"""D4 v34: overlap the independent CPU tasks and avoid redundant layout conversions."""
from concurrent.futures import wait
from itertools import chain
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as rt

from enemy_io import OnnxEnemy
from enemy_pseudo import digest
from enemy_validation import require
from enemy_zoom import merge, seeds, tiles
from enemy_zoom_fast import FastZoom, centered_jobs, centered_pair, crop_model, grid_pair

CROP_SHA = "b8362cbf0575d5ef501adbcdde2051060f30be3165087da8b4a070d42380b156"
NCHWC = "com.microsoft.nchwc"


def _options():
    options = rt.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def full_model(path, expected):
    require(digest(path) == expected, "Unexpected full-screen weights")
    session = rt.InferenceSession(str(path), _options(), providers=["CPUExecutionProvider"])
    return OnnxEnemy(session, proposals=True)


def _bypass(nodes, shapes, boundaries):
    """Find whole components where no consumer needs ordinary NCHW storage.

    On this x86 provider channels are blocked in groups of 8 or 16. A split
    or concatenation on whole 16-channel boundaries copies identical spans
    in either layout. Pointwise operations commute with the permutation.
    Block the entire component at a fan-out to any other operation.
    """
    parents, candidates = {}, {}
    blocked = set(boundaries)

    def root(key):
        while key in parents:
            key = parents[key]
        return key

    def aligned(key):
        dims = shapes.get(key, ())
        return len(dims) == 4 and min(dims) > 0 and dims[1] % 16 == 0

    for index, node in enumerate(nodes):
        op, domain = node.op_type, node.domain
        attrs = {a.name: a.i for a in node.attribute}
        inputs, outputs = list(node.input), list(node.output)
        if domain == NCHWC and len(inputs) == len(outputs) == 1 and not attrs.get("channels_last"):
            if op == "ReorderInput" and aligned(inputs[0]):
                candidates[index] = inputs[0]
                blocked.update(outputs)
                continue
            if (op == "ReorderOutput" and aligned(outputs[0])
                    and attrs.get("channels") == shapes[outputs[0]][1]):
                candidates[index] = outputs[0]
                blocked.update(inputs)
                continue
        data = inputs[:1] if op == "Split" else inputs
        keys = data + outputs
        if all(aligned(k) for k in keys) and (
            (domain == "com.microsoft" and op == "QuickGelu")
            or (not domain and op == "Add" and len({shapes[k] for k in keys}) == 1)
            or (not domain and op in ("Split", "Concat") and attrs.get("axis") == 1)
        ):
            for k in keys[1:]:
                a, b = root(keys[0]), root(k)
                if a != b:
                    parents[b] = a
        else:
            blocked.update(inputs + outputs)
    fixed = {root(k) for k in blocked}
    return {i for i, name in candidates.items() if root(name) not in fixed}


def _rewrite(graph, shapes):
    nodes = list(graph.node)
    skip = _bypass(nodes, shapes, {x.name for x in (*graph.input, *graph.output, *graph.initializer)})
    aliases = {nodes[i].output[0]: nodes[i].input[0] for i in skip}
    del graph.node[:]
    for index, node in enumerate(nodes):
        if index not in skip:
            for j, key in enumerate(node.input):
                while key in aliases:
                    key = aliases[key]
                node.input[j] = key
            graph.node.append(node)
    return len(skip)


def compact_crop(path, expected):
    """Only specialize the verified 320 model on the tested runtime. No weight edits."""
    require(digest(path) == expected, "Unexpected crop weights")
    if (expected != CROP_SHA or platform.machine() != "x86_64"
            or rt.__version__ != "1.23.2"):
        return crop_model(path, expected), 0
    try:
        import onnx
    except ImportError:
        return crop_model(path, expected), 0

    source = onnx.shape_inference.infer_shapes(onnx.load(path))
    shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
              for v in source.graph.value_info}
    with TemporaryDirectory() as temp:
        optimized = Path(temp) / "cpu.onnx"
        options = _options()
        options.optimized_model_filepath = str(optimized)
        reference = rt.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        local = onnx.load(optimized)
    count = _rewrite(local.graph, shapes)
    if not count:
        return OnnxEnemy(reference, secondary=True, proposals=True), 0
    options = _options()
    options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    packed = rt.InferenceSession(local.SerializeToString(), options, providers=["CPUExecutionProvider"])
    model = OnnxEnemy(packed, secondary=True, proposals=True)
    # Catch a provider/layout mismatch before the first replay.
    probe = np.random.default_rng(34).random((1, 3, 320, 320), dtype=np.float32)
    require(reference.run(None, {model.name: probe})[0].tobytes()
            == packed.run(None, {model.name: probe})[0].tobytes(), "CPU layout mismatch")
    return model, count


class OverlapZoom(FastZoom):
    """Run full(image) in the caller while grid pairs run on v33's pool."""

    def __call__(self, image, full):
        require(image.shape == (1080, 1920, 3) and image.dtype == np.uint8,
                "Expected a full HD BGR image")
        pending = [self.pool.submit(grid_pair, image, self.detector, tile) for tile in tiles()]
        try:
            original = full(image)
            groups = [f.result() for f in pending]
        except BaseException:
            wait(pending)
            raise
        grid = list(chain.from_iterable(groups))
        locations = seeds(grid, original)
        extra = self._collect(centered_pair, image, centered_jobs(locations))
        detections, audit = merge(image, original, grid + extra)
        audit.update(grid_candidates=len(grid), centered_candidates=len(extra),
                     locations=[d.box for d in locations])
        return original, detections, audit
