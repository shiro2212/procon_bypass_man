"""Run the v32 crops in parallel on CPU, preserving proposal and tie-break order."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import chain
from time import perf_counter

import cv2 as cv
import numpy as np
import onnxruntime as rt

from enemy_io import OnnxEnemy
from enemy_pseudo import digest, views
from enemy_review import require
from enemy_track import Detection, iou
from enemy_zoom import View, merge, seeds, tiles, valid

WIDTHS = (320, 416, 512, 576, 768)
WORKERS = 5


def crop_model(path, expected):
    """One shared read-only model. Parallelism is across crops, not inside a crop."""
    require(digest(path) == expected, "Unexpected crop weights")
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    model = OnnxEnemy(session, secondary=True, proposals=True)
    require(model.side == 320, "Expected 320-pixel crop detector")
    return model


def grid_pair(image, model, tile):
    """Keep one resize per tile. Grid images are mirrored after resizing in v32."""
    x, y, size = tile
    scale = size/320
    resized = cv.resize(image[y:y+size, x:x+size], (320, 320), interpolation=cv.INTER_LINEAR)
    result = []
    for mirrored in (False, True):
        patch = cv.flip(resized, 1) if mirrored else resized
        blob = cv.dnn.blobFromImage(patch, 1./255, swapRB=True)
        raw = model.session.run(None, {model.name: blob})[0][0]
        for a, b, c, d, score, cls in raw[raw[:, 4] >= .025].tolist():
            if not (cls == 0 and .025 <= score <= 1 and 2 < a < c < 318 and 2 < b < d < 318):
                continue
            if mirrored:
                a, c = 320-c, 320-a
            box = x+a*scale, y+b*scale, x+c*scale, y+d*scale
            if 18 <= box[3]-box[1] <= 150 and box[2]-box[0] >= 8:
                result.append(View(Detection(box, score), tile, mirrored))
    return result


def centered_jobs(locations):
    """Match the original loop over peaks and sorted (left, top, width, height)."""
    for peak in locations:
        x, y = peak.center
        regions = [(max(0, min(1920-w, round(x-w/2))), max(0, min(1080-w, round(y-w/2))), w)
                   for w in WIDTHS]
        for region in sorted(regions):
            yield peak, region


def centered_pair(image, model, job):
    """The original centered path mirrors before resizing and checks the margins."""
    peak, tile = job
    result = []
    for row in views(image, [peak.box], None, model, widths=(tile[2],)):
        det = Detection(tuple(row["box"]), row["score"])
        if valid(det) and iou(peak.box, det.box) >= .32:
            result.append(View(det, tile, row["flip"]))
    return result


class FastZoom:
    """Reuse a bounded executor across frames. Use as a context manager."""

    def __init__(self, detector, workers=WORKERS):
        require(detector.side == 320, "Expected a 320-pixel crop detector")
        require(type(workers) is int and 1 <= workers <= 16, "Invalid worker count")
        self.detector = detector
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="d4-zoom")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _collect(self, operation, image, jobs):
        # executor.map yields in submission order even if later tasks finish first.
        groups = self.pool.map(partial(operation, image, self.detector), jobs)
        return list(chain.from_iterable(groups))

    def __call__(self, image, original):
        require(image.shape == (1080, 1920, 3) and image.dtype == np.uint8,
                "Expected a full HD BGR image")
        start = perf_counter()
        grid = self._collect(grid_pair, image, tiles())
        locations = seeds(grid, original)
        extra = self._collect(centered_pair, image, centered_jobs(locations))
        detections, audit = merge(image, original, grid+extra)
        audit.update(grid_candidates=len(grid), centered_candidates=len(extra),
                     locations=[d.box for d in locations], extra_ms=(perf_counter()-start)*1000)
        return detections, audit
