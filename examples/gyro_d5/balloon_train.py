"""Train just the YOLO26n detection head on an isolated, local balloon corpus."""
import argparse
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import time

import cv2 as cv
import numpy as np
import torch

from balloon_data import check_sources, PLAN_SHA

TRAIN = ("20230605-222300", "20230605-223434", "20260511-233633")
CONTROL = "20230711-175929"
BASE_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
EPOCHS, BATCH, SEED = 10, 16, 5124


def samples(root, names, seen):
    images, labels = [], []
    for name in names:
        rows = json.loads((root/name/"samples.json").read_text())
        for r in rows:
            path = root/name/r["file"]
            if r["recording"] != name or path.resolve().parent != (root/name).resolve():
                raise ValueError("Invalid source")
            im = cv.imread(str(path))
            if im.shape != (192,192,3) or sha256(im).hexdigest() != r["sha256"] or r["sha256"] in seen:
                raise ValueError("Invalid or duplicate crop")
            seen.add(r["sha256"])
            images.append(im[:,:,::-1])
            labels.append(torch.tensor(r["boxes"],dtype=torch.float32).reshape(-1,4))
    return torch.tensor(np.stack(images)).permute(0,3,1,2).float().div_(255), labels


@torch.no_grad()
def features(model, images):
    model.eval()
    data = []
    for x in images.split(BATCH):
        history = []
        for layer in model.model[:-1]:
            if layer.f != -1:
                x = (history[layer.f] if isinstance(layer.f,int)
                     else [x if j == -1 else history[j] for j in layer.f])
            x = layer(x)
            history.append(x if layer.i in model.save else None)
        data.append([history[j] for j in model.model[-1].f])
    return [torch.cat(z) for z in zip(*data)]


@torch.no_grad()
def evaluate(head, maps, labels):
    from torchvision.ops import box_iou, box_convert
    head.eval()
    hits = found = total = 0
    for start in range(0,len(labels),BATCH):
        out = head([x[start:start+BATCH] for x in maps])[0]
        for result,truth in zip(out,labels[start:]):
            pred = result[result[:,4] >= .25,:4]
            total += len(truth)
            found += len(pred)
            if len(truth):
                overlap = box_iou(pred,box_convert(truth*192,"cxcywh","xyxy"))
                for row in overlap:
                    if row.max() >= .5:
                        overlap[:,row.argmax()] = 0
                        hits += 1
    return dict(tp=hits, fp=found-hits, labels=total, f1=2*hits/(total+found))


def train(args):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO, __version__
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.cfg import get_cfg
    cv.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    if sha256(args.base.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError("Expected the pinned generic YOLO26n checkpoint")
    sources = {p.stem:p for p in args.movies}
    names = (*TRAIN,CONTROL)
    if set(sources) != set(names) or len(args.movies) != len(names):
        raise ValueError("Incorrect source set")
    check_sources(args.archive,args.movies)
    seen = set()
    x, labels = samples(args.crops,TRAIN,seen)
    control, truth = samples(args.crops,[CONTROL],seen)
    args.out.mkdir(parents=True,exist_ok=False)
    log = dict(train=TRAIN,control=CONTROL,plan_sha256=PLAN_SHA,base_sha256=BASE_SHA,
               manifests={s:sha256((args.crops/s/"samples.json").read_bytes()).hexdigest() for s in names},
               seed=SEED,ultralytics=__version__,torch=torch.__version__,epochs=EPOCHS,
               train_crops=len(x),train_boxes=sum(map(len,labels)),negative_crops=sum(len(l)==0 for l in labels),
               control_crops=len(control),history=[])
    print(log)
    source = YOLO(str(args.base)).model
    model = DetectionModel(copy.deepcopy(source.yaml),nc=1,verbose=False)
    model.load(source)
    model.names = {0:"yellow_balloon"}
    model.args = get_cfg(overrides=dict(epochs=EPOCHS,device="cpu",batch=BATCH,imgsz=192,amp=False,
                                        seed=SEED,optimizer="AdamW",lr0=.001))
    model.requires_grad_(False)
    head = model.model[-1]
    head.requires_grad_(True)
    criterion = model.init_criterion()
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=.00008)
    flipped = [r.clone() for r in labels]
    for r in flipped:
        r[:,0] = 1-r[:,0]
    x = torch.cat((x,x.flip(3)))
    labels += flipped
    start = time.monotonic()
    print("caching frozen features")
    maps = features(model,x)
    checks = features(model,control)
    print("cached",time.monotonic()-start)
    best = -1
    for epoch in range(1,EPOCHS+1):
        head.train()
        values = []
        for idx in torch.randperm(len(labels)).split(BATCH):
            rows = [labels[i] for i in idx]
            boxes = torch.cat(rows)
            batch = dict(img=x[idx],bboxes=boxes,cls=torch.zeros(len(boxes),1),
                         batch_idx=torch.repeat_interleave(torch.arange(len(idx)),torch.tensor(list(map(len,rows)))))
            optimizer.zero_grad(set_to_none=True)
            loss,_ = criterion(head([m[idx] for m in maps]),batch)
            value = loss.sum()/len(idx)
            if not torch.isfinite(value):
                raise ArithmeticError("Nonfinite loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),10.)
            optimizer.step()
            values.append(value.item())
        scheduler.step()
        criterion.update()
        result = dict(epoch=epoch,loss=float(np.mean(values)),elapsed=time.monotonic()-start,
                      **evaluate(head,checks,truth))
        print(result)
        log["history"].append(result)
        if result["f1"] > best:
            log["selected_epoch"] = epoch
            best = result["f1"]
            torch.save(model.state_dict(),args.out/"best.pth")
        (args.out/"training.json").write_text(json.dumps(log,indent=2))
    model.load_state_dict(torch.load(args.out/"best.pth",map_location="cpu",weights_only=True))
    model.eval()
    model.requires_grad_(False)
    torch.save(dict(model=copy.deepcopy(model),ema=None,train_args=vars(model.args),epoch=-1),args.out/"balloon.pt")
    export(model,control,args.out)


def export(model,control,out):
    import onnxruntime as ort
    class Boxes(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, image):
            return self.net(image)[0]
    boxes = Boxes(model.fuse(verbose=False)).eval()
    path = out/"balloon.onnx"
    torch.onnx.export(boxes,control[:1].contiguous(),str(path),input_names=["images"],output_names=["boxes"],
                      opset_version=17)
    session = ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    for x in control[::10]:
        x = x[None].contiguous()
        actual = session.run(None,{"images":x.numpy()})[0]
        expected = boxes(x).detach().numpy()
        np.testing.assert_allclose(actual[0,:1,:5],expected[0,:1,:5],atol=.002,rtol=.001)
    print("verified",sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","base","crops","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("movies",type=Path,nargs=4)
    train(parser.parse_args())
