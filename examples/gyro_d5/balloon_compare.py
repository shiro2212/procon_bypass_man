"""Paired, offline comparison. Never create a camera, follow link or SSH session."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from math import dist
from pathlib import Path
from time import perf_counter, sleep

import cv2 as cv
import numpy as np

import live
from balloon_prepare import read_inputs, require, validate, PLAN
from balloon_detector import Detector
from balloon_track import create_trial, unique_box


def iou(box,reference):
    x,y,w,h,_ = box
    l,t,a,b = reference[:4]
    common = max(0,min(x+w/2,l+a)-max(x-w/2,l))*max(0,min(y+h/2,t+b)-max(y-h/2,t))
    return common/(w*h+a*b-common)


def detect(detector,im,point,z,negative):
    then = perf_counter()
    boxes = detector(im,point)
    ms = 1000*(perf_counter()-then)
    under = [b for b in boxes if abs(b[0]-point[0])<=b[2]/2 and abs(b[1]-point[1])<=b[3]/2]
    match = max([iou(b,z["reference"][0]) for b in under],default=0.) if not negative else None
    return dict(id=z["id"],negative=negative,boxes=boxes,under=len(under),
                matched=match,unique=unique_box(boxes,point),ms=ms)


def trial(practice,pool,detector,frames,z,point,negative,mode,version):
    paced = mode=="paced"
    inference = []

    def clock():
        if paced:
            return frames[0].received+(perf_counter()-epoch)
        return frame.received+.005

    def predict(image,xy):
        start = perf_counter()
        boxes = detector(image,xy)
        inference.append((perf_counter()-start)*1000)
        return boxes

    if version=="current":
        run = live.Trial(practice,live.Simulation(),pool,clock=clock)
    else:
        run = create_trial(practice,pool,predict,clock=clock)
    click = live.Click(0,tuple(point),True)
    trace = []
    epoch = perf_counter()
    try:
        for i,frame in enumerate(frames):
            if paced:
                sleep(max(0,frame.received-clock()))
                sleep(.002)
            start = perf_counter()
            view = run.step(frame,click if i==0 else None)
            end = perf_counter()
            lag = (end-epoch+frames[0].received-frame.received)*1000
            if paced and lag>35 and view.status!="STOP":
                # Do not count late CHECK results, even before a grant.
                require(view.status=="CHECK","Late grant")
                view = run.stop(frame,"STALE")
            xy = None if view.center is None else list(map(float,view.center))
            trace.append(dict(i=i,state=view.status,reason=view.reason,xy=xy,
                              ms=round((end-start)*1000,5),age_ms=round(lag,5) if paced else None))
            if view.status=="STOP":
                break
        require(len(inference)<=1,"Repeated inference")
        return dict(id=z["id"],version=version,mode=mode,negative=negative,point=point,
                    trace=trace,decisions=[int(x) for x in run.link.decisions],
                    inference_ms=inference,proposal=getattr(run,"proposal",None),
                    used=getattr(run,"used_yolo",False),rejection=run.rejection)
    finally:
        run.reset()


def score(row,z):
    first = row["trace"][0]
    accepted = first["xy"] is not None
    good = bool(not row["negative"] and accepted and dist(first["xy"],z["point"])<=10)
    x10 = row["trace"][10]["xy"] if len(row["trace"])>10 else None
    error = abs(x10[0]-z["point"][0]-z["dx10"]) if x10 and not row["negative"] else None
    last = row["trace"][-1]
    return dict(id=z["id"],recording=z["recording"],version=row["version"],mode=row["mode"],
                negative=row["negative"],distance=z["distance"],motion=z["motion"],initial=first["reason"] or first["state"],
                accepted=int(accepted),correct=int(good),wrong=int(accepted and not good),
                inference=int(bool(row["inference_ms"])),proposal=int(row["proposal"] is not None),used=int(row["used"]),
                any10=int(x10 is not None),good10=int(error is not None and error<=10),err10=error,
                armed=int(bool(row["decisions"])),start=int(any(row["decisions"])),
                commands=sum(bool(v) for v in row["decisions"]),end=last["reason"] or last["state"],
                frames=sum(t["xy"] is not None for t in row["trace"]),click_ms=first["ms"])


def timing(values):
    if not values:
        return None
    return dict(n=len(values),p50=round(float(np.median(values)),3),
                p95=round(float(np.percentile(values,95)),3),over35=sum(t>35 for t in values))


def summarize(rows,raw,lookup,out):
    scores = [score(r,lookup[r["id"]]) for r in rows]
    with (out/"byclip.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    result = {}
    for mode in ("fixed","paced"):
        for neg in (False,True):
            subset = [s for s in scores if s["mode"]==mode and bool(s["negative"])==neg]
            total = 224 if neg else 112
            require(len(subset)==2*total,"Missing trials")
            table = {}
            tracks = {}
            for version in ("current","hybrid"):
                trials = [r for r in rows if r["mode"]==mode and r["version"]==version
                          and bool(r["negative"])==neg]
                tracks[version] = {(r["id"],r["negative"],t["i"]):t["ms"] for r in trials
                                   for t in r["trace"][1:] if t["xy"] is not None}
                sel = [s for s in subset if s["version"]==version]
                require(len(set((s["id"],s["negative"]) for s in sel))==total,"Duplicate")
                summary = {k:sum(s[k] for s in sel) for k in ("accepted","correct","wrong","inference",
                          "proposal","used","any10","good10","armed","start","commands","frames")}
                summary.update(n=total,initial=Counter(s["initial"] for s in sel),
                               end=Counter(s["end"] for s in sel),
                               click=timing([s["click_ms"] for s in sel]),
                               accepted_click=timing([s["click_ms"] for s in sel if s["accepted"]]),
                               inference_ms=timing([v for r in trials for v in r["inference_ms"]]),
                               track=timing(list(tracks[version].values())))
                table[version] = summary
            common = tracks["current"].keys() & tracks["hybrid"].keys()
            for key in tracks:
                table[key]["common_track"] = timing([tracks[key][k] for k in common])
            if not neg:
                for metric in ("correct","start","good10"):
                    a,b = [{s["id"] for s in subset if s["version"]==v and s[metric]} for v in tracks]
                    table[metric+"_change"] = dict(gained=sorted(b-a),lost=sorted(a-b))
            result[mode+("_background" if neg else "")] = table
    targets = [r for r in raw if not r["negative"]]
    backgrounds = [r for r in raw if r["negative"]]
    require(len(targets)==112 and len(backgrounds)==224,"Incomplete detector observations")
    result["detector"] = dict(match=sum(r["matched"]>=.5 for r in targets),
                              unique=sum(bool(r["unique"]) for r in targets),
                              background=sum(bool(r["under"]) for r in backgrounds),
                              unique_background=sum(bool(r["unique"]) for r in backgrounds),
                              ms=timing([r["ms"] for r in targets]))
    (out/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","fixtures","model","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    data = (args.fixtures/"fixtures.json").read_bytes()
    require(sha256(data).hexdigest()=="306b085655380883aeeca6a70037b8b4975a7c46146f7f72abb62e05803cc771",
            "Expected the original 112 targets and 224 background controls")
    cases = json.loads(data)
    expected = read_inputs(args.archive)
    require([{k:v for k,v in z.items() if k!="negatives"} for z in cases]==expected,"Fixture drift")
    require(all(len(z["negatives"])==2 and z["negatives"][0]!=z["negatives"][1] for z in cases),"Backgrounds")
    practice = live.Practice(live.REFERENCE)
    detector = Detector(args.model)
    args.out.mkdir(parents=True,exist_ok=False)
    manifest = dict(plan=PLAN,fixtures=sha256(data).hexdigest(),model=sha256(args.model.read_bytes()).hexdigest(),
                    code={p.name:sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob("*.py")},cv=cv.__version__,numpy=np.__version__)
    (args.out/"freeze.json").write_text(json.dumps(manifest,indent=2,sort_keys=True))
    raw,rows = [],[]
    with ThreadPoolExecutor(4) as pool, (args.out/"pairs.jsonl").open("x") as log:
        # Warm up on the existing local practice reference, outside all 34.
        warm = list(live.recording(live.REFERENCE,20700,20700,20734,345687,346254))
        frames = [live.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(warm)]
        for _ in range(5):
            detector(frames[0].image,(1043,478))
        trial(practice,pool,detector,frames,{"id":"warm"},[1043,478],0,"fixed","current")
        for index,z in enumerate(cases):
            pixels = np.load(args.fixtures/(z["id"]+".npy"),allow_pickle=False)
            validate(pixels,z)
            pixels.flags.writeable = False
            frames = [live.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(zip(z["pts"],pixels))]
            for neg,point in enumerate([z["point"],*z["negatives"]]):
                for k,mode in enumerate(("paced","fixed")):
                    order = ["current","hybrid"]
                    if (index+k+neg)%2:
                        order.reverse()
                    for version in order:
                        row = trial(practice,pool,detector,frames,z,point,neg,mode,version)
                        log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                        rows.append(row)
                raw.append(detect(detector,pixels[0],point,z,neg))
            log.flush()
            if (index+1)%8==0:
                print(index+1,"/ 112",flush=True)
    (args.out/"detector.json").write_text(json.dumps(raw,indent=1,allow_nan=False))
    summarize(rows,raw,{z["id"]:z for z in cases},args.out)


if __name__=="__main__":
    main()
