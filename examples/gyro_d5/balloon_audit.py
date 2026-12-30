"""Attribute misses after comparison. Never use the audit to generate grants."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np

import live
from appearance import _components
from balloon_color import purple_at
from balloon_prepare import require
from balloon_track import _seed
from outline import _center, snap_center
from practice import verify_torso


def stage(image,point,proposal):
    if not proposal:
        return "no_box"
    bodies = list(_components(image,point,None,coarse=True,torso=True))
    if len(bodies)!=1:
        return "outline"
    axis = _center(bodies[0])
    _,h,labels,_,_ = bodies[0]
    x,y,w,full,_ = proposal
    if (axis is None or abs(h-full)>.10*h or abs(labels.shape[1]-w)>.15*h
            or dist((x,y),axis)>.10*h):
        return "geometry"
    center = tuple(map(round,axis))
    if not (640<=center[0]<=1280 and 160<=center[1]<=920
            and live.Practice.yellow(image,center,h)):
        return "yellow"
    return "seed" if _seed(image,point,proposal) is not None else "inside"


def inspect(z,pixels,negative,point,a,b,practice):
    require(a["point"]==b["point"]==point,"Click drift")
    image = pixels[0]
    snap = None
    if practice.lobby(image) and not purple_at(image,point):
        try:
            snap = snap_center(image,point,torso_check=verify_torso)
        except ValueError:
            pass
    # Count the first available center, *before* testing it against the
    # reference. Never choose whichever has a lower error.
    fallback = b["proposal"]
    hybrid = snap if snap is not None else (fallback[:2] if fallback else None)
    def classify(center):
        if center is None:
            return "miss"
        if negative:
            return "background"
        return "match" if dist(center,point)<=10 else "wrong"
    return dict(id=z["id"],negative=negative,current=classify(snap),hybrid=classify(hybrid),
                proposal=classify(fallback[:2] if fallback else None),
                stage=stage(image,point,fallback) if b["inference_ms"] else "skipped",
                reason=a["rejection"] or a["trace"][0]["reason"] or "accepted",
                accepted=int(b["trace"][0]["xy"] is not None),used=int(b["used"]),
                follow=int(any(b["decisions"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures",type=Path)
    parser.add_argument("results",type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    out = args.results
    fixed = json.loads((out/"freeze.json").read_text())
    data = (args.fixtures/"fixtures.json").read_bytes()
    require(sha256(data).hexdigest()==fixed["fixtures"],"Fixture mismatch")
    require(all(sha256((Path(__file__).parent/k).read_bytes()).hexdigest()==v
                for k,v in fixed["code"].items()),"Replay code changed")
    with (out/"pairs.jsonl").open() as f:
        pairs = {(r["id"],r["negative"],r["version"]):r for r in map(json.loads,f) if r["mode"]=="fixed"}
    require(len(pairs)==672,"Incomplete comparison")
    practice = live.Practice(live.REFERENCE)
    records = []
    for z in json.loads(data):
        pixels = np.load(args.fixtures/(z["id"]+".npy"),mmap_mode="r",allow_pickle=False)
        for n,p in enumerate([z["point"],*z["negatives"]]):
            records.append(inspect(z,pixels,n,p,pairs[z["id"],n,"current"],pairs[z["id"],n,"hybrid"],practice))
    with (out/"audit.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    counts = {}
    for n,label in [(False,"target"),(True,"background")]:
        subset = [r for r in records if bool(r["negative"])==n]
        counts[label] = {k:Counter(r[k] for r in subset) for k in ("current","hybrid","proposal","stage","reason")}
    (out/"audit.json").write_text(json.dumps(counts,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
