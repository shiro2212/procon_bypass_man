"""Offline training crops only. The replay manifest is an exclusion list."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import cv2 as cv
import numpy as np

PLAN_SHA = "0c311b2f8a5bf37e97011619437e42efbc332122188d8b5a7120f4730f7361f2"
SEALED = {"20230625","20230702","20231010"}


def check_sources(archive, sources):
    raw = (archive/"plan.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PLAN_SHA:
        raise ValueError("Unrecognized validation manifest")
    plan = json.loads(raw)
    held = {z["recording"] for z in plan}
    if len(plan)!=112 or len(held)!=34:
        raise ValueError("Invalid split")
    paths = json.loads((archive/"paths.json").read_text())
    # Reject aliases of held-out movies, including copies with the same size.
    sizes = {Path(paths[name]).stat().st_size for name in held}
    for path in sources:
        if (not re.fullmatch(r"20[0-9]{6}-[0-9]{6}",path.stem)
                or path.stem in held or path.stem[:8] in SEALED
                or path.is_symlink() or not path.is_file() or path.stat().st_size in sizes):
            raise ValueError("Ineligible movie: "+path.name)
        sizes.add(path.stat().st_size)
    return held


def candidates(image):
    """Yellow connected bodies with several vertically enclosed dark bands."""
    hsv = cv.cvtColor(image,cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv,(13,74,68),(40,255,255))
    mask = cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    bodies,possible = [],[]
    for contour in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv.boundingRect(contour)
        if not 38<=h<=430 or not .22*h<=w<=1.35*h:
            continue
        possible.append((x,y,w,h))
        if (not 53<=h<=320 or not .36*h<=w<=.88*h or y<75 or y+h>=1000
                or x<4 or x+w>=1916 or not .41<cv.contourArea(contour)/(w*h)<.97):
            continue
        local = mask[y:y+h,x:x+w]>0
        if not .25<local.mean()<.86 or local[:max(2,h//12)].mean()>.58:
            continue
        stripe = local[round(h*.06):round(h*.86)]
        edges = np.diff(stripe.astype(np.int8),axis=0)
        cols = np.flatnonzero(np.count_nonzero(edges,axis=0)==8)
        cols = cols[stripe[0,cols]&stripe[-1,cols]]
        if len(cols)<3:
            continue
        bands = np.nonzero(edges[:,cols].T)[1].reshape(-1,4,2)
        gap = np.diff(bands.mean(axis=-1),axis=1)/h
        widths = (bands[:,:,1]-bands[:,:,0])/h
        ok = ((gap.min(1)>.065)&(gap.max(1)<.175)&(np.ptp(gap,axis=1)<.068)
              &(widths.min(1)>.009)&(widths.max(1)<.13))
        if ok.sum()>=max(3,.07*w):
            bodies.append((x,y,w,h))
    return sorted(bodies),possible


def clipped(box,left,top,side):
    x,y,w,h = box
    x0,y0 = max(x-left,0),max(y-top,0)
    x1,y1 = min(x+w-left,side),min(y+h-top,side)
    if x1<=x0 or y1<=y0 or (x1-x0)*(y1-y0)<.65*w*h:
        return
    return [(x0+x1)/2/side,(y0+y1)/2/side,(x1-x0)/side,(y1-y0)/side]


def extract(path,out,start,stop,stride,cap_count):
    root = out/path.stem
    root.mkdir(parents=True,exist_ok=False)
    rng = random.Random(path.stem)
    stream = cv.VideoCapture(str(path))
    if not stream.isOpened() or stream.get(3)*9!=stream.get(4)*16:
        raise ValueError("Expected local 16:9 recording")
    if start:
        stream.set(cv.CAP_PROP_POS_FRAMES,start)
    records = []
    seen = set()
    def save(x,y,side,labels):
        left,top = min(1920-side,max(0,x-side//2)),min(1080-side,max(0,y-side//2))
        boxes = [c for b in labels if (c:=clipped(b,left,top,side))]
        if labels and not boxes:
            return
        im = cv.resize(image[top:top+side,left:left+side],(192,192),interpolation=cv.INTER_AREA)
        key = hashlib.sha256(im).hexdigest()
        if key in seen:
            return
        seen.add(key)
        file = f"{i:06d}-{len(records):05d}.png"
        if not cv.imwrite(str(root/file),im):
            raise IOError(file)
        records.append(dict(recording=path.stem,index=i,t_ms=round(stream.get(0),3),
                            roi=[left,top,side],file=file,boxes=boxes,sha256=key))
    try:
        for i in range(start,stop,stride):
            ok,image = stream.read()
            if not ok:
                break
            if image.shape[:2]!=(1080,1920):
                image = cv.resize(image,(1920,1080),interpolation=cv.INTER_AREA)
            bodies,possible = candidates(image)
            rng.shuffle(bodies)
            for x,y,w,h in bodies[:2]:
                side = max(round(h*1.28),rng.choice((320,384,384,448,512)))
                radius = min(round(.24*side),(side-h)//2-4)
                save(x+w//2+rng.randint(-radius,radius),y+h//2+rng.randint(-radius,radius),side,bodies)
            if rng.random()<.30:
                for _ in range(12):
                    u,v = rng.randint(192,1728),rng.randint(192,888)
                    if not any(x<u+192 and y<v+192 and x+w>u-192 and y+h>v-192
                               for x,y,w,h in possible):
                        save(u,v,384,[])
                        break
            if len(records)>=cap_count:
                break
            for _ in range(stride-1):
                if not stream.grab():
                    break
    finally:
        stream.release()
    (root/"samples.json").write_text(json.dumps(records,indent=1))
    print(path.name,Counter("pos" if a["boxes"] else "neg" for a in records),
          "boxes",sum(len(a["boxes"]) for a in records),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("start",type=int)
    parser.add_argument("stop",type=int)
    parser.add_argument("--stride",type=int,default=18)
    parser.add_argument("--limit",type=int,default=1000)
    args = parser.parse_args()
    cv.setNumThreads(1)
    check_sources(args.archive,[args.source])
    if not 0<=args.start<args.stop or args.stride<=0:
        raise ValueError("Invalid frame range")
    extract(args.source,args.out,args.start,args.stop,args.stride,args.limit)


if __name__=="__main__":
    main()
