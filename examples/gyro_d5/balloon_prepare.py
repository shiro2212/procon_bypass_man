"""Reproduce the locked 34-recording practice set. No training or hardware."""
import argparse
import json
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import cv2 as cv
import numpy as np


PLAN = "0c311b2f8a5bf37e97011619437e42efbc332122188d8b5a7120f4730f7361f2"
# Locks the 224 reviewed background clicks, including the ceiling beams.
FIXTURES = "306b085655380883aeeca6a70037b8b4975a7c46146f7f72abb62e05803cc771"
LABELS = (
    "12f362f4197f4f29189fa2ed288a017a69027899236aa98f857cc9fbeb1dc700",
    "b75ca747e4b8ba88ec701242aed40965d5f4b65b53d66bc25018dd7a42a72940",
    "cf6ce9a696fe6a28deea4820c1ec982258eee55961db0389330ac4ceda3be9d1",
)
SHAPE = (34,1080,1920,3)


def require(condition,what):
    if not condition:
        raise ValueError(what)


def read_inputs(archive):
    raw = (archive/"plan.json").read_bytes()
    require(sha256(raw).hexdigest()==PLAN,"Unexpected validation plan")
    rows = sorted(json.loads(raw),key=lambda z:(z["recording"],z["start"]))
    require(len(rows)==len({z["id"] for z in rows})==112
            and len({z["recording"] for z in rows})==34,"Unexpected recording split")
    labels = {}
    for i,digest in enumerate(LABELS):
        raw = (archive/f"labels{i}.txt").read_bytes()
        require(sha256(raw).hexdigest()==digest,"Unexpected 10-frame labels")
        for line in raw.decode("utf8").splitlines():
            if line.strip():
                key,value = line.split()
                require(int(key) not in labels,"Duplicate label")
                labels[int(key)] = float(value)
    require(sorted(labels)==list(range(len(rows))),"Missing label")
    for i,z in enumerate(rows):
        z["dx10"] = labels[i]
        require(len(z["pts"])==SHAPE[0],z["id"])
    return rows


def validate(a,z):
    require(a.shape==SHAPE and a.dtype==np.uint8 and a.flags.c_contiguous
            and sha256(a).hexdigest()==z["sha"],"Unexpected pixels in "+z["id"])


def decode(archive,dest,rows):
    paths = json.loads((archive/"paths.json").read_text())
    for name,group in groupby(rows,key=lambda z:z["recording"]):
        entries = list(group)
        if all((dest/(z["id"]+".npy")).exists() for z in entries):
            for z in entries:
                validate(np.load(dest/(z["id"]+".npy"),mmap_mode="r"),z)
            continue
        require(name[:8] not in ("20230625","20230702","20231010")
                and name!="20260511-233633","Reserved recording")
        path = Path(paths[name])
        require(path.stem==name and path.is_file() and not path.is_symlink(),name)
        cap = cv.VideoCapture(str(path))
        n = 0
        try:
            for z in entries:
                key = z["id"]
                require(n<=z["start"],"Overlapping clips")
                for _ in range(n,z["start"]):
                    require(cap.grab(),key)
                frames = np.empty(SHAPE,dtype=np.uint8)
                for i,t in enumerate(z["pts"]):
                    ok,img = cap.read()
                    require(ok and img.shape==SHAPE[1:] and img.dtype==np.uint8,key)
                    require(abs(t-cap.get(cv.CAP_PROP_POS_MSEC)/1000)<1e-7,"Timestamp "+key)
                    frames[i] = img
                validate(frames,z)
                n = z["start"]+len(frames)
                out = dest/(key+".npy")
                if out.exists():
                    validate(np.load(out,mmap_mode="r"),z)
                else:
                    temp = dest/(key+".part.npy")
                    np.save(temp,frames,allow_pickle=False)
                    validate(np.load(temp,mmap_mode="r"),z)
                    temp.rename(out)
                print("verified",key,flush=True)
                del frames
        finally:
            cap.release()


def backgrounds(frame,z):
    """Choose one textured or warm distractor and one nearby control."""
    # Use only frame zero and the existing target annotation. No detector
    # scores, controller outputs, or later frames enter the selection.
    crop = frame[20:1060,440:1480]
    hsv = cv.cvtColor(crop,cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv,(10,65,43),(45,255,255))
    forbidden = np.zeros_like(mask)
    # Multiple saturation levels prevent a dim balloon from merging with
    # a yellow wall and escaping exclusion as one oversized component.
    for hue,lo,hi in ((10,65,43),(11,110,55),(12,133,70)):
        gold = cv.inRange(hsv,(hue,lo,hi),(45,255,255))
        closed = cv.morphologyEx(gold,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
        for a,b,w,h,area in cv.connectedComponentsWithStats(closed)[2][1:]:
            if h>=26 and w>=12 and .12*h<=w<=2*h and area>=180:
                cv.rectangle(forbidden,(a-54,b-54),(a+w+54,b+h+54),255,-1)
    x,y,w,h = z["proposal"][2][:4]
    cv.rectangle(forbidden,(x-440-80,y-20-80),(x-440+w+80,y-20+h+80),255,-1)
    gy,gx = np.mgrid[168:920:12,648:1280:12]
    allowed = ((forbidden[gy-20,gx-440]==0)
               & ((abs(gx-960)>96)|(gy<405)|(gy>640))
               & ((abs(gx-920)>196)|(gy<560)))
    require(allowed.any(),"Review background clicks for "+z["id"])
    x,y = gx[allowed],gy[allowed]
    distance = np.hypot(x-z["point"][0],y-z["point"][1])
    yy,xx = y-20,x-440

    def density(image,size):
        return cv.blur(image,(size,size))[yy,xx].astype(float)
    # Prefer structures, ink and signage over blank walls when available.
    edges = cv.Canny(hsv[:,:,2],55,120)
    hard = (2*density(mask,21)+density(mask,55)+density(edges,67)
            -.025*distance)
    j = hard.argmax()
    clear = np.hypot(x-x[j],y-y[j])>=166
    require(clear.any(),"Insufficient background for "+z["id"])
    other = np.where(clear,distance+2*density(mask,111),np.inf).argmin()
    return [[int(x[i]),int(y[i])] for i in (j,other)]


def write_fixtures(dest,rows):
    for z in rows:
        a = np.load(dest/(z["id"]+".npy"),mmap_mode="r",allow_pickle=False)
        z["negatives"] = backgrounds(a[0],z)
    freeze_clicks(dest,rows)


def freeze_clicks(dest,rows):
    # Fixed frame-zero annotations for yellow ceiling beams that would
    # otherwise be excluded by the conservative component mask above.
    beams = {
        "01-2": (898,165),
        "01-1": (1011,165),
        "09-1": (1272,191),
        "09-0": (1274,177),
        "15-0": (1247,197),
        "21-1": (1112,188),
        "22-3": (1104,399),
        "34-2": (1005,204),
        "35-2": (903,170),
        "37-0": (1169,173),
        "38-2": (713,221),
        "56-2": (1272,229),
    }
    for z in rows:
        if z["id"] in beams:
            x,y = beams[z["id"]]
            choices = z["negatives"]
            far = max(choices,key=lambda p:(p[0]-x)**2+(p[1]-y)**2)
            z["negatives"] = [[x,y],far]
        if z["id"]=="62-1":
            # A flattened balloon appears on the floor. Use the wall
            # logo and the wall above the selected target instead.
            z["negatives"] = [[997,294],[730,362]]
        require(len({tuple(p) for p in z["negatives"]})==2 and
                all(640<=x<=1280 and 160<=y<=920 for x,y in z["negatives"]),z["id"])
    data = (json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    require(sha256(data).hexdigest()==FIXTURES,"Fixture changed; reproduce with OpenCV 4.6.0")
    target = dest/"fixtures.json"
    if target.exists():
        require(target.read_bytes()==data,"Existing fixture differs")
    else:
        with target.open("xb") as out:
            out.write(data)
    print("112 clips, 224 background clicks, fixtures.json SHA256",FIXTURES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True,help="D5-generalization-8018e84")
    parser.add_argument("--output",type=Path,required=True,help="Private directory, around 24 GB")
    args = parser.parse_args()
    rows = read_inputs(args.archive)
    args.output.mkdir(parents=True,exist_ok=True,mode=0o700)
    cv.setNumThreads(1)
    decode(args.archive,args.output,rows)
    write_fixtures(args.output,rows)


if __name__=="__main__":
    main()
