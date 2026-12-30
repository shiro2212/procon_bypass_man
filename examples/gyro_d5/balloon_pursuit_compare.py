"""Compare 00611fe and pursuit, using the saved clicks. Offline simulations only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import balloon_fast
import balloon_pursuit
import balloon_prepare as prep
from balloon_prepare import require
import balloon_speed as speed
import balloon_retention as bench
import live


VERSIONS = ("fast","pursuit")
TRIALS = dict(fast=balloon_fast.create_trial,pursuit=balloon_pursuit.create_trial)
SOURCE = "38c279487908d98a8783a56ab5e0474de6ce6628abde0c75dd022b791b7e462f"
MANIFEST = "0c2d5e413ac01977ac9c806ad50aebdbc34b90c633f980bbd95506860f467885"
OBS = ("i","pts","xy","height","velocity","flow","prediction","caution")


def fixed_check(a,b,z):
    key = z["id"]
    require(all(a[k]==b[k] for k in ("id","negative","point","proposal","used","rejection")),
            "Initial selection changed: "+key)
    require(a["trace"][0]["xy"]==b["trace"][0]["xy"],"Wrong click: "+key)
    require(len(a["inference_ms"])==len(b["inference_ms"]),"Additional inference: "+key)
    if b["negative"] or not a["trace"][0]["xy"]:
        require(speed.signature(a)==speed.signature(b),"Rejected trial changed: "+key)
    for t in a["trace"]:
        if t["xy"] is None:
            continue
        require(t["i"]<len(b["trace"]),"Shortened track: "+key)
        u = b["trace"][t["i"]]
        require(all(t[k]==u[k] for k in OBS),"Position or forecast changed: "+key)
        if t["decision"] is not None:
            require(t["decision"]==u["decision"],"Existing command changed: "+key)
    for t in b["trace"]:
        if t["xy"] is None:
            continue
        j = t["i"]
        if j<len(z["reference"]) and z["reference"][j]:
            x,y,w,h = z["reference"][j][:4]
            cx,cy = t["xy"]
            require(x<=cx<x+w and y<=cy<y+h,"Outside reference: "+key)
        if j>=len(a["trace"]) or a["trace"][j]["xy"] is None:
            require(j<len(z["reference"]) and z["reference"][j],"Unscored extension: "+key)
        if t["decision"]:
            require(t["prediction"] and not t["caution"],"Unconfirmed command: "+key)
    old,new = [bench.score(r,z) for r in (a,b)]
    require(old["good10"]<=new["good10"] and (old["any10"] or not new["any10"] or
            new["good10"]),"10-frame accuracy: "+key)


def read(args):
    raw = (args.previous/"buffered/fixed/pairs.jsonl").read_bytes()
    require(sha256(raw).hexdigest()==SOURCE,"Wrong 00611fe log")
    original = {(r["id"],r["negative"]):r for r in map(json.loads,raw.splitlines())
                if r["version"]=="fast"}
    require(len(original)==336,"Missing original trials")
    metadata = (args.previous/"buffered/freeze.json").read_bytes()
    require(sha256(metadata).hexdigest()==MANIFEST,"Unexpected previous code")
    code = {}
    for rel in ("gyro_d4","gyro_d5"):
        for f in (Path(__file__).resolve().parents[1]/rel).glob("*.py"):
            code[("gyro_d4/" if rel=="gyro_d4" else "")+f.name] = sha256(f.read_bytes()).hexdigest()
    for name,digest in json.loads(metadata)["code"].items():
        if name not in ("gyro_d4/camera.py","gyro_d4/follow.py"):
            require(code.get(name)==digest,"Previous version changed: "+name)
    raw = (args.previous/"fixtures.json").read_bytes()
    require(sha256(raw).hexdigest()==prep.FIXTURES,"Changed click points")
    cases = json.loads(raw)
    require([{k:v for k,v in z.items() if k!="negatives"} for z in cases]==
            prep.read_inputs(args.archive),"Changed recording plan")
    model = args.model_dir/"trained/balloon.onnx"
    require(sha256(model.read_bytes()).hexdigest()==bench.MODEL,"Unexpected detector")
    meta = dict(model=bench.MODEL,fixtures=prep.FIXTURES,plan=prep.PLAN,original=SOURCE,
                code=code,cv=cv.__version__,numpy=np.__version__,cv_threads=2,workers=4)
    return cases,original,model,meta


def summarize(rows,cases,original):
    # Keep 00611fe's paired statistics, giving both versions unambiguous names.
    alias = dict(zip(VERSIONS,speed.VERSIONS))
    stats = speed.summarize([dict(r,version=alias[r["version"]]) for r in rows],cases,original)
    for table in stats.values():
        a,b = [table.pop(k) for k in speed.VERSIONS]
        table.update(fast=a,pursuit=b)
    return stats


def write(dest,rows,cases,original):
    lookup = {z["id"]:z for z in cases}
    dest.mkdir()
    scores = [speed.score(r,lookup[r["id"]]) for r in rows]
    with (dest/"byclip.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    with (dest/"pairs.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f)
    speed.write_json(dest/"summary.json",summarize(rows,cases,original))


def frames(z,pixels):
    return [live.Frame(i,t,image,t+.0097) for i,(t,image) in enumerate(zip(z["pts"],pixels))]


def run(args):
    cv.setNumThreads(2)
    cases,original,model,meta = read(args)
    practice = live.Practice(live.REFERENCE)
    detector = bench.Detector(model)
    fixed = args.load=="fixed"
    cache = args.out/"prefix"
    if fixed:
        args.out.mkdir(parents=True,exist_ok=False)
        cache.mkdir()
        hashes,reference = {},{}
        speed.write_json(args.out/"freeze.json",meta)
    else:
        require(json.loads((args.out/"freeze.json").read_text())==meta,"Build changed")
        hashes = json.loads((cache/"index.json").read_text())
        data = (args.out/"fixed/pairs.jsonl").read_bytes()
        require(sha256(data).hexdigest()==hashes["fixed_sha"],"Changed fixed results")
        reference = {(r["id"],r["negative"],r["version"]):r for r in map(json.loads,data.splitlines())}
        dest = args.out/args.load
        dest.mkdir()
        speed.write_json(dest/"freeze.json",dict(meta,rounds=args.rounds,load=args.load))

    def load(z):
        key = z["id"]
        a = np.load(cache/(key+".npy"),allow_pickle=False)
        require(a.shape[1:]==prep.SHAPE[1:] and a.dtype==np.uint8 and
                hashes[key]==[len(a),sha256(a).hexdigest()],"Cache mismatch: "+key)
        a.flags.writeable = False
        return frames(z,a)

    buffered = [load(z) for z in cases] if args.load=="buffered" else None
    with ExitStack() as stack:
        pools = {v:stack.enter_context(ThreadPoolExecutor(4)) for v in VERSIONS}

        def one(v,images,key,point,n,mode):
            try:
                return bench.replay(TRIALS[v],practice,pools[v],detector,images,key,point,n,mode,v)
            finally:
                speed.drain(pools[v],4)

        warm = [live.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(
            live.recording(live.REFERENCE,20700,20700,20734,345687,346254))]
        for _ in range(5):
            detector(warm[0].image,(1043,478))
        for v in VERSIONS:
            one(v,warm,"warm",[1043,478],0,"fixed")
        del warm
        all_rows = []
        for num in ([0] if fixed else range(1,args.rounds+1)):
            rows = []
            for idx,z in enumerate(cases):
                key = z["id"]
                if fixed:
                    a = np.load(args.full/(key+".npy"),allow_pickle=False)
                    prep.validate(a,z)
                    a.flags.writeable = False
                    images = frames(z,a)
                    depth = 0
                else:
                    images = buffered[idx] if buffered else load(z)
                for n,point in enumerate([z["point"],*z["negatives"]]):
                    order = VERSIONS[::-1] if (idx+n+num)%2 else VERSIONS
                    for v in order:
                        r = one(v,images,key,point,n,"fixed" if fixed else "paced")
                        r["round"] = num
                        if fixed:
                            depth = max(depth,len(r["trace"]))
                            if v=="fast":
                                speed.validate_trial(r,original[key,n],z)
                            else:
                                fixed_check(original[key,n],r,z)
                        else:
                            speed.validate_trial(r,reference[key,n,v],z)
                        rows.append(r)
                if fixed:
                    hashes[key] = [depth,sha256(a[:depth]).hexdigest()]
                    np.save(cache/(key+".npy"),a[:depth],allow_pickle=False)
                    del a
                del images
                if (idx+1)%8==0:
                    print(args.load,num,idx+1,"/ 112",flush=True)
            if fixed:
                write(args.out/"fixed",rows,cases,original)
                hashes["fixed_sha"] = sha256((args.out/"fixed/pairs.jsonl").read_bytes()).hexdigest()
                speed.write_json(cache/"index.json",hashes)
            else:
                write(dest/f"round-{num:02d}",rows,cases,original)
                all_rows.extend(rows)
        if not fixed:
            speed.write_json(dest/"summary.json",summarize(all_rows,cases,original))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","full","model_dir","previous","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--load",choices=("fixed","buffered","per-clip"),required=True)
    p.add_argument("--rounds",type=speed.positive,default=2)
    run(p.parse_args())
