"""Paired checks against d879f5c and paced D5 replay. No device link or GUI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path
from threading import Barrier

import cv2 as cv
import numpy as np

import balloon_cache as cache
import balloon_retention as bench
from balloon_prepare import require
import live

VERSIONS = ("lock","fast")


def signature(row):
    """Keep every per-frame observation and output, excluding wall-clock costs."""
    head = {k:v for k,v in row.items()
            if k not in ("version","round","trace","inference_ms")}
    trace = [({k:v for k,v in t.items() if k not in ("ms","age_ms","inference_ms")},
              len(t["inference_ms"])) for t in row["trace"]]
    return head,trace,len(row["inference_ms"])


def validate_trial(row,original,case):
    trace = row["trace"]
    require(len(trace)==len(case["pts"]) or trace[-1]["state"]=="STOP",
            "Cached prefix exhausted "+row["id"])
    if row["mode"]=="fixed":
        require(signature(row)==signature(original),
                f"Fixed replay changed {row['version']} {row['id']}/{row['negative']}")
    for t in trace:
        require(t["decision"] is None or t["age_ms"] is None or t["age_ms"]<=35,
                "Late decision")
        # Pacing is allowed to stop the track early, never to issue a different
        # observation, prediction or decision on a frame that did complete.
        if row["mode"]=="paced" and t["xy"] is not None:
            expected = original["trace"][t["i"]]
            require(all(t[k]==expected[k] for k in ("pts","xy","height","flow","velocity",
                        "prediction","caution","decision","state","reason")),
                    f"Nonterminal mismatch {row['version']} {row['id']}/{t['i']}")


def order(index,negative,round_no):
    return VERSIONS[::-1] if (index+negative+round_no-1)%2 else VERSIONS


def score(row,z):
    result = bench.score(row,z)
    trace = row["trace"]
    result.update(stale=int(result["end"]=="STALE"),
                  click_late=int((trace[0]["age_ms"] or 0)>35),
                  click_age_ms=trace[0]["age_ms"],round=row["round"])
    return result


def summarize_pair(rows,lookup,reference):
    # Adapt only the two version names for the existing paired scorer.
    # Qualify each ID by the round to keep repeated observations distinct.
    alias = dict(zip(VERSIONS,bench.VERSIONS))
    adapted,cases = [],{}
    for r in rows:
        key = f"{r['round']}/{r['id']}"
        adapted.append(dict(r,id=key,version=alias[r["version"]]))
        cases[key] = lookup[r["id"]]
    stats = bench.summarize_pair(adapted,cases)
    previous = [stats.pop(k) for k in bench.VERSIONS]
    stats.update(zip(VERSIONS,previous))
    for version in VERSIONS:
        selected = [r for r in rows if r["version"]==version]
        s = stats[version]
        # Use the same five fixed-clock YOLO selections for both arms even
        # when host stalls change the subset accepted during a paced run.
        yolo = [score(r,lookup[r["id"]]) for r in selected
                if reference[r["id"],r["negative"]]["used"] and
                reference[r["id"],r["negative"]]["trace"][0]["xy"] is not None]
        s["yolo_duration_ms"] = bench.duration_stats([a["duration_ms"] for a in yolo])
        s["yolo_starts"] = sum(a["start"] for a in yolo)
        s["stale"] = s["end"].get("STALE",0)
        s["click_stale"] = s["initial"].get("STALE",0)
        s["track_stale"] = s["stale"]-s["click_stale"]
        s["click_late"] = sum((r["trace"][0]["age_ms"] or 0)>35 for r in selected)
        s["track_late"] = s["late"]-s["click_late"]
        s["click_age"] = bench.baseline.timing([r["trace"][0]["age_ms"] for r in selected
                                               if r["trace"][0]["age_ms"] is not None])
        s["late_decisions"] = sum(t["decision"] is not None and (t["age_ms"] or 0)>35
                                  for r in selected for t in r["trace"])
    return stats


def summarize(rows,cases,reference):
    lookup = {z["id"]:z for z in cases}
    result = {}
    rounds = {(r["mode"],r["round"]) for r in rows}
    expected = {(mode,num,z["id"],n,v) for mode,num in rounds for z in cases
                for n in range(3) for v in VERSIONS}
    keys = {(r["mode"],r["round"],r["id"],r["negative"],r["version"]) for r in rows}
    require(bool(rows) and len(rows)==len(keys) and keys==expected,"Missing or duplicate trial")
    for mode in sorted({mode for mode,_ in rounds}):
        for bg in (False,True):
            subset = [r for r in rows if r["mode"]==mode and bool(r["negative"])==bg]
            result[mode+("_background" if bg else "")] = summarize_pair(subset,lookup,reference)
    return result


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))


def save_round(dest,rows,cases,reference):
    result = summarize(rows,cases,reference)
    lookup = {z["id"]:z for z in cases}
    scores = [score(r,lookup[r["id"]]) for r in rows]
    dest.mkdir()
    with (dest/"pairs.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    with (dest/"byclip.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    write_json(dest/"summary.json",result)


def drain(pool,count):
    """Each thread reaches this fence after all previously queued work."""
    barrier = Barrier(count,timeout=30)
    waiting = [pool.submit(barrier.wait) for _ in range(count)]
    for task in waiting:
        task.result()


def read_inputs(args):
    cases,reference = cache.inputs(args.archive,args.prior)
    model = args.previous/"trained/balloon.onnx"
    require(sha256(model.read_bytes()).hexdigest()==bench.MODEL,"Unexpected model")
    pins = {name:digest for digest,name in (s.split(maxsplit=1) for s in
            (args.prior/"SHA256SUMS").read_text().splitlines() if s.strip())}
    path = args.prior/"results/freeze.json"
    require(sha256(path.read_bytes()).hexdigest()==pins["results/freeze.json"],"Invalid prior manifest")
    freeze = json.loads(path.read_text())
    require((freeze["fixtures"],freeze["model"],freeze["plan"])==
            (bench.FIXTURES,bench.MODEL,bench.PLAN),"Prior experiment mismatch")
    code = {p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    require(all(code.get(k)==v for k,v in freeze["code"].items()),"Prior source changed")
    d4 = Path(__file__).resolve().parents[1]/"gyro_d4"
    code.update({"gyro_d4/"+p.name:sha256(p.read_bytes()).hexdigest() for p in d4.glob("*.py")})
    manifest = dict(model=bench.MODEL,fixtures=bench.FIXTURES,plan=bench.PLAN,prior=cache.PRIOR,
                    cache=sha256((args.cache/"index.json").read_bytes()).hexdigest(),
                    code=code,cv=cv.__version__,numpy=np.__version__,load=args.load,
                    rounds=args.rounds,settings={v:dict(threads=getattr(args,v+"_threads"),
                    workers=getattr(args,v+"_workers")) for v in VERSIONS})
    return cases,reference,model,manifest


def load(cache_dir,case,reference):
    a = cache.load_frames(cache_dir,case,reference)
    return [live.Frame(i,t,image,t+.0097) for i,(t,image) in enumerate(zip(case["pts"],a))]


def run(args):
    import balloon_lock
    import balloon_fast
    factories = dict(lock=balloon_lock.create_trial,fast=balloon_fast.create_trial)
    cv.setNumThreads(1)
    cases,reference,model,manifest = read_inputs(args)
    args.out.mkdir(parents=True,exist_ok=False)
    practice = live.Practice(live.REFERENCE)
    detector = bench.Detector(model)
    buffered = args.load=="buffered"
    ready = [load(args.cache,z,reference) for z in cases] if buffered else None
    settings = manifest["settings"]
    with ExitStack() as stack:
        pools = {v:stack.enter_context(ThreadPoolExecutor(settings[v]["workers"])) for v in VERSIONS}
        for v,pool in pools.items():
            drain(pool,settings[v]["workers"])

        def one(v,frames,key,point,n,mode):
            cv.setNumThreads(settings[v]["threads"])
            try:
                return bench.replay(factories[v],practice,pools[v],detector,frames,key,point,n,mode,v)
            finally:
                # OpenCV's setting is process-wide. Do not switch it while a
                # background prepare() task might still be using OpenCV.
                drain(pools[v],settings[v]["workers"])

        warm = [live.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(
                live.recording(live.REFERENCE,20700,20700,20734,345687,346254))]
        for _ in range(5):
            detector(warm[0].image,(1043,478))
        for v in VERSIONS:
            one(v,warm,"warm",[1043,478],0,"fixed")
            settings[v]["reported_threads"] = cv.getNumThreads()
        del warm
        write_json(args.out/"freeze.json",manifest)
        all_rows = []
        # Run buffered first to enforce full parity. Per-clip is a separate
        # paced-only measurement with loading immediately before each pair.
        for num in range(0 if buffered else 1,args.rounds+1):
            mode,name = ("fixed","fixed") if num==0 else ("paced",f"round-{num:02d}")
            rows = []
            for index,z in enumerate(cases):
                key = z["id"]
                frames = ready[index] if buffered else load(args.cache,z,reference)
                for n,p in enumerate([z["point"],*z["negatives"]]):
                    for v in order(index,n,num):
                        row = one(v,frames,key,p,n,mode)
                        row["round"] = num
                        validate_trial(row,reference[key,n],z)
                        rows.append(row)
                del frames
                if (index+1)%8==0:
                    print(name,index+1,"/ 112",flush=True)
            save_round(args.out/name,rows,cases,reference)
            all_rows.extend(rows)
    write_json(args.out/"summary.json",summarize(all_rows,cases,reference))


def positive(value):
    n = int(value)
    if n<1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","cache","previous","prior","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--load",choices=("buffered","per-clip"),default="buffered")
    parser.add_argument("--rounds",type=positive,default=2)
    for version in VERSIONS:
        parser.add_argument("--"+version+"-threads",type=positive,default=2 if version=="fast" else 1)
        parser.add_argument("--"+version+"-workers",type=positive,default=4)
    run(parser.parse_args())
