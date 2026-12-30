"""Compare the frozen YOLO/D4 replay with continuous tracking. Simulated links only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, sleep

import cv2 as cv
import numpy as np

import balloon_compare as baseline
from balloon_prepare import PLAN, read_inputs, require, validate
from balloon_detector import Detector
import live

MODEL = "8b20487a14479ed7b6cf704a445f3b642f7375285354cd9a6355119bd0c90d55"
FIXTURES = "306b085655380883aeeca6a70037b8b4975a7c46146f7f72abb62e05803cc771"
VERSIONS = ("hybrid","lock")


def vector(value):
    return None if value is None else list(map(float,value))


def replay(factory,practice,pool,detector,frames,key,point,negative,mode,version):
    """Same immediate click, two clocks and hard stop as balloon_compare.trial."""
    paced = mode=="paced"
    inference,trace = [],[]

    def clock():
        if paced:
            return frames[0].received+(perf_counter()-epoch)
        return frame.received+.005

    def predict(image,xy):
        start = perf_counter()
        boxes = detector(image,xy)
        inference.append((perf_counter()-start)*1000)
        return boxes

    run = factory(practice,pool,predict,clock=clock)
    require(isinstance(run.link,live.Simulation),"Only offline simulation is supported")
    click = live.Click(0,tuple(point),True)
    epoch = perf_counter()
    try:
        for i,frame in enumerate(frames):
            if paced:
                sleep(max(0,frame.received-clock()))
                sleep(.002)
            calls = len(inference)
            count = len(run.link.decisions)
            start = perf_counter()
            view = run.step(frame,click if i==0 else None)
            end = perf_counter()
            lag = (end-epoch+frames[0].received-frame.received)*1000
            decisions = run.link.decisions[count:]
            require(len(decisions)<=1,"Repeated decision")
            # Match the previous replay: count neither a late CHECK nor a
            # late grant. Never retroactively drop a recorded command.
            if paced and lag>35:
                require(not decisions,"Late grant")
                if view.status!="STOP":
                    require(view.status=="CHECK","Unexpected late state")
                    view = run.stop(frame,"STALE")
            trace.append(dict(i=i,state=view.status,reason=view.reason,xy=vector(view.center),pts=frame.pts,
                              height=float(view.height) if view.height is not None else None,
                              flow=vector(view.flow),velocity=vector(view.velocity),
                              prediction=vector(view.prediction),caution=bool(view.caution),
                              ms=round((end-start)*1000,5),age_ms=round(lag,5) if paced else None,
                              inference_ms=inference[calls:],decision=int(decisions[0]) if decisions else None))
            if view.status=="STOP":
                break
        return dict(id=key,version=version,mode=mode,negative=negative,point=point,
                    trace=trace,decisions=[int(x) for x in run.link.decisions],
                    inference_ms=inference,proposal=vector(getattr(run,"proposal",None)),
                    used=getattr(run,"used_yolo",False),rejection=run.rejection,
                    events=list(getattr(run,"events",[])))
    finally:
        run.reset()


def signature(row):
    """Compare all prior observations and commands, excluding host timings."""
    return ([row[k] for k in ("id","version","mode","negative","point","decisions","proposal","used","rejection")],
            len(row["inference_ms"]),[(t["i"],t["state"],t["reason"],t["xy"]) for t in row["trace"]])


def score(row,z):
    s = baseline.score(row,z)
    trace = row["trace"]
    require([t["i"] for t in trace]==list(range(len(trace))),"Nonconsecutive observations")
    require([t["decision"] for t in trace if t["decision"] is not None]==row["decisions"],"Lost grants")
    require([v for t in trace for v in t["inference_ms"]]==row["inference_ms"],"Lost inference")
    # A completed track ends at the last measured position, never at STOP or
    # the next frame. A missing initial view and a one-frame run both span 0.
    prefix = next((t["i"] for t in trace if t["xy"] is None),len(trace))
    require(all(t["state"]!="STOP" for t in trace[:-1]),"Resumed after stop")
    duration = z["pts"][prefix-1]-z["pts"][0] if prefix else 0.
    require(duration>=0,"PTS order")
    follow = next((t["i"] for t in trace if t["decision"]),None)
    repeated = [v for t in trace[1:] for v in t["inference_ms"]]
    s.update(duration_ms=round(duration*1000,6),consecutive=prefix,
             full=int(prefix==len(z["pts"])),correct_start=int(s["start"] and s["correct"]),
             first_command=follow,first_command_ms=(round((z["pts"][follow]-z["pts"][0])*1000,6)
                                                  if follow is not None else None),
             click_calls=len(trace[0]["inference_ms"]),track_calls=len(repeated),
             track_inference_ms=round(sum(repeated),5),
             late=sum(t["age_ms"] is not None and t["age_ms"]>35 for t in trace))
    return s


def duration_stats(values):
    if not values:
        return dict(n=0,mean=None,p50=None,p95=None,total=0.)
    return dict(n=len(values),mean=round(float(np.mean(values)),3),total=round(sum(values),3),
                p50=round(float(np.median(values)),3),p95=round(float(np.percentile(values,95)),3))


def summarize_pair(subset,lookup):
    table,tracks = {},{}
    scores = {v:{} for v in VERSIONS}
    for r in subset:
        bucket = scores[r["version"]]
        key = r["id"],r["negative"]
        require(key not in bucket,"Duplicate trial")
        bucket[key] = score(r,lookup[r["id"]])
    old,new = [scores[v] for v in VERSIONS]
    require(old.keys()==new.keys(),"Unpaired trials")
    common = {k for k in old if old[k]["accepted"] and new[k]["accepted"]}
    # Anchor this subset to the old version. A lost YOLO initialization
    # stays in the denominator, even if the new trial produces no position.
    yolo = {k for k in old if old[k]["accepted"] and old[k]["used"]}
    for v in VERSIONS:
        trials = [r for r in subset if r["version"]==v]
        sel = list(scores[v].values())
        tracks[v] = {(r["id"],r["negative"],t["i"]):t["ms"] for r in trials
                     for t in r["trace"][1:] if t["xy"] is not None}
        stats = {k:sum(s[k] for s in sel) for k in ("accepted","correct","wrong","inference",
                 "proposal","used","any10","good10","armed","start","correct_start","commands",
                 "frames","full","click_calls","track_calls","late")}
        stats.update(n=len(sel),initial=Counter(s["initial"] for s in sel),
                     end=Counter(s["end"] for s in sel),
                     click=baseline.timing([s["click_ms"] for s in sel]),
                     accepted_click=baseline.timing([s["click_ms"] for s in sel if s["accepted"]]),
                     click_inference=baseline.timing([t for r in trials for t in r["trace"][0]["inference_ms"]]),
                     track_inference=baseline.timing([t for r in trials for f in r["trace"][1:] for t in f["inference_ms"]]),
                     track=baseline.timing(list(tracks[v].values())),
                     duration_ms=duration_stats([s["duration_ms"] for s in sel]),
                     accepted_duration_ms=duration_stats([s["duration_ms"] for s in sel if s["accepted"]]),
                     common_duration_ms=duration_stats([scores[v][k]["duration_ms"] for k in common]),
                     yolo_duration_ms=duration_stats([scores[v][k]["duration_ms"] for k in yolo]),
                     yolo_starts=sum(scores[v][k]["start"] for k in yolo))
        table[v] = stats
    shared = set.intersection(*(set(t) for t in tracks.values()))
    for v in VERSIONS:
        table[v]["common_track"] = baseline.timing([tracks[v][k] for k in shared])
    def label(k):
        return k[0] if not k[1] else f"{k[0]}/{k[1]}"
    for metric in ("accepted","correct","wrong","start","correct_start","good10","full","duration_ms"):
        table[metric+"_change"] = dict(
            gained=sorted(label(k) for k in old if new[k][metric]>old[k][metric]),
            lost=sorted(label(k) for k in old if new[k][metric]<old[k][metric]))
    return table


def summarize(rows,cases,out):
    lookup = {z["id"]:z for z in cases}
    result = {}
    for mode in ("fixed","paced"):
        for neg in (False,True):
            subset = [r for r in rows if r["mode"]==mode and bool(r["negative"])==neg]
            require(len(subset)==(448 if neg else 224),"Incomplete comparison")
            result[mode+("_background" if neg else "")] = summarize_pair(subset,lookup)
    with (out/"byclip.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        scores = [score(r,lookup[r["id"]]) for r in rows]
        writer = csv.DictWriter(stream,fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    (out/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))


def prepare(args):
    data = (args.fixtures/"fixtures.json").read_bytes()
    require(sha256(data).hexdigest()==FIXTURES,"Unexpected fixtures or background clicks")
    cases = json.loads(data)
    require([{k:v for k,v in z.items() if k!="negatives"} for z in cases]==read_inputs(args.archive),
            "Validation plan or 10F labels changed")
    model = args.previous/"trained/balloon.onnx"
    require(sha256(model.read_bytes()).hexdigest()==MODEL,"Model changed")
    pin = {name:digest for digest,name in (s.split(maxsplit=1) for s in
           (args.previous/"SHA256SUMS").read_text().splitlines() if s.strip())}
    for name in ("results/freeze.json","results/pairs.jsonl"):
        require(sha256((args.previous/name).read_bytes()).hexdigest()==pin[name],"Changed "+name)
    prior = json.loads((args.previous/"results/freeze.json").read_text())
    require((prior["model"],prior["fixtures"],prior["plan"])==(MODEL,FIXTURES,PLAN),"Experiment mismatch")
    code = {p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    require(all(code.get(name)==v for name,v in prior["code"].items()),"Baseline source mismatch")
    reference = {}
    with (args.previous/"results/pairs.jsonl").open() as stream:
        for row in map(json.loads,stream):
            if row["mode"]=="fixed" and row["version"]=="hybrid":
                k = row["id"],row["negative"]
                require(k not in reference,"Duplicate old observation")
                reference[k] = signature(row)
    require(len(reference)==336,"Missing old observations")
    args.out.mkdir(parents=True,exist_ok=False)
    manifest = dict(model=MODEL,plan=PLAN,fixtures=FIXTURES,previous=pin["results/pairs.jsonl"],
                    code=code,cv=cv.__version__,numpy=np.__version__)
    (args.out/"freeze.json").write_text(json.dumps(manifest,sort_keys=True,indent=2))
    return cases,model,reference


def main():
    from balloon_lock import create_trial
    factories = dict(hybrid=baseline.create_trial,lock=create_trial)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","fixtures","previous","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    cases,model,reference = prepare(args)
    practice = live.Practice(live.REFERENCE)
    detector = Detector(model)
    rows = []
    with ThreadPoolExecutor(4) as pool, (args.out/"pairs.jsonl").open("x") as log:
        warm = [live.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(
                live.recording(live.REFERENCE,20700,20700,20734,345687,346254))]
        for _ in range(5):
            detector(warm[0].image,(1043,478))
        for version in VERSIONS:
            replay(factories[version],practice,pool,detector,warm,"warm",[1043,478],0,"fixed",version)
        del warm
        for index,z in enumerate(cases):
            pixels = np.load(args.fixtures/(z["id"]+".npy"),allow_pickle=False)
            validate(pixels,z)
            pixels.flags.writeable = False
            frames = [live.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(zip(z["pts"],pixels))]
            for neg,point in enumerate([z["point"],*z["negatives"]]):
                for k,mode in enumerate(("paced","fixed")):
                    order = VERSIONS[::-1] if (index+k+neg)%2 else VERSIONS
                    for v in order:
                        row = replay(factories[v],practice,pool,detector,frames,z["id"],point,neg,mode,v)
                        log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                        rows.append(row)
                        if mode=="fixed" and v=="hybrid":
                            require(signature(row)==reference[z["id"],neg],f"Baseline drift {z['id']}/{neg}")
            log.flush()
            del frames,pixels
            if (index+1)%8==0:
                print(index+1,"/ 112",flush=True)
    summarize(rows,cases,args.out)


if __name__=="__main__":
    main()
