"""Score fixed replay windows offline. Only the validation split may be read."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from math import dist, isfinite
from pathlib import Path
from statistics import mean, median


VERSIONS = ("v15", "v22", "v23")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"Duplicate record {k}")
        result[k] = row
    return result


def validate_split(manifest, windows):
    """A source recording can have just one role, even across excerpts."""
    roles = unique(manifest, lambda r: r["recording"])
    used = defaultdict(list)
    for name, w in windows.items():
        recording = w["recording"]
        entry = roles[recording]
        require(entry["role"]=="validation" and int(entry["train"])==int(entry["val"])==0,
                f"Recording is not held out for validation in {name}")
        a, b = int(w["first"]), int(w["stop"])
        start, end = int(w["start"]), int(w["end"])
        require(0<=a and start-a==25 and end-start==900 and b-end==8,
                f"Expected 25 warm-up, 900 scored and 8 trailing frames in {name}")
        require(all(b<=i or a>=j for i,j in used[recording]), f"Overlapping windows in {name}")
        used[recording].append((a,b))
    expected = {k for k,entry in roles.items() if entry["role"]=="validation"}
    require(bool(expected) and expected==set(used) and all(len(group)==4 for group in used.values()),
            "Expected all validation recordings and four windows per recording")


def target(times, i):
    # First eight subsequent frames, using actual presentation timestamps.
    candidates = [j for j in range(i+1,i+9) if j in times]
    if candidates:
        j = min(candidates, key=lambda j: abs(times[j]-times[i]-.100))
        if abs(times[j]-times[i]-.100)<=.003000001:
            return j
    return None


def markers(rows, times, start, end):
    """Pick one origin per ID, rank-sampled before looking at forecast errors."""
    first = {}
    for r in sorted(rows, key=lambda r: (int(r["frame"]),int(r["id"]))):
        i, identity = int(r["frame"]), int(r["id"])
        if identity in first or not start<=i<end or not r["pred_x"]:
            continue
        j = target(times, i)
        if j is not None:
            first[identity] = dict(frame=i,id=identity,target=j,x=r["x"],y=r["y"],
                                   height=float(r["y2"])-float(r["y1"]))
    result = []
    for normal, limit in ((True,5),(False,2)):
        group = [m for m in first.values() if (m["id"]>0)==normal]
        if len(group)>limit:
            group = [group[round(i*(len(group)-1)/(limit-1))] for i in range(limit)]
        result.extend(group)
    return sorted(result, key=lambda m: (m["frame"],m["id"]))


def box(row):
    x,y,u,v = (float(row[c]) for c in ("x1","y1","x2","y2"))
    require(0<=x<u<=1920 and 0<=y<v<=1080, "Invalid reference or tracking box")
    return x,y,u,v


def overlap(a,b):
    x,y,u,v = a
    i,j,k,l = b
    area = max(0,min(u,k)-max(x,i))*max(0,min(v,l)-max(y,j))
    return area/((u-x)*(v-y)+(k-i)*(l-j)-area)


def match(truth, boxes):
    """Maximize number of pairs with IoU >= .5, then their total overlap."""
    @lru_cache(None)
    def best(i, available):
        if i==len(truth):
            return 0,0.,()
        winner = best(i+1,available)
        for j in available:
            score = overlap(truth[i],boxes[j])
            if score>=.5:
                n,s,rest = best(i+1,tuple(k for k in available if k!=j))
                winner = max(winner,(n+1,s+score,((i,j,score),)+rest))
        return winner
    return best(0,tuple(range(len(boxes))))[2]


def point(r, prefix=""):
    p = tuple(float(r[prefix+c]) for c in "xy")
    require(all(isfinite(v) for v in p), "Non-finite point")
    return p


def score_boxes(w, rows, tracks):
    """Unmatched detections can include unlabelled enemies. Record separately."""
    truth, uncertain = [], []
    for r in rows:
        state = r["status"]
        if state=="enemy":
            truth.append(box(r))
        elif state=="unclear":
            uncertain.append(box(r))
        else:
            require(state=="empty" and len(rows)==1, "Invalid label")
    i = int(rows[0]["frame"])
    for version, by_frame in tracks.items():
        observations = [r for r in by_frame.get(i,[]) if r["confirmed"]=="1"]
        boxes = list(map(box,observations))
        pairs = match(truth,boxes)
        unmatched = set(range(len(boxes)))-{j for _,j,_ in pairs}
        unclear = sum(any(overlap(ref,boxes[j])>=.5 for ref in uncertain) for j in unmatched)
        small = {a for a,b in enumerate(truth) if b[3]-b[1]<75}
        yield dict(window=w,frame=i,version=version,enemies=len(truth),under75=len(small),
                   hits=len(pairs),small_hits=sum(a in small for a,_,_ in pairs),
                   boxes=len(boxes),unmatched=len(unmatched),near_unclear=unclear)


def group_tracks(tracks, times):
    grouped = {}
    for v in VERSIONS:
        by_frame = defaultdict(list)
        for r in tracks[v]:
            i = int(r["frame"])
            require(abs(float(r["pts"])-times[i])<1e-6, "Timestamp mismatch")
            by_frame[i].append(r)
        grouped[v] = by_frame
    return grouped


def verified_tracks(tracks):
    """Check that the comparisons really share their tracks and their origins."""
    indices = {v: unique(tracks[v],lambda r:(int(r["frame"]),int(r["id"]))) for v in VERSIONS}
    require(indices["v22"].keys()==indices["v23"].keys(), "Track identity changed")
    require(indices["v15"].keys()<=indices["v22"].keys(), "Missing baseline tracks")
    for key, old in indices["v22"].items():
        updated = indices["v23"][key]
        free = {"pred_x","pred_y","caution"} if key[1]>0 and old["pred_x"] else set()
        require(all(old[c]==updated[c] for c in old.keys()-free), "Changed detection or grid track")
        require(bool(old["pred_x"])==bool(updated["pred_x"]), "Changed forecast coverage")
        base = indices["v15"].get(key)
        if key[1]>0:
            require(base and base["pred_x"]==old["pred_x"] and base["pred_y"]==old["pred_y"],
                    "Ordinary prediction changed before v23")
        if base and base["confirmed"]=="1":
            require(old["confirmed"]=="1" and box(old)==box(base) and
                    old["gap"]==base["gap"] and point(old)==point(base), "Changed baseline box")
    return indices


def compare(w, r, newer, truth, method, target_frame):
    normal = int(r["id"])>0
    d = dict(window=w,frame=int(r["frame"]),id=int(r["id"]),target=target_frame,
             method=method,route="ordinary" if normal else "grid",
             under75=int(float(r["y2"])-float(r["y1"])<75),gap=int(r["gap"]),
             hold=dist(point(r),truth),v15="",v22=dist(point(r,"pred_"),truth),
             v23=dist(point(newer,"pred_"),truth))
    if normal:
        d["v15"] = d["v22"]
    return d


def evaluate_window(w, limits, times, tracks, labels, refs):
    start,end = int(limits["start"]),int(limits["end"])
    require(set(times)==set(range(int(limits["first"]),int(limits["stop"]))), "Incomplete timeline")
    ordered = [times[i] for i in sorted(times)]
    require(all(t>=0 and isfinite(t) for t in ordered) and
            all(b>a for a,b in zip(ordered,ordered[1:])), "Invalid PTS")
    by_frame = group_tracks(tracks,times)
    ids = verified_tracks(tracks)
    truth = defaultdict(list)
    for r in labels:
        truth[int(r["frame"])].append(r)
    require(set(truth)==set(range(start+30,end,120)), f"Missing or extra labelled images in {w}")
    detection = [d for i in sorted(truth) for d in score_boxes(w,truth[i],by_frame)]

    expected = markers(tracks["v22"],times,start,end)
    manual = unique(refs,lambda r:(int(r["frame"]),int(r["id"])))
    require(set(manual)=={(m["frame"],m["id"]) for m in expected}, f"Changed manual sample in {w}")
    scores = []
    counts = []
    for version, index in ids.items():
        selected = [r for (i,_),r in index.items() if start<=i<end]
        forecasts = [r for r in selected if r["pred_x"]]
        counts.append(dict(window=w,version=version,frames=end-start,
                           confirmed=sum(int(r["confirmed"]) for r in selected),
                           forecasts=len(forecasts),grid=sum(int(r["id"])<0 for r in forecasts),
                           cautions=sum(int(r["caution"]) for r in forecasts)))
    for (i,identity), r in ids["v22"].items():
        if not start<=i<end or not r["pred_x"]:
            continue
        j = target(times,i)
        newer = ids["v23"][i,identity]
        require(abs(float(r["target_pts"])-times[i]-.1)<1e-6, "Invalid horizon")
        if j is None:
            continue
        future = ids["v22"].get((j,identity))
        if future and future["confirmed"]=="1" and future["gap"]=="0":
            if identity>0:
                baseline = ids["v15"].get((j,identity))
                require(baseline and baseline["confirmed"]=="1" and baseline["gap"]=="0",
                        "Expected a common measured reference")
            scores.append(compare(w,r,newer,point(future),"same_id",j))
        ref = manual.get((i,identity))
        if ref:
            require(int(ref["target"])==j, "Reference is at the wrong time")
            if ref["status"]=="enemy":
                x,y = point(ref)
                require(0<=x<1920 and 0<=y<1080, "Invalid manual reference")
                scores.append(compare(w,r,newer,(x,y),"visual",j))
            else:
                require(ref["status"] in ("unclear","other") and not ref["x"] and not ref["y"],
                        "Excluded reference needs a status and blank coordinates")
    return detection, scores, counts


def summary(name, method, route, subset, scores):
    rows = [r for r in scores if r["method"]==method and r["route"]==route
            and (subset=="all" or r["under75"])]
    result = dict(recording=name,method=method,route=route,subset=subset,n=len(rows))
    for v in ("hold",*VERSIONS):
        values = sorted(r[v] for r in rows if r[v]!="")
        result[v+"_median"] = round(median(values),4) if values else ""
        result[v+"_mean"] = round(mean(values),4) if values else ""
        result[v+"_within20"] = sum(x<=20 for x in values) if values else ""
    result["better"] = sum(r["v23"]<r["v22"] for r in rows)
    result["worse"] = sum(r["v23"]>r["v22"] for r in rows)
    result["tie"] = len(rows)-result["better"]-result["worse"]
    return result


def calculate(root):
    windows = unique(read(root/"windows.csv"),lambda r:r["window"])
    validate_split(read(root/"manifest.csv"),windows)

    def by_window(filename):
        parts = defaultdict(list)
        for r in read(root/filename):
            require(r["window"] in windows, "Unknown window")
            parts[r["window"]].append(r)
        return parts

    times = by_window("times.csv")
    checks = unique(read(root/"runs.csv"),lambda r:(r["window"],r["version"]))
    require(set(checks)=={(w,v) for w in windows for v in VERSIONS}, "Missing run summary")
    labels = by_window("truth.csv")
    refs = by_window("reference.csv")
    all_tracks = {v:by_window(v+"-tracks.csv") for v in VERSIONS}
    detection, scores, counts = [], [], []
    for w,limits in windows.items():
        stamps = unique(times[w],lambda r:int(r["frame"]))
        pts = {i:float(r["pts"]) for i,r in stamps.items()}
        tracks = {v:all_tracks[v][w] for v in VERSIONS}
        for v, rows in tracks.items():
            check = checks[w,v]
            require(int(check["frames"])==len(pts) and int(check["rows"])==len(rows) and
                    int(check["confirmed_boxes"])==sum(int(r["confirmed"]) for r in rows) and
                    int(check["forecasts"])==sum(bool(r["pred_x"]) for r in rows),
                    f"Run summary does not match tracks for {w}, {v}")
        result = evaluate_window(w,limits,pts,tracks,labels[w],refs[w])
        for output, rows in zip((detection,scores,counts),result):
            output.extend(rows)
    totals, metrics = [], []
    for name in sorted({r["recording"] for r in windows.values()})+["all"]:
        names = {w for w,r in windows.items() if name=="all" or r["recording"]==name}
        for v in VERSIONS:
            row = dict(recording=name,version=v)
            for items, fields in ((counts,("frames","confirmed","forecasts","grid","cautions")),
                                  (detection,("enemies","under75","hits","small_hits","boxes","unmatched","near_unclear"))):
                selected = [r for r in items if r["version"]==v and r["window"] in names]
                row.update({f:sum(r[f] for r in selected) for f in fields})
            row["labelled_frames"] = sum(r["version"]==v and r["window"] in names for r in detection)
            totals.append(row)
        sample = [r for r in scores if r["window"] in names]
        for method in ("visual","same_id"):
            for route in ("ordinary","grid"):
                for subset in ("all","under75"):
                    metrics.append(summary(name,method,route,subset,sample))
    return {"counts":counts,"detection":detection,"errors":scores,"totals":totals,"metrics":metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = calculate(args.root)
    args.out.mkdir(parents=True,exist_ok=False)
    for name, rows in results.items():
        write(args.out/(name+".csv"),rows)
    for row in results["totals"]:
        print(row)


if __name__=="__main__":
    main()
