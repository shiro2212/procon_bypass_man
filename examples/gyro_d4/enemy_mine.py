"""Mine local recordings for annotation. No class assignments or model updates."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryFile
from zipfile import ZipFile, ZIP_STORED

import cv2 as cv
import numpy as np

from enemy_device import signature
from enemy_io import OnnxEnemy, source
from enemy_marker import teammate
from enemy_track import candidates
from enemy_weak import _hue_distance, _teams


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_sources(manifest, plan, videos):
    """Reject reserved, validation, legacy and ambiguous inputs before decoding."""
    blocked = {r["recording"] for r in manifest}
    sizes = {int(r["bytes"]) for r in manifest}
    protected = set()
    for role in ("validation","reserved"):
        values = plan[role].values() if role=="validation" else plan[role]
        names = {Path(v).stem for v in values}
        expected = {r["recording"] for r in manifest if r["role"]==role}
        require(len(names)==3 and names==expected, f"Check {role} inventory")
        protected.update(names)
    require(len(protected)==6, "Expected six distinct holdouts")
    dates = {s[:8] for s in protected}
    # The v24 plan predates four additional validation matches. Three are
    # already on protected days. Also reject renamed copies by file size.
    dates.add("20260601")
    sizes.update((1026306147, 1102940876, 1155435672, 1689664691))
    files = []
    for path in videos:
        video = path.resolve(strict=True)
        require(path.stem==video.stem and not path.is_symlink() and video.is_file()
                and video.suffix.lower()==".mp4" and re.fullmatch(r"[0-9]{8}-[0-9]{6}",video.stem),
                "Expected an original dated MP4")
        size = video.stat().st_size
        require(video.stem not in blocked and video.stem[:8] not in dates and size not in sizes,
                f"Ineligible recording or possible copy: {video.stem}")
        files.append(video)
        blocked.add(video.stem)
        sizes.add(size)
    return files


def sample(video, step, *, indices=None):
    """Select by presentation index, without converting variable-rate footage to CFR."""
    require(step>=1,"Invalid stride")
    if indices is None:
        selection = f"not(mod(n,{step}))"
    else:
        indices = list(indices)
        require(indices and all(type(i) is int and i>=0 for i in indices)
                and indices==sorted(set(indices)), "Expected increasing frame indices")
        selection = "+".join(f"eq(n,{i})" for i in indices)
    vf = f"select='{selection}',showinfo"
    cmd = ["ffmpeg","-nostdin","-v","info","-nostats","-xerror","-noautorotate",*source(video),
           "-map","0:v:0","-an","-sn","-vf",vf,"-fps_mode","passthrough",
           "-pix_fmt","bgr24","-enc_time_base","1:1000000","-threads","2","-f","rawvideo","pipe:1"]
    probe = ["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height",
             "-of","json",*source(video)]
    stream, = json.loads(subprocess.check_output(probe))["streams"]
    require((stream["width"],stream["height"])==(1920,1080),"Use 1080p recordings")
    with TemporaryFile() as log, subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log) as proc:
        count = 0
        try:
            while True:
                buf = proc.stdout.read(1920*1080*3)
                if not buf:
                    break
                require(len(buf)==1920*1080*3,"Short decoded frame")
                frame = count*step if indices is None else indices[count]
                yield frame,np.frombuffer(buf,np.uint8).reshape(1080,1920,3)
                count += 1
            require(proc.wait()==0,"Failed to decode")
            require(indices is None or count==len(indices), "Requested frames outside recording")
        finally:
            if proc.poll() is None:
                proc.terminate()
        log.seek(0)
        info = log.read().decode(errors="replace")
        tb = re.search(r"config in time_base: (\d+)/(\d+)",info)
        pairs = re.findall(r" n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:",info)
        require(tb and count>0 and [int(n) for n,t in pairs]==list(range(count)),
                "Could not verify frame timestamps")
        times = [int(t)*int(tb[1])/int(tb[2]) for n,t in pairs]
        require(all(a<b for a,b in zip(times,times[1:])),"Nonmonotonic timestamps")
        yield None,times


def evidence(image, item, colors):
    a,b,c,d = map(round,item.box)
    hue,sat,val = cv.split(cv.cvtColor(image[b:d,a:c],cv.COLOR_BGR2HSV))
    mask = (sat>=90)&(val>=72)
    def fraction(color):
        return float(np.mean(mask&(_hue_distance(hue.astype(float),color)<15)))
    own, other = map(fraction,colors)
    ally = teammate(image,item.box)
    device = signature(image,item.box) is not None
    return dict(box=list(map(float,item.box)),confidence=float(item.score),height=float(item.height),
                own=own,enemy=other,marker=bool(ally),device=device)


def inspect(image, detector, cropper):
    teams = _teams(image)
    if teams is None:
        return None
    patch = cv.resize(image[150:860],(480,180),interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
    if np.mean(gray<36)>.65 or np.mean(gray>242)>.70:
        return None
    h,s,v = cv.split(cv.cvtColor(patch,cv.COLOR_BGR2HSV))
    enemy = ((s>100)&(v>85)&(_hue_distance(h.astype(float),teams[1])<15))
    rough = (cv.dilate(v,None)-cv.erode(v,None))>80
    activity = (enemy & rough).astype(np.uint8)
    zones = [(x,120,640,640) for x in (0,320,640,960,1280)]
    def detail(zone):
        x = zone[0]//4
        return int(activity[:145,x:x+160].sum())
    primary = detector(image)
    tiles = []
    chosen = []
    for zone in sorted(zones,key=detail,reverse=True):
        if detail(zone)<32 or any(abs(zone[0]-old[0])<640 for old in chosen):
            continue
        tiles.extend(cropper.crop(image,zone))
        chosen.append(zone)
        if len(chosen)>=2:
            break
    boxes = []
    for item in candidates(primary+tiles,.025):
        x,y = item.center
        if not (145<y<865 and 19<=item.height<=300 and .22<(item.box[2]-item.box[0])/item.height<1.75):
            continue
        r = evidence(image,item,teams)
        r["view"] = "full" if item in primary else "crop"
        boxes.append(r)
    return dict(activity=int(activity.sum()),enemy_area=float(np.mean(enemy)),colors=list(map(float,teams)),
                crop_calls=len(chosen),boxes=boxes)


def scan(video, destination, weights, crop_weights, step):
    destination.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(1)
    primary = OnnxEnemy.load(weights,proposals=True)
    crop = OnnxEnemy.load(crop_weights,secondary=True)
    require(crop.side==320,"Use a 320x320 crop model")
    stages = []
    for i,image in sample(video,step):
        if i is None:
            stamps = image
            break
        if i%(step*100)==0:
            print(video.stem,i,len(stages),flush=True)
        result = inspect(image,primary,crop)
        if result is None:
            continue
        name = f"{video.stem}_{i:06d}.jpg"
        require(cv.imwrite(str(destination/name),image,[cv.IMWRITE_JPEG_QUALITY,96]),"JPEG write failed")
        stages.append(dict(frame=i,filename=name,**result))
    for r in stages:
        r["pts"] = stamps[r["frame"]//step]
    info = dict(recording=video.stem,bytes=video.stat().st_size,step=step,sampled=len(stamps),frames=stages)
    (destination/"candidates.json").write_text(json.dumps(info,allow_nan=False))
    print("done",video.stem,len(stamps),len(stages),flush=True)


def priority(frame):
    """Reasons to review a frame, never ground truth labels."""
    choices = []
    for b in frame["boxes"]:
        h = b["height"]
        confidence = b["confidence"]
        if not 24<=h<=240:
            continue
        support = min(1.,confidence/.2)
        appearance = min(1.,b["enemy"]*4)
        if b["marker"]:
            choices.append((3.7+support,"teammate",b))
        elif b["device"]:
            choices.append((3.5+support,"device",b))
        elif b["own"]>.22 and b["own"]>2*b["enemy"]:
            choices.append((1.+support,"own_color",b))
        else:
            distance = int(h<75)
            detail = int(b["view"]=="crop")
            score = 1.+support+.55*appearance+.25*detail+.2*distance
            if b["enemy"]>.38 and frame["enemy_area"]>.15:
                reason = "ink"
            elif distance:
                reason = "small"
            elif confidence<.15:
                reason = "weak"
            else:
                reason = "body"
            choices.append((score,reason,b))
    if choices:
        return max(choices,key=lambda c:c[0])
    # Visually busy regions without a box also matter for missed detections.
    if frame["activity"]>=500 and .045<frame["enemy_area"]<.62:
        return min(1.,frame["activity"]/3000),"search",None
    return None


def separated(frame, selected, gap=1.2):
    return all(abs(frame["pts"]-old["pts"])>=gap for old in selected)


def choose(folder, frames, limit, reject, seen):
    """Spread selections across time and review reasons. Skip near-duplicates."""
    pool = []
    for f in frames:
        p = priority(f)
        if p and f["filename"] not in reject:
            pool.append(dict(f,rank=p[0],reason=p[1],focus=p[2]))
    chosen = []
    groups = Counter()
    times = Counter()
    while pool and len(chosen)<limit:
        def value(f):
            bucket = int(f["pts"]//8)
            return f["rank"]/(1+.16*groups[f["reason"]]+.45*times[bucket]),-f["frame"]
        best = max(pool,key=value)
        pool.remove(best)
        if not separated(best,chosen):
            continue
        if best["reason"]=="search" and groups["search"]>=max(1,round(limit*.20)):
            continue
        data = (folder/best["filename"]).read_bytes()
        image = cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
        require(image is not None and image.shape==(1080,1920,3),"Invalid JPEG")
        thumb = cv.resize(image[135:922,64:1856],(48,24),interpolation=cv.INTER_AREA)
        if any(cv.norm(t,thumb,cv.NORM_L1)<thumb.size*9 for t in seen):
            continue
        seen.append(thumb)
        groups[best["reason"]] += 1
        times[int(best["pts"]//8)] += 1
        chosen.append(best)
    return sorted(chosen,key=lambda r:r["frame"])


def pack(videos, work, out, limit, reject=(), expected_step=None):
    require(limit>0,"Invalid image limit")
    out.mkdir(parents=True,exist_ok=False)
    (out/"images").mkdir()
    (out/"archives").mkdir()
    seen, manifest, totals = [], [], []
    for video in videos:
        name = video.stem
        folder = work/name
        require(not folder.is_symlink() and not (folder/"candidates.json").is_symlink(),
                "Linked caches are not allowed")
        data = json.loads((folder/"candidates.json").read_text())
        require((data["recording"],data["bytes"])==(name,video.stat().st_size),
                "Candidate source mismatch")
        frames = data["frames"]
        step, count = data["step"], data["sampled"]
        require(all(type(n) is int and n>0 for n in (step,count)), "Invalid scan dimensions")
        require(expected_step is None or step==expected_step, "Cache stride mismatch")
        for f in frames:
            index = f["frame"]
            require(type(index) is int and 0<=index<min(count*step,1000000) and index%step==0
                    and f["filename"]==f"{name}_{index:06d}.jpg" and isfinite(f["pts"])
                    and not (folder/f["filename"]).is_symlink(),
                    "Invalid frame identifier or timestamp")
        require(len(set(r["frame"] for r in frames))==len(frames),"Repeated frame")
        # A short clip should not supply most of the examples.
        budget = min(limit,max(1,round(data["sampled"]*data["step"]/180)))
        chosen = choose(folder,frames,budget,reject,seen)
        totals.append(dict(recording=name,sampled=data["sampled"],screened=len(frames),
                           crop_calls=sum(f["crop_calls"] for f in frames),selected=len(chosen)))
        if not chosen:
            continue
        images = out/"images"/name
        images.mkdir()
        with ZipFile(out/"archives"/(name+".zip"),"x",compression=ZIP_STORED) as z:
            for i,r in enumerate(chosen):
                filename = r["filename"]
                binary = (folder/filename).read_bytes()
                (images/filename).write_bytes(binary)
                z.writestr(filename,binary)
                box = r["focus"] or {}
                manifest.append(dict(recording=name,task_frame=i,filename=filename,frame=r["frame"],
                                     pts=round(r["pts"],6),reason=r["reason"],view=box.get("view",""),
                                     height=box.get("height",""),confidence=box.get("confidence",""),
                                     focus_box=json.dumps(box.get("box",[])),sha256=sha256(binary).hexdigest()))
    require(manifest,"No usable frames")
    write(out/"manifest.csv",manifest)
    write(out/"sources.csv",totals)
    print(len(manifest),"images",Counter(r["reason"] for r in manifest))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inventory",type=Path,required=True,help="Frozen validation inventory folder")
    cli.add_argument("--video",type=Path,action="append",required=True)
    cli.add_argument("--weights",type=Path,required=True)
    cli.add_argument("--crop-weights",type=Path,required=True)
    cli.add_argument("--step",type=int,default=24)
    cli.add_argument("--limit",type=int,default=60)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--skip",type=Path,help="UTF-8 file, one rejected JPEG name per line")
    cli.add_argument("--reuse",action="store_true",help="Repack already reviewed working folders")
    args = cli.parse_args()
    plan = json.loads((args.inventory/"plan.json").read_text())
    videos = validate_sources(read(args.inventory/"manifest.csv"),plan,args.video)
    require(not args.out.exists(),"Select an unused output path")
    require(args.step>0 and args.limit>0,"Step and limit must be positive")
    for size,path in (("640",args.weights),("320",args.crop_weights)):
        require(sha256(path.read_bytes()).hexdigest()==plan["weights"][size],"Model mismatch")
    rejected = set(args.skip.read_text(encoding="utf-8-sig").splitlines()) if args.skip else set()
    if not args.reuse:
        args.work.mkdir(parents=True,exist_ok=False)
        for video in videos:
            scan(video,args.work/video.stem,args.weights,args.crop_weights,args.step)
    pack(videos,args.work,args.out,args.limit,rejected,args.step)


if __name__=="__main__":
    main()
