"""Validate all 3,808 replay frames; save only prefixes used in the prior fixed-clock run."""
import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from balloon_prepare import FIXTURES, SHAPE, read_inputs, require, validate

PRIOR = "8239f567886a80cc1add5f5dedeb4b4bd41fc2d318c26861838508146966aeb2"


def inputs(archive,prior):
    data = (prior/"fixtures.json").read_bytes()
    require(sha256(data).hexdigest()==FIXTURES,"Changed clicks")
    cases = json.loads(data)
    require([{k:v for k,v in z.items() if k!="negatives"} for z in cases]==read_inputs(archive),
            "Changed plan or labels")
    raw = (prior/"results/pairs.jsonl").read_bytes()
    require(sha256(raw).hexdigest()==PRIOR,"Expected the d879f5c replay")
    reference = {}
    for r in map(json.loads,raw.splitlines()):
        if r["mode"]=="fixed" and r["version"]=="lock":
            reference[r["id"],r["negative"]] = r
    require(len(reference)==336,"Incomplete replay")
    return cases,reference


def length(reference,key):
    return max(len(reference[key,n]["trace"]) for n in range(3))


def load_frames(cache,z,reference):
    key = z["id"]
    table = json.loads((cache/"index.json").read_text())
    a = np.load(cache/(key+".npy"),allow_pickle=False)
    require(table[key]==[z["sha"],sha256(a).hexdigest()]
            and a.shape==(length(reference,key),*SHAPE[1:]) and a.dtype==np.uint8,key)
    a.flags.writeable = False
    return a


def build(archive,prior,cache):
    cases,reference = inputs(archive,prior)
    paths = json.loads((archive/"paths.json").read_text())
    cache.mkdir(parents=True,exist_ok=True)
    hashes = {}
    total = 0
    for name,group in groupby(cases,key=lambda z:z["recording"]):
        path = Path(paths[name])
        require(path.stem==name and path.is_file() and not path.is_symlink() and
                name[:8] not in ("20230625","20230702","20231010"),"Unexpected source")
        cap = cv.VideoCapture(str(path))
        start = 0
        try:
            for z in group:
                key = z["id"]
                require(start<=z["start"],key)
                for _ in range(start,z["start"]):
                    require(cap.grab(),key)
                arr = np.empty(SHAPE,np.uint8)
                for i,t in enumerate(z["pts"]):
                    ok,im = cap.read()
                    require(ok and im.shape==SHAPE[1:] and im.dtype==np.uint8 and
                            abs(cap.get(cv.CAP_PROP_POS_MSEC)/1000-t)<1e-7,key)
                    arr[i] = im
                validate(arr,z)
                start = z["start"]+len(arr)
                n = length(reference,key)
                total += n
                hashes[key] = [z["sha"],sha256(arr[:n]).hexdigest()]
                temp = cache/(key+".part.npy")
                np.save(temp,arr[:n],allow_pickle=False)
                temp.rename(cache/(key+".npy"))
                del arr
                print(key,n,flush=True)
        finally:
            cap.release()
    require(len(hashes)==112,"Missing clips")
    (cache/"index.json").write_text(json.dumps(hashes,sort_keys=True,indent=1))
    print("DONE",len(hashes),total)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","prior","cache"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    build(args.archive,args.prior,args.cache)
