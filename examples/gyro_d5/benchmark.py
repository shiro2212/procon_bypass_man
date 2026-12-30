"""Offline D5 timings on two fixed, predecoded windows. No camera or SSH."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np

CASES = (("rail",(21900,22164,22248,370136,371536),(981,241)),
         ("near",(20700,20701,20734,345703,346254),(1051,477)))


def stats(name,values,budget):
    med,p95 = np.percentile(values,[50,95])
    within = sum(v<=budget for v in values)
    print(f"{name:15} {med:6.2f} ms {med*.06:5.2f} F   p95 {p95:6.2f} ms   "
          f"within {within}/{len(values)}")


def run(L,practice,frames,point,repeats,prefetch):
    # Drive the same decision paths independently of machine load. The
    # controller clock is simulated. The elapsed-time clock is real.
    # Keep the 60 Hz arrival interval, including when the window is READY.
    cases = [(0,False),(2,True),(3,True),(2,False),(3,False)]
    timings = {case:[] for case in cases}
    track = []
    with (ThreadPoolExecutor(4 if prefetch else 3) as matches,
          ThreadPoolExecutor(3) as workers):
        for run in range(repeats+1):
            for delay,hover in cases:
                sim = L.Simulation()
                trial = L.Trial(practice,sim,matches,clock=lambda:frame.received+.003)
                cache = prefetch(workers,matches) if prefetch else None
                if cache:
                    trial.preview.prefetch = cache
                for i,frame in enumerate(frames):
                    click = L.Click(0,point,True) if i==delay else None
                    then = perf_counter()
                    v = trial.step(frame,click)
                    if cache and v.status=="READY":
                        cache.ready(frame,point if hover else None)
                    elapsed = (perf_counter()-then)*1000
                    if i==delay:
                        if v.status!="CHECK":
                            raise ValueError(f"Unexpected selection {v.status} {v.reason}")
                        if run:
                            timings[delay,hover].append(elapsed)
                        if delay:
                            break
                    if v.status=="STOP":
                        break
                    if run and i>delay:
                        track.append(elapsed)
                    # Keep each receive-to-result sample separate from the
                    # inter-frame wait. No hidden warmup on the timed click.
                    sleep(max(0,1/60-(perf_counter()-then)))
                trial.reset()
                if not delay and not sim.decisions:
                    raise ValueError("No simulated decisions.")
                # No overlap between independent trials.
                sleep(.040)
    for (delay,hover),values in timings.items():
        stats(f"click+{delay} "+("hover" if hover else "cold"),values,1000/60)
    stats("tracking",track,500/60)
    return track


def arrival(L,practice,frames,point,repeats,prefetch):
    """Measure completion by playback time, including backlog and a 2 ms pickup."""
    counts = Counter()
    for _ in range(repeats):
        for delay in (2,3):
            with (ThreadPoolExecutor(4 if prefetch else 3) as matches,
                  ThreadPoolExecutor(3) as workers):
                start = perf_counter()
                def clock():
                    return frames[0].received+(perf_counter()-start)
                trial = L.Trial(practice,L.Simulation(),matches,clock=clock)
                cache = prefetch(workers,matches) if prefetch else None
                if cache:
                    trial.preview.prefetch = cache
                for i,frame in enumerate(frames):
                    sleep(max(0,frame.received-clock()))
                    sleep(.002)
                    v = trial.step(frame,L.Click(0,point,True) if i==delay else None)
                    if v.status=="READY" and cache:
                        cache.ready(frame,point)
                    if v.status in ("ARMING","STOP"):
                        break
                counts[delay,v.reason or v.status] += 1
                trial.reset()
                sleep(.040)
    print(counts)


def follow(L,practice):
    """Fixed decision time. A passive recording cannot react to a gyro command."""
    cases = (("rail-long",(21900,22164,22270,370136,371903),(981,241)),
             ("near-clipped",(20700,20700,20734,345687,346254),(1043,478)),CASES[1])
    for name,window,point in cases:
        sim = L.Simulation()
        counts = Counter()
        with closing(L.recording(L.REFERENCE,*window)) as frames, ThreadPoolExecutor(4) as pool:
            trial = L.Trial(practice,sim,pool,clock=lambda:frame.received+.010)
            for i,(pts,image) in enumerate(frames):
                frame = L.Frame(i,pts,image,pts+.0097)
                view = trial.step(frame,L.Click(0,point,True) if not i else None)
                if view.status=="STOP":
                    break
                counts[view.status] += 1
            trial.reset()
        print(name,"tracked",sum(counts.values()),"states",dict(counts),
              "commands",dict(Counter(sim.decisions)),"end",view.reason or "window")


def feedback(L):
    """Sensitivity example, not a calibration of sustained motion or game hits."""
    from control import horizontal
    from forecast import turning, WINDOW
    from forecast_check import ForecastCheck
    # D1 medians per nominal 180 ms, linearly spread over a 60 Hz sequence.
    travel = {0:0,20:7.05,40:13.57}
    for speed in (30,60,120):
        errors = []
        for side in (-1,1):
            x = 960+side*60
            path = deque(maxlen=WINDOW)
            check = ForecastCheck()
            pending = deque([0.0]*6)
            # A fixed two seconds for BOTH controllers. Qualified target
            # throughout. Include the initial zero commands in this window.
            for i in range(120):
                t = i/60
                path.append((t,x,540))
                prediction = turning(path,.100,paired_x=True)
                caution = check.update(t,(x,540),prediction)
                view = L.View(L.Frame(i,t,None),"TRACKING",(x,540),80,
                              prediction=prediction,caution=caution)
                gz = horizontal(view) if i>=2 else 0
                pending.append(np.sign(gz)*travel[abs(gz)]/(60*.180))
                x += speed*side/60+pending.popleft()
            errors.append(round(abs(x-960),2))
        print("model",speed,"px/s, |error| after 2 s, left/right px",errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats",type=int,default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arrival",action="store_true")
    mode.add_argument("--follow",action="store_true",help="check continuity and delayed response")
    parser.add_argument("--tree",type=Path,default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if not 1<=args.repeats<=100:
        parser.error("repeats must be between 1 and 100")
    # Use the selected local checkout for all modules, including D4.
    sys.path.insert(0,str(args.tree.resolve()/"examples"/"gyro_d5"))
    import live as L
    L.cv.setNumThreads(2)
    practice = L.Practice(L.REFERENCE)
    if args.follow:
        follow(L,practice)
        feedback(L)
        return
    prefetch = getattr(L,"Prefetch",None)
    print("OpenCV",L.cv.__version__,"prefetch",bool(prefetch))
    all_track = []
    for name,window,point in CASES:
        with closing(L.recording(L.REFERENCE,*window)) as source:
            frames = [L.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(source)]
        print(name)
        if args.arrival:
            arrival(L,practice,frames,point,args.repeats,prefetch)
        else:
            all_track.extend(run(L,practice,frames,point,args.repeats,prefetch))
        del frames
    if all_track:
        stats("both",all_track,500/60)


if __name__=="__main__":
    main()
