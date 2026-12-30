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


def selection(L,practice,delay=0):
    """Repeat one Shift-click on a 5x5 grid. Never replace a missed click."""
    # Two different target sizes. Keep the same source frame, raw click
    # offsets and clock model on both controller versions.
    for (name,window,point),step in zip(CASES,(8,12)):
        with closing(L.recording(L.REFERENCE,*window)) as source:
            frames = [L.Frame(i,t,im,t+.0097) for i,(t,im) in enumerate(source)]
        stats = Counter()
        def try_click(pos,timed=True):
            link = L.Simulation()
            cache = L.Prefetch(workers,pool) if delay else None
            def clock():
                if delay and timed:
                    return frames[0].received+(perf_counter()-start)
                return frame.received+.010
            trial = L.Trial(practice,link,pool,clock=clock)
            trial.preview.prefetch = cache
            start = perf_counter()
            path = []
            for i,frame in enumerate(frames):
                if delay and timed:
                    sleep(max(0,frame.received-clock()))
                    sleep(.002)
                v = trial.step(frame,L.Click(0,pos,True) if i==delay else None)
                if v.status=="STOP":
                    break
                if v.status=="READY":
                    cache.ready(frame,pos)
                else:
                    path.append(v.center)
                if any(link.decisions):
                    break
            trial.reset()
            if delay:
                sleep(.040)
            return path,any(link.decisions),v.reason
        with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as workers:
            reference,started,_ = try_click(point,timed=False)
            if not started:
                raise ValueError("No response at the reference click")
            for j in range(-2,3):
                for i in range(-2,3):
                    pos = point[0]+step*i,point[1]+step*j
                    path,started,reason = try_click(pos)
                    if started:
                        stats["same" if path==reference else "different"] += 1
                    else:
                        stats[reason or "no command"] += 1
            for dx,dy in ((-96,0),(96,0),(0,-126),(0,126)):
                _,started,_ = try_click((point[0]+dx,point[1]+dy))
                stats["outside starts"] += int(started)
        print(name,"delay",delay,"grid 25, step",step,"px, plus 4 outside",dict(stats))


def feedback(L):
    """Sensitivity example, not a calibration of sustained motion or game hits."""
    from control import horizontal
    from forecast import turning, WINDOW
    from forecast_check import ForecastCheck
    # D1 medians per nominal 180 ms, linearly spread over a 60 Hz sequence.
    # The 60 step is interpolated halfway between measured 40 and 80.
    travel = {0:0,20:7.05,40:13.57,60:(13.57+26.83)/2}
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
    mode.add_argument("--selection",action="store_true",help="repeat offset Shift-clicks")
    mode.add_argument("--selection-delay",type=int,choices=(2,3),help="grid with timed arrival and hover")
    parser.add_argument("--tree",type=Path,default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if not 1<=args.repeats<=100:
        parser.error("repeats must be between 1 and 100")
    # Use the selected local checkout for all modules, including D4.
    sys.path.insert(0,str(args.tree.resolve()/"examples"/"gyro_d5"))
    import live as L
    L.cv.setNumThreads(2)
    practice = L.Practice(L.REFERENCE)
    if args.selection or args.selection_delay:
        selection(L,practice,args.selection_delay or 0)
        return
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
