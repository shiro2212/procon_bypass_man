"""Find a short correction to perpendicular, leaving the original takeoff intact.

Run with --out DIR. Only the PC runs this search. Cases are paired across
commands: the Pi does not attempt to identify initial speed, speed history or ink.
"""
import argparse
import csv
import json
from pathlib import Path
from itertools import product
import numpy as np
from physics import PATTERNS, binary, history, polar

WAIT = 20


def splice(reference, start, angles, radii):
    p = dict(reference, angles=reference['angles'].copy(), radii=reference['radii'].copy())
    section = slice(start, start+len(angles))
    p['angles'][section] = [round(float(a), 3) for a in angles]
    p['radii'][section] = [round(float(r), 4) for r in radii]
    return p


def score(reference, commands):
    """Each row is one correction. Prefer the tested GP0 full-speed feel.

    Use a recent simultaneous speed/angle sample as a proxy. The separate
    checks keep all five references, including peak, where this can fail.
    """
    n = reference['jump']
    cap, v0, f, accel = np.array([
        (cap, v, mode, a) for mode, cap in product((1, 0), (2.016, 2.4))
        for v in (cap, 1.78, 1.45, 1.4) for a in (.1, .093, .107)]).T
    ref = history(v0+0j, binary(reference)[:n], cap, f, accel)
    v = history(np.broadcast_to(v0+0j,(len(commands),len(cap))),
                commands.T[:,:,None], cap, f, accel)
    z = v[1:].sum(axis=0)
    goal = ref[1:].sum(axis=0)
    diff = abs(z-goal)
    speed = abs(v)
    # Require a usable velocity AND angle at the same eligible sample.
    # Reward an eligible sample in the last 8 slots before nominal B.
    gap = np.angle(v,deg=True) - reference['angles'][n]
    margin = np.maximum(0, 1.48-speed)*80 + np.maximum(0, 66-gap)
    miss = margin[n-7:n+1].min(axis=0)
    # Also challenge the partial tilt with a nonlinear stick response.
    # A nominal 74% command may fall short of the speed threshold here.
    reduced = commands * abs(commands)**.2
    w = history(np.full((len(commands),1),1.43+0j),reduced.T[:,:,None],2.016,1.)
    weak = np.maximum(0,1.48-abs(w[n-7:n+1]))*80 + np.maximum(0,66-(np.angle(w[n-7:n+1],deg=True)+45))
    miss_weak = weak.min(axis=0).ravel()
    # Also leave a turning margin at B if the game uses the current vector.
    gap_now = np.maximum(0, 64-gap[n])
    # Match the Y press -> B distance, the velocity just before B and the
    # final braking path. No fitted flight position enters the score.
    return (5*diff[:,0]+35*abs(v[n,:,0]-ref[n,0])
            + 1.5*abs(v[1:,:,0]-ref[1:,None,0]).sum(axis=0)
            + .7*diff.mean(axis=1)+3*abs(v[n]-ref[n]).mean(axis=1)
            + 1.5*abs(z[:,6]-goal[0])+3*abs(z[:,6].imag-goal[0].imag)
            + 2*miss.mean(axis=1)+1.3*miss.max(axis=1)
            + 2*gap_now.max(axis=1) + 2*miss_weak)


def candidates(ref):
    # Grid over the location, duration and steering of one short intervention.
    # Retain 3 to 7 original final braking frames and at least two initial turns.
    n = ref['jump']
    for length in (3,4,5,6):
        for start in range(2,6):
            if not 3 <= n-start-length <= 7:
                continue
            angles, radii = np.array(list(product(range(10,29), range(730,846,5)))).T
            u = np.tile(binary(ref)[:n], (len(angles),1))
            u[:,start:start+length] = polar(angles, radii/1000.)[:,None]
            costs = score(ref,u)
            idx = costs.argmin()
            p = splice(ref,start,[angles[idx]]*length,[radii[idx]/1000.]*length)
            yield float(costs[idx]),start,length,p


def refine(ref, seed, start, length, p):
    # Independent angles and radii in the correction, two deterministic restarts.
    rng = np.random.default_rng(seed)
    x = np.r_[p['angles'][start:start+length],p['radii'][start:start+length]]
    bounds = np.r_[np.full(length,7.),np.full(length,.04)]
    for scale in (1.,.4,.16,.06,.02):
        for _ in range(7):
            pop = x + scale*bounds*rng.normal(size=(40,len(x)))
            pop[0] = x
            a = np.clip(pop[:,:length],-45,90).round(3)
            r = np.clip(pop[:,length:],.5,1.).round(4)
            u = np.tile(binary(ref)[:ref['jump']], (len(pop),1))
            u[:,start:start+length] = polar(a,r)
            vals = score(ref,u)
            i = vals.argmin()
            x = np.r_[a[i],r[i]]
    return float(vals[i]), start, length, splice(ref,start,a[i],r[i])


def explore(ref):
    grid = list(candidates(ref))
    trials = [(0,*row) for row in grid]
    for _,start,length,p in sorted(grid,key=lambda row:row[0])[:4]:
        for seed in (294,811):
            trials.append((seed,*refine(ref,seed,start,length,p)))
    return sorted(trials,key=lambda row:row[1])


def optimize(reference, out):
    trials = explore(reference)
    with (out/'brake_search.csv').open('w', newline='') as f:
        table=csv.writer(f, lineterminator='\n')
        table.writerow('rank seed loss first_F frames pattern'.split())
        for i,(seed,cost,start,length,p) in enumerate(trials,1):
            table.writerow([i,seed,round(cost,6),start+1,length,json.dumps(p,separators=(',',':'))])
    return trials[0][-1]


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    target=cli.parse_args().out
    target.mkdir(parents=True,exist_ok=True)
    doc=json.loads(PATTERNS.read_text())
    doc['patterns']['brake']=optimize(doc['patterns']['perpendicular'],target)
    doc.setdefault('wait_angles',{})['brake']=WAIT
    (target/'roll_patterns.json').write_text(json.dumps(doc,indent=2)+'\n')
