"""Fit the pre-jump path to a high-speed perpendicular reference.

The take-off input stays fixed within a trial. Matching launch position does not imply matching
landing position if the game also carries pre-jump velocity into the roll.
"""
from itertools import product
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from physics import PATTERNS, binary, history, judge, pattern, polar


# Full tilt, 65 degrees apart from the shipped B inputs. Verify with wait_check.py.
WAIT_ANGLES = dict(line=16, perpendicular=20, short3=7)


def cases(reference):
    # Both limits of the light-weight speed range. The intermediate GP levels,
    # other speeds and the odd frame offsets are reserved for validation.
    rows = [(cap, speed, follow, acc) for cap in [2.016, 2.4]
            for speed in (1.45, 1.75, cap) for follow in (0., 1.) for acc in (.092, .1)]
    cap, speed, f, acc = np.asarray(rows).T
    def run(p):
        return history(cap+0j, binary(p)[:p['jump']], cap, f, acc)[1:]
    y = run(reference).imag.sum(axis=0)
    return cap, speed, f, acc, y


def loss(pop, sc, beta):
    cap, speed, follow, acc, target = sc
    n = pop.shape[1] // 2
    u = polar(pop[:, :n], pop[:, n:])
    # One population member per row, one speed/model combination per column.
    cmd = np.concatenate([u, u[:, -1:], u[:, -1:]], axis=1)
    v = history(np.broadcast_to(speed+0j, (len(pop),len(cap))), cmd.T[:, :, None],
                cap, follow, acc)
    margins = []
    for offset in (-2, 0, 2):
        w = v[n+offset-10:n+offset+1]
        d = judge(w, polar(beta), grace=9, window=10, return_details=True)
        margins.append(np.where(d['valid'], d['gap'].min(axis=0), -20))
    margins = np.stack(margins)
    penalty = np.maximum(0.,np.array([60.25,65.1,60.25])[:,None,None]-margins)
    # Keep the last 5 candidate trigger frames fast, even without grace.
    slow = np.maximum(0,1.49-abs(v[n-2:n+3]))
    z = v[1:n+1].cumsum(axis=0)
    # Design allowance in DU per extra degree of full-tilt launch.
    # This is a soft target, not a measured airborne steering law.
    error = abs(z[-1].imag-target-.22*(-beta-45))
    excess = np.maximum(0,abs(z.imag).max(axis=0)-target)
    loss_x = np.maximum(0, (n*cap-z[-1].real))
    return (.14*(-beta-45)+90*penalty.max(axis=(0,2)) + 15*penalty.mean(axis=(0,2))
            + 90*slow.max(axis=(0,2)) + 1.1*error.max(axis=1) + error.mean(axis=1)
            + .6*excess.max(axis=1) + .16*loss_x.mean(axis=1)
            + .025*abs(np.diff(u,axis=1)).sum(axis=1) + .52*(n-13))


def search(n, seed, sources, beta=-45, generations=80, size=48):
    rng = np.random.default_rng(seed)
    sc = cases(sources['perpendicular'])
    # Real and signed angles are free per frame. Very small radii are omitted
    # to avoid dependence on the unknown dead zone in this particular study.
    low = np.r_[np.full(n,-180.),np.full(n,.40)]
    high = np.r_[np.full(n,180.),np.ones(n)]
    pop = np.ones((size,2*n))
    pop[:,:n] = rng.uniform(-30,145,(size,n))
    for i, name in enumerate(('perpendicular','short3','low','gp0','mid','common')):
        p = sources[name]
        a = np.interp(np.linspace(0,p['jump']-1,n),np.arange(p['jump']),p['angles'][:p['jump']])
        pop[i,:n] = a
        pop[i+6,:n] = a + rng.normal(0,6,n)
    for vary in (False, True):
        if vary:
            pop[size//2:,n:] = rng.uniform(.4,1,(size//2,n))
        score=loss(pop,sc,beta)
        for _ in range(generations):
            elite = pop[score.argmin()]
            a,b,c = [pop[rng.permutation(size)] for j in range(3)]
            mutant = np.where(rng.random((size,1))<.8,elite,a)+(b-c)*rng.uniform(.2,.8,(size,1))
            trial = np.where(rng.random(pop.shape)<rng.uniform(.05,.65,(size,1)),mutant,pop)
            k = size//3
            trial[:k] = elite
            ix = rng.integers(0,2*n if vary else n,k)
            trial[np.arange(k),ix] += rng.normal(size=k)*np.where(ix>=n,.12,10.)
            trial = np.clip(trial,low,high)
            if not vary:
                trial[:,n:]=1.
            new = loss(trial,sc,beta)
            keep = new < score
            score[keep],pop[keep] = new[keep],trial[keep]
        pop=pop[np.argsort(score)]
        best = pop[0]
        result = pattern(best[:n],beta,2,radius=best[n:])
        rounded = np.r_[result['angles'][:n],result['radii'][:n]]
        yield (float(loss(rounded[None,:],sc,beta)[0]), result)


def optimize(sources, out):
    trials = []
    for beta, n, seed in product((-45, -47, -49, -51), range(13, 17), (154, 511)):
        for stage, (cost, p) in zip(('full', 'radius'), search(n, seed, sources, beta)):
            trials.append((cost, n, beta, seed, stage, p))
    # Preserve short3's handover deadline. Keep slower controls for comparison.
    limit = len(sources['short3']['angles'])
    winner = min((t for t in trials if len(t[-1]['angles']) <= limit), key=lambda t: t[0])
    with (out/'line_search.csv').open('w', newline='') as f:
        table = csv.writer(f, lineterminator='\n')
        table.writerow('prep angle seed stage cost eligible selected pattern'.split())
        for t in trials:
            cost, n, beta, seed, stage, p = t
            table.writerow([n, beta, seed, stage, round(cost, 6),
                            int(len(p['angles']) <= limit), int(t is winner),
                            json.dumps(p, separators=(',', ':'))])
    print('line:', winner[:-1], winner[-1])
    return winner[-1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True,
                        help='Write a new copy of the pattern set and the sweep log here')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(PATTERNS.read_text())
    data['patterns']['line'] = optimize(data['patterns'], args.out)
    data.setdefault('wait_angles', {}).update(WAIT_ANGLES)
    (args.out/'roll_patterns.json').write_text(json.dumps(data, indent=2)+'\n')
