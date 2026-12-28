"""Search for a single preparation for Y taps and holds. No speed sensor on Pi."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from physics import PATTERNS, GEAR, binary, history, judge, pattern, polar

# Search for a comfortable steering margin first. Then choose a
# shallower wait angle and a launch angle from the discrete sweep below.
SEARCH_WAIT = 35
SEARCH_BETA = -55


def costs(a,r):
    # Front-load the GP0 tracking targets. Challenge the same inputs with
    # increased gear, alternate acceleration, stick exponent and additive motion.
    cap,v0,follow,acc,power=np.array(
        [(2.016,s,1,.1,1) for s in (2.016,1.,1.45,1.2,.90,1.8)]
        + [(c,s,1,t,k) for c in (2.016,2.4) for s in (1.,c,1.38)
           for t,k in ((.095,1),(.105,1),(.1,1.12),(.1,.90))]
        + [(c,s,0,.1,1) for c in (2.016,2.4) for s in (1.,c)]).T
    size,n=a.shape
    u=polar(a.T[:,:,None],r.T[:,:,None]**power)
    vs=history(np.broadcast_to(v0+0j,(size,len(cap))),u,cap,follow,acc)
    extra=history(vs[-1],[polar(SEARCH_WAIT)]*10,cap,follow,acc)
    v=np.concatenate((vs,extra[1:]))
    speed=abs(v)
    gap=np.angle(v,deg=True)-SEARCH_BETA
    # Joint rule. Require one common frame with both conditions in each
    # window, from a 2F early tap to a full hold. Include an extra margin.
    margin=100*np.maximum(0,1.463-speed)+np.maximum(0,64-gap)
    worst=np.maximum.reduce([margin[t-9:t+1].min(axis=0) for t in range(n-2,n+11)])
    tap=margin[n-7:n+1].min(axis=0)
    current=np.maximum(0,63-gap[n:]).max(axis=(0,2))
    miss=worst+tap
    penalty=(6*miss[:,:6].max(1)+2*miss.max(1)+3*miss.mean(1)+2*current)
    # Prefer less forward speed and less total speed at B. Avoid buying
    # extra braking with additional displacement, especially off axis.
    z=vs[1:].sum(axis=0)
    vx=v[n,:,:6].real
    side=z[:,:6].imag
    drift=abs(side-6).mean(1)+4*np.maximum(0,side.max(1)-6.6)
    travel=6*np.maximum(0,z[:,0].real-19.4)+.5*abs(z[:,0].real-z[:,1].real)
    smooth=.006*abs(np.diff(a,axis=1)).sum(1)+1.6*abs(np.diff(r,axis=1)).sum(1)
    # Any nominal reference, including the earliest sample in a peak
    # window, should have turned far enough in the two pure models.
    early=np.maximum(0,60.5-gap[n-10:n+1]).max(axis=(0,2))
    return (penalty+1.5*early+200*np.maximum(0,1.52-speed[1:n+1,:,1].max(0))+travel+drift+smooth+1.1*(n-13)
            +56*vx[:,0]+44*vx[:,1]+16*speed[n,:,:6].mean(1)
            +6*vx.max(1)+3*v[n,:,-4:].real.mean(1))


def search(n,seed):
    rng=np.random.default_rng(seed)
    size=72
    i=np.arange(n)
    split=rng.integers(n-7,n-4,size=(size,1))
    start=i<split//2
    end=i>=split
    a=np.where(end,136.,np.where(start,9.,25.))
    r=np.where(end,1.,np.where(start,.79,.75))
    x=np.c_[a,r]
    scale=np.r_[np.full(n,11.),np.full(n,.036)]
    cost=np.full(size,np.inf)
    for g in range(150):
        if g:
            elite=x[np.argsort(cost)[:12]]
            mom,dad,other=elite[rng.integers(len(elite),size=(3,size))]
            x=mom+0.32*(dad-other)
        mask=rng.random(x.shape)<.42
        x+=mask*rng.normal(size=x.shape)*scale*(.025**(g/149))
        # Last phase is always a full braking input. Earlier radii can
        # vary continuously, including early braking or late acceleration.
        x[:,:n]=x[:,:n].clip(-30,180).round(3)
        x[:,n:]=x[:,n:].clip(.5,1).round(4)
        x[:,-5:]=1.
        if g:
            x[:5]=elite[:5]
        cost=costs(x[:,:n],x[:,n:])
    idx=cost.argmin()
    return float(cost[idx]),pattern(x[idx,:n],SEARCH_BETA,radius=x[idx,n:])


def optimize(out):
    trials=[]
    for n in (13,14,15,16):
        for seed in (13,79,912):
            loss,p=search(n,seed)
            trials.append((loss,seed,p))
    trials.sort(key=lambda t:t[0])
    with (out/'hardbrake_search.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('loss seed prep_F wait_angle pattern'.split())
        for loss,seed,p in trials:
            w.writerow([round(loss,6),seed,p['jump'],SEARCH_WAIT,json.dumps(p,separators=(',',':'))])
    return tune(trials[0][-1],out)


def grid(p,wait):
    # 8 gear caps, 101 starting speeds plus each cap, 2 models, 3
    # accelerations. The extra samples are whole game reads, not reports.
    cap,start,mode,acc=np.array([
        (c,s,m,a) for c in GEAR.values() for s in [*np.arange(100,201)/100,c]
        for m in (0,1) for a in (.095,.100,.105)]).T
    u=binary(p)[:p['jump']]
    return history(start+0j,np.r_[u,np.full(10,polar(wait))],cap,mode,acc)


def tune(p,out):
    # Prefer the smallest launch deviation, then the shallowest wait
    # steering on the 5-degree grid with no failures across all waits.
    n=p['jump']
    rows=[]
    for wait in (20,25,30,35,40):
        v=grid(p,wait)
        for beta in (-54,-55,-56,-57,-58):
            ok=np.stack([judge(v[:n+w+1],polar(beta),grace=9) for w in range(11)])
            rows.append([beta,wait,int(ok.all(axis=1).sum()),ok.shape[0]*ok.shape[2],
                         *ok.sum(axis=(0,2))])
    with (out/'hardbrake_tuning.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('B_angle wait_angle all trials current last peak mean same'.split())
        w.writerows(rows)
    beta,wait=max(((row[0],row[1]) for row in rows if row[2]==row[3]),
                  key=lambda x:(x[0],-x[1]))
    return pattern(p['angles'][:n],beta,radius=p['radii'][:n]),wait


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    doc=json.loads(PATTERNS.read_text())
    doc['patterns']['hardbrake'],doc['wait_angles']['hardbrake']=optimize(out)
    (out/'roll_patterns.json').write_text(json.dumps(doc,indent=2)+'\n')
