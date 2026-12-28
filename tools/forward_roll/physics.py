"""Forward roll experiments. Velocities are complex numbers: real forward, imaginary left."""
import json
from pathlib import Path
import numpy as np

GEAR = {0:2.016, 3:2.053, 6:2.088, 10:2.132, 20:2.228, 29:2.296, 30:2.303, 57:2.400}
REFS = ("current", "last", "peak", "mean", "same")
ROOT = Path(__file__).resolve().parent
PATTERNS = ROOT.parents[1]/"examples/zl_sneak/roll_patterns.json"
OLD = [115]*5+[114,95,93,91,88,84,83,68,47,42,40,42]
TINY = 1e-10

def polar(angle, radius=1):
    return radius*np.exp(1j*np.deg2rad(angle))

def delta(v, u):
    return abs(np.angle(v*np.conj(u), deg=True))

def approach(v, target, a):
    d = target-v
    return v+d*np.minimum(1, a/np.maximum(abs(d), TINY))

def move(v, u, cap, follow, acc=.1, drag=0., dead=.15, dec=None):
    """Ground update. Follow=0/1 for add/follow, or intermediate blend as sensitivity test."""
    u = np.where(abs(u) < dead-TINY, 0j, u)
    add = v+acc*u
    add = add*np.minimum(1,cap/np.maximum(abs(add),TINY))
    tracking = approach(v,cap*u,acc)
    return np.where(abs(u)<TINY,approach(v,0,acc if dec is None else dec),
                    (add+follow*(tracking-add))*(1-drag))

def history(v, inputs, cap, follow, acc=.1, drag=0., dead=.15, dec=None):
    """Time on axis 0. Includes v0 and the updated velocity after each input."""
    v = np.broadcast_arrays(v,cap,follow,acc,drag,dead)[0]
    vs = [v]
    for u in inputs:
        v = move(v,u,cap,follow,acc,drag,dead,dec)
        vs.append(v)
    return np.stack(np.broadcast_arrays(*vs))

def judge(vs, b, grace=10, window=10, threshold=1.45, angle=60, eps=.05,
          dead=.15, refresh=True, return_details=False, samples=None):
    """Evaluate all five rules. No mixing angle samples into the joint rule."""
    age = np.arange(len(vs)-1,-1,-1).reshape((-1,)+(1,)*(vs.ndim-1))
    speed = abs(vs)
    qualified = speed >= threshold-TINY
    if samples is not None:
        qualified &= age<=samples
    # Competing timer: use only the first uninterrupted qualifying run and the current frame.
    if not refresh:
        previous = np.concatenate([np.zeros_like(qualified[:1]), qualified[:-1]])
        starts = (qualified & ~previous).cumsum(axis=0)
        qualified &= (starts<=1) | (age==0)
    last = np.min(np.where(qualified,age,100000),axis=0)
    valid = (last<=grace) & (speed[-1]>=eps) & (abs(b)>=dead-TINY)
    w = age<=window if samples is None else age<=np.minimum(window,samples)
    peak = np.max(np.where(w,speed,0),axis=0)
    peak_age = np.min(np.where(w & (speed>=peak-TINY),age,100000),axis=0)
    def select(a):
        return np.sum(np.where(age==a,vs,0),axis=0)
    direct = [vs[-1], select(last), select(peak_age), np.sum(vs*w,axis=0)/w.sum(axis=0)]
    joint = qualified & w & (age<=grace) & (speed>=eps)
    joint_d = np.where(joint,delta(vs,b),-180.)
    best_d = joint_d.max(axis=0)
    different = [np.where(abs(v)>=eps,delta(v,b),-180.) for v in direct]+[best_d]
    gap = np.stack(different)
    ok = valid & (gap>=angle-TINY)
    if not return_details:
        return ok
    return dict(ok=ok, gap=gap, age=last, peak_age=peak_age, valid=valid,
                same_age=np.min(np.where(joint & (joint_d>=best_d-TINY),age,100000),axis=0))

def pattern(pre, jump, hold=2, post=(), radius=None, br=1., pr=None):
    # All arrays include an explicit release-to-X sample after B.
    a = list(pre)+[jump]*hold+list(post)+[0]
    r = ([1.]*len(pre) if radius is None else list(radius))+[br]*hold+(
         [1.]*len(post) if pr is None else list(pr))+[1.]
    assert len(a)==len(r) and all(0<=x<=1 for x in r)
    return dict(angles=[round(float(x),3) for x in a],radii=[round(float(x),4) for x in r],
                jump=len(pre),hold=hold)

def binary(p):
    return polar(np.asarray(p['angles']),np.array(p['radii']))

def shift(p,k):
    """k<0 truncate preparation, k>0 repeat its last angle. Earlier than trigger clamps at 0."""
    u = binary(p)
    j = p['jump']
    prefix = u[:max(0,j+k)] if k<0 else np.r_[u[:j],np.full(k,u[j-1] if j else 1+0j)]
    return prefix, u[j:]

def packets(p,times,phase=0,legacy=False,period=1000/60):
    """Return game-read prefix and tail. Times and phase in ms, 0 is first PBM report."""
    times = np.asarray(times)
    read = np.arange(phase,times[-1]+TINY,period)
    n = np.searchsorted(times,read+TINY,side='right')-1
    idx = n if legacy else np.floor(times[n]*.06+TINY).astype(int)
    u = binary(p)
    b = np.flatnonzero((idx>=p['jump']) & (idx<p['jump']+p['hold']))
    stream = np.r_[u,1+0j][np.clip(idx,0,len(u))]
    return (stream,None) if not len(b) else (stream[:b[0]],stream[b[0]:])

def flight(v, tail, cap, frames=22, air=.20, launch=1., dead=.15):
    """Hypothetical horizontal flight. First frame is the B frame. Always returns towards X."""
    v = cap*tail[0]*launch + 0*v
    out = [v]
    for i in range(1,frames):
        u = tail[i] if i<len(tail) else 1+0j
        v = approach(v,cap*np.where(abs(u)<dead-TINY,0,u),air)
        out.append(v)
    return np.stack(np.broadcast_arrays(*out))

def simulate(p, cap=2.016, start=None, follow=1., ref="last", offset=0, drift=0.,
             acc=.1, grace=10, window=10, angle=60, threshold=1.45, drag=0., dead=.15,
             frames=22, air=.2, horizon=60, armor_delay=0, launch=1., dec=None, ideal90=False, refresh=True, prefill=0):
    """One trajectory. A failed jump is continued as ground motion, never counted as a roll."""
    pre,tail = shift(p,offset)
    v0 = polar(0,cap if start is None else start)
    if ideal90:
        v = v0
        for i in range(len(pre)):
            pre[i] = polar(np.angle(v,deg=True)+90)
            v = move(v,pre[i],cap,follow,acc,drag,dead,dec)
    pre,tail = pre*polar(drift),tail*polar(drift)
    vs = history(v0,pre,cap,follow,acc,drag,dead,dec)
    detail = judge(np.r_[np.full(prefill,v0),vs],tail[0],grace,window,threshold,angle,
                   dead=dead,refresh=refresh,return_details=True)
    success = bool(detail['ok'][REFS.index(ref)])
    j = len(pre)
    land = j+frames
    n = max(horizon,land)
    vel = list(vs)
    if success:
        vel.extend(flight(vs[-1],tail,cap,frames,air,launch,dead))
    while len(vel)<=n:
        i = len(vel)-1-j
        u = tail[i] if i<len(tail) else 1+0j
        vel.append(move(vel[-1],u,cap,follow,acc,drag,dead,dec))
    pos = np.r_[0j,np.cumsum(vel[1:])]
    straight = history(v0,np.ones(horizon),cap,follow,acc,drag,dead,dec)[1:].sum().real
    return dict(success=success, b=j+1, armor=(j+1+armor_delay if success else None),
                speed=abs(vs[-1]), age=int(detail['age']), gaps=detail['gap'],
                pre_x=pos[j].real, pre_y=pos[j].imag, x=pos[horizon].real,
                loss=straight-pos[horizon].real, lateral=abs(pos[:horizon+1].imag).max(),
                land_y=pos[land].imag if success else None, land_x=pos[land].real if success else None,
                land_v=abs(vel[land]) if success else None, positions=pos, velocities=np.array(vel))

def read_patterns():
    return json.loads(PATTERNS.read_text())["patterns"]

if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("name")
    for key,default in dict(cap=2.016,start=None,follow=1.,ref="last",offset=0,drift=0.,
                            acc=.1,grace=10,window=10,angle=60.,threshold=1.45,drag=0.,
                            dead=.15,frames=22,air=.2,horizon=60,armor_delay=0,launch=1.,dec=None,prefill=0).items():
        cli.add_argument('--'+key,default=default,type=float if default is None else type(default))
    cli.add_argument('--no-refresh',dest='refresh',action='store_false')
    opts=vars(cli.parse_args())
    result=simulate(read_patterns()[opts.pop('name')],**opts)
    print({k:v for k,v in result.items() if k not in ['positions','velocities']})
