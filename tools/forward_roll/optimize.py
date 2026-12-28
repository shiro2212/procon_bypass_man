"""Offline mixed integer differential evolution. No dependencies beyond NumPy."""
from physics import (simulate, GEAR, OLD, PATTERNS, ROOT, history, judge, pattern, polar, approach, np, json)
import argparse
import csv
from pathlib import Path

# Each vector is [N, alpha[0:M], beta, B duration, P, post[0:Q], pre_radii, B radius, post_radii].
M,Q = 23,6
B = 1+M
R = B+3+Q
D = R+M+1+Q

def decode(x):
    n,b,h,k = int(round(x[0])),x[B],int(round(x[B+1])),int(round(x[B+2]))
    return pattern(x[1:1+n],b,h,x[B+3:B+3+k],x[R:R+n],x[R+M],x[R+M+1:R+M+1+k])

def scenarios(tag,fit=None):
    if tag.startswith("gp"):
        c=GEAR[int(tag[2:])]
        pairs=[(c,c),(c,c*.94)]
    elif tag=="low":
        pairs=[(c,v) for c in [2.016,2.4] for v in [1.45,1.69]]
    elif tag=="mid":
        pairs=[(c,v) for c in [2.016,2.4] for v in [1.7,.94*c]]
    elif tag in ("grace","grace_fast"):
        pairs=[(2.016,1.65),(2.016,1.60)]
    else:
        pairs=[(2.016,2.016),(2.4,2.4),(2.4,2.23),(2.016,1.89)]
    # X-axis is the player's heading. Also stress a slightly lower acceleration.
    cells = [(c,v,f,a) for c,v in pairs for f in [0.,1.] for a in [.092,.1]]
    if fit:
        cells.extend((c,v,fit['follow'],fit['acc']) for c,v in pairs)
    base=np.array(cells).T
    dec=base[3].copy()
    drag=np.zeros_like(dec)
    if fit:
        dec[-len(pairs):]=fit['dec']
        drag[-len(pairs):]=fit['drag']
    return [v[None,:] for v in (*base,dec,drag)]

def cost(pop,sc,tag):
    cap,start,follow,acc,dec,drag=sc
    n=np.rint(pop[:,0:1]).astype(int)
    h=np.rint(pop[:,B+1:B+2]).astype(int)
    post=np.rint(pop[:,B+2:B+3]).astype(int)
    u=polar(pop[:,1:B],pop[:,R:R+M])
    target=polar(pop[:,B:B+1],pop[:,R+M:R+M+1])
    tail=polar(pop[:,B+3:R],pop[:,R+M+1:])
    # Vectorize the entire population across physical scenarios. Evaluate B two frames early,
    # on-time and late. Padded v0 samples are excluded using the samples argument.
    fine = tag in ("grace","grace_fast")
    inputs=np.arange(M+2)[None,:]
    idx=np.minimum(inputs,np.maximum(0,n-1))
    u=np.where(n>0,np.take_along_axis(u,idx,axis=1),1+0j)
    v=start+np.zeros_like(target)
    vel=[v]
    from physics import move
    for t in range(M+2):
        v=move(v,u[:,t:t+1],cap,follow,acc,drag,dec=dec)
        vel.append(v)
    vel=np.stack(vel)
    cols=np.arange(len(pop))
    gaps=[]

    for off in ([-1,0,1] if tag=="grace_fast" else [-2,0,2]):
        steps=np.maximum(0,n+off)
        ix=np.maximum(0,steps.T+np.arange(-10,1)[:,None])
        check=vel[ix,cols]
        d=judge(check,target,grace=10 if tag=='grace_fast' else 9,return_details=True,samples=steps)
        # In the intentional deceleration experiment assume current direction ONLY.
        g=d["gap"][:1] if fine else d["gap"]
        gaps.append(np.where(d["valid"],g.min(axis=0),-25.))

    margin=np.stack(gaps)-65
    shortfall=np.maximum(0,-margin)
    bad=shortfall.max(axis=(0,2))*3+shortfall.mean(axis=(0,2))*2
    worst=margin.min(axis=(0,2))
    pos=np.cumsum(vel[1:],axis=0)
    loc=np.where(n>0,pos[n[:,0]-1,cols],0j)
    maxy=np.max(np.where(np.arange(1,M+3)[:,None,None]<=n,abs(pos.imag),0),axis=0)
    preloc=loc.copy()
    # 22-frame proxy. Include forward distance at a common horizon by subtracting distance lost.
    for i in range(22):
        if i==0:
            v=cap*target
        else:
            s=np.clip(i-h,0,Q-1)
            cmd=np.where(i<h,target,np.where(i<h+post,np.take_along_axis(tail,s,axis=1),1+0j))
            v=approach(v,cap*cmd,.20)
        loc+=v
        maxy=np.maximum(maxy,abs(loc.imag))
    # Missing B samples at 1F hold are common when two clocks are asynchronous.
    time=(n+.42*(h+post+1)+np.where(h<2,16,0)).ravel()
    loss=cap*(n+22)-loc.real
    path=(.46*maxy+.30*abs(loc.imag)+.36*loss+.95*(cap-abs(v))).max(axis=1)
    # Soft penalty only. A full reversal, pauses and intermediate tilt are permitted.
    rough=(abs(np.diff(u,axis=1))*(np.arange(1,u.shape[1])<n)).sum(axis=1)
    score=50*bad+time+path+.06*rough-.28*np.minimum(worst,3)
    if fine:
        # Require actual use of low-speed grace on the nominal path, even on add.
        speeds=abs(vel[n[:,0],cols])
        score+=500*np.maximum(0,speeds.max(axis=1)-1.42)+.35*abs(preloc.imag).max(axis=1)
    return score

def seeds(rng,size,tag):
    p=rng.uniform(-180,180,(size,D))
    p[:,0]=rng.integers(6,M+1,size)
    p[:,B]=-rng.uniform(20,50,size)
    p[:,B+1]=rng.integers(1,4,size)
    p[:,B+2]=rng.integers(0,Q+1,size)
    p[:,B+3:R]=rng.uniform(-40,45,(size,Q))
    p[:,R:]=1.
    for i in range(size):
        j=i%8
        if j==0:
            p[i,0]=17
            p[i,1:18]=OLD
            p[i,B]=-35 if i==0 else -45
        elif j==1: p[i,1:B]=rng.uniform(40,120)
        elif j==2: p[i,1:B]=np.linspace(120,5,M)
        elif j==3: p[i,1:B]=90+np.arange(M)*2.6
        elif j==4: p[i,1:B]=rng.choice([90,110,130,180],M)
        elif j==5: p[i,1:B]=np.r_[np.full(4,180),np.full(M-4,90)]
        elif j==6:
            p[i,1:B]=np.linspace(90,12,M)+rng.normal(0,10,M)
    return p

def search(tag,seed,size,generations,fit=None):
    rng=np.random.default_rng(seed)
    sc=scenarios(tag,fit)
    p=seeds(rng,size,tag)
    limit={"short":56,"grace":38,"grace_fast":38,"free":180,"instant":180}.get(tag,45)
    if tag=="grace_fast":
        for i in range(size//2):
            p[i,0]=9+i%4
            p[i,1:B]=rng.uniform(90,140)
            p[i,1:4]=rng.uniform(20,100)
            p[i,7:13]=rng.uniform(115,160)
            p[i,B]=-38
    if tag in ("free","instant"):
        p[:size//2,0]=rng.integers(0,6,size//2)
        p[:size//2,B]=rng.uniform(-180,180,size//2)
        p[0,[0,B,B+1,B+2]]=[0,-70,2,0]
    lo=np.full(D,-180.); hi=-lo
    lo[[0,B,B+1,B+2]]=[0,-limit,1,0]
    hi[[0,B,B+1,B+2]]=[M,limit,3,Q]
    lo[R:]=0
    hi[R:]=1
    lo[R+M]=.25
    if tag=="instant":
        # Explicit first-report jump with a dead-zone margin: .36**1.2 > .26.
        hi[0]=0
        lo[R+M]=.36
    p=np.clip(p,lo,hi)
    stages=[]
    for variable in (False,True):
        if variable:
            # Preserve the incumbent. Add neutral and half-stick seeds independently of DE.
            p[:]=p[np.argsort(cost(p,sc,tag))]
            p[size//2:,R:]=rng.choice([0,.5,1],(size-size//2,D-R),p=[.1,.25,.65])
            p[size//2:,R+M]=rng.uniform(lo[R+M],1,size-size//2)
        score=cost(p,sc,tag)
        for g in range(generations):
            elite=p[score.argmin()]
            a,b,c=[p[rng.permutation(size)] for _ in range(3)]
            diff=(b-c)*rng.uniform(.3,.85,(size,1))
            trial=np.where(rng.random((size,1))<.78,elite,a)+diff
            crossover=rng.uniform(.08,.85,(size,1))
            trial=np.where(rng.random(p.shape)<crossover,trial,p)
            # Local, single-coordinate refinement fights convergence at the radius bounds.
            k=size//4
            trial[:k]=elite
            dims=rng.integers(0,D if variable else R,k)
            trial[np.arange(k),dims]+=rng.normal(size=k)*np.where(dims>=R,.18,
                    np.where(np.isin(dims,[0,B+1,B+2]),1.8,12.))
            if variable and g%3==0:
                trial[-2:,R+M]=rng.uniform(.2,1,(2,))
            trial=np.clip(trial,lo,hi)
            if not variable: trial[:,R:]=1.
            new=cost(trial,sc,tag)
            pick=new<score
            p[pick],score[pick]=trial[pick],new[pick]
        stages.append((float(score.min()),decode(p[score.argmin()])))
    return stages

def baseline():
    # Exhaustive fixed-angle grid (1 degree x 1 frame) or perpendicular open loop at GP0.
    result={}
    for tag in ("fixed","fixed56","perpendicular"):
        pools=[]
        for n in range(2,M+1):
            for deg in range(-180,181) if tag.startswith("fixed") else [90]:
                x=np.zeros(D)
                x[0]=n
                x[1:B]=deg if tag.startswith("fixed") else 90+np.arange(M)*np.rad2deg(np.arctan(.1/2.016))
                x[B:B+2]=[-56 if tag=="fixed56" else -45,2]
                x[R:]=1.
                pools.append(x)
        p=np.array(pools)
        scores=np.concatenate([cost(x,scenarios("common"),tag) for x in np.array_split(p,1+len(p)//150)])
        result[tag]=decode(p[scores.argmin()])
    return result

def experiments():
    ex={}
    for age in range(8,13):
        n=5+age
        ex["probe"+str(age)]=pattern([0]*n,180,radius=[0]*n)
    ex["ref_a"]=pattern([100]*6+[115]*2,63)
    ex["ref_b"]=pattern([70]*6+[115]*4,-40)
    ex["ref_c"]=pattern([40]*4+[150]*12,-28)
    ex["refresh"]=pattern([0]*22,180,radius=[0]*10+[1]*6+[0]*6)
    for a in [120,0,45,55,60,65,70,75,90]:
        ex["angle"+str(a)]=pattern([],-a)
    for n in (10,22):
        ex['neutral'+str(n)]=pattern([0]*n,180,radius=[0]*n)
    for name in ['ref_a','ref_b','ref_c']+[f'probe{k}' for k in range(8,13)]:
        ex[name+'_mirror']=dict(ex[name],angles=[-x for x in ex[name]['angles']])
    return ex

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--size',type=int,default=48)
    parser.add_argument('--generations',type=int,default=60)
    parser.add_argument('--seeds',type=int,nargs='+',default=[154,511])
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--fit',type=Path)
    parser.add_argument('--out',type=Path,help='Write a fresh candidate set and search.csv to a separate output directory')
    args=parser.parse_args()
    fit=None
    if args.fit:
        fit=json.loads(args.fit.read_text())
        if not all(0<=fit[k]<=limit for k,limit in zip(['follow','acc','dec','drag'],[1,.5,.5,.2])):
            parser.error("Invalid fit parameters")
        if not args.out:
            parser.error("Use --out DIR to keep measured candidates separate")
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
    tags=['common','short','free','instant','grace','grace_fast','low','mid']+['gp'+str(g) for g in GEAR]
    work=[(t,s,args.size,args.generations,fit) for t in tags for s in args.seeds]
    if args.jobs>1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            results=pool.starmap(search,work)
    else: results=[search(*w) for w in work]
    with ((args.out or ROOT)/'search.csv').open('w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['tag','seed','stage','cost','b_frame','angle','hold','release','pattern'])
        for (t,s,_,_,_),stages in zip(work,results):
            for stage,(score,p) in zip(['full','radius'],stages):
                out.writerow([t,s,stage,round(score,5),p['jump']+1,p['angles'][p['jump']],p['hold'],
                              len(p['angles']),json.dumps(p,separators=(',',':'))])
    patterns={}
    for tag in tags:
        candidates=[a[-1] for w,a in zip(work,results) if w[0]==tag]
        price,p=min(candidates,key=lambda x:x[0])
        patterns[tag]=p
        print(tag,round(price,2),p['jump']+1,p['angles'][p['jump']],p['radii'][p['jump']])
    # Keep the original DE minimum. In a paired post-search sweep (-56 to -59°)
    # one extra degree removed all non-capture losses in the 2,400-case training grid.
    # Preserve the pre-jump motion, and avoid a larger launch-angle penalty.
    nominal=patterns['short']
    refined=dict(nominal,angles=list(nominal['angles']))
    for i in range(nominal['jump'],nominal['jump']+nominal['hold']):
        refined['angles'][i]+=float(np.sign(refined['angles'][i]))
    # Three frames at the jump angle to tolerate a missed report. Use one more degree,
    # then fit launch tilt for the GP0 tracking model, conditional on a successful roll.
    j=refined['jump']
    beta=refined['angles'][j]
    candidates=[pattern(refined['angles'][:j],beta+np.sign(beta),3,radius=refined['radii'][:j],br=i/1000)
                for i in range(350,501)]
    def residual(p):
        y=simulate(p)['land_y']
        return abs(y) if y is not None else float('inf')
    long_hold=min(candidates,key=residual)
    base=baseline()
    ordered={'common':patterns.pop('common'), **base, 'previous':pattern(OLD,-35),
             'short':refined,'short3':long_hold,'short56':patterns.pop('short'),'free':patterns.pop('free'),'instant':patterns.pop('instant'),'snap':pattern([],-70,2,br=.25),
             'grace':patterns.pop('grace'),**experiments(),**patterns}
    for key in ("short","short3","common","free","instant"):
        ordered[key+'_mirror']=dict(ordered[key],angles=[-a for a in ordered[key]["angles"]])
    from narrow import WAIT_ANGLES, optimize as optimize_line
    ordered['line'] = optimize_line(ordered, args.out or ROOT)
    from brake import WAIT, optimize as optimize_brake
    ordered['brake'] = optimize_brake(ordered['perpendicular'], args.out or ROOT)
    from hardbrake import optimize as optimize_hardbrake
    ordered['hardbrake'], hard_wait = optimize_hardbrake(args.out or ROOT)
    destination=args.out/'roll_patterns.json' if args.out else PATTERNS
    print('Final short and short3:',refined,long_hold)
    destination.write_text(json.dumps(dict(version=1,fps=60,patterns=ordered,wait_angles=dict(WAIT_ANGLES,brake=WAIT,hardbrake=hard_wait)),indent=2)+'\n')

if __name__=='__main__':
    main()
