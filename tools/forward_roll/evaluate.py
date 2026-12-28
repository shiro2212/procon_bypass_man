"""Regenerate the comparison tables from the actual rounded JSON used on Pi."""
import csv
from itertools import product
from physics import (np, GEAR, ROOT, REFS, read_patterns, polar, delta, pattern, packets,
                     shift, history, move, judge, simulate)
from reproduce import reproduce

P = read_patterns()
NAMES = ['legacy','previous','fixed','fixed56','ideal90','perpendicular','common','short','short3','short56','free','instant',
         'grace','grace_fast','gear','auto','auto_reject']
LEGACY=pattern([90]*11,-30)
STARTS = ['max','90%','1.60','1.45','1.40']

def speed(label,cap):
    return cap if label=='max' else .9*cap if label=='90%' else float(label)

def choose(tag,gp,v,est_error=0):
    if tag in ('auto','auto_reject'):
        s=min(GEAR[gp],v+est_error)
        # Only --reject applies the estimated-speed gate. These cases
        # assume straight, full physical input with no conflicting buttons.
        if tag=='auto_reject' and s<1.45: return None
        tag='low' if s<1.70 else 'mid' if s<.94*GEAR[gp] else 'gear'
    if tag=='legacy': return LEGACY
    if tag=='ideal90': return P['perpendicular']
    return P['gp'+str(gp) if tag=='gear' else tag]

def save(name,head,rows):
    with (ROOT/name).open('w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(head.split())
        for row in rows:
            out.writerow([round(float(v),5) if isinstance(v,(float,np.floating)) else v for v in row])

def criteria(tag,gp,label):
    cap=GEAR[gp]
    v=speed(label,cap)
    p=choose(tag,gp,v)
    if not p:return [tag,gp,label,None,None,None,0,0,0]+[0]*5+[None]*8
    ok=[]
    for offset in range(-2,3):
        pre,tail=shift(p,offset)
        f=np.arange(2)
        if tag=='ideal90':
            vel=[np.full(2,v+0j)]
            for _ in pre:
                vel.append(move(vel[-1],1j*vel[-1]/abs(vel[-1]),cap,f))
            vs=np.array(vel)
        else:
            vs=history(v+0j,pre,cap,f)
        d=judge(vs,tail[0])
        ok.append(d)
    ok=np.stack(ok)
    details=simulate(p,cap=cap,start=v,ideal90=tag=='ideal90')
    return [tag,gp,label,p['jump']+1,len(p['angles'])-int(tag=='legacy'),p['angles'][p['jump']],
            int(ok[2].sum()),int(ok[1:4].sum()),int(ok.sum()),*ok.sum(axis=(0,2)),
            *[details[k] for k in ['speed','age','pre_x','lateral','land_y','land_v','x','loss']]]

def stress(tag,label,count=1200,seed=20261228):
    """Paired stress trials. Each trial checks all 5 timers/directions x 3 motion models."""
    rng=np.random.default_rng(seed)
    gs=np.resize(list(GEAR),count)
    cap=np.array([GEAR[g] for g in gs])
    requested=np.array([speed(label,c) for c in cap])
    start=np.clip(requested+rng.uniform(-.06,.06,count),0,cap)
    error=rng.uniform(-.12,.12,count)
    drift=rng.uniform(-4,4,count)
    acc=rng.uniform(.09,.11,count)
    dec=rng.uniform(.085,.115,count)
    dead=rng.uniform(.12,.26,count)
    angle=rng.uniform(60,63,count)
    threshold=rng.uniform(1.43,1.47,count)
    grace=rng.choice([9,10],size=count)
    window=rng.choice([9,10],size=count)
    cycle=rng.choice([4.,8.,12.,16.,20.],size=count)
    intervals=cycle[:,None]*rng.uniform(.75,1.25,(count,160))
    skip=rng.random(intervals.shape)<.02
    intervals*=1+skip
    phases=rng.uniform(0,1000/60,count)
    noise=rng.uniform(-1.,1.,(count,60))
    exponent=rng.uniform(.8,1.2,count)
    streams=[]; missed=rejected=dupes=holes=0
    for i,g in enumerate(gs):
        p=choose(tag,g,start[i],error[i])
        if p is None:
            rejected+=1
            continue
        times=np.r_[0,intervals[i].cumsum()]
        # Stop playback at the first stall instead of fabricating a late command.
        stall=np.flatnonzero(np.diff(times)>50)
        if len(stall): times=times[:stall[0]+1]
        pre,tail=packets(p,times,phases[i],legacy=tag=='legacy')
        if tail is None:
            missed+=1
            continue
        if tag!='legacy':
            reads=phases[i]+np.arange(len(pre)+1)*1000/60
            ix=np.floor(times[np.searchsorted(times,reads+1e-10,side="right")-1]*.06+1e-10)
            dupes+=int((np.diff(ix)==0).any())
            holes+=int((np.diff(ix)>1).any())
        streams.append((i,np.r_[pre,tail[0]]))
    rows=np.array([i for i,u in streams],int)
    checks=np.zeros((5,3,count),bool)
    if len(rows):
        n=np.array([len(u)-1 for i,u in streams])
        full=np.zeros((n.max()+1,len(rows)),complex)
        for col,(i,u) in enumerate(streams):
            full[:len(u),col]=polar(np.angle(u,deg=True)+drift[i]+noise[i,:len(u)],abs(u)**exponent[i])
        model=np.array([0.,1.,.5])[:,None]
        drag=np.array([0.,0.,.003])[:,None]
        vs=history(start[rows]+0j,full[:-1,None,:],cap[rows],model,acc[rows],drag,dead[rows],dec[rows])
        ix=np.maximum(0,n+np.arange(-10,1)[:,None])
        view=vs[ix,:,np.arange(len(rows))].transpose(0,2,1)
        b=full[n,np.arange(len(rows))]
        checks[:,:,rows]=judge(view,b,grace[rows],window[rows],threshold[rows],angle[rows],
                               dead=dead[rows],samples=n)
    return [tag,label,count,rejected,missed,dupes,holes,int(checks.all(axis=(0,1)).sum()),
            *(checks.all(axis=1).sum(axis=1).tolist())]

def air_rows():
    for tag,mode,gp,air,duration,law in product(['previous','fixed','common','short','short3','short56','free','instant','gear'],
                                             [0,1],GEAR,[.12,.20,.28],[18,22,26],['scaled','full']):
        p=choose(tag,gp,GEAR[gp])
        launch=1 if law=='scaled' else 1/p['radii'][p['jump']]
        d=simulate(p,cap=GEAR[gp],follow=mode,air=air,frames=duration,launch=launch)
        yield [tag,mode,gp,air,duration,law,int(d['success']),d['lateral'],d['land_y'],d['land_v'],d['loss']]

def probe_cases():
    for name in ['probe8','probe9','probe10','probe11','probe12','refresh','ref_a','ref_b','ref_c','grace','grace_fast']:
        for f,g,refresh in product([0,1],[9,10],[True,False] if name=='refresh' else [True]):
            v=1.6 if name.startswith("grace") else 2.016
            pre,tail=shift(P[name],0)
            vs=history(v+0j,pre,2.016,f)
            d=judge(vs,tail[0],grace=g,window=10,refresh=refresh,return_details=True)
            yield [name,v,f,g,int(refresh),d['age'],abs(vs[-1]),*d['ok'].astype(int),*d['gap']]

def legacy_rates():
    for tag,ms in product(['legacy','short','short3','common','free','instant'],[4,8,12,16,1000/60,20]):
        seen=success=0
        slots=[]
        for phase in np.arange(120)/120*1000/60:
            pre,tail=packets(choose(tag,0,2.016),np.arange(0,600,ms),phase,legacy=tag=='legacy')
            if tail is None: continue
            seen+=1
            slots.append(len(pre)+1)
            vs=history(2.016+0j,pre,2.016,np.arange(2))
            success+=int(judge(vs,tail[0]).all())
        yield [tag,ms,seen,success,min(slots,default=None),max(slots,default=None)]

def sweep():
    p=P['short56']
    for extra in range(4):
        angles=list(p['angles'])
        for k in range(p['jump'],p['jump']+p['hold']):
            angles[k]+=np.sign(angles[k])*extra
        P['tmp']=dict(p,angles=angles)
        res=stress('tmp','max',2400)
        d=simulate(P['tmp'])
        yield [angles[p['jump']],res[2],res[4],res[7],d['land_y'],d['loss']]
    del P['tmp']

def dense():
    caps=np.arange(20160,24001)/10000
    for t in ['previous','fixed56','short56','short','short3','common','instant']:
        checks=[]
        for dt in range(-2,3):
            pre,tail=shift(P[t],dt)
            vs=history(caps+0j,pre,caps,np.arange(2)[:,None])
            detail=judge(vs,tail[0],return_details=True)
            checks.append(detail['ok'].all(axis=(0,1)))
            yield [t,dt,int(checks[-1].sum()),detail['gap'].min(),abs(vs[-1]).min()]
        yield [t,'all',int(np.all(checks,axis=0).sum()),None,None]

if __name__=='__main__':
    save('dense.csv','method offset both_all_of3841 min_gap min_speed',dense())
    save('sweep.csv','degrees trials missed_B all land_y loss60',sweep())
    save('validation.csv','method start trials rejected missed_B duplicate gap all current last peak mean same',
        (stress(t,l,10000,20270131) for t,l in product(['instant','short','short3','fixed56'],['max','1.45'])))
    save('holdout.csv','method start trials rejected missed_B duplicate gap all current last peak mean same',
        (stress(t,l,8000,1142803) for t,l in product(['instant','short','short3','short56','common','previous','fixed56','auto','auto_reject'],['max','1.45'])))
    save('reproduction.csv','follow offset old65_of3841 new60_of3841 min_speed current last peak mean same',reproduce())
    save('comparison.csv','method gp start B_F release_after_F jump_deg ok_of10 ok_pm1_of30 ok_pm2_of50 '
        'current_of10 last_of10 peak_of10 mean_of10 same_of10 pre_speed age pre_x max_abs_y land_y land_v x60 loss60',
        (criteria(*case) for case in product(NAMES,GEAR,STARTS)))
    save('stress.csv','method start trials rejected missed_B duplicate gap all current last peak mean same',
        (stress(t,l) for t,l in product(NAMES,STARTS[:4]) if t!='ideal90'))
    save('air.csv','method follow gp air_acc duration launch_law ok max_abs_y land_y land_v loss60',air_rows())
    save('probe.csv','name v0 follow grace refresh age pre_speed current last peak mean same d1 d2 d3 d4 d5',probe_cases())
    save('phase.csv','method cycle_ms B_of120 joint_of120 earliest_B latest_B',legacy_rates())
