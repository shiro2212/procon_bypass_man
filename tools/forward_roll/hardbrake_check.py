"""Compare the exact shipping inputs. The offline search is not required."""
import json
from itertools import product
import numpy as np
from evaluate import criteria, save, speed, stress
from physics import GEAR, PATTERNS, binary, history, judge, polar, simulate

TAGS = ('hardbrake','brake','perpendicular')
STARTS = ('max','1.80','1.45','1.20','1.10','1.00','0.95','0.90','0.80')


def compare(doc):
    for tag,label in product(TAGS,STARTS):
        p=doc['patterns'][tag]
        n=p['jump']
        start=speed(label,GEAR[0])
        tally=np.sum([criteria(tag,gp,label)[6:14] for gp in GEAR],axis=0)
        for model in (1,0):
            d=simulate(p,start=start,follow=model)
            v=np.array(d['velocities'][:n+1])
            q=np.flatnonzero(abs(v)>=1.45-1e-10)
            yield [tag,label,model,n,d['pre_x'],d['pre_y'],v[-1].real,d['speed'],
                   abs(v).max(),q[0] if q.size else None,q[-1] if q.size else None,
                   int(d['success']),d['land_y'],*tally]


def holds(doc):
    for tag in TAGS:
        p=doc['patterns'][tag]
        n=p['jump']
        u=binary(p)
        start=np.array([speed(label,GEAR[0]) for label in STARTS])
        angle=doc['wait_angles'][tag]
        vs=history(start+0j,np.r_[u[:n],np.full(10,polar(angle))],GEAR[0],1)
        for w in range(11):
            v=vs[:n+w+1]
            check=judge(v,u[n],grace=9,return_details=True)
            z=v[1:].sum(axis=0)
            for i,label in enumerate(STARTS):
                a=check['age'][i]
                yield [tag,label,w,z[i].real,z[i].imag,v[-1,i].real,abs(v[-1,i]),
                       a if a<100000 else None,*check['ok'][:,i].astype(int)]


if __name__=='__main__':
    data=json.loads(PATTERNS.read_text())
    save('hardbrake_check.csv',
         'pattern start gp0_follow prep_F pre_x pre_y vx pre_speed peak first_F last_F last_ok '
         'hypothetical_landing_y ok_of80 pm1_of240 pm2_of400 current_of80 last_of80 peak_of80 mean_of80 same_of80',
         compare(data))
    save('hardbrake_hold.csv',
         'pattern start extra_F pre_x pre_y vx pre_speed age current last peak mean same', holds(data))
    save('hardbrake_stress.csv',
         'method start trials rejected missed_B duplicate gap all current last peak mean same',
         (stress(t,l,4000,653947) for t,l in product(TAGS, ('max','1.45','1.10','1.00','0.90'))))
