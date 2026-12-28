"""Contrast stopping distance with activation conditions, using the shipped JSON."""
from itertools import product
import numpy as np
from evaluate import criteria, save, speed, stress
from physics import GEAR, read_patterns, simulate

TAGS = ('perpendicular', 'brake', 'line', 'short3')
STARTS = ('max', '1.80', '1.60', '1.45', '1.30', '1.10')


def comparison():
    pats = read_patterns()
    for tag, label in product(TAGS, STARTS):
        grid = np.sum([criteria(tag, gp, label)[6:14] for gp in GEAR], axis=0)
        p = pats[tag]
        for mode in (1, 0):
            d = simulate(p, start=speed(label, GEAR[0]), follow=mode)
            vx = d['velocities'][p['jump']].real
            yield [tag,label,mode,p['jump'],d['pre_x'],d['pre_y'],vx,d['speed'],
                   d['age'] if d['age'] < 100000 else None,
                   d['gaps'][1] if d['age'] < 100000 else None,int(d['success']),*grid]


if __name__=='__main__':
    save('brake_check.csv',
         'pattern start gp0_follow prep_F pre_x pre_y vx pre_speed age last_gap last_ok '
         'ok_of80 pm1_of240 pm2_of400 current_of80 last_of80 peak_of80 mean_of80 same_of80',
         comparison())
    save('brake_stress.csv',
         'method start trials rejected missed_B duplicate gap all current last peak mean same',
         (stress(t,l,4000,653947) for t,l in product(TAGS, STARTS[:4])))
