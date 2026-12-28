"""Simulate the shipped patterns. Run from here with python3 narrow_check.py."""
from itertools import product

from evaluate import P, criteria, save, speed, stress
from physics import GEAR, REFS, simulate

TAGS = ('fixed', 'perpendicular', 'short3', 'line')
STARTS = ('max', '90%', '1.80', '1.60', '1.45', '1.40')


def comparisons():
    # First three counts span all GP levels, both ground models and all references.
    # The remaining columns are a single GP0 tracking scenario for interpretation.
    for tag, label in product(TAGS, STARTS):
        totals = [sum(row) for row in zip(*(criteria(tag, gp, label)[6:9] for gp in GEAR))]
        p = P[tag]
        v = speed(label, GEAR[0])
        scaled = simulate(p, start=v)
        full = simulate(p, start=v, launch=1/p['radii'][p['jump']])
        yield [tag, label, *totals, scaled['b'], len(p['angles']), scaled['speed'],
               scaled['age'] if scaled['age'] < 100000 else None,
               scaled['gaps'][REFS.index('last')] if scaled['age'] < 100000 else None,
               int(scaled['success']),
               scaled['pre_y'], scaled['land_y'], full['land_y'],
               scaled['lateral'], full['lateral'], scaled['x'], full['x'],
               scaled['loss'], full['loss']]


def air_sensitivity():
    # GP0 at full speed. Both hypotheses change only the initial B sample.
    for tag, f, air, frames, law in product(TAGS, (0, 1), (.12, .20, .28),
                                           (18, 22, 26), ('scaled', 'full')):
        p = P[tag]
        launch = 1 if law == 'scaled' else 1/p['radii'][p['jump']]
        d = simulate(p, follow=f, air=air, frames=frames, launch=launch)
        yield [tag, f, air, frames, law, int(d['success']), d['pre_y'], d['land_y'],
               d['lateral'], d['x'], d['loss']]


def main():
    save('line_check.csv',
         'method start ok_of80 ok_pm1_of240 ok_pm2_of400 b_frame release_after_F '
         'gp0_pre_speed age gap_last ok_last pre_y land_y_scaled land_y_full '
         'max_abs_y_scaled max_abs_y_full x60_scaled x60_full loss60_scaled loss60_full',
         comparisons())
    save('line_air.csv', 'method follow air_acc duration launch_law ok pre_y land_y max_abs_y x60 loss60',
         air_sensitivity())
    save('line_stress.csv',
         'method start trials rejected missed_B duplicate gap all current last peak mean same',
         (stress(t, label, 4000, 831764) for t, label in product(TAGS, ('max', '1.80', '1.45'))))


if __name__ == '__main__':
    main()
