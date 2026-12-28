"""Check each pre-B wait length against all five direction hypotheses."""
from itertools import product
import json
import numpy as np
from physics import PATTERNS, GEAR, REFS, binary, history, judge, polar
from evaluate import save

STARTS = ('max', '1.80', '1.60', '1.45')


def rows(doc):
    # Each wait length describes an idealized number of game reads. PBM uses
    # elapsed time, and the release report does not have to land on a boundary.
    for tag, angle in doc['wait_angles'].items():
        p = doc['patterns'][tag]
        u, j = binary(p), p['jump']
        cases = [(cap, cap if label == 'max' else float(label), mode)
                 for cap, label, mode in product(GEAR.values(), STARTS, (0, 1))]
        cap, start, mode = np.array(cases).T
        inputs = np.r_[u[:j], np.repeat(polar(angle), 10)]
        vs = history(start + 0j, inputs, cap, mode)
        for wait in range(11):
            v = vs[:j+wait+1]
            # Conservative 9F bound also covers a 10F exclusive interpretation.
            checks = [judge(v, u[j], grace=9, angle=a).reshape(len(REFS), len(GEAR), len(STARTS), 2)
                      for a in (60, 65)]
            yield [tag, angle, wait, checks[0].sum(), checks[1].sum(),
                   checks[0][REFS.index('last'), :, 0, :].sum(), abs(v[-1]).min(),
                   v[j+1:, 1].imag.sum()]


if __name__ == '__main__':
    save('wait_check.csv',
         'pattern angle wait_F ok60_of320 ok65_of320 last60_at_max_of16 min_speed gp0_follow_max_extra_y',
         rows(json.loads(PATTERNS.read_text())))
