"""Offline extrapolation in screen pixels. No camera, control or network I/O.

Call on consecutive observations of one identity, including the current frame.
Reinitialize the caller's history on a miss or identity change. Motion here
includes camera motion. These provisional gates target 1080p at about 60 Hz.
"""
from math import hypot, isfinite
from numbers import Real
from statistics import median

WINDOW = 9


def _valid(number, upper):
    return (isinstance(number, Real) and not isinstance(number, bool)
            and 0 <= number <= upper and isfinite(number))


def _window(samples, horizon):
    try:
        if not _valid(horizon, .2) or len(samples) < 5:
            return None
        rows = []
        for t,x,y in list(samples)[-WINDOW:]:
            if not (_valid(t, float('inf')) and _valid(x, 1920) and _valid(y, 1080)
                    and x < 1920 and y < 1080):
                return None
            t = float(t)
            if rows and not .009 <= t-rows[-1][0] <= .026:
                return None
            rows.append((t, float(x), float(y)))
    except (TypeError, ValueError, LookupError, OverflowError):
        return None
    # Center the time axis on the last observation, never the query time.
    return [(t-rows[-1][0],x,y) for t,x,y in rows]


def _inside(x, y):
    return (x,y) if 0 <= x < 1920 and 0 <= y < 1080 else None


def linear(samples, horizon):
    """Least-squares constant velocity, with only input and viewport checks."""
    rows = _window(samples,horizon)
    if not rows:
        return None
    t = sum(r[0] for r in rows)/len(rows)
    energy = sum((r[0]-t)**2 for r in rows)

    def axis(k):
        mean = sum(r[k] for r in rows)/len(rows)
        slope = sum((r[0]-t)*(r[k]-mean) for r in rows)/energy
        return mean+slope*(float(horizon)-t)

    return _inside(axis(1),axis(2))


def estimate(samples, horizon):
    """Predict (x,y) or abstain on evidence of a turn, jump or unstable fit.

    Use medians of long-baseline pair slopes and zero-time intercepts. Skip
    adjacent-pair slopes, which multiply small pixel errors by roughly 60.
    The gates use observed pixels or pixels per 1/60 s, never future data.
    """
    rows = _window(samples,horizon)
    if not rows:
        return None
    gap = max(2, len(rows)//3)
    pairs = [(a,b) for i,a in enumerate(rows) for b in rows[i+gap:]]

    def axis(k):
        v = median((b[k]-a[k])/(b[0]-a[0]) for a,b in pairs)
        return median(r[k]-v*r[0] for r in rows),v

    x,vx = axis(1)
    y,vy = axis(2)
    speed = hypot(vx,vy)
    steps = []
    for a,b in zip(rows,rows[1:]):
        dt = b[0]-a[0]
        u,w = (b[1]-a[1])/(60*dt),(b[2]-a[2])/(60*dt)
        if hypot(u,w)>32 or hypot(u-vx/60,w-vy/60)>max(3.,.65*speed/60):
            return None
        if speed>=30 and u*vx+w*vy < -.75*speed:
            return None
        steps.append((u,w))

    # A reversal near the middle can cancel the fitted velocity entirely.
    first,last = rows[0],rows[-1]
    for _,cx,cy in rows[1:-1]:
        ax,ay = cx-first[1],cy-first[2]
        bx,by = last[1]-cx,last[2]-cy
        if min(hypot(ax,ay),hypot(bx,by))>=1.5 and ax*bx+ay*by<=0:
            return None
    residuals = [hypot(cx-x-vx*t,cy-y-vy*t) for t,cx,cy in rows]
    if max(residuals)>2.5 or residuals[-1]>1.75:
        return None
    # Compare the last two intervals to the earlier motion. Avoid carrying
    # a large velocity through a sudden stop or a new acceleration.
    n = len(steps)//2
    for segment in (steps[:n],steps[-2:]):
        u = sum(a for a,_ in segment)/len(segment)
        w = sum(b for _,b in segment)/len(segment)
        if speed>=45 and hypot(u,w)<.2:
            return None
        if hypot(u-vx/60,w-vy/60)>max(1.25,.55*speed/60):
            return None
    if speed*(-first[0]) <= 2*median(residuals):
        return _inside(median(r[1] for r in rows),median(r[2] for r in rows))
    return _inside(x+vx*float(horizon),y+vy*float(horizon))
