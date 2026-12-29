"""Offline extrapolation in screen pixels. No camera, control or network I/O.

Call on consecutive observations of one identity, including the current frame.
Reinitialize the caller's history on a miss or identity change. Motion here
includes camera motion. These provisional gates target 1080p at about 60 Hz.
"""
from math import exp, hypot, isfinite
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


def damped(samples,horizon):
    """Blend the last two intervals with a five-frame fit. Screen pixels."""
    rows = _window(samples,horizon)
    if not rows:
        return None
    rows = rows[-5:]
    t = sum(r[0] for r in rows)/len(rows)
    energy = sum((r[0]-t)**2 for r in rows)
    # Integrate a decaying velocity. Do not assume that a fast pan will
    # continue at its current speed for the whole prediction horizon.
    lead = .16*(1-exp(-horizon/.16))

    def axis(k):
        slope = sum((r[0]-t)*(r[k]-rows[-1][k]) for r in rows)/energy
        quick = (rows[-1][k]-rows[-3][k])/(-rows[-3][0])
        return rows[-1][k]+.5*(slope+quick)*lead
    return _inside(axis(1),axis(2))


def turning(samples,horizon,*,paired_x=False):
    """Screen model for a rapid pan. Slow axes retain the damped forecast.

    Work in pixels per nominal frame, compensating for actual PTS intervals.
    Blend in the last velocity and a bounded fraction of the acceleration.
    paired_x compares two adjacent pairs of horizontal steps. Vertical
    motion retains the original model, as does the default horizontal axis.
    """
    rows = _window(samples,horizon)
    if not rows:
        return None
    rows = rows[-5:]
    base = damped(samples,horizon)
    if base is None:
        return None
    frames = 60*float(horizon)

    def axis(k):
        v = [(b[k]-a[k])/((b[0]-a[0])*60) for a,b in zip(rows,rows[1:])]
        old = .5*(v[0]+v[1])
        if paired_x and k==1:
            # Longer horizontal pans. Use equal weights within each pair.
            new = .5*(v[2]+v[3])
            spacing,tau = 2.,16.
            amount = min(1.,max(abs(old),abs(new))/3.)
        else:
            new = .75*v[3]+.25*v[2]
            spacing,tau = 2.25,9.6
            amount = max(0.,min(1.,(max(abs(old),abs(new))-2)/5))
        # Nominal distance in frames between weighted interval midpoints.
        accel = max(-8.,min(8.,(new-old)/spacing))
        lead = tau*(1-exp(-frames/tau))
        fast = rows[-1][k]+lead*(new+accel*min(2.5,.25*frames))
        return (1-amount)*base[k-1]+amount*fast
    return _inside(axis(1),axis(2))


def _adaptive(steps,robust):
    """Measured steps in px/s. Require sustained evidence for a new direction."""
    if len(steps)<5 or any(s is None for s in steps[-5:]):
        return None
    latest = steps[-3:]
    x,y = (sum(axis)/3 for axis in zip(*latest))
    if max(hypot(a-x,b-y) for a,b in latest)>120:
        return robust
    earlier = median(s[0] for s in steps[-8:-3] if s is not None)
    if abs(x)<30 and max(abs(s[0]) for s in latest)<78:
        return (0.,0.)
    if abs(x)>60 and all(a*x>30*abs(x) for a,_ in latest):
        if abs(earlier)<45 or earlier*x<0:
            return x,y
        if robust is not None and abs(earlier)>abs(x)+60:
            return x,y
    if robust is None:
        return None
    return .65*robust[0]+.35*x,.65*robust[1]+.35*y


def shelf_forecasts(rows,horizon):
    """Causal relative forecasts. Do not bridge gaps or mix reference frames."""
    if not _valid(horizon,.2):
        return
    recent = []
    last = None
    for row in rows:
        if row.stop or row.center is None:
            return
        if not isfinite(row.pts) or row.pts<0:
            return
        if last is not None and (row.frame!=last.frame+1 or not .009<=row.pts-last.pts<=.026):
            return
        if last is None or not row.shelf or not last.shelf:
            recent.clear()
        last = row
        if (not row.shelf or row.relative is None or
                not all(isfinite(a) for a in row.relative)):
            recent.clear()
            continue
        recent = (recent+[row.relative])[-15:]
        # Derive the robust component solely from the current reference.
        # Its history is valid once every one of its last eight pairs is
        # on the shelf, or from the original seed if there was no gap.
        if len(recent)<8 and row.frame-rows[0].frame!=len(recent):
            continue
        speed = _adaptive(recent,row.velocity)
        # Short and long windows disagree as the target leaves a stop.
        # Distinguish a gradual start from an abrupt burst.
        if len(recent)<6:
            continue
        quick = sum(s[0] for s in recent[-3:])/3
        prior = sum(s[0] for s in recent[-6:-3])/3
        pause = any(abs(sum(v[0] for v in recent[j-3:j]))<108
                    for j in range(3,len(recent)-2))
        sign = 1 if quick>0 else -1
        if pause and 30<=abs(quick)<165 and 12<=sign*prior<100 and abs(quick)+prior*sign>=85:
            steps = [v[0]*sign for v in recent[-3:]]
            if min(steps)>-60 and sum(v>12 for v in steps)>=2 and max(steps)<255:
                ramp = min(45.,max(0.,abs(quick)-sign*prior))
                vx = min(140.,abs(quick)+ramp)
                speed = (sign*vx,sum(s[1] for s in recent[-3:])/3)
        if speed is None:
            continue
        x,y = row.center
        vx,vy = speed
        if abs(vx)>=50:
            x += vx*horizon*(.75 if pause and abs(vx)>165 else 1.)
            y += vy*horizon*.75
        yield row.frame,_inside(x,y)
