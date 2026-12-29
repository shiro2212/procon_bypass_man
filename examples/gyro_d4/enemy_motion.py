"""Optional camera-aware correction for v21 tile forecasts in offline replays."""
from collections import Counter, deque
from dataclasses import replace
from math import dist

import cv2 as cv
import numpy as np

from forecast_check import ForecastCheck, HORIZON


MOTION_COLUMNS = ("id","mode","bg_dx","bg_dy","min_inlier_ratio","residual_std",
                  "v21_x","v21_y","v22_x","v22_y","correction_px")
_RATE = 60.  # normalized velocity in px per 1/60 second
_STEPS = HORIZON*_RATE


def _mask(u,v,x,y,h):
    # The target, score strip, reticle, local avatar and corner HUD cannot
    # vote for camera motion. Keep nearby scenery on both sides of the enemy.
    return ((u>70)&(u<1860)&(v>140)&(v<795)
            & ((np.abs(u-x)>.55*h+15)|(np.abs(v-y)>.65*h+15))
            & ((np.abs(u-960)>70)|(v<470)) & ((np.abs(u-960)>205)|(v<580))
            & ((u<1584)|(v>260)))


def _background(previous,current,x,y,h):
    """Local similarity fit, evaluated at the previous target center."""
    left = min(1280,max(0,round(x)-320))
    top = min(640,max(0,round(y)-220))
    images = [cv.cvtColor(cv.resize(frame[top:top+440,left:left+640],(320,220),
                                   interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
              for frame in (previous,current)]
    v,u = np.ogrid[top:top+440:2,left:left+640:2]
    pts = cv.goodFeaturesToTrack(images[0],200,.004,8,
                                 mask=_mask(u,v,x,y,h).astype(np.uint8),blockSize=3)
    if pts is None or len(pts)<32:
        return None
    opts = dict(winSize=(15,15),maxLevel=2,
                criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,17,.015))
    q,status,err = cv.calcOpticalFlowPyrLK(*images,pts,None,**opts)
    r,reverse,_ = cv.calcOpticalFlowPyrLK(*images[::-1],q,None,**opts)
    old,new,back = (p.reshape(-1,2)*2+np.float32([left+.5,top+.5]) for p in (pts,q,r))
    valid = (status[:,0].astype(bool)&reverse[:,0].astype(bool)&(err[:,0]<13)
             & (np.linalg.norm(back-old,axis=1)<1.2)&_mask(*new.T,x,y,h))
    old,new = old[valid],new[valid]
    if len(old)<32:
        return None
    model,_ = cv.estimateAffinePartial2D(old,new,method=cv.RANSAC,ransacReprojThreshold=1.8,
                                        maxIters=100,confidence=.995,refineIters=4)
    if model is None or not np.isfinite(model).all() or np.linalg.norm(model[:,:2]-np.eye(2))>.06:
        return None
    ok = np.linalg.norm(old@model[:,:2].T+model[:,2]-new,axis=1)<=1.8
    if ok.sum()<max(32,.40*len(old)):
        return None
    # Require the inliers to surround the target. A good fit on just one
    # side can represent a different depth or even a moving foreground.
    if cv.pointPolygonTest(cv.convexHull(old[ok]),(x,y),True)<20:
        return None
    delta = model@np.array([x,y,1.])-[x,y]
    return delta,float(ok.mean())


def _velocity(screen,bg,dt):
    """Four pairs of velocities in px per nominal frame, with PTS weights."""
    recent = np.average(screen[2:],axis=0,weights=dt[2:])
    turn = np.diff(bg,axis=0)
    change = np.diff(screen,axis=0)
    if np.linalg.norm(bg[-1])>8:
        # During a fast pan, a sharp turn makes the two-step mean lag.
        # Trust the newest interval only on axes that turned together.
        jump = (np.abs(turn[-1])>2.5)&(turn[-1]*change[-1]>0)
        if jump.any():
            return "fast",np.where(jump,screen[-1],recent)
        return "steady",recent

    abrupt = (np.abs(turn[-2:])>=2.5)&(np.abs(change[-2:])>=2.5)
    if np.any(abrupt&(turn[-2:]*change[-2:]>0)):
        # Do not project a single discontinuous slow-pan step for 100 ms.
        return "brake",.4*np.average(screen,axis=0,weights=dt)

    # Extend a sustained camera trend for at most half the horizon. A turn
    # confined to one axis must not inject acceleration into the other one.
    older = np.average(screen[:2],axis=0,weights=dt[:2])
    direction = np.sign(screen[-1]-screen[0])
    stable = (np.all(direction*change>.1,axis=0) & np.all(direction*turn>.05,axis=0)
              & (np.abs(older)>=1) & (np.abs(screen[-1])>=.5))
    if not stable.any():
        return "steady",recent
    spacing = dt.sum()-.5*(dt[0]+dt[-1])
    lead = np.minimum(3.,np.abs(screen[-1]-screen[0])*.5*_STEPS/spacing)
    # Do not predict a reversal unless the scenery already moved that way.
    braking = (recent*direction<0)&(bg[-1]*direction<=0)
    lead = np.where(braking,np.minimum(lead,np.abs(recent)),lead)
    result = recent+np.where(stable,direction*lead,0.)
    if np.linalg.norm(result)<.5:
        return "hold",np.zeros(2)
    return "trend",result


def _refine(row,path,history):
    """Fall back to the exact v21 value whenever evidence is inconclusive."""
    original = row.prediction
    missing = ("missing",original,(None,None,None,None))
    if len(path)<5 or len(history)!=5:
        return missing
    samples = np.array(list(path)[-5:])
    if not np.array_equal(samples[:,0],[t for t,_ in history]):
        return missing
    dt = np.diff(samples[:,0])
    if not np.all((dt>=.009)&(dt<=.026)):
        return missing
    dt *= _RATE
    screen = np.diff(samples[:,1:],axis=0)/dt[:,None]
    shifts,ratios = [],[]
    frames = [im for _,im in history]
    for old,new,(_,x,y) in zip(frames,frames[1:],samples):
        try:
            motion = _background(old,new,float(x),float(y),row.box[3]-row.box[1])
        except cv.error:
            return missing
        if motion is None:
            return missing
        shifts.append(motion[0])
        ratios.append(motion[1])
    bg = np.asarray(shifts)/dt[:,None]
    # A smooth relative velocity is independent evidence that the apparent
    # accelerations are shared. Reject jitter, occlusion and depth conflicts.
    spread = float(np.std(screen-bg,axis=0).max())
    detail = (*bg[-1],min(ratios),spread)
    if not np.isfinite(bg).all() or not spread<1.:
        return "unstable",original,detail
    mode,v = _velocity(screen,bg,dt)
    if mode=="steady":
        return mode,original,detail
    point = np.asarray(row.center)+v*_STEPS
    correction = point-original
    length = np.linalg.norm(correction)
    if length>18:
        if mode=="hold":
            mode = "brake"
        point = np.asarray(original)+correction*(18/length)
    x,y = map(float,point)
    if not (0<=x<1920 and 120<=y<830 and dist((x,y),row.center)<=1920*HORIZON):
        return "bounds",original,detail
    return mode,(x,y),detail


class GridMotion:
    """Read v21 optical histories without mutating its IDs, checks or rows."""
    def __init__(self):
        self.history = deque(maxlen=5)
        self.checks = {}
        self.last = None
        self.modes = Counter()
        self.changed = 0

    def summary(self):
        return dict(forecasts=sum(self.modes.values()),adjusted=self.changed,modes=dict(self.modes))

    def update(self,index,t,previous,image,rows,follower,*,duplicate=False):
        if (self.last is None or previous is None or duplicate or index!=self.last[0]+1
                or not .009<=t-self.last[1]<=.026):
            self.history.clear()
            self.checks.clear()
        self.last = index,t
        if duplicate:
            return rows,[]
        self.history.append((t,image))
        if not follower.runs:
            self.checks.clear()
            return rows,[]
        paths = {r.identity:r.path for r in follower.runs}
        self.checks = {key:self.checks.get(key) or ForecastCheck() for key in paths}
        result,audit = [],[]
        for row in rows:
            if row.grid_followed and not row.gap and row.prediction is not None:
                mode,point,detail = _refine(row,paths.get(row.id,()),self.history)
                self.modes[mode] += 1
                delta = dist(point,row.prediction)
                audit.append((row.id,mode,*detail,*row.prediction,*point,delta))
                if delta:
                    self.changed += 1
                    row = replace(row,prediction=point,
                                  caution=row.caution or mode in ("brake","hold","fast"))
            # The v21 check still sees the original forecast. Also compare
            # earlier corrected positions when they become due on this ID.
            if row.grid_followed and row.id in self.checks:
                if self.checks[row.id].update(t,row.center,row.prediction):
                    row = replace(row,caution=True)
            result.append(row)
        return result,audit
