"""Local background flow for two consecutive 1080p frames."""
from collections import namedtuple
from contextvars import ContextVar
from functools import lru_cache
from math import isfinite
from numbers import Real

import cv2 as cv
import numpy as np


# Only the opt-in recording comparison sets this in the calling thread.
parallel_motion = ContextVar("parallel_motion",default=False)


def _background(u, v, wall):
    # Protect the central avatar, reticle, score bar and corner HUD.
    top = (v>=146)
    if wall:
        # The upper wall has usable features away from the corner HUD.
        # Points above the target alone can never support the estimate.
        top = top | (v>=40) & (u>=90) & (u<1470)
    return ((u>=60) & (u<1860) & top & (v<969)
            & ((np.abs(u-960)>215) | (v<594))
            & ((np.abs(u-960)>80) | (v<367))
            & ((u<1584) | (v>260)) & ((u<1512) | (v<726))
            & ((u>242) | (v<753)))


def _outside(u,v,x,y,h):
    return (np.abs(u-x)>.47*h+36) | (np.abs(v-y)>.60*h+36)


def _usable(u, v, x, y, h, wall=False):
    return _background(u,v,wall) & _outside(u,v,x,y,h)


@lru_cache(maxsize=8)
def _grid(left,top,wall):
    # Four sampling phases for each HUD mask, no image data.
    v,u = np.ogrid[top:1080:2,left:1920:2]
    return _background(u,v,wall)


_Prepared = namedtuple("_Prepared", "frame position data")


def prepare(prev, x, y, h, *, precompute=False):
    """Prepare just the previous frame while waiting for its successor.

    This is a one-pair snapshot. The source pixels must remain unchanged.
    A failed OpenCV operation remains a missing measurement for that pair.
    """
    position = tuple(map(float,(x,y,h)))
    try:
        data = _features(prev,*position)
        if precompute and data is not None:
            # No information from the current frame is needed to transform
            # the previous feature coordinates or to test their HUD mask.
            _,left,top,_,_,_,pts = data
            offset = np.float32([left+.5,top+.5])
            old = pts.reshape(-1,2)*2+offset
            data += (offset,old,_usable(*old.T,*position))
    except cv.error:
        data = None
    return _Prepared(prev,position,data)


def _features(prev, x, y, h):
    wall = y<=340 and h<=130
    left = max(0,min(960,round(x)-480))
    top = max(0,min(360,round(y)-360))
    roi = np.s_[top:top+720,left:left+960]
    patch = cv.resize(prev[roi],(480,360),interpolation=cv.INTER_AREA)
    a = cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
    yy,xx = np.ogrid[top:top+720:2,left:left+960:2]
    grid = _grid(left%2,top%2,wall)
    mask = grid[top//2:top//2+360,left//2:left//2+480] & _outside(xx,yy,x,y,h)
    pts = cv.goodFeaturesToTrack(a,200 if wall else 160,.002,12,mask=mask.astype(np.uint8),blockSize=5)
    if pts is None or len(pts)<12:
        return None
    return wall,left,top,roi,patch,a,pts


def _flow(curr, x, y, h, data):
    if data is None:
        return None
    wall,left,top,roi,patch,a,pts = data[:7]
    next_patch = cv.resize(curr[roi],(480,360),interpolation=cv.INTER_AREA)
    b = cv.cvtColor(next_patch,cv.COLOR_BGR2GRAY)
    opts = dict(winSize=(15,15),maxLevel=3,
                criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,18,.012))
    q,status,err = cv.calcOpticalFlowPyrLK(a,b,pts,None,**opts)
    fast = parallel_motion.get()
    if fast:
        # Reverse photometric error is never used. Request the minimum
        # eigenvalue already computed by LK instead of a second patch scan.
        # Out-of-image returns still fail the 1.2px round-trip check below.
        opts["flags"] = cv.OPTFLOW_LK_GET_MIN_EIGENVALS
    p,reverse,_ = cv.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    if len(data)==7:
        old,new,back = (v.reshape(-1,2)*2+np.float32([left+.5,top+.5]) for v in (pts,q,p))
        source_mask = None
    else:
        offset,old,source_mask = data[7:]
        new,back = q.reshape(-1,2)*2+offset,p.reshape(-1,2)*2+offset
    visible = _usable(*new.T,x,y,h,wall)
    ok = (status[:,0].astype(bool) & reverse[:,0].astype(bool) & (err[:,0]<10)
          & (np.linalg.norm(back-old,axis=1)<1.2) & visible)
    if ok.sum()<max(12,.32*len(pts)):
        return None
    # The same forward/backward tracks supply both hypotheses.
    if source_mask is None:
        source_mask = _usable(*old.T,x,y,h)
    primary = ok & source_mask
    if fast:
        # With identical masks the destination was already checked.
        # The only extra condition on the general mask for wall features
        # is its stricter top boundary. Never omit the subpixel old check.
        if wall:
            primary &= new[:,1]>=146
    else:
        primary &= _usable(*new.T,x,y,h)
    if primary.sum()>=max(12,.32*len(pts)):
        result = _fit(old[primary],new[primary],x,y)
        if result is not None:
            return result
    if wall:
        # Small targets high in this range can sit on a rail. A foreground
        # box and the floor then move differently from the dark, low-chroma
        # back wall. Gate by appearance before fitting, never by target speed.
        points = pts.reshape(-1,2).astype(int)
        colors = cv.blur(patch,(5,5))[points[:,1],points[:,0]]
        hsv = cv.cvtColor(colors[:,None],cv.COLOR_BGR2HSV)[:,0]
        ok &= ((old[:,1]<y+110) & (abs(old[:,0]-x)<440)
               & (hsv[:,1]<75) & (hsv[:,2]<120))
        return _fit(old[ok],new[ok],x,y,wall=True)
    return None


def _split(points, vectors, center):
    # Two depths can mimic a single zoom or shear across a blank swath.
    # Compare each half's independent center prediction where the features
    # span enough of the image for both local fits to be informative.
    relative = points-center
    fast = parallel_motion.get()
    if fast:
        # Build the same double-precision design once. Keep original order,
        # strict half-plane boundaries, rank and SVD checks in every fit.
        all_design = np.empty((len(relative),3))
        all_design[:,:2] = relative
        all_design[:,2] = 1
    for axis in (0,1):
        estimates = []
        for side in (-1,1):
            use = relative[:,axis]*side > 0
            if fast:
                design = all_design[use]
                local = design[:,:2]
            else:
                local = relative[use]
            if len(local)<8 or np.min(np.ptp(local,axis=0))<100:
                break
            if not fast:
                design = np.column_stack([local,np.ones(len(local))])
            coefs,_,rank,_ = np.linalg.lstsq(design,vectors[use],rcond=None)
            if rank<3 or np.linalg.norm(coefs[:2])>.08:
                break
            estimates.append(coefs[-1])
        if len(estimates)==2 and np.linalg.norm(estimates[0]-estimates[1])>2.5:
            return True
    return False


def _fit(old, new, x, y, *, wall=False):
    # The local affine model allows modest rotation/scale. Never extrapolate
    # to a point outside the support of the agreeing tracks.
    if wall and len(old)<22:
        return None
    model,_ = cv.estimateAffine2D(old,new,method=cv.RANSAC,ransacReprojThreshold=1.8,
                                    maxIters=200,confidence=.995,refineIters=5)
    if model is None or not np.isfinite(model).all():
        return None
    predicted = old@model[:,:2].T + model[:,2]
    errors = np.linalg.norm(predicted-new,axis=1)
    keep = errors<=1.8
    if keep.sum()<max(12,.72*len(old)) or np.median(errors)>.95:
        return None
    points = old[keep]
    hull = cv.convexHull(points)
    if cv.pointPolygonTest(hull,(x,y),False)<0 or cv.contourArea(hull)<18000:
        return None
    if _split(points,new[keep]-points,(x,y)) or np.linalg.norm(model[:,:2]-np.eye(2))>.065:
        return None
    delta = model@np.array([x,y,1.])-[x,y]
    if wall:
        # Refuse high pan rates where wall/rail depth differences matter.
        if (np.max(np.abs(delta))>10 or (points[:,1]>y).sum()<4
                or (points[:,1]<y).sum()<4):
            return None
    if np.linalg.norm(delta)>76:
        return None
    return tuple(map(float,delta))


def displacement(prev, curr, x, y, h, *, prepared=None):
    """Return local background (new minus old) in full pixels, or None.

    A rejected pair is missing data, never a zero-motion observation. The
    caller must check timestamps, cuts and dropped frames independently.
    """
    if any(not isinstance(im,np.ndarray) or im.dtype!=np.uint8 or im.shape!=(1080,1920,3)
           for im in (prev,curr)):
        raise ValueError("1920×1080のBGRカラー画像が2枚必要です。")
    if not (all(isinstance(v,Real) and not isinstance(v,bool) and isfinite(v)
                for v in (x,y,h)) and 0<=x<1920 and 0<=y<1080 and 0<h<=1080):
        raise ValueError("前フレームの位置と高さを確認してください。")
    try:
        x,y,h = map(float,(x,y,h))
        if (prepared is None or prepared.frame is not prev
                or prepared.position!=(x,y,h)):
            prepared = prepare(prev,x,y,h)
        return _flow(curr,x,y,h,prepared.data)
    except cv.error:
        return None
