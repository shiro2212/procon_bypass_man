"""Measure one magenta dot with four white diagonal ticks. Diagnostics only.

Coordinates use the 1080p image's pixel indices. This is the visible marker,
not a hit prediction. Other colors or ring-only indicators are not supported.
"""
import cv2 as cv
import numpy as np


# Probe each diagonal on both sides of the dot. Neighboring white rings
# may touch a tick. Verify its narrow shape and a common radial position.
_SX = np.array([-1,1,-1,1])[:,None,None]
_SY = np.array([-1,-1,1,1])[:,None,None]
_R = np.arange(1,47)[None,:,None]
_SIDE = np.array([-5,-2,-1,0,1,2,5])[None,None,:]


def _ticks(white, x, y):
    values = white[y+_SY*_R,x+_SX*(_R+_SIDE)]
    ridge = values[:,:,1:-1].any(axis=2)
    if np.any(ridge[:,:5].sum(axis=1)>2):
        return False
    thin = ridge & ~values[:,:,0] & ~values[:,:,-1]
    def sums(signal, length):
        total = np.cumsum(signal,axis=1)
        return total[:,length:]-total[:,:-length]
    # Four short segments (~11px per axis), not a pair of long crossing
    # lines. Test the same 9px window on all four arms at once.
    score = sums(thin,9)[:,6:28]
    support = sums(values[:,:,2:-2].any(axis=2),9)[:,6:28]
    outer = sums(ridge,4)[:,19:41]
    return bool(((score>=6) & (support>=8) & (outer<=3)).all(axis=0).any())


def locate_crop(crop):
    """Inspect a centered 400x400 uint8 BGR crop. Return full (x,y) or None."""
    if not isinstance(crop,np.ndarray) or crop.shape!=(400,400,3) or crop.dtype!=np.uint8:
        raise ValueError("中央400×400のBGRカラー画像が必要です。")
    blue,green,red = cv.split(crop)
    dot = cv.inRange(cv.subtract(cv.min(blue,red),green),129,255)
    dot &= cv.inRange(red,165,255)
    _,_,stats,centers = cv.connectedComponentsWithStats(dot)
    white = None
    found = None
    for (_,_,w,h,n),(x,y) in zip(stats[1:],centers[1:]):
        if not (2<=w<=7 and 2<=h<=7 and 4<=n<=32 and 52<=x<348 and 52<=y<348):
            continue
        if white is None:
            white = cv.inRange(crop,(173,173,173),(255,255,255))>0
        if _ticks(white,round(x),round(y)):
            if found is not None:
                return None
            found = float(x+760),float(y+340)
    return found


def locate(bgr):
    """Inspect a 1920x1080 uint8 BGR frame. Search only the centered crop."""
    if not isinstance(bgr,np.ndarray) or bgr.shape!=(1080,1920,3) or bgr.dtype!=np.uint8:
        raise ValueError("1920×1080のBGRカラー画像が必要です。")
    return locate_crop(bgr[340:740,760:1160])
