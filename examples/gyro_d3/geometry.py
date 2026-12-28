"""Compare the detected stripe center with a fit to both flanks at 1080p.

This estimator changes positions only. It does not find extra targets,
change confidence or set any permission to move. Use on front views only.
"""
from dataclasses import replace
from math import isfinite

import cv2 as cv
import numpy as np

# Normalize the approximate height to 100. The usable part of each edge is
# below the fins and above the feet. Fit oblique edges, including a lean.
_Y = np.arange(68,101)
_S = np.linspace(-.36,.36,25)
_X = np.arange(14,136)
_COL = np.rint(_X[:,None,None]+_S[None,:,None]*(_Y-75)).astype(np.intp)
_W = _X[None,:]-_X[:,None]
_SHAPE = (_W>=42) & (_W<=69) & (np.abs(_X[None,:]+_X[:,None]-149)<=55)


def align(image, box):
    """Return a conservative center estimate or the exact input on a poor fit."""
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.shape!=(1080,1920,3):
        raise ValueError("1920×1080のカラー画像が必要です。")
    if not all(isfinite(v) for v in (box.x,box.y,box.h)) or not 60<=box.h<=330:
        raise ValueError("対象の位置・高さを確認してください。")
    x,y = round(box.x),round(box.y)
    r = round(.75*box.h)
    if min(x,1920-x,y,1080-y)<r:
        return box
    patch = cv.resize(image[y-r:y+r,x-r:x+r],(150,150)).astype(np.float32)
    # Clipped color contrast avoids letting one very bright pixel dominate.
    delta = patch[_Y,2:]-patch[_Y,:-2]
    energy = np.minimum(1.,np.sqrt(np.mean(delta**2,axis=2))/45)
    strength = energy[np.arange(len(_Y)),_COL-1].mean(axis=2)
    scores, slopes = [],[]
    for sign in (-1,1):
        curve = strength-.18*np.abs(_S[None,:]-sign*.13)
        ids = np.argmax(curve,axis=1)
        scores.append(curve[np.arange(len(_X)),ids])
        slopes.append(_S[ids])
    left,right = scores[0][:,None],scores[1][None,:]
    taper = slopes[1][None,:]-slopes[0][:,None]
    good = _SHAPE & (left>.20) & (right>.20) & (taper>.02) & (taper<.64)
    if not good.any():
        return box
    pair = (left+right-.009*np.abs(_W-53)-.30*np.abs(taper-.28)
            -.002*np.abs(_X[:,None]+_X[None,:]-149))
    pair[~good] = -np.inf
    i,j = np.unravel_index(np.argmax(pair),pair.shape)
    if pair[i,j]<.84:
        return box
    # Interpolate nearby pairs to reduce pixel-scale switching. Don't
    # average remote edges (e.g. a neighboring object against a wall).
    mid = (_X[:,None]+_X[None,:]+1)*.5
    weight = np.maximum(pair-pair[i,j]+.12,0.) * (np.abs(mid-mid[i,j])<=2.)
    dx = (float(np.average(mid,weights=weight))-75.)*r/75
    # A high stripe bias was observed on the development labels only.
    # Limit height adjustment and blend in the old center for weak edges.
    trust = min(1.,max(0.,(pair[i,j]-.70)/.78))
    px = box.x+trust*(x+dx-box.x)
    py = box.y+trust*min(3.,.016*box.h)
    if not (192<=px<=1728 and 108<=py<=972):
        return box
    return replace(box,x=round(float(px),2),y=round(float(py),2))


def bounded(box, estimate):
    """Return None on a missing/implausible fit. Never authorize a raw fallback."""
    dx,dy = estimate.x-box.x, estimate.y-box.y
    size = float(np.hypot(dx,dy))
    if not 0 < size <= min(.08*box.h,8.):
        return None
    weight = min(1.,4./size)
    return replace(box,x=box.x+dx*weight,y=box.y+dy*weight)
