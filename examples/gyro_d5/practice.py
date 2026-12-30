"""Visual interlocks for D5. All decisions use unmodified BU113 pixels."""
from contextlib import closing
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path

import cv2 as cv
import numpy as np

from follow import recording
from cover import features
from near_pose import extent, four_bands
from scale_track import band_span


# Only the exact decoded Japanese prompts from the local yellow trial.
# Never learn a new "practice" screen from the current video input.
_LABELS = ("c99134107645520b118aded4e35c7186a7746688070605b18b5f34dca2bec074",
           "59151da17ffb6e88881ad4b0b4160023218469e33d6be68cdf1be8f95e2db60e")


def _labels(image):
    # Exclude the controller button hints, team colors and panel edges.
    return (cv.cvtColor(image[932:978,1728:1848],cv.COLOR_BGR2GRAY),
            cv.cvtColor(image[1004:1052,1684:1804],cv.COLOR_BGR2GRAY))


def _valid(image):
    return (isinstance(image,np.ndarray) and image.shape==(1080,1920,3)
            and image.dtype==np.uint8)


def _stripes(ink,g,top):
    # At the edge of a tilted balloon a stripe may not be enclosed at
    # both sides. Count four gaps bounded vertically by yellow instead.
    strip = ink[top+10:top+63,32:80]
    edges = np.diff(strip,axis=0)
    columns = np.flatnonzero((np.count_nonzero(edges,axis=0)==8)&(strip[0]==1)&(strip[-1]==1))
    if len(columns)<4:
        return False
    gaps = np.nonzero(edges[:,columns].T)[1].reshape(-1,4,2)+1
    widths = gaps[:,:,1]-gaps[:,:,0]
    bands = gaps.mean(axis=2)
    period = np.diff(bands,axis=1)
    dark = g[top+10+bands.astype(int),32+columns[:,None]]<100
    good = ((period.min(axis=1)>=6)&(period.max(axis=1)<=13)
            &(widths.min(axis=1)>=2)&(widths.max(axis=1)<=10)
            &(dark.sum(axis=1)>=3))
    return np.count_nonzero(good)>=4


def verify_slim(image,center,height):
    """When dark stripes reduce the yellow area, measure the entire body."""
    if not 60<=height<120:
        return False
    ends = extent(image,center,height)
    if (ends is None or abs(ends[1]-height)>.05*height
            or dist(ends[0],center)>.05*height):
        return False
    span = band_span(image,center,height)
    return (span is not None and .30*height<=span<=.36*height
            and _frontal_bands(image,center,height))


def verify_torso(image,click,center,height,labels,k,row,col):
    """Only extend a Shift-click to a pixel within that same yellow torso."""
    if (dist(click,center)>min(36,.28*height) or not 0<=row<len(labels)
            or not 0<=col<labels.shape[1]):
        return False
    line = labels[row]
    if line[col]!=k:
        # A dark stripe can be clicked only between the two flanks of
        # the SAME label. Do not snap a click across a neighboring object.
        b,g,r = image[round(click[1]),round(click[0])]
        if line[col] or g>=100 or r>=125 or b>=165:
            return False
        left = np.flatnonzero(line[:col])
        right = np.flatnonzero(line[col+1:])+col+1
        if (not len(left) or not len(right) or line[left[-1]]!=k or line[right[0]]!=k
                or right[0]-left[-1]>.40*height):
            return False
    return Practice.yellow(image,center,height)


def verify_clipped(image,center,height,patch):
    """Check a cropped last band at the same measured position and full height."""
    black = patch[:,10:18,0].mean(axis=1)<.22
    edges = np.flatnonzero(np.diff(black.astype(int)))
    spacing = np.diff(edges[::2])
    if (height<120 or black[0] or not black[-1] or len(edges)!=7
            or not np.all((spacing>=6)&(spacing<=12))):
        return False
    # The raw match can truncate the bottom band before the feet are
    # measured. Require the entire stripe pattern in a new sample. Do not
    # move the center, search other heights or infer a missing stripe.
    return _frontal_bands(image,center,height)


def _frontal_bands(image,center,height):
    # Require four bands through the center as well as a unique yellow
    # silhouette. Gaps near the edge alone can survive a sideways view.
    x,y = center
    s = height/80
    m = np.array([[s,0,x-30*s],[0,s,y-43*s]])
    tile = cv.warpAffine(image,m,(61,87),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    return (four_bands(features(tile)[17:59,16:44])
            and Practice.yellow(image,center,height))


class Practice:
    def __init__(self,reference_path: Path):
        with closing(recording(Path(reference_path),20628,20652,20730,344887,346187)) as images:
            self.labels = _labels(next(images)[1])
        if tuple(sha256(t.tobytes()).hexdigest() for t in self.labels)!=_LABELS:
            raise ValueError("試し撃ち録画のロビーメニューとカスタマイズを確認できません。")

    def lobby(self,bgr):
        """Require BOTH labels on this frame. Missing or covered means stop."""
        if not _valid(bgr):
            return False
        for crop,template in zip(_labels(bgr),self.labels):
            # Correlation alone can survive a fade to black.
            if cv.meanStdDev(crop)[1][0,0]<35 or not cv.computeECC(crop,template)>=.88:
                return False
        return True

    @staticmethod
    def yellow(bgr,center,height):
        """Accept a single frontal yellow body with four visible stripe gaps."""
        if not _valid(bgr) or center is None or height is None:
            return False
        x,y = center
        if (not all(isfinite(n) for n in (x,y,height)) or not 60<=height<=330
                or min(x,y,1919-x,1079-y)<.70*height):
            return False
        # Normalize the tracked area to 80px height. Use the original color
        # even if a preview elsewhere has mapped a purple balloon to yellow.
        s = height/80
        m = np.array([[s,0,x-56*s],[0,s,y-52*s]])
        tile = cv.warpAffine(bgr,m,(112,104),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        b,g,r = cv.split(tile.astype(np.int16))
        ink = ((np.minimum(g,r)-b>24)&(g>60)).astype(np.uint8)
        _,labels,boxes,_ = cv.connectedComponentsWithStats(ink)
        bodies = np.flatnonzero(boxes[1:,4]>=800)+1
        if len(bodies)!=1:
            return False
        k = int(bodies[0])
        i,j,w,h,area = map(int,boxes[k])
        if (i==0 or j==0 or i+w>=112 or j+h>=104
                or not 62<=h<=90 or not .42*h<=w<=1.05*h
                or not .25*h*h<=area<=.76*h*h
                or abs(i+w/2-56)>12 or abs(j+h/2-52)>11):
            return False
        body = labels[j:j+h,i:i+w]
        if (body[:round(.10*h)]==k).mean()>.50:
            return False
        # Yellow should dominate the selected component. A bright green
        # or orange shape can also pass the loose outline threshold.
        selected = labels==k
        chroma = np.maximum(g,r)-b
        golden = (chroma>40)&(2*np.abs(g-r)<=chroma)
        if np.count_nonzero(selected&golden)<.45*area:
            return False
        return _stripes(selected.astype(np.uint8),g,j)
