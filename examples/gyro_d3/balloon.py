"""Detect ordinary yellow practice targets in 16:9 BGR images. No device I/O."""
from math import hypot
import cv2 as cv
import numpy as np

from selection import Detection

# A vertical black-hat filter isolates the four dark, approximately parallel
# marks. Test their spacing before spending time on color and body geometry.
_BRIDGE = np.ones((19, 1), np.uint8)
_OPEN = np.ones((2, 2), np.uint8)
_ROWS = np.arange(32,75)
_RADIUS = np.rint(15+.17*(_ROWS-32)).astype(int)
_CENTERS = np.arange(27,69)
_LEFT = _CENTERS[:,None]-_RADIUS
_RIGHT = _CENTERS[:,None]+_RADIUS


def _marks(a, central=False):
    # Keep native vertical resolution to separate the thinnest stripes.
    x0,y0,x1,y1 = (704,340,1216,740) if central else (96,48,1824,1032)
    g = cv.resize(cv.extractChannel(a[y0:y1,x0:x1],1),((x1-x0)//2,y1-y0),
                  interpolation=cv.INTER_LINEAR)
    dark = cv.morphologyEx(g, cv.MORPH_BLACKHAT, _BRIDGE)
    m = cv.bitwise_and(cv.inRange(dark, 30, 255), cv.inRange(g, 0, 85))
    m = cv.morphologyEx(m, cv.MORPH_OPEN, _OPEN)
    marks = []
    for c in cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv.boundingRect(c)
        w *= 2
        if (6 <= w <= 165 and 2 <= h <= 32 and 1.18*h <= w <= 11*h
                and cv.contourArea(c) >= .102*w*h):
            marks.append((x0+2*x+w/2-2, y0+y+h/2-1, w, h))
    return marks


def _groups(marks):
    # Bins keep work local even on busy backgrounds.
    bins = {}
    for x,y,w,h in sorted(marks, key=lambda b: b[1], reverse=True):
        k = int(x//16)
        neighbors = []
        for key in (k-1,k,k+1):
            for u,v,b,d in reversed(bins.get(key, ())):
                if v-y > 39:
                    break
                if (v-y >= 5.5 and abs(u-x) <= .48*(v-y)+1.5 and
                        .7*(v-y) <= b <= 4.8*(v-y) and .45*w <= b <= 2.35*w
                        and max(h,d) < .95*(v-y)):
                    neighbors.append((u,v,b,d))
        bins.setdefault(k,[]).append((x,y,w,h))
        for u,v,b,d in neighbors:
            step = v-y
            group = [(x,y,w,h),(u,v,b,d)]
            for j in (2,3):
                px,py = u+(j-1)*(u-x), y+j*step
                best, cost = None, float('inf')
                z = int(px//16)
                for key in (z-1,z,z+1):
                    for item in reversed(bins.get(key, ())):
                        xx,yy,ww,hh = item
                        if yy > py+.37*step:
                            break
                        if (abs(yy-py) <= .37*step and abs(xx-px) <= .58*step
                                and .53*b <= ww <= 1.97*b and hh < .91*step):
                            dist = abs(yy-py) + .6*abs(xx-px)
                            if dist < cost:
                                best,cost = item,dist
                if best is None:
                    break
                group.append(best)
            if len(group)==4:
                yield group


def _body(a,group,refine=False):
    x = sum(s[0] for s in group)/4
    y = sum(s[1] for s in group)/4
    step = (group[-1][1]-group[0][1])/3
    h = 9.45*step
    if not (60 <= h <= 330 and 140 <= x <= 1780 and 85 <= y <= 990):
        return
    cx,cy = round(x),round(y)
    r = round(6*step)
    if cy < r or cy+r > 1080 or cx < r or cx+r > 1920:
        return
    # Canonical patch 12 periods across. The stripe center can be to either
    # side of the aim point. Fit the whole tapered body, not just its marks.
    patch = cv.resize(a[cy-r:cy+r,cx-r:cx+r],(96,96),interpolation=cv.INTER_LINEAR)
    blue,green,red = patch.astype(np.float32).transpose(2,0,1)
    yellow = np.minimum(red,green)-blue
    # Reject gratings, floor texture, ink and HUD. The four marks should
    # be consistently dark and less yellow than both the crown and base.
    cap = yellow[18:31,31:65].mean()
    foot_color = yellow[65:74,33:63].mean()
    if cap < 18 or foot_color < 12 or cv.countNonZero(cv.inRange(green,196,255)) > .15*green.size:
        return
    xs = np.array([round(47.5+(u-cx)*48/r) for u,_,_,_ in group])[:,None]
    ys = np.array([round(47.5+(v-cy)*48/r) for _,v,_,_ in group])[:,None]
    xs = xs + np.arange(-3,4)
    ink = green[ys,xs].mean(axis=1)
    gap = .5*(green[ys-4,xs].mean()+green[ys+4,xs].mean())
    dark = ink.mean()
    if (dark > 70 or gap-dark < 25 or ink.std() > 15 or
            min(cap,foot_color)-yellow[ys,xs].mean() < 19):
        return
    warm = (red >= green-10) & (red-green < 74)
    body = np.clip((yellow-13)/28,0,1)*warm
    # A bright rim on the outside survives even when the wall is also warm.
    edge = np.abs(cv.Sobel(green,cv.CV_32F,1,0,ksize=3))
    edge = np.minimum(edge/250,1)
    rows,radius,centers,left,right = _ROWS,_RADIUS,_CENTERS,_LEFT,_RIGHT
    integral = np.cumsum(body,axis=1)
    inside = (integral[rows,right]-integral[rows,left])/(2*radius)
    outside = (integral[rows,right+5]-integral[rows,right] +
               integral[rows,left]-integral[rows,left-5])/10
    rim = (edge[rows,left]+edge[rows,right])*.5
    fits = (inside-.55*outside+.5*rim).mean(axis=1)
    loc = np.argmax(fits)
    fit = float(fits[loc])
    mid = int(centers[loc])
    top = float(body[19:31,mid-8:mid+8].mean())
    foot = float(body[64:74,mid-14:mid+14].mean())
    fill = float(inside[loc].mean())
    if top < .22 or foot < .17 or fill < .23 or fit < .16:
        return
    score = min(.99, .52 + .30*fit + .12*fill + .07*(top+foot))
    if score < .80:
        return
    if refine:
        # Average nearby peaks to reduce
        # jumps between neighboring pixels when the fit is nearly flat.
        start,end = max(0,loc-4),loc+5
        weight = np.maximum(fits[start:end]-fit+.14,0.)
        mid = float(np.average(centers[start:end],weights=weight))
    bx,by = cx+(mid-47.5)*step/8,y+.36*step
    return Detection(round(bx,2), round(by,2), round(.69*h,2), round(h,2),round(score,3))


def detect(frame, *, refine=False, central=False):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[2] != 3 or frame.shape[0] < 540 or frame.shape[1]*9 != frame.shape[0]*16):
        raise ValueError("16:9、540p以上のBGRカラー映像が必要です。")
    scale = frame.shape[0]/1080
    a = frame if scale == 1 else cv.resize(frame,(1920,1080))
    boxes = []
    for group in _groups(_marks(a, central)):
        d = _body(a,group,refine)
        if d and 192 <= d.x <= 1728 and 108 <= d.y <= 972 and 60 <= d.h <= 330:
            boxes.append(d)
    result = []
    for d in sorted(boxes,key=lambda b:-b.score):
        if any(hypot(d.x-u.x,d.y-u.y) < min(d.h,u.h)*.24 for u in result):
            continue
        result.append(d)
    return [Detection(d.x*scale,d.y*scale,d.w*scale,d.h*scale,d.score) for d in result]
