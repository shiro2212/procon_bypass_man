"""Reproducible independent 1080p synthetic spot check for D4's observe().

Run in a separate process for each implementation. Only aggregate metrics
are printed. No recordings, control interface or capture devices.
"""
from math import dist, sin, pi
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'/'gyro_d4'))
from follow import Seed, observe

# Simulate a patterned, static backdrop with enough corners to estimate
# flow. Render an asymmetric soft-edged dummy with fins, feet and a sheen.
def background():
    rng = np.random.default_rng(76403)
    tile = rng.integers(37,108,(26,45),dtype=np.uint8)
    field = cv.resize(tile,(1920,1080),interpolation=cv.INTER_LINEAR)
    return cv.merge((field+10,field+3,field))

BACK = background()
def paint(image, x, y, h, kind, i, event):
    x,y,h = int(x),int(y),int(h)
    if event=='missing':
        return
    if event=='wrong-size':
        h = round(h*.67)
    if event=='wrong-location':
        x += 59
    canvas = image[y-h:y+h, x-h:x+h]
    tilt = .145 if kind=='lean' else 0
    def xy(a,b):
        return (round(h*(1+a-tilt*b)),round(h*(1+b)))
    def oval(a,b,w,t,color,angle=0):
        cv.ellipse(canvas,xy(a,b),(round(w*h),round(t*h)),angle,0,360,color,-1,cv.LINE_AA)
    edge = (26,139,172)
    for d in (-1,1):
        oval(d*.134,.374,.084,.121,edge,-d*14)
        points = [(.18,-.25),(.312,-.083),(.322,.025),(.207,.003)]
        cv.fillConvexPoly(canvas,np.array([xy(d*a,b) for a,b in points],np.int32),edge,cv.LINE_AA)
    oval(0,-.02,.268,.473,(16,179+round(5*sin(i/6)),212),tilt*57)
    oval(-.11,-.297,.027,.077,(70,217,235),23)
    for n in range(4):
        if n==2 and event=='false-bars':
            continue
        dy = -.197+n*.109
        dx = ((n-1.5)*.026 if kind=='turn' else tilt*dy)+.01*sin(.12*i)
        oval(dx,dy,.132,.032,(68,28,36) if kind=='turn' else (28,26,32))
    if kind=='split':
        canvas[round(1.375*h):round(1.407*h)] = (71,70,77)
    if event=='crate':
        canvas[h+round(.061*h):,:] = (171,188,190)
    if event=='side-cut':
        canvas[:,h+round(.102*h):] = (151,173,177)
    cv.GaussianBlur(canvas,(3,3),.79,dst=canvas)

def depth(a,b,n):
    # Constant radial speed implies a linear change in reciprocal scale.
    return np.rint(1/np.linspace(1/a,1/b,n+1)).astype(int)

def positions(heights):
    return [(round(834+3.25*i+5*sin(i*.13)), round(494+(.12*h)+7*sin(.17*i))) for i,h in enumerate(heights)]

def score(kind,heights,name,event=None,start=None):
    truth = positions(heights)
    def images():
        for i,((x,y),h) in enumerate(zip(truth,heights)):
            frame = BACK.copy()
            paint(frame,x,y,h,kind,i,event if i==start else None)
            yield i/60,frame
    try:
        rows = list(observe(images(),0,Seed(*truth[0],int(heights[0]))))
    except ValueError as exc:
        if '選択対象' not in str(exc):
            raise
        rows = []
    if event:
        if not rows or rows[start-1].center is None:
            return 'unreached'
        if rows[start].center is not None:
            return 'accepted'
        if any(r.center is not None for r in rows[start+1:]):
            return 'resumed'
        return 'rejected'
    n = (len(heights)-1)//3
    errors = [dist(row.center,truth[i]) for i,row in enumerate(rows) if i and i%3==0 and row.center]
    stop = next((f'{r.frame}/{r.stop}' for r in rows if r.stop),'end' if rows else 'init')
    print(f'{kind:7} {name:8} {sum(e<=5 for e in errors):2}/{n} ({len(errors)} tracked) {stop}')
    return n, errors, stop=='end'

if __name__=='__main__':
    cv.setNumThreads(2)
    cv.setRNGSeed(187)
    total=0
    values=[]
    completed=0
    views=('front','lean','turn','split')
    trials={'approach':depth(148,271,51),'withdraw':depth(260,144,51),
            'reverse':np.r_[depth(154,249,27),depth(249,141,24)[1:]],
            'control':depth(177,203,51)}
    for name,hs in trials.items():
        for kind in views:
            n,errors,full=score(kind,hs,name)
            total+=n
            values+=errors
            completed+=full
    print('total',sum(e<=5 for e in values),total,'tracked',len(values),
          'full',completed, 'median/p95',np.round(np.percentile(values,[50,95]),2) if values else '-')
    from collections import Counter
    for start in (6,24):
        statuses=Counter()
        hs=depth(151,263,30)
        for event in ('missing','wrong-size','wrong-location','false-bars','crate','side-cut'):
            result = {kind:score(kind,hs[:start+4],"negative",event,start) for kind in views}
            print(start, event, list(result.values()))
            statuses.update(result.values())
        print(start,statuses)
