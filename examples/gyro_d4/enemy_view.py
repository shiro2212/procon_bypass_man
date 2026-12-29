"""Draw a single offline YOLO + D4 observation frame. No display or file I/O."""
from math import hypot

import cv2 as cv
import numpy as np

from enemy_track import GRID_FIRST_ID
from preview_view import (WIDTH, HEIGHT, TOP, _point, _symbol, _INK, _LINE, _TEXT,
                          _MUTED, _CENTER, _FUTURE, _MOTION, _WARNING)

_COLORS = (_CENTER, _MOTION, (255,161,220), (166,247,255), (255,173,106))


def _text(image,value,x,y,color=_TEXT,size=.56):
    cv.putText(image,value,(x,y),cv.FONT_HERSHEY_DUPLEX,size,color,1,cv.LINE_AA)


def _diamond(image,point,caution):
    color = _WARNING if caution else _FUTURE
    _symbol(image,point,cv.MARKER_DIAMOND,28,color)
    if caution:
        for shade,width in ((_INK,4),(color,2)):
            cv.putText(image,"!",(point[0]-4,point[1]+5),cv.FONT_HERSHEY_DUPLEX,
                       .48,shade,width,cv.LINE_AA)


def _outline(image,box,color,confirmed,gap=0):
    x,y,u,v = box
    tick = min(12,max(2,min(u-x,v-y)//3))
    for shade,width in ((_INK,3),(color,1)):
        if gap:
            # Retain the track color, but break all four edges for optical flow.
            for i in range(x,u,14):
                for j in (y,v):
                    cv.line(image,(i,j),(min(i+6,u),j),shade,width+1,cv.LINE_AA)
            for j in range(y,v,14):
                for i in (x,u):
                    cv.line(image,(i,j),(i,min(j+6,v)),shade,width+1,cv.LINE_AA)
            continue
        if confirmed:
            cv.rectangle(image,(x,y),(u,v),shade,width,cv.LINE_AA)
        for i,j,dx,dy in ((x,y,1,1),(x,v,1,-1),(u,y,-1,1),(u,v,-1,-1)):
            cv.line(image,(i+dx*tick,j),(i,j),shade,width+1,cv.LINE_AA)
            cv.line(image,(i,j+dy*tick),(i,j),shade,width+1,cv.LINE_AA)


def _motion(image,row,color,occupied):
    current = _point(row.center)
    trail = [_point(pos) for pos in row.trail[-10:]]
    if trail and trail[-1]!=current:
        trail.append(current)
    if len(trail)>1:
        points = np.asarray(trail,np.int32)
        cv.polylines(image,[points],False,_INK,3,cv.LINE_AA)
        cv.polylines(image,[points],False,color,1,cv.LINE_AA)
    for i,point in enumerate(trail):
        cv.circle(image,point,1+int(2*i>=len(trail)),color,cv.FILLED,cv.LINE_AA)
    if row.prediction is not None:
        future = _point(row.prediction)
        x,y = future
        occupied.append((x-17,y-17,x+17,y+17))
        dx,dy = future[0]-current[0],future[1]-current[1]
        length = hypot(dx,dy)
        # Link each forecast to the right ID even in a crowded frame.
        for step in range(12,int(length)-18,10):
            pt = (current[0]+round(dx*step/length),current[1]+round(dy*step/length))
            cv.circle(image,pt,2,_INK,cv.FILLED,cv.LINE_AA)
            cv.circle(image,pt,1,color,cv.FILLED,cv.LINE_AA)


def _label(image,row,box,color,occupied):
    x,y,u,v = box
    grid = getattr(row,"grid_checked",False)
    crop = grid or getattr(row,"crop_checked",False)
    name = "NEW" if row.id<0 and (crop or getattr(row,"scale_checked",False)) else f"#{row.id}"
    gap = getattr(row,"gap",0)
    score = f"D4 +{gap}" if gap else f"{row.score:.0%}"
    if grid:
        if getattr(row,"grid_followed",False):
            name = f"G{GRID_FIRST_ID-row.id+1}"
        score = "GRID "+score
    elif crop:
        score = "ZOOM "+score
    elif getattr(row,"scale_checked",False):
        score = "PAIR "+score
    elif getattr(row,"weak",False):
        score = "D4 OK "+score
    length = cv.getTextSize(name,cv.FONT_HERSHEY_DUPLEX,.47,1)[0][0]+12
    w,h = length+max(54,cv.getTextSize(score,cv.FONT_HERSHEY_DUPLEX,.45,1)[0][0]+12),23
    # Prefer the top edge. At borders or an overlap, try the opposite edge.
    options = []
    for j in (y-h-4,v+4,y-2*h-7,v+h+7):
        if not 0<=j<=HEIGHT-h:
            continue
        for i in (x,u-w):
            i = max(0,min(WIDTH-w,i))
            area = sum(max(0,min(i+w,c)-max(i,a))*max(0,min(j+h,d)-max(j,b))
                       for a,b,c,d in occupied)
            options.append((area,i,j))
    if options:
        _,i,j = min(options,key=lambda p:p[0])
    else:
        i,j = max(0,min(WIDTH-w,x)),max(0,min(HEIGHT-h,y+4))
    occupied.append((i,j,i+w,j+h))
    cv.rectangle(image,(i,j),(i+w-1,j+h-1),_INK,cv.FILLED)
    cv.rectangle(image,(i+1,j+1),(i+length,j+h-2),color,cv.FILLED)
    _text(image,name,i+6,j+17,_INK,.47)
    _text(image,score,i+length+6,j+16,_TEXT,.45)


def render(image,observations,*,pts,index):
    """Draw current YOLO boxes and D4 estimates without changing the source image."""
    if not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3) or image.dtype!=np.uint8:
        raise ValueError("1920×1080のBGRカラー映像が必要です。")
    bottom = TOP+HEIGHT
    out = np.empty((bottom+64,WIDTH,3),np.uint8)
    cv.rectangle(out,(0,0),(WIDTH-1,TOP-1),_INK,cv.FILLED)
    cv.rectangle(out,(0,bottom),(WIDTH-1,len(out)-1),_INK,cv.FILLED)
    scene = out[TOP:bottom]
    cv.resize(image,(WIDTH,HEIGHT),dst=scene,interpolation=cv.INTER_LINEAR)
    items = []
    for row in observations:
        box = (*_point(row.box[:2]),*_point(row.box[2:]))
        color = _COLORS[(row.id-1)%len(_COLORS)] if row.confirmed else _MUTED
        items.append((row,box,color))
        _outline(scene,box,color,row.confirmed,getattr(row,"gap",0))
    occupied = [box for _,box,_ in items]
    for row,_,color in items:
        if row.confirmed:
            _motion(scene,row,color,occupied)
    for row,box,color in items:
        _label(scene,row,box,color,occupied)
    for row,_,color in items:
        if row.confirmed and row.prediction is not None:
            _diamond(scene,_point(row.prediction),row.caution)
        if row.confirmed:
            _symbol(scene,_point(row.center),None,6,color)
        else:
            _symbol(scene,_point(row.center),cv.MARKER_CROSS,11,color)

    cv.rectangle(out,(20,14),(64,49),_CENTER,cv.FILLED)
    _text(out,"D4",29,40,_INK,.66)
    _text(out,"YOLO",79,40,_TEXT,.66)
    _text(out,"ENEMY TRACKS",151,40,_MUTED,.58)
    cv.line(out,(315,15),(315,49),_LINE)
    cv.circle(out,(338,33),5,_MUTED,cv.FILLED,cv.LINE_AA)
    _text(out,"REPLAY",353,39,_MUTED,.55)
    cv.rectangle(out,(441,17),(556,48),_LINE,cv.FILLED)
    _text(out,"NO OUTPUT",453,38,_TEXT,.50)
    active = [row for row,_,_ in items if row.confirmed]
    bridged = sum(bool(getattr(row,"gap",0)) for row,_,_ in items)
    forecasts = sum(row.prediction is not None for row in active)
    seconds,ms = divmod(round(pts*1000),1000)
    stamp = f"{seconds//60:02d}:{seconds%60:02d}.{ms:03d}"
    for x,key,val in ((588,"VIDEO TIME",stamp),(747,"FRAME",index),
                      (847,"YOLO",len(items)-bridged),(937,"D4 ONLY",bridged),
                      (1043,"TRACKS",len(active)),(1152,"FORECASTS",forecasts)):
        cv.line(out,(x-16,15),(x-16,49),_LINE)
        _text(out,key,x,22,_MUTED,.44)
        _text(out,str(val),x,48,_TEXT,.58)

    y = bottom+32
    _outline(out,(24,y-11,46,y+11),_MUTED,False)
    _symbol(out,(35,y),cv.MARKER_CROSS,11,_MUTED)
    _text(out,"Tentative",59,y+6)
    _symbol(out,(191,y),None,6,_CENTER)
    _text(out,"Center",210,y+6)
    cv.line(out,(328,y+4),(356,y-4),_CENTER,1,cv.LINE_AA)
    for i in range(5):
        cv.circle(out,(328+7*i,y+4-i*2),1+i//2,_CENTER,cv.FILLED,cv.LINE_AA)
    _text(out,"History",370,y+6)
    _outline(out,(484,y-11,506,y+11),_CENTER,True,gap=1)
    _text(out,"D4 only",520,y+6)
    _diamond(out,(660,y),False)
    _text(out,"+100 ms",688,y+6)
    _diamond(out,(839,y),True)
    _text(out,"Caution",867,y+6)
    cv.line(out,(994,y-17),(994,y+17),_LINE)
    _text(out,"# ID   /   % or D4 +N",1020,y+6,_MUTED,.54)
    return out
