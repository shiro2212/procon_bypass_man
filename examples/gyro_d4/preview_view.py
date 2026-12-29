"""Render the D4 preview into memory. The video and both bars are separate."""
from math import hypot, isfinite

import cv2 as cv
import numpy as np

WIDTH, HEIGHT, TOP = 1280, 720, 64
_INK, _LINE = (32, 21, 13), (75, 57, 45)
_TEXT, _MUTED = (251, 246, 237), (206, 184, 163)
_CENTER, _MOTION, _FUTURE = (255, 225, 66), (138, 250, 101), (60, 186, 255)
_WARNING = (128, 128, 255)
_PICK = ("READY", "LOST", "REJECTED")
_HINTS = {
    "READY": "Click center",
    "LOST": "Click to reselect",
    "REJECTED": "Click closer to center",
    "STALE": "Delayed video. Waiting for fresh frames.",
    "GAP": "Frame gap. Waiting for stable video.",
    "FROZEN": "Repeated frame. Waiting for fresh video.",
    "CLEARING": "Selection cleared. Waiting for the next frame.",
    "NO SIGNAL": "No video input. Check the source.",
}


def mouse_to_frame(x,y):
    """Map the display pixel center back to the 1920 x 1080 input."""
    if 0<=x<WIDTH and TOP<=y<TOP+HEIGHT:
        return int((x+.5)*1920/WIDTH),int((y-TOP+.5)*1080/HEIGHT)


def _point(position):
    x,y = position
    return round((x+.5)*WIDTH/1920-.5),round((y+.5)*HEIGHT/1080-.5)


def _symbol(canvas,point,kind,size,color):
    # A keyline keeps the indicators visible against bright ink.
    for shade,width in ((_INK,4),(color,2)):
        if kind==cv.MARKER_CROSS:
            cv.drawMarker(canvas,point,shade,kind,size,width-1,cv.LINE_AA)
        elif kind==cv.MARKER_DIAMOND:
            cv.drawMarker(canvas,point,shade,kind,size,width,cv.LINE_AA)
        else:
            cv.circle(canvas,point,size,shade,width,cv.LINE_AA)


def _track(canvas,center,height,velocity,prediction,caution):
    x,y = _point(center)
    if height is not None:
        h = round(height*HEIGHT/1080/2)
        w = round(.69*h)
        tick = max(5,min(16,w//2))
        for color,width in ((_INK,4),(_CENTER,2)):
            for u,v in ((1,1),(1,-1),(-1,1),(-1,-1)):
                a,b = x+u*w,y+v*h
                cv.line(canvas,(a-u*tick,b),(a,b),color,width,cv.LINE_AA)
                cv.line(canvas,(a,b),(a,b-v*tick),color,width,cv.LINE_AA)
    if velocity is not None:
        vx,vy = velocity
        speed = hypot(vx,vy)
        if isfinite(speed) and speed>=5:
            # The arrow indicates direction. Only the diamond marks a future point.
            scale = min(72,max(20,.04*speed*WIDTH/1920))/speed
            end = x+round(scale*vx),y+round(scale*vy)
            for color,width in ((_INK,5),(_MOTION,2)):
                cv.arrowedLine(canvas,(x,y),end,color,width,cv.LINE_AA,tipLength=.32)
    if prediction is not None:
        point = _point(prediction)
        _symbol(canvas,point,cv.MARKER_DIAMOND,30,_WARNING if caution else _FUTURE)
        if caution:
            for color,width in ((_INK,4),(_WARNING,2)):
                cv.putText(canvas,"!",(point[0]-4,point[1]+6),cv.FONT_HERSHEY_DUPLEX,
                           .50,color,width,cv.LINE_AA)
    _symbol(canvas,(x,y),None,6,_CENTER)


def _xy(point):
    return "--" if point is None else f"{point[0]:.0f}, {point[1]:.0f}"


def render(image, *, live, status, center=None, height=None, velocity=None,
           prediction=None, fps=None, cost_ms=None, age_ms=None, drops=0, hover=None,
           snapped=False, caution=False):
    """Draw on a resized copy. Never carry a target into an inactive state."""
    output = np.empty((TOP+HEIGHT+64,WIDTH,3),np.uint8)
    bottom = TOP+HEIGHT
    cv.rectangle(output,(0,0),(WIDTH-1,TOP-1),_INK,cv.FILLED)
    cv.rectangle(output,(0,bottom),(WIDTH-1,len(output)-1),_INK,cv.FILLED)
    canvas = output[TOP:bottom]
    if status=="NO SIGNAL" or (image is None and status in ("CLEARING","GAP","STALE")):
        cv.rectangle(canvas,(0,0),(WIDTH-1,HEIGHT-1),_LINE,cv.FILLED)
    else:
        if not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3) or image.dtype!=np.uint8:
            raise ValueError("1920×1080のBGRカラー映像が必要です。")
        cv.resize(image,(WIDTH,HEIGHT),dst=canvas,interpolation=cv.INTER_LINEAR)
        _symbol(canvas,(WIDTH//2,HEIGHT//2),cv.MARKER_CROSS,15,_TEXT)

    def text(value,x,y,color=_TEXT,size=.58):
        cv.putText(output,value,(x,y),cv.FONT_HERSHEY_DUPLEX,size,color,1,cv.LINE_AA)

    def metric(label,value,x,top=0,color=_MUTED):
        text(label,x,top+22,color,.44)
        text(value,x,top+48)

    def value(number,unit=""):
        return "--" if number is None else f"{number:.1f}{unit}"

    cv.rectangle(output,(20,14),(64,49),_CENTER,cv.FILLED)
    text("D4",29,40,_INK,.66)
    text("PREVIEW",78,40,_TEXT,.65)
    cv.line(output,(194,15),(194,49),_LINE)
    source = _MOTION if live else _MUTED
    cv.circle(output,(221,33),5,source,-1,cv.LINE_AA)
    text("LIVE" if live else "REPLAY",237,39,source,.55)
    cv.rectangle(output,(327,17),(442,48),_LINE)
    text("NO OUTPUT",339,38,_TEXT,.50)
    color = _CENTER if status=="READY" else _MOTION if status=="TRACKING" else _WARNING
    text(status,476,41,color,.72)
    for x in (659,797,955,1119):
        cv.line(output,(x,15),(x,49),_LINE)
    metric("PROCESS FPS",value(fps),676)
    metric("TRACK",value(cost_ms," ms"),819)
    metric("FRAME AGE",value(age_ms," ms"),978)
    metric("DROPS",str(drops),1143)

    if status=="TRACKING" and center is not None:
        caution = caution and prediction is not None
        _track(canvas,center,height,velocity,prediction,caution)
        _symbol(output,(30,bottom+33),None,6,_CENTER)
        metric("CENTER  /  SNAP" if snapped else "CENTER  X, Y",_xy(center),50,bottom,_CENTER)
        metric("HEIGHT","--" if height is None else f"{height:.0f} px",224,bottom,_CENTER)
        cv.arrowedLine(output,(359,bottom+40),(378,bottom+23),_MOTION,2,cv.LINE_AA,tipLength=.4)
        motion = "--" if velocity is None else f"{velocity[0]:+.0f}, {velocity[1]:+.0f} px/s"
        metric("MOTION  X, Y",motion,393,bottom,_MOTION)
        color = _WARNING if caution else _FUTURE
        _symbol(output,(660,bottom+33),cv.MARKER_DIAMOND,20,color)
        metric("+100 ms  CAUTION" if caution else "+100 ms  X, Y",_xy(prediction),684,bottom,color)
    else:
        if status in _PICK:
            text(_HINTS[status],20,bottom+39,_TEXT,.54)
            text("Shift + click  /  S    Snap to center",254,bottom+39,_CENTER,.53)
        else:
            text(_HINTS.get(status,"Waiting for a target."),20,bottom+39)
        if status in _PICK and hover is not None:
            _symbol(canvas,_point(hover),None,9,_CENTER)
            metric("CURSOR  X, Y",_xy(hover),684,bottom,_CENTER)
    cv.line(output,(864,bottom+15),(864,bottom+49),_LINE)
    text("R / Right click    Clear",889,bottom+39,_MUTED,.53)
    text("Esc    Exit",1157,bottom+39,_MUTED,.53)
    return output
