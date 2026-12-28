"""Read-only enlarged BU113 preview. No frame is saved or sent to the Pi."""
from functools import lru_cache
from math import ceil
import sys
import time
import cv2
import numpy as np

if __package__:
    from .point_model import plan
else:
    from point_model import plan

TITLE = 'D2    /    Aim point'
W, H, K, TOP = 208, 124, 4, 62
CX, CY = W*K//2, TOP+H*K//2
BLUE = (255, 206, 78)
GREEN = (128, 246, 111)
AMBER = (54, 204, 255)
RED = (108, 119, 255)
INK = (31, 25, 18)
TEXT = (244, 243, 234)
MUTED = (199, 177, 154)
LABELS = dict(PICK='CLICK A POINT', WAIT='KEEP STILL', PRESS='PRESS D-PAD RIGHT',
              HOLD='HOLD', RELEASE='RELEASE', DONE='RELEASED',
              INSIDE='WITHIN 5 PX', OUTSIDE='OUTSIDE 5 PX', CHECK='CHECK LOG',
              ABORT='STOPPED  /  RELEASE')
COLORS = dict(PRESS=GREEN, INSIDE=GREEN, OUTSIDE=AMBER, CHECK=AMBER, RELEASE=AMBER, ABORT=RED)


def pick(x, y):
    if 0 <= x < W*K and TOP <= y < TOP+H*K:
        return round((x-CX)/K), round((y-CY)/K)


def _valid(point):
    if point is None:
        return False
    try:
        plan(*point)
    except ValueError:
        return False
    return True


@lru_cache(maxsize=1)
def _zones():
    # Derive the highlight from the same integer-pixel policy as clicking.
    # Even the thin pure-X and pure-Y strips use pick's rounding at ties.
    xs = np.rint((np.arange(W*K)-CX)/K).astype(int)
    ys = np.rint((np.arange(H*K)+TOP-CY)/K).astype(int)
    # The current pitch and yaw limits are independent. Test the axes once,
    # then exclude the one valid-axis combination that needs no movement.
    x_ok = np.array([x == 0 or _valid((x, 0)) for x in range(-W//2, W//2+1)])
    y_ok = np.array([y == 0 or _valid((0, y)) for y in range(-H//2, H//2+1)])
    table = y_ok[:, None] & x_ok
    table[H//2, W//2] = False
    mask = table[ys[:, None]+H//2, xs+W//2].astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return mask, contours


def render(gray, label, target=None, pos=(0., 0.), hold_left=None, *, round_no=1, result=None, hover=None):
    body = gray[540-H//2:540+H//2, 960-W//2:960+W//2]
    image = np.empty((TOP+H*K+55, W*K, 3), dtype=np.uint8)
    image[:TOP] = image[TOP+H*K:] = INK
    body = cv2.resize(body, (W*K,H*K), interpolation=cv2.INTER_NEAREST)
    scene = image[TOP:TOP+H*K]
    color, title = COLORS.get(label, BLUE), LABELS[label]
    if label == 'PICK':
        mask, contours = _zones()
        shaded = cv2.convertScaleAbs(body, alpha=.43)
        cv2.copyTo(body, mask, shaded)
        cv2.cvtColor(shaded, cv2.COLOR_GRAY2BGR, dst=scene)
        cv2.drawContours(scene, contours, -1, BLUE, 1, cv2.LINE_AA)
        if hover is not None:
            x, y = hover
            p = CX+x*K, CY-TOP+y*K
            if _valid(hover):
                title = 'CLICK   X%+d   Y%+d' % hover
                for c, t in ((INK, 5), (BLUE, 2)):
                    cv2.circle(scene, p, K*5, c, t, cv2.LINE_AA)
            else:
                title, color = 'OUT OF RANGE', RED
                for c, t in ((INK, 5), (RED, 2)):
                    cv2.drawMarker(scene, p, c, cv2.MARKER_TILTED_CROSS, 17, t, cv2.LINE_AA)
    else:
        cv2.cvtColor(body, cv2.COLOR_GRAY2BGR, dst=scene)

    def text(value, at, c=TEXT, size=.63, thick=1):
        cv2.putText(image, value, at, cv2.FONT_HERSHEY_DUPLEX, size, c, thick, cv2.LINE_AA)

    left_color, right_color, title_color, size = TEXT, MUTED, color, .84
    if hold_left is not None and label == 'HOLD':
        # Only existing control decisions can change HOLD into RELEASE.
        # Round up and never show zero during a hold, even on a late frame.
        title = 'HOLD    %.1f s' % (max(1,ceil(10*hold_left))/10)
        bar = image[TOP-8:TOP]
        bar[:] = MUTED
        filled = int((1.-min(1.,max(0.,hold_left)))*bar.shape[1])
        bar[:filled] = BLUE
    elif hold_left is not None and label == 'RELEASE':
        image[:TOP] = AMBER
        left_color = right_color = title_color = INK
        size = 1.08
    text('D2   /   %02d' % round_no, (20,39), left_color, .68)
    title_width = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, size, 2)[0][0]
    text(title, (CX-title_width//2,40), title_color, size, 2)
    text('4x   /   ESC quit', (658,38), right_color, .53)
    foot = TOP+H*K+35
    if target is not None:
        x, y = target
        dx, dy = x-pos[0], y-pos[1]
        p = CX+round(dx*K), CY-TOP+round(dy*K)
        for c, t in ((INK,6), (BLUE,3)):
            cv2.circle(scene, p, K*5, c, t, cv2.LINE_AA)
    previous = label == 'PICK' and result and result['round'] < round_no
    current = result and result['round'] == round_no and label == result['verdict']
    if previous or current:
        verdict = result['verdict']
        if previous:
            text('LAST  %02d' % result['round'], (20,foot), MUTED)
            text('STOPPED' if verdict == 'ABORT' else LABELS[verdict], (177,foot), COLORS[verdict])
        elif result.get('target') is not None:
            text('TARGET   X%+d   Y%+d px' % tuple(result['target']), (20,foot), BLUE)
        if verdict == 'ABORT':
            text('NO SCORE', (422,foot), RED)
        else:
            error, arrival = result['error'], result['arrival_ms']
            text('GAP  ' + ('--' if error is None else f'{error:.1f} px'), (422,foot))
            text('REACH  ' + ('--' if arrival is None else f'{arrival:.0f} ms'), (618,foot))
    elif label == 'ABORT':
        text('NO SCORE     /     RELEASE D-PAD RIGHT', (20,foot), RED)
    elif target is not None:
        text('POINT  %d, %d' % (960+x,540+y), (20,foot), BLUE)
        text('MOVE  %+.1f  %+.1f' % pos, (300,foot))
        text('GAP  %.1f px' % np.hypot(dx,dy), (617,foot), color)
    elif label == 'PICK':
        text('CLICK IN BLUE OUTLINES      /      WAIT FOR GREEN BEFORE PRESSING', (20,foot), BLUE, .59)
    else:
        text('RELEASE D-PAD RIGHT' if label == 'RELEASE' else 'KEEP D-PAD RELEASED',
             (20,foot), color)
    for c, t in ((INK,6), (TEXT,2)):
        for i,j in ((1,0),(-1,0),(0,-1),(0,1)):
            cv2.line(image,(CX+4*i,CY+4*j),(CX+13*i,CY+13*j),c,t,cv2.LINE_AA)
    return image


def _cocoa_visible():
    # OpenCV's Cocoa backend can return -1 even for an open HighGUI window.
    # Look only at the current Python process's own named window.
    from AppKit import NSApplication
    return any(str(w.title()) == TITLE and w.isVisible() and not w.isMiniaturized()
               for w in NSApplication.sharedApplication().windows())


def _visible():
    try:
        value = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE)
        if value >= 0:
            return value > 0
        if sys.platform == "darwin":
            return _cocoa_visible()
        # Backends without WND_PROP_VISIBLE must still confirm a real window.
        _, _, w, h = cv2.getWindowImageRect(TITLE)
        return w > 0 and h > 0
    except (cv2.error, AttributeError, ImportError) as exc:
        raise RuntimeError("プレビューの表示状態を確認できません。") from exc


class Window:
    def __init__(self, enabled):
        self.enabled = enabled
        self.round_no = 1
        self.result = None
        self._pick_round = self.hover = None
        self.click = None
        self.picking = False

    def _mouse(self, event, x, y, flags, param):
        if self.picking and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            self.hover = pick(x, y)
            if event == cv2.EVENT_LBUTTONDOWN and _valid(self.hover):
                # Latch a single point. Repeated clicks must never replace it.
                self.click = self.hover
                self.picking = False

    def __enter__(self):
        if self.enabled:
            cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(TITLE,self._mouse)
            try:
                self.show((np.zeros((1080,1920),np.uint8), 'WAIT'))
            except BaseException:
                self.__exit__()
                raise
        return self

    def show(self, preview=None):
        if not self.enabled:
            time.sleep(.004)
            return
        entering = False
        if preview:
            picking = preview[1] == 'PICK'
            entering = picking and self._pick_round != self.round_no
            if entering or not picking:
                self.picking = False
                self.click = self.hover = None
            self._pick_round = self.round_no if picking else None
            cv2.imshow(TITLE,render(*preview, round_no=self.round_no, result=self.result,
                                    hover=self.hover))
        if (cv2.waitKey(1) & 255) in (27, ord('q'), ord('Q')):
            raise KeyboardInterrupt
        if not _visible():
            raise RuntimeError("プレビューを閉じたか、最小化したため停止しました。")
        if entering:
            # Drain any old callback queued during HOLD before accepting input.
            self.picking = True

    def __exit__(self, *args):
        self.picking = False
        self.click = self.hover = self._pick_round = None
        if self.enabled:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
