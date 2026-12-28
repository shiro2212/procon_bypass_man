"""Read-only enlarged BU113 preview. No frame is saved or sent to the Pi."""
import time
import cv2
import numpy as np

TITLE = 'D2    /    Aim point'
W, H, K, TOP = 208, 124, 4, 62
CX, CY = W*K//2, TOP+H*K//2
BLUE = (255, 206, 78)
GREEN = (128, 246, 111)
AMBER = (54, 204, 255)
INK = (31, 25, 18)
TEXT = (244, 243, 234)
LABELS = dict(PICK='CLICK A POINT', WAIT='KEEP STILL', PRESS='PRESS D-PAD RIGHT',
              HOLD='HOLD', RELEASE='RELEASE', DONE='RELEASED',
              INSIDE='WITHIN 5 PX', OUTSIDE='OUTSIDE 5 PX', CHECK='CHECK LOG')


def pick(x, y):
    if 0 <= x < W*K and TOP <= y < TOP+H*K:
        return round((x-CX)/K), round((y-CY)/K)


def render(gray, label, target=None, pos=(0., 0.)):
    body = gray[540-H//2:540+H//2, 960-W//2:960+W//2]
    image = np.full((TOP+H*K+55, W*K, 3), INK, dtype=np.uint8)
    image[TOP:TOP+H*K] = cv2.cvtColor(cv2.resize(body, (W*K,H*K), interpolation=cv2.INTER_NEAREST),
                                      cv2.COLOR_GRAY2BGR)
    color = (GREEN if label in ('PRESS','INSIDE') else
             AMBER if label in ('RELEASE','OUTSIDE','CHECK') else BLUE)

    def text(value, at, c=TEXT, size=.63, thick=1):
        cv2.putText(image, value, at, cv2.FONT_HERSHEY_DUPLEX, size, c, thick, cv2.LINE_AA)

    text('D2   /   01', (20,39), TEXT, .68)
    text(LABELS[label], (218,40), color, .84, 2)
    text('4x    1080p', (673,39))
    if target is not None:
        x, y = target
        dx, dy = x-pos[0], y-pos[1]
        p = CX+round(dx*K), CY+round(dy*K)
        for c, t in ((INK,6), (BLUE,3)):
            cv2.circle(image, p, K*5, c, t, cv2.LINE_AA)
        text('POINT  %d, %d' % (960+x,540+y), (20,TOP+H*K+35), BLUE)
        text('MOVE  %+.1f  %+.1f' % pos, (300,TOP+H*K+35))
        text('GAP  %.1f px' % np.hypot(dx,dy), (617,TOP+H*K+35), color)
    else:
        text('X   +/- 6-60      Y   -38 to -8  or  +8 to +33      0 on one axis OK',
             (15,TOP+H*K+35), BLUE, .59)
    for c, t in ((INK,6), (TEXT,2)):
        for i,j in ((1,0),(-1,0),(0,-1),(0,1)):
            cv2.line(image,(CX+4*i,CY+4*j),(CX+13*i,CY+13*j),c,t,cv2.LINE_AA)
    return image


class Window:
    def __init__(self, enabled):
        self.enabled = enabled
        self.click = None

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = pick(x, y)

    def __enter__(self):
        if self.enabled:
            cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(TITLE,self._mouse)
            self.show((np.zeros((1080,1920),np.uint8), 'WAIT'))
        return self

    def show(self, preview=None):
        if not self.enabled:
            time.sleep(.004)
            return
        if preview:
            cv2.imshow(TITLE,render(*preview))
        if (cv2.waitKey(1) & 255) in (27, ord('q')) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt

    def __exit__(self, *args):
        if self.enabled:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
