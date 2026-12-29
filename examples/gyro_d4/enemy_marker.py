"""Conservative 1080p teammate veto using the white name pointer above a box."""
import cv2 as cv
import numpy as np


def _pointer(width):
    height = round(.9*width)
    y,x = np.ogrid[-2:height+2,-width//2-1:width//2+2]
    triangle = (y>=0) & (np.abs(x)<=.55*(height-y))
    return triangle.astype(np.float32)


_POINTERS = tuple(_pointer(w) for w in (11,15,19))


def teammate(image,box):
    """Require both a bright downward pointer and white lettering above it.

    Look near the expected head, not throughout the frame. The strength of
    other team colors varies by match, so do not use a fixed ink hue.
    """
    x,y,u,v = box
    center,top = round((x+u)/2),round(y)
    reach = min(30,max(12,round(.32*(u-x))))
    left,right = max(0,center-reach-11),min(1920,center+reach+12)
    start,end = max(0,top-66),min(1080,top+min(26,round(.18*(v-y)))+4)
    if end-start<50 or right-left<23:
        return False
    patch = image[start:end,left:right]
    light = cv.cvtColor(patch,cv.COLOR_BGR2GRAY).astype(np.float32)
    for pointer in _POINTERS:
        h,w = pointer.shape
        scores = cv.matchTemplate(light,pointer,cv.TM_CCOEFF_NORMED)
        for j,i in np.argwhere(scores>=.78):
            if (j<24 or abs(left+i+w//2-center)>reach
                    or start+j+h-3<top-max(24,.25*(v-y))):
                continue
            shape = light[j:j+h,i:i+w]
            if (shape[pointer>0].mean()<184 or
                    shape[pointer>0].mean()-shape[pointer==0].mean()<68):
                continue
            a = i+w//2
            name = patch[max(0,j-30):j-1,max(0,a-14):a+15]
            if np.count_nonzero(np.min(name,axis=2)>206)>=34:
                return True
    return False
