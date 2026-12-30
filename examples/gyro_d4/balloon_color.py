"""Map a selected practice balloon into D4's yellow feature space."""
import cv2 as cv
import numpy as np

from appearance import _components


def purple_at(image,point):
    """Vote around the displayed click. A stripe can be black with a gold rim."""
    if not (0<=point[0]<1920 and 0<=point[1]<1080):
        raise ValueError("選択した中心座標を確認してください。")
    x,y = map(round,point)
    patch = image[max(0,y-24):y+25,max(0,x-24):x+25]
    b,g,r = patch.astype(np.int16).transpose(2,0,1)
    purple = (b-g>20)&(r-g>6)&(b>35)
    if np.count_nonzero(purple)<.18*purple.size:
        return False
    # A yellow balloon may have wide violet stripes at close range. Give
    # any existing yellow outline at the click priority, including ambiguity.
    return next(_components(image,point,None,coarse=True),None) is None


# BGR input. Suppress the yellow floor and the bright rims of the black
# stripes. Boost B-G and R-G on the dark violet body, retaining shading.
# The blue offset keeps neutral shadows out of D4's yellow mask.
_PURPLE = np.float32([[0,.25,0,26],
                      [2.5,-3,.5,0],
                      [1.5,-3,1.5,0]])
_VERTICAL = np.ones((9,1),np.uint8)


def purple_target(image,point):
    """Only the target matcher sees this copy. Keep native coordinates."""
    x,y = map(round,point)
    # Cover the largest outline search plus one camera step and snap margin.
    area = np.s_[max(0,y-400):y+401,max(0,x-400):x+401]
    target = image.copy()
    cv.transform(image[area],_PURPLE,dst=target[area])
    # On a large balloon a narrow reflection separates the feet. Close
    # short vertical breaks below the central stripes, without widening the mask.
    lower = target[y+55:y+230,max(0,x-170):x+170]
    if lower.size:
        cv.morphologyEx(lower,cv.MORPH_CLOSE,_VERTICAL,dst=lower)
    return target
