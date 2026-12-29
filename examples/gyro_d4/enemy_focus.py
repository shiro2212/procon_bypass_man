"""Gate replay tile scans on local contrast and follow short-lived proposals."""
from math import dist

import cv2 as cv
import numpy as np

from enemy_grid import GridSearch, TILES, tile_at, _inside, _small
from enemy_weak import _hue_distance


def _activity(image,teams):
    """Count textured, opponent-colored patches in each thumbnail."""
    patch = cv.resize(image[112:688],(320,96),interpolation=cv.INTER_LINEAR)
    hue,sat,value = cv.split(cv.cvtColor(patch,cv.COLOR_BGR2HSV))
    # Evaluate the 180 possible hues once instead of converting the whole band twice.
    shades = np.arange(180)
    colorful = (sat>=100)&(value>=76)
    ink = (_hue_distance(shades,teams[1])<15)[hue]&colorful
    edges = cv.dilate(value,None)-cv.erode(value,None)

    def count(mask):
        return cv.boxFilter(mask.astype(np.uint8),-1,(6,9),normalize=False,
                            borderType=cv.BORDER_CONSTANT)

    # A 6x9 window corresponds to a 36x54px opponent in the source.
    enemy,bright = count(ink),count(value>175)
    own = count((_hue_distance(shades,teams[0])<15)[hue]&colorful)
    mixed = ((enemy>=5)&(enemy<=27)&(bright>=6)&(bright<49)&(own<=17)
             &(count(value<75)<=17)&(count(edges>89)>=13)).astype(np.uint8)
    # Avoid our avatar and most ground splashes. Bias urgent scans away
    # from HUD graphics at the extreme left and right of the upper band.
    total,upper = {},{}
    for rect,weight in zip(TILES,(.5,.85,1.,.85,.5)):
        start = rect[0]//6
        region = mixed[:,start:start+96]
        total[rect] = cv.countNonZero(region[7:76])
        upper[rect] = weight*cv.countNonZero(region[7:40])
    return total,upper


class FocusSearch(GridSearch):
    def __init__(self):
        super().__init__()
        self.skipped = self.revisits = self.adjacent = self.redirected = 0
        self.scanned = 0

    def summary(self):
        return dict(super().summary(),skipped=self.skipped,revisits=self.revisits,
                    adjacent_priors=self.adjacent,redirected=self.redirected,
                    frames_with_tiles=self.scanned)

    def _regions(self,index,image,teams):
        rect = tile_at(index)
        revisit = self._revisits(index)
        total,upper = _activity(image,teams)
        best = max(upper,key=upper.get)
        # Do not displace a scheduled tile that is similarly busy.
        if upper[best]>=300 and total[rect]<.8*total[best]:
            rect = best
            self.redirected += 1
        active = [r for r in revisit if r!=rect]
        self.revisits += len(active)
        if total[rect]>=100 or rect in revisit:
            active.insert(0,rect)
        else:
            self.skipped += 1
        self.scanned += int(bool(active))
        return rect,active

    def _remember(self,index,rect,tiles,open_space):
        # An older full-frame proposal may still help schedule a scan after
        # a fast pan. Final confirmation always requires the full exclusion.
        fresh = [d for r,items in tiles.items() for d in items
                 if d.score>=.03 and _inside(d,r) and _small(d)
                 and (open_space(d) or (d.score>=.07 and not any(
                     dist(d.center,z.center)<100 for z in self.history[-1])))
                 and (r==rect or dist(d.center,self.focus[1])<=120)]
        if fresh:
            self.focus = index,max(fresh,key=lambda d:d.score).center

    @staticmethod
    def _valid(e):
        # Be conservative with two weak scores on dark silhouettes or
        # flashes that started below the minimum target height.
        if max(e.item.score,e.prior.score)<.085 and (e.prior.height<32 or e.colors[4]>.20):
            return False
        return GridSearch._valid(e)

    def _in_range(self,item,old_focus):
        return item.score>=.05 or super()._in_range(item,old_focus)

    def _age(self,index,rect,r,item,old_focus):
        if old_focus and dist(item.center,old_focus[1])<=120:
            return index-old_focus[0]
        return 0

    def _prior(self,index,previous,detector,rect,old):
        matches = super()._prior(index,previous,detector,rect,old)
        if not matches:
            for other in TILES:
                if other not in self.previous_tiles and _inside(old,other):
                    self.adjacent += 1
                    return super()._prior(index,previous,detector,other,old)
        return matches
