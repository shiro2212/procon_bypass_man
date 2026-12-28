"""Deterministic comparison of the existing peak and a local weighted center."""
from math import hypot
import sys
from pathlib import Path
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
from balloon import detect
from rehearse import chart


def trials():
    rng = np.random.default_rng(213)
    for i in range(96):
        x,y = int(rng.integers(-110,111)),int(rng.integers(-40,41))
        # Vary the pattern's surroundings independently of the card.
        a = chart(x,y)
        outside = np.ones(a.shape[:2],dtype=bool)
        outside[540+y-51:540+y+51,960+x-30:960+x+30] = False
        field = cv.resize(rng.integers(34,188,(92+i,160+i),np.uint8),(1920,1080))
        for c in range(3):
            a[:,:,c][outside] = field[outside]
        a = cv.convertScaleAbs(a,alpha=rng.uniform(.76,1.12),beta=rng.uniform(0,8))
        if i%3:
            height = 720 if i%3 == 1 else 1080
            image = cv.resize(a,(height*16//9,height),interpolation=cv.INTER_AREA)
            ok, data = cv.imencode(".jpg",image,[cv.IMWRITE_JPEG_QUALITY,int(rng.integers(58,92))])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            a = cv.imdecode(data,cv.IMREAD_COLOR)
        factor = 1080/a.shape[0]
        def residual(boxes):
            if len(boxes)==1:
                b, = boxes
                return hypot(b.x*factor-960-x,b.y*factor-540-y)
        yield residual(detect(a)),residual(detect(a,refine=True))


class CenterTest(unittest.TestCase):
    def test_weighted_center_is_optional(self):
        a = chart(-44,20)
        b, = detect(a)
        self.assertEqual(b,detect(a,refine=False)[0])
        r, = detect(a,refine=True)
        self.assertEqual((r.w,r.h,r.y,r.score),(b.w,b.h,b.y,b.score))
        self.assertLess(abs(r.x-916),abs(b.x-916))

    def test_negative_stays_empty(self):
        for refine in (True,False):
            self.assertEqual(detect(np.zeros((1080,1920,3),np.uint8),refine=refine),[])


if __name__ == "__main__":
    cv.setNumThreads(2)
    if sys.argv[1:] == ["--matrix"]:
        rows = list(trials())
        print("合成校正図のみ。中心が1個に決まらない画像を5px以内に含めない。")
        for label,values in zip(("最大値","近傍加重平均"),zip(*rows)):
            e = [v for v in values if v is not None]
            print(label,"1候補",len(e),"5px以内",sum(v<=5 for v in e),"/",len(rows),
                  "中央値・p95",np.percentile(e,[50,95]) if e else None)
    else:
        unittest.main()
