"""Artificial side-view cards. Pass --matrix for a deterministic JPEG sweep."""
import json
from math import hypot
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
from selection import Detection
from side_probe import compare, side_candidates


def card(h=144, x=1000, y=511, *, body=(22,185,210), bg=(45,40,35), seam="dark",
         shape="taper", hide="", lean=0., offset=0.):
    a = np.zeros((1080,1920,3),np.uint8)
    cv.rectangle(a,(0,0),(1919,1079),bg,-1)
    def point(u,v):
        return round(x+h*(u+lean*(.5-v))),round(y+h*(v-.5))
    profile = {
        "taper": [(0,.05),(.04,.105),(.16,.16),(.60,.245),(.83,.26),(.95,.23),(1,.165)],
        "post": [(0,.19),(1,.19)],
        "pill": [(0,.05),(.1,.195),(.25,.215),(.85,.215),(1,.08)],
    }[shape]
    xy = [point(-u,v) for v,u in profile]+[point(u,v) for v,u in reversed(profile)]
    cv.fillPoly(a,[np.int32(xy)],body)
    if seam:
        color = {"dark":(19,46,56),"light":(153,247,251),"noise":(24,39,43)}[seam]
        for start,end in ([(.15,.19),(.26,.29)] if seam=="noise" else [(.09,.39)]):
            cv.line(a,point(offset,start),point(offset+.015,end),color,max(1,round(.023*h)),cv.LINE_AA)
    if hide:
        start,end = {"top":(.0,.26),"bottom":(.55,1.),"middle":(.36,.56)}[hide]
        cv.rectangle(a,point(-.5,start),point(.5,end),bg,-1)
    return a


def jpeg(a, height):
    small = cv.resize(a,(height*16//9,height),interpolation=cv.INTER_AREA)
    ok,encoded = cv.imencode(".jpg",small,[cv.IMWRITE_JPEG_QUALITY,84])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return encoded


class SideTest(unittest.TestCase):
    def test_seam_contrast_and_taper(self):
        for h in (66,82,100,120,144,178,220,270,300):
            for style in (dict(seam="dark"),dict(seam="light"),dict(lean=.09),
                          dict(offset=.05),dict(bg=(41,60,85))):
                with self.subTest(h=h,style=style):
                    boxes = list(side_candidates(card(h,**style),[]))
                    self.assertEqual(len(boxes),1)
                    d, = boxes
                    self.assertAlmostEqual(d.x,1000,delta=.05*h+2)
                    self.assertAlmostEqual(d.y,511,delta=.04*h+2)
                    self.assertAlmostEqual(d.h,h,delta=.12*h)

    def test_reject_edge_alone_short_marks_and_posts(self):
        for h in (66,82,100,120,144,178,220,270,300):
            for style in (dict(seam=None),dict(seam="noise"),dict(shape="post"),dict(shape="pill")):
                with self.subTest(h=h,style=style):
                    self.assertEqual(list(side_candidates(card(h,**style),[])),[])

    def test_occlusion_color_and_bounds(self):
        for style in (dict(hide="middle"),dict(hide="bottom"),dict(hide="top"),
                      dict(body=(127,127,127)),dict(body=(190,44,20)),
                      dict(body=(18,51,210)),dict(h=34),dict(h=385),dict(x=178),dict(y=977)):
            with self.subTest(style=style):
                self.assertFalse(list(side_candidates(card(**style),[])))

    def test_front_suppression(self):
        a = card()
        front = Detection(995,514,80,145,.92)
        self.assertFalse(list(side_candidates(a,[front])))
        self.assertEqual(len(list(side_candidates(card(x=1254),[front]))),1)

    def test_jpeg_coordinate_scaling_and_paired_report(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            labels = {}
            for i,height in enumerate((540,720,1080)):
                for j,style in enumerate((dict(lean=.06),dict(seam="light"),
                                          dict(bg=(90,140,180)),dict(seam=None),dict(shape="post"))):
                    index = i*5+j
                    (folder/f"{index:03d}.jpg").write_bytes(jpeg(card(144,**style),height).tobytes())
                    labels[str(index)] = [[1000,511,144]] if j < 3 else []
            target = folder/"labels.json"
            target.write_text(json.dumps(labels),encoding="utf8")
            before,after = compare(folder,target)
            self.assertEqual(len(before),15)
            self.assertEqual(sum(row.fn for row in before),9)
            self.assertEqual(sum(row.fp for row in after),0)
            self.assertEqual(sum(row.fn for row in after),0)
            self.assertTrue(all(error < 8 for row in after for error in row.errors))

    def test_shape(self):
        for bad in (None,card()[:,:,1],card().astype(float),card()[::2,::2]):
            with self.assertRaises(ValueError):
                list(side_candidates(bad,[]))


def matrix(stress=False):
    """Measure only extra side candidates, not detection on real footage."""
    rng = np.random.default_rng(5387 if stress else 329)
    backgrounds = [(55,48,44),(128,75,65),(64,79,110),(90,140,180),(53,60,95)]
    types = ["dark","light","post","pill","noise","no seam","wrong color","occluded"]
    errors = []
    false_frames = 0
    print("合成JPEG、横向き候補だけを比較。実録画上の性能は未評価。")
    for label in types:
        found = total = 0
        for i in range(30):
            h = int(rng.integers(74,270))
            height = (540,720,1080)[i%3]
            style = dict(h=h,lean=rng.uniform(-.095,.095),offset=rng.uniform(-.045,.045),
                         bg=backgrounds[i%5])
            if label in ("dark","light","noise"):
                style["seam"] = label
            elif label in ("post","pill"):
                style["shape"] = label
            elif label == "no seam":
                style["seam"] = None
            elif label == "wrong color":
                style["body"] = (150,65,33)
            elif label == "occluded":
                style["hide"] = ("middle","top","bottom")[i%3]
            x,y = 1000,511
            if stress:
                # A second fixed population with different placement,
                # brightness, background gradient, compression and focus.
                x,y = int(rng.integers(260,1660)),int(rng.integers(240,840))
                style.update(x=x,y=y,offset=rng.uniform(-.075,.075),lean=rng.uniform(-.14,.14))
                a = cv.resize(card(**style),(height*16//9,height),interpolation=cv.INTER_AREA)
                alpha = rng.uniform(.62,1.18)
                a = cv.convertScaleAbs(a,alpha=alpha,beta=rng.uniform(0,9))
                light = np.linspace(0,int(rng.integers(8,30)),a.shape[1],dtype=np.uint8)
                a = cv.add(a,np.broadcast_to(light[None,:,None],a.shape))
                a = cv.GaussianBlur(a,(5,5),sigmaX=rng.uniform(.45,1.3))
                ok, data = cv.imencode(".jpg",a,[cv.IMWRITE_JPEG_QUALITY,int(rng.integers(48,84))])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
            else:
                data = jpeg(card(**style),height)
            frame = cv.imdecode(data,cv.IMREAD_COLOR)
            boxes = list(side_candidates(cv.resize(frame,(1920,1080)),[]))
            found += bool(boxes)
            total += len(boxes)
            if label in ("dark","light"):
                if len(boxes) == 1:
                    errors.append(hypot(boxes[0].x-x,boxes[0].y-y))
            else:
                false_frames += bool(boxes)
        print(f"{label}  候補あり {found}/30枚  候補計 {total}件")
    print(f"正例で候補1件 {len(errors)}/60枚  負例で候補あり {false_frames}/180枚")
    if errors:
        p50,p95 = np.percentile(errors,[50,95])
        print(f"単一候補の中心誤差 中央値 {p50:.2f}px  p95 {p95:.2f}px  "
              f"5px以内 {sum(v<=5 for v in errors)}/60枚")


if __name__ == "__main__":
    cv.setNumThreads(2)
    if sys.argv[1:] == ["--stress"]:
        matrix(stress=True)
    elif sys.argv[1:] == ["--matrix"]:
        matrix()
    else:
        unittest.main()
