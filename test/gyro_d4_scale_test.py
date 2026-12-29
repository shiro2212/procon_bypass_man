"""Geometric, offline scale exercises for D4. No camera, log or saved frames."""
from math import dist
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from appearance import Target
from follow import Seed, observe
from near_pose import extent, refine_axis, _search
from outline import confirm, initial_height
from replay_score import start_sweep, summary
from scale_track import band_span


def scene(mode, height, x, y, count=4):
    frame = np.full((1080,1920,3),42,np.uint8)
    tilted = mode=="tilt"
    side = mode=="side"
    angle = 10 if tilted else 0
    def size(a,b):
        return round(a*height/160),round(b*height/160)
    cv.ellipse(frame,(x,y),size(49 if side else 44,80),angle,0,360,(22,186,202),-1)
    for j in range(count):
        a,b = size(4*j-6,17*j-31) if side else size(0,18*j-38)
        cv.ellipse(frame,(x+a,y+b),size(21,5),0,0,360,(72,30,42) if side else (26,22,30),-1)
    if mode=="split":
        frame[y+round(.35*height):y+round(.38*height)] = 42
    return frame


def route(h0,h1,n=30):
    return [round(1/((1-i/n)/h0+(i/n)/h1)) for i in range(n+1)]


def trace(mode,heights):
    points = [(870+i*3,500+round((h-heights[0])*.14)) for i,h in enumerate(heights)]
    frames = ((i/60,scene(mode,h,*points[i])) for i,h in enumerate(heights))
    rows = list(observe(frames,0,Seed(*points[0],heights[0])))
    return rows,points


def paths():
    return {"approach":route(160,300), "withdraw":route(280,150),
            "reverse":route(160,300,15)+route(300,160,15)[1:],
            "fast-in":route(160,300,12), "fast-out":route(300,160,12)}


def matrix():
    """Also runs unchanged in a v3 checkout for paired comparisons."""
    for name,heights in paths().items():
        scores = []
        for kind in ("front","tilt","side","split"):
            rows,points = trace(kind,heights)
            errors = [dist(row.center,points[row.frame]) for row in rows[3::3] if row.center]
            scores.append((sum(e<=5 for e in errors),len(points[3::3]),int(bool(rows[-1].center))))
        print(name,"5px / points / completed",tuple(map(sum,zip(*scores))))


class AutoHeightTest(unittest.TestCase):
    pos = (960,540)

    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)

    def test_pale_rim_keeps_visible_core_for_at_most_three_merged_frames(self):
        def frames():
            for i in range(10):
                x = 960+i
                image = scene("front",160,x,540)
                if 4<=i<8:
                    image[:,:x-36] = (155,194,200)
                yield i/60,image
        rows = list(observe(frames(),0,Seed(*self.pos,160)))
        for i,row in enumerate(rows[:7]):
            self.assertLess(dist(row.center,(960+i,540)),1)
        self.assertTrue(all(row.stop and row.center is None for row in rows[7:]))

    def test_split_pose_obeys_the_same_three_frame_limit(self):
        image = scene("split",160,*self.pos)
        ref = Target(image,Seed(*self.pos,160),measured_split=True)
        for _ in range(3):
            self.assertIsNotNone(ref.locate(image,self.pos))
        covered = image.copy()
        covered[:,:922] = (155,194,200)
        for _ in range(3):
            self.assertIsNotNone(ref.locate(covered,self.pos))
        self.assertIsNone(ref.locate(covered,self.pos))

    def test_pale_rim_needs_history_both_ends_four_bars_and_one_clear_side(self):
        for issue in ("history","core","two","bands","feet","pale_feet","head","rival"):
            with self.subTest(issue=issue):
                image = scene("front",160,*self.pos)
                ref = Target(image,Seed(*self.pos,160))
                if issue!="history":
                    for _ in range(3):
                        self.assertIsNotNone(ref.locate(image,self.pos))
                test = scene("front",160,*self.pos,count=3 if issue=="bands" else 4)
                test[:,:940 if issue=="core" else 924] = (155,194,200)
                if issue=="two":
                    test[:,996:] = (155,194,200)
                if issue=="feet":
                    test[595:] = 42
                if issue=="pale_feet":
                    # Warm pale panels can pass the yellow color test and
                    # even supply a bottom edge at the expected height.
                    test[595:621,900:1020] = (155,194,200)
                if issue=="head":
                    test[:485] = 42
                if issue=="rival":
                    with patch("appearance._components",return_value=[None,None]):
                        self.assertIsNone(ref.locate(test,self.pos))
                else:
                    self.assertIsNone(ref.locate(test,self.pos))

    def test_click_only_measures_the_first_image_and_preserves_center(self):
        for mode,h in (("front",72),("side",160),("tilt",200),("split",142),("split",298)):
            with self.subTest(mode=mode,h=h):
                def samples():
                    yield 0.,scene(mode,h,*self.pos)
                    self.fail("looked ahead to select height")
                row = next(observe(samples(),0,Seed(*self.pos)))
                self.assertEqual(row.center,self.pos)
                self.assertLessEqual(abs(row.height-h),3)

    def test_small_split_measures_native_feet_before_normalizing(self):
        for h in (90,100,118):
            with self.subTest(h=h):
                samples = ((i/60,scene("split",h,960+2*i,540)) for i in range(5))
                rows = list(observe(samples,0,Seed(*self.pos)))
                self.assertEqual(rows[0].center,self.pos)
                self.assertEqual(rows[0].height,h+1)
                self.assertLess(dist(rows[-1].center,(968,540)),1)

    def test_small_split_rejects_impostor_feet(self):
        missing = scene("split",100,*self.pos)
        missing[575:] = 42
        warm = missing.copy()
        warm[578:591,940:980] = (65,74,160)
        slab = missing.copy()
        slab[578:591,940:980] = (22,186,202)
        cut = scene("split",100,*self.pos)
        cut[575:,960:] = 42
        for image in (missing,warm,slab,cut,scene("split",100,*self.pos,3),
                      scene("split",80,*self.pos)):
            with self.assertRaises(ValueError):
                initial_height(image,self.pos)

    def test_small_split_loss_is_terminal_with_a_flat_replacement(self):
        sample = scene("split",100,*self.pos)
        fake = scene("split",100,962,540)
        fake[579:591,942:982] = (22,186,202)
        frames = iter([(0.,sample),(1/60,fake),(2/60,sample)])
        rows = list(observe(frames,0,Seed(*self.pos)))
        self.assertTrue(all(r.center is None and r.stop for r in rows[1:]))

    def test_small_split_does_not_switch_to_shelf_outline_matching(self):
        image = scene("split",100,*self.pos)
        ref = Target(image,Seed(*self.pos,101),measured_split=True)
        self.assertEqual(ref.unit,80)
        self.assertTrue(ref.measured_split)
        with patch("outline._components",side_effect=AssertionError):
            self.assertIsNone(confirm(image,self.pos,ref))

    def test_fixed_height_never_uses_click_estimation(self):
        image = scene("front",160,*self.pos)
        with patch("follow.initial_height",side_effect=AssertionError):
            row = next(observe(iter([(0.,image)]),0,Seed(*self.pos,160)))
            self.assertEqual(row.height,160)

    def test_missing_feet_bars_or_outline_cannot_define_height(self):
        missing = scene("split",200,*self.pos)
        missing[610:] = 42
        solid = np.full_like(missing,42)
        solid[495:585,935:985] = (22,186,202)
        for image in (missing,solid,scene("split",200,*self.pos,3),
                      np.zeros_like(missing),scene("front",350,*self.pos)):
            with self.assertRaises(ValueError):
                initial_height(image,self.pos)

    def test_gap_between_two_balloons_is_not_a_selection(self):
        image = np.maximum(scene("front",120,890,540),scene("front",120,1030,540))
        with self.assertRaises(ValueError):
            initial_height(image,self.pos)
        self.assertEqual(initial_height(image,(890,540)),(121,False))

    def test_partial_marks_do_not_count_as_a_small_back_view(self):
        for h in (72,90,110):
            for count in range(4):
                with self.subTest(h=h,count=count),self.assertRaises(ValueError):
                    initial_height(scene("front",h,*self.pos,count),self.pos)

    def test_refinement_cannot_bypass_the_search_radius(self):
        target = Target(scene("split",160,*self.pos),Seed(*self.pos,161),
                        measured_split=True)
        before = target.height,tuple(target.scale.recent)
        with patch("near_pose.refine_axis",return_value=(993,540)) as refine:
            self.assertIsNone(target.locate(scene("split",166,990,540),self.pos))
            refine.assert_called_once()
        self.assertEqual(before,(target.height,tuple(target.scale.recent)))

    def test_tip_cannot_extend_height_past_the_stripe_estimate(self):
        image = scene("split",200,*self.pos)
        # A thin extension of the component is too narrow to define the
        # crown and too far above the independently measured stripe stack.
        image[437:441,959:962] = (22,186,202)
        with patch("outline.band_span",return_value=65):
            self.assertEqual(initial_height(image,self.pos),(201,True))

    def test_one_stripe_shift_does_not_hide_a_real_competitor(self):
        image = scene("split",160,*self.pos)
        template = np.zeros((87,61,4),np.float32)
        for dx,dy,complete,auto,keep in ((0,9,False,True,False),(0,9,True,True,True),
                                         (6,9,False,True,True),(0,9,False,False,True)):
            with self.subTest(dx=dx,dy=dy,complete=complete,auto=auto):
                area = np.full((131,105,4),.5,np.float32)
                if complete:
                    for y in (4,13,22,31):
                        top = 22+dy+17+y
                        area[top:top+4,:,0] = 0
                scores = np.zeros((45,45),np.float32)
                scores[22,22] = .9
                scores[22+dy,22+dx] = .86
                with patch("near_pose.features",return_value=area), \
                        patch("near_pose.cv.matchTemplate",return_value=scores):
                    result = _search(image,self.pos,template,160,split=True,measured=auto)
                self.assertEqual(result[3]>.8,keep)

    def test_clipping_and_invalid_click_are_rejected(self):
        image = scene("front",160,960,50)
        for pos in ((960,50),(-1,0),(float("nan"),50)):
            with self.assertRaises(ValueError):
                initial_height(image,pos)
        with self.assertRaises(ValueError):
            initial_height(image[:720],self.pos)

    def test_loss_after_auto_start_is_terminal(self):
        image = scene("split",200,*self.pos)
        frames = [image,scene("split",196,962,540),np.zeros_like(image),image]
        with patch("follow.initial_height",wraps=initial_height) as estimate:
            rows = list(observe(((i/60,img) for i,img in enumerate(frames)),0,Seed(*self.pos)))
        self.assertEqual(estimate.call_count,1)
        self.assertIsNotNone(rows[1].center)
        self.assertTrue(rows[2].stop)
        self.assertIsNone(rows[3].center)

    def test_auto_sweep_estimates_every_new_start_including_rejected_ones(self):
        truth = {i:[960+i,540] for i in range(0,25,3)}
        def images():
            for i in range(25):
                img = scene("front",80,960+i,540)
                if i==0:
                    img.fill(42)
                yield i/60,img
        result = start_sweep(images(),0,None,truth)
        self.assertEqual((result.trials,result.accepted,result.finished),(2,1,1))
        self.assertEqual((result.close,result.known),(4,8))


class ScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)

    def test_split_registration_requires_sustained_motion(self):
        pos = (960,540)
        for sizes,active in [([160,166,172,178],True),([200,194,188,182],True),
                             ([160,166,162,170],False),([160,161,162,163],False)]:
            with self.subTest(sizes=sizes):
                ref = Target(scene("split",sizes[0],*pos),Seed(*pos,sizes[0]))
                original = ref.ref.target.copy()
                for h in sizes[1:]:
                    self.assertFalse(ref.scale.split)
                    self.assertIsNotNone(ref.locate(scene("split",h,*pos),pos))
                self.assertEqual(ref.scale.split,active)
                np.testing.assert_array_equal(original,ref.ref.target)

    def test_reflected_rims_do_not_count_as_extra_bands(self):
        pos = (960,540)
        image = scene("split",160,*pos)
        for offset in (-38,-20,-2,16):
            y = 540+offset
            image[y-8:y-7,943:978] = (98,73,95)
        self.assertIsNone(band_span(image,pos,160))
        self.assertAlmostEqual(band_span(image,pos,160,core=True),54,delta=1)
        image[531:545,935:987] = (22,186,202)
        self.assertIsNone(band_span(image,pos,160,core=True))

    def test_slow_growth_keeps_adjacent_profiles_across_old_limit(self):
        pos = (960,540)
        ref = Target(scene("split",160,*pos),Seed(*pos,160))
        measured = []
        for h in range(162,249,2):
            image = scene("split",h,*pos)
            hit = ref.locate(image,pos)
            self.assertIsNotNone(hit)
            measured.append(band_span(image,hit,ref.height,core=True))
        self.assertGreater(ref.height,1.45*ref.initial)
        self.assertFalse(ref.scale.split)
        self.assertEqual(list(ref.scale.core_history),measured[-2:])

    def test_vertical_center_uses_visible_ends_and_rejects_cuts(self):
        image = scene("split",200,960,540)
        image[426,934:986] = (22,186,202)  # Isolated background row
        center,h = extent(image,(960,533),200)
        self.assertLessEqual(abs(center[1]-540),1)
        self.assertLessEqual(abs(h-200),2)
        image[609:] = 42
        self.assertIsNone(extent(image,(960,533),200))
        for y in (111,968):
            image = scene("split",200,960,y)
            self.assertIsNotNone(extent(image,(960,y),200))
        self.assertIsNone(extent(scene("split",200,960,94),(960,94),200))

    def test_weak_background_above_the_crown_is_not_a_size_jump(self):
        pos = (960,540)
        image = scene("split",200,*pos)
        target = Target(image,Seed(*pos,201),measured_split=True)
        # Two or more consecutive rows can still be a distant warm mark.
        image[421:427,925:995] = (90,118,126)
        self.assertEqual(extent(image,pos,200),((960,540.),201))
        self.assertLess(dist(target.locate(image,pos),pos),1.)
        self.assertEqual(target.height,201)
        image[:480] = (90,118,126)
        self.assertIsNone(extent(image,pos,200))

    def test_warm_wall_requires_a_distinct_tip_and_a_visible_base(self):
        image = scene("split",200,960,540)
        sky = image[:480]
        sky[sky[:,:,1]==42] = (92,112,128)
        point = (967,540)
        self.assertLess(dist(refine_axis(image,point,200),(960,540)),2.)
        self.assertEqual(refine_axis(image,(980,540),200),(980,540))
        image[580:] = 42
        self.assertEqual(refine_axis(image,point,200),point)

    def test_weak_background_does_not_restore_a_missing_flank(self):
        pos = (960,540)
        image = scene("split",200,*pos)
        target = Target(image,Seed(*pos,201),measured_split=True)
        image[444:590,883:933] = (82,112,124)
        self.assertIsNone(target.locate(image,pos))
        self.assertEqual(len(target.scale.recent),1)

    def test_split_refusal_does_not_commit_new_scale(self):
        pos = (960,540)
        ref = Target(scene("split",160,*pos),Seed(*pos,160))
        for h in (166,172):
            self.assertIsNotNone(ref.locate(scene("split",h,*pos),pos))
        before = tuple(ref.scale.recent),tuple(ref.scale.core_history),ref.height
        for cut in (np.s_[:480],np.s_[601:],np.s_[:,986:]):
            image = scene("split",178,*pos)
            image[cut] = 42
            self.assertIsNone(ref.locate(image,pos))
            self.assertFalse(ref.scale.split)
            self.assertEqual(before,(tuple(ref.scale.recent),tuple(ref.scale.core_history),ref.height))

    def test_losing_stripes_after_scale_change_still_ends_track(self):
        sizes = (160,166,172,178,184,190,196)
        frames = ((i/60,scene("split",h,960,540,count=3 if i==4 else 4))
                  for i,h in enumerate(sizes))
        rows = list(observe(frames,0,Seed(960,540,160)))
        self.assertIsNotNone(rows[3].center)
        for row in rows[4:]:
            self.assertTrue(row.stop)
            self.assertIsNone(row.center)
            self.assertIsNone(row.height)

    def test_grow_shrink_and_turn_back(self):
        for kind in ("front","tilt","split","side"):
            with self.subTest(kind=kind):
                heights = paths()["reverse"]
                rows,points = trace(kind,heights)
                for row,point,h in zip(rows,points,heights):
                    self.assertFalse(row.stop)
                    self.assertLess(dist(row.center,point),5)
                    self.assertLess(abs(row.height/h-1),.08)

    def test_fast_withdrawal_and_approach(self):
        for name in ("fast-out","fast-in"):
            for kind in ("tilt","split","side","front"):
                with self.subTest(name=name,kind=kind):
                    rows,points = trace(kind,paths()[name])
                    self.assertFalse(rows[-1].stop)
                    self.assertLess(max(dist(r.center,p) for r,p in zip(rows,points)),5)

    def test_scale_does_not_replace_the_selected_appearance(self):
        pos = (960,540)
        ref = Target(scene("tilt",160,*pos),Seed(*pos,160))
        original = ref.ref.target.copy()
        for h in route(160,280,16)[1:]:
            self.assertIsNotNone(ref.locate(scene("tilt",h,*pos),pos))
        np.testing.assert_array_equal(original,ref.ref.target)
        self.assertLessEqual(len(ref.scale.recent),4)

    def test_bad_scale_and_missing_bands_stop_permanently(self):
        sizes = route(160,260,15)
        for h,count in ((230,4),(295,4),(266,3),(266,0)):
            sequence = [(z,4) for z in sizes]+[(h,count),(264,4),(268,4)]
            frames = ((i/60,scene("front",z,900+i,510,bands))
                      for i,(z,bands) in enumerate(sequence))
            rows = list(observe(frames,0,Seed(900,510,160)))
            self.assertIsNotNone(rows[-4].center)
            self.assertTrue(rows[-3].stop)
            for row in rows[-3:]:
                self.assertEqual(row.stop,rows[-3].stop)
                self.assertIsNone(row.center)
                self.assertIsNone(row.height)
                self.assertIsNone(row.velocity)

    def test_rejected_frame_cannot_advance_the_size_history(self):
        pos = (960,540)
        ref = Target(scene("front",160,*pos),Seed(*pos,160))
        for h in route(160,260,15)[1:]:
            self.assertIsNotNone(ref.locate(scene("front",h,*pos),pos))
        before = (ref.height,tuple(ref.scale.recent),ref.scale.last_span)
        self.assertIsNone(ref.locate(scene("front",266,*pos,count=3),pos))
        self.assertEqual(before,(ref.height,tuple(ref.scale.recent),ref.scale.last_span))

    def test_profile_is_required_beyond_the_old_range(self):
        pos = (960,540)
        ref = Target(scene("front",160,*pos,count=3),Seed(*pos,160))
        self.assertIsNone(ref.scale.span)
        for h in route(160,255,20)[1:]:
            if ref.locate(scene("front",h,*pos,count=3),pos) is None:
                break
        self.assertIn("初期の縞",ref.scale_stop)

    def test_reject_a_truncated_outline_as_a_scale_measurement(self):
        pos = (875,540)
        for side in [np.s_[:420],np.s_[660:],np.s_[:,:817],np.s_[:,933:]]:
            ref = Target(scene("front",160,*pos),Seed(*pos,160))
            for h in route(160,280,20)[1:-1]:
                self.assertIsNotNone(ref.locate(scene("front",h,*pos),pos))
            bad = scene("front",280,*pos)
            bad[side] = 42
            self.assertIsNone(ref.locate(bad,pos))

    def test_padding_can_leave_frame_but_body_cannot(self):
        for kind in ("front","side"):
            pos = (875,208)
            ref = Target(scene(kind,160,*pos),Seed(*pos,160))
            for h in route(160,300,18)[1:]:
                self.assertIsNotNone(ref.locate(scene(kind,h,*pos),pos))
            self.assertIsNone(ref.locate(scene(kind,300,875,135),(875,135)))

    def test_missing_inner_stripe_is_not_a_scale_change(self):
        seed = Seed(960,540,160)
        ref = Target(scene("front",160,960,540),seed)
        image = scene("front",166,961,540)
        image[531:545,935:987] = (22,186,202)
        self.assertIsNone(ref.locate(image,(960,540)))
        self.assertEqual(ref.scale_stop,"縞の間隔が不一致")

    def test_no_unbounded_scale_drift(self):
        pos = (960,540)
        ref = Target(scene("front",160,*pos),Seed(*pos,160))
        for h in route(160,320)[1:]:
            self.assertIsNotNone(ref.locate(scene("front",h,*pos),pos))
        self.assertIsNone(ref.locate(scene("front",340,*pos),pos))
        self.assertEqual(ref.scale_stop,"全高の範囲外")

    def test_report_uses_seed_and_excludes_unmeasured_frames(self):
        rows,points = trace("front",route(160,300))
        lines = summary(rows,{i:points[i] for i in range(0,31,3)})
        self.assertIn("初期指定160.0px",lines[4])
        self.assertIn("範囲外で追跡11枚",lines[4])


def compressed():
    """Count complete tracks within 5px on *every* frame after selection."""
    sequences = [(160,300,30),(280,150,30),(100,185,30),(200,108,24),
                 (120,220,18),(300,160,12),(160,300,12),(160,320,30),
                 (320,160,30),(120,240,30),(120,80,20)]
    def sample(kind,h,x,y):
        frame = scene(kind,h,x,y)
        window = frame[y-220:y+220,x-260:x+260]
        blur = cv.GaussianBlur(window,(5,5),1.25)
        ok,data = cv.imencode(".jpg",blur,[cv.IMWRITE_JPEG_QUALITY,64])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        window[:] = cv.imdecode(data,cv.IMREAD_COLOR)
        return frame
    for kind in ("front","tilt","side","split"):
        total = 0
        for start,end,n in sequences:
            center = 900,540
            try:
                target = Target(sample(kind,start,*center),Seed(*center,start))
            except ValueError:
                print(kind,start,end,n,"init")
                continue
            for i,h in enumerate(route(start,end,n)[1:],1):
                point = 900+5*i,540+2*i
                center = target.locate(sample(kind,h,*point),center)
                if center is None or dist(center,point)>5:
                    print(kind,start,end,n,"stop" if center is None else "error",i)
                    break
            else:
                total += 1
        print(kind,"complete",total,"/",len(sequences))


if __name__=="__main__":
    if sys.argv[1:]==["--matrix"]:
        cv.setNumThreads(2)
        matrix()
    elif sys.argv[1:]==["--jpeg"]:
        cv.setNumThreads(2)
        compressed()
    else:
        unittest.main()
