"""Exercise only the in-memory display. No capture device, window or file I/O."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from preview_view import HEIGHT, TOP, WIDTH, mouse_to_frame, render


class PreviewViewTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((1080,1920,3),(80,70,60),np.uint8)
        self.details = dict(center=(300,450),height=150,velocity=(900,0),
                            prediction=(420,450),fps=60.,cost_ms=12.,age_ms=14.,drops=2)

    def test_bars_and_outside_clicks_are_never_frame_positions(self):
        for x,y in ((0,0),(10,TOP-1),(-1,TOP),(WIDTH,TOP),(0,TOP+HEIGHT)):
            self.assertIsNone(mouse_to_frame(x,y))
        self.assertEqual(mouse_to_frame(0,TOP),(0,0))
        self.assertEqual(mouse_to_frame(WIDTH//2,TOP+HEIGHT//2),(960,540))
        self.assertEqual(mouse_to_frame(WIDTH-1,TOP+HEIGHT-1),(1919,1079))

    def test_scaled_copy_preserves_frame_and_marks_current_height_motion_and_forecast(self):
        with self.assertRaises(ValueError):
            render(self.image[:,:,0],live=True,status="READY")
        before = self.image.copy()
        output = render(self.image,live=True,status="TRACKING",**self.details)
        np.testing.assert_array_equal(before,self.image)
        self.assertFalse(np.shares_memory(output,self.image))
        self.assertEqual(output.shape,(848,1280,3))
        scene = output[TOP:TOP+HEIGHT]
        # Inspect the ring, upper/lower corners, arrow shaft and forecast diamond.
        for x,y in ((206,300),(166,250),(234,350),(216,300),(280,285),(640,360)):
            self.assertFalse(np.array_equal(scene[y,x],before[0,0]))
        np.testing.assert_array_equal(scene[50,100],before[0,0])

    def test_loss_or_gap_hides_all_previous_target_information(self):
        for state in ("LOST","REJECTED","GAP","STALE","FROZEN","NO SIGNAL"):
            with self.subTest(state=state):
                bare = render(self.image,live=True,status=state)
                scene = render(self.image,live=True,status=state,**self.details)
                np.testing.assert_array_equal(bare[TOP:],scene[TOP:])
        blank = render(None,live=True,status="NO SIGNAL")
        np.testing.assert_array_equal(blank,render(self.image,live=True,status="NO SIGNAL"))

    def test_hover_only_on_selectable_images_and_source_label_outside_video(self):
        for state in ("READY","LOST","REJECTED","GAP","STALE","FROZEN","TRACKING"):
            with self.subTest(state=state):
                live = render(self.image,live=True,status=state,**self.details)
                replay = render(self.image,live=False,status=state,hover=(90,150),**self.details)
                self.assertFalse(np.array_equal(live[:TOP],replay[:TOP]))
                changed = not np.array_equal(live[TOP:],replay[TOP:])
                self.assertEqual(changed,state in ("READY","LOST","REJECTED"))

    def test_snap_and_warning_affect_only_active_indicators(self):
        def display(status="TRACKING",**flags):
            return render(self.image,live=True,status=status,**self.details,**flags)
        plain = display()
        snap = display(snapped=True)
        np.testing.assert_array_equal(plain[:TOP+HEIGHT],snap[:TOP+HEIGHT])
        self.assertFalse(np.array_equal(plain,snap))
        warn = display(caution=True)
        np.testing.assert_array_equal(plain[:TOP],warn[:TOP])
        future = np.s_[TOP+285:TOP+315,265:295]
        self.assertFalse(np.array_equal(plain[future],warn[future]))
        np.testing.assert_array_equal(display("LOST"),display("LOST",snapped=True,caution=True))

    def test_markers_at_border_are_clipped_to_video(self):
        basic = render(self.image,live=True,status="TRACKING",**self.details)
        for x,y in ((0,0),(1919,1079)):
            details = dict(self.details,center=(x,y),prediction=(x,y),velocity=(0,-2000))
            out = render(self.image,live=True,status="TRACKING",**details)
            np.testing.assert_array_equal(basic[:TOP],out[:TOP])


if __name__=="__main__":
    unittest.main()
