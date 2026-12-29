"""Opt-in Mac video preview, or a bounded replay. No controller interface."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
import sys
from threading import Event, Lock
from time import monotonic

import cv2 as cv
import numpy as np

from follow import recording
from preview_track import Click, Frame, PICKABLE, Preview, View, stale
from preview_view import mouse_to_frame, render

TITLE = "D4  |  Balloon preview  |  NO OUTPUT"


def options(argv):
    parser = argparse.ArgumentParser(description="D4 バルーン追跡の映像表示専用",allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live",action="store_true",help="MacのBU113から映像だけを取得")
    source.add_argument("--replay",type=Path,help="ローカル録画ファイル")
    parser.add_argument("--window",type=int,nargs=5,metavar=("SEEK","FIRST","LAST","T0_MS","T1_MS"))
    parser.add_argument("--click",type=int,nargs=2,metavar=("X","Y"),help="録画の開始画像上の中心座標")
    parser.add_argument("--snap",action="store_true",help="録画の --click を輪郭から補正")
    parser.add_argument("--headless",action="store_true",help="録画の画面描画だけをメモリ内で確認")
    args = parser.parse_args(argv)
    if args.live and (args.window or args.click or args.headless or args.snap):
        parser.error("--live は単独で指定してください。")
    if not args.live and not args.window:
        parser.error("録画には --window が必要です。")
    if args.headless and not args.click:
        parser.error("--headless には --click が必要です。")
    if args.snap and not args.click:
        parser.error("--snap には --click が必要です。")
    if args.click and not (0<=args.click[0]<1920 and 0<=args.click[1]<1080):
        parser.error("録画の1920×1080の範囲を指定してください。")
    return args


class Rate:
    def __init__(self):
        self.recent = deque(maxlen=31)

    def tick(self):
        self.recent.append(monotonic())
        dt = self.recent[-1]-self.recent[0]
        if dt>0:
            return (len(self.recent)-1)/dt


def draw(view,fps,hover):
    frame = view.frame
    age = None if frame.received is None else (monotonic()-frame.received)*1000
    return render(frame.image,live=age is not None,status=view.status,
                  center=view.center,height=view.height,velocity=view.velocity,
                  prediction=view.prediction,fps=fps,cost_ms=view.cost_ms,
                  age_ms=age,drops=frame.drops,hover=hover,snapped=view.snapped,
                  caution=view.caution)


def visible():
    # Cocoa can return -1 even when the window is open.
    if sys.platform=="darwin":
        from AppKit import NSApplication
        return any(str(w.title())==TITLE and w.isVisible() and not w.isMiniaturized()
                   for w in NSApplication.sharedApplication().windows())
    return cv.getWindowProperty(TITLE,cv.WND_PROP_VISIBLE)>0


class Quit(Exception):
    pass


class Window:
    def __init__(self):
        self.selectable = self.arm = self.hover = self.click = None
        self.reset = False

    def mouse(self,event,x,y,flags,data):
        self.hover = mouse_to_frame(x,y)
        if event==cv.EVENT_RBUTTONDOWN:
            self.clear()
        elif event==cv.EVENT_LBUTTONDOWN:
            self.select(bool(flags & cv.EVENT_FLAG_SHIFTKEY))

    def select(self,snap):
        if (self.selectable is not None and self.hover is not None
                and not self.reset and self.click is None):
            self.click = Click(self.selectable,self.hover,snap)
            self.selectable = None

    def clear(self):
        self.click = self.selectable = self.arm = None
        self.reset = True

    def show(self,view,fps=None,*,blank="NO SIGNAL"):
        if view is None:
            self.selectable = self.arm = None
            cv.imshow(TITLE,render(None,live=True,status=blank))
            return
        canvas = draw(view,fps,self.hover)
        if stale(view.frame,monotonic()):
            self.clear()
            self.show(None,blank="STALE")
            return
        cv.imshow(TITLE,canvas)
        if view.status not in PICKABLE:
            self.selectable = self.arm = None
        elif self.selectable is None:
            # Drain callbacks from the previous non-selectable screen first.
            self.arm = view.frame.index
        else:
            self.selectable = view.frame.index

    def poll(self,ms=1):
        key = cv.waitKey(ms)&255
        if key in (27,ord("q"),ord("Q")) or not visible():
            raise Quit
        if key in (ord("r"),ord("R")):
            self.clear()
        elif key in (ord("s"),ord("S")):
            self.select(True)
        if self.arm is not None and not self.reset:
            self.selectable,self.arm = self.arm,None


@contextmanager
def window():
    cv.namedWindow(TITLE,cv.WINDOW_AUTOSIZE)
    try:
        ui = Window()
        cv.setMouseCallback(TITLE,ui.mouse)
        yield ui
    finally:
        try:
            cv.destroyWindow(TITLE)
        except cv.error:
            pass  # Already closed with the window button.


class Live:
    """One FIFO tracker. Only the latest completed result goes to HighGUI."""
    def __init__(self):
        self.lock = Lock()
        self.done = Event()
        self.latest = self.click = None
        self.reset = False

    def process(self,source,match_pool):
        tracker,rate = Preview(match_pool=match_pool),Rate()
        index,last_status = 0,None
        try:
            while not self.done.is_set():
                pts,received,_,image = source.read_color(
                    timeout=.2 if index else 2.,latest=not tracker.tracking)
                frame = Frame(index,pts,image,received,source.dropped)
                index += 1
                with self.lock:
                    click,reset = self.click,self.reset
                    self.click,self.reset = None,False
                if reset:
                    tracker.clear()
                view = tracker.feed(frame,click)
                if source.dropped!=frame.drops:
                    tracker.clear("GAP")
                    view = View(frame,"GAP")
                fps = rate.tick()
                with self.lock:
                    if not self.reset:  # Discard a result computed across a reset.
                        self.latest = view,fps
                if view.status!=last_status and view.status not in ("TRACKING","READY"):
                    print(f"[D4] {view.status}  {view.reason}")
                last_status = view.status
        finally:
            tracker.clear()

    def exchange(self,ui):
        with self.lock:
            if ui.reset:
                self.latest = self.click = None
                self.reset = True
            elif ui.click and self.click is None and not self.reset:
                self.click = ui.click
            ui.reset,ui.click = False,None
            result,self.latest = self.latest,None
            return result

    def run(self,source,ui):
        ui.show(None)
        frame = None
        with ThreadPoolExecutor(max_workers=3) as matches, ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(self.process,source,matches)
            try:
                while not worker.done():
                    ui.poll()
                    if frame:
                        expired = stale(frame,monotonic())
                        gap = source.dropped!=frame.drops
                        if expired or gap or ui.reset:
                            status = "STALE" if expired else "GAP" if gap else "CLEARING"
                            ui.show(None,blank=status)
                            ui.clear()
                            frame = None
                    result = self.exchange(ui)
                    if result:
                        view,fps = result
                        frame = view.frame
                        if source.dropped!=frame.drops:
                            ui.clear()
                            ui.show(None,blank="GAP")
                            frame = None
                        else:
                            ui.show(view,fps)
                worker.result()
            finally:
                self.done.set()


def live():
    # The device module is never imported on the replay or help paths.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gyro_d1"))
    from capture import LiveCapture
    print("[D4] 映像のみ。左クリックで選択、Shift＋左クリックかSで中心補正、右クリックかRで解除、Escで終了。")
    with LiveCapture(color=True) as source, window() as ui:
        Live().run(source,ui)


def replay(args,ui=None):
    first = args.window[1]
    rate = Rate()
    costs = []
    tracked = predictions = cautions = total = 0
    with closing(recording(args.replay,*args.window)) as images, ThreadPoolExecutor(max_workers=3) as matches:
        tracker = Preview(match_pool=matches)
        for index,(pts,image) in enumerate(images,first):
            frame = Frame(index,pts,image)
            click = None
            if index==first:
                if args.click:
                    click = Click(index,tuple(args.click),args.snap)
                else:
                    while not ui.click:
                        ui.show(View(frame,"READY"))
                        ui.poll(16)
                        ui.reset = False
                next_time = monotonic()
            else:
                next_time += pts-previous
            previous = pts
            if ui:
                if ui.reset:
                    tracker.clear()
                click = click or ui.click
                ui.reset,ui.click = False,None
            view = tracker.feed(frame,click)
            fps = rate.tick()
            if view.reason:
                print(f"[D4] {view.status}  {view.reason}")
            total += 1
            tracked += int(view.center is not None)
            predictions += int(view.prediction is not None)
            cautions += int(view.caution)
            if view.cost_ms is not None:
                costs.append(view.cost_ms)
            if ui is None:
                draw(view,fps,None)
            else:
                ui.show(view,fps)
                ui.poll(max(1,min(26,round((next_time-monotonic())*1000))))
    print(f"[D4] 追跡 {tracked}/{total}枚　100ms先の予測 {predictions}枚（うち注意 {cautions}枚）")
    if costs:
        median,p95 = np.percentile(costs,[50,95])
        print(f"[D4] 追跡時間　中央値 {median:.2f}ms　95%点 {p95:.2f}ms")
    return 0 if tracked else 1


def main(argv=None):
    args = options(argv)
    cv.setNumThreads(2)
    try:
        if args.live:
            live()
        elif args.headless:
            return replay(args)
        else:
            with window() as ui:
                return replay(args,ui)
    except (KeyboardInterrupt,Quit):
        pass
    except (RuntimeError,ValueError,ImportError,OSError,cv.error) as exc:
        print(f"[D4] {exc}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
