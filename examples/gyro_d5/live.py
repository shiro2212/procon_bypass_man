"""Opt-in yellow practice balloon trial. Default to no device access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import shlex
import sys
from threading import Event, Lock
from time import monotonic

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[1:1] = [str(HERE.parent/name) for name in ("gyro_d4","gyro_d1","gyro_d2")]
from control import Trial
from follow import recording
from link import FollowLink
from practice import Practice
from prefetch import Prefetch
import preview
from preview_track import Click, Frame, View, stale

REFERENCE = Path.home()/"Documents/Codex/splatoon3-yolo-enemy-detection/videos/20260511-233633.mp4"
TITLE = "D5  |  Practice only  |  Horizontal gyro"


class Simulation:
    """Use only in the bounded offline self-test. No SSH or camera imports."""
    def __init__(self):
        self.decisions = []

    def poll(self):
        pass

    def idle(self):
        pass

    def grant(self,index,received,gz,*,clicked_at):
        self.decisions.append(gz if len(self.decisions)>=2 else 0)
        return "wait" if len(self.decisions)==1 else "hold"


def simulate(practice,window,point):
    link = Simulation()
    with (closing(recording(REFERENCE,*window)) as frames,
          ThreadPoolExecutor(3) as matches):
        trial = Trial(practice,link,matches,clock=lambda: pts+.015)
        for i,(pts,image) in enumerate(frames):
            view = trial.step(Frame(i,pts,image,pts+.005),Click(0,point,True) if i==0 else None)
            if view.status=="STOP":
                break
    return link.decisions


def check(practice):
    left = simulate(practice,(21900,22164,22248,370136,371536),(981,241))
    # Recheck the full fourth stripe when the initial crop cuts its end.
    clipped = simulate(practice,(20700,20700,20734,345687,346254),(1043,478))
    right = simulate(practice,(20700,20701,20734,345703,346254),(1051,477))
    if set(left)!={0,20,40,60} or any(set(case)!={0,-60} for case in (right,clipped)):
        raise RuntimeError("既存録画で左右の判定を確認できません。")
    print(f"[D5] 録画確認 OK。上段の左補正は20が{left.count(20)}枚、40が{left.count(40)}枚、60が{left.count(60)}枚。近距離の右補正は60が開始位置別に{clipped.count(-60)}枚と{right.count(-60)}枚。実機への送信なし。")


def ready_hint(hold):
    # A hint only. The press must still predate the selected frame, and
    # the same press must survive every subsequent Pi and USB check.
    if hold=="SYNC":
        return "Release RIGHT   /   Wait for READY"
    if hold=="READY":
        return "SHIFT + CLICK   /   Keep holding RIGHT"
    if hold=="RELEASE":
        return "Release RIGHT   /   Then press again"
    return "Hold RIGHT   /   Wait for green"


def draw(view,fps,hover,hold=None):
    # Keep the original captured pixels and D4 symbols, replace its preview-only headers.
    active = view.center is not None
    base = replace(view,status="TRACKING" if active else "READY")
    canvas = preview.draw(base,fps,hover if view.status=="READY" else None)
    dark,white = (32,21,13),(251,246,237)
    confirmed = view.status=="HELD" or (view.status=="READY" and hold=="READY")
    color = ((125,243,100) if confirmed else
             (130,130,255) if view.status=="STOP" else (255,225,66))
    def text(msg,x,y,scale=.55,ink=white):
        cv.putText(canvas,msg,(x,y),cv.FONT_HERSHEY_DUPLEX,scale,ink,1,cv.LINE_AA)
    cv.rectangle(canvas,(0,0),(657,63),dark,-1)
    text("D5   |   YELLOW   /   X ONLY   /   20 / 40 / 60",18,23,.48)
    text("PI WAIT" if view.status=="READY" and hold=="SYNC" else view.status,18,51,.70,color)
    hints = {"READY":ready_hint(hold),
             "CHECK":"Checking motion   /   Keep holding RIGHT",
             "ARMING":"Checking hold   /   Keep holding RIGHT",
             "HELD":"Release to stop   /   max 3 s",
             "VERIFY":"Checking motion   /   Zero command",
             "STOP":"Release D-pad    "+view.reason}
    text(hints[view.status],158,50,.54,color)
    if view.status=="READY":
        # Hide the generic D4 keyboard shortcut, which is disabled in D5.
        cv.rectangle(canvas,(0,784),(850,847),dark,-1)
        text("One yellow balloon   /   Aim for the four stripes   /   Release RIGHT to stop",20,824,.53)
    if view.status=="STOP":
        cv.rectangle(canvas,(0,784),(860,847),dark,-1)
        text("Release RIGHT   /   Select again at READY",20,824)
    return canvas


class Screen(preview.Window):
    def select(self,snap):
        # D4's S shortcut must never select a target in D5.
        pass

    def mouse(self,event,x,y,flags,data):
        if event==cv.EVENT_LBUTTONDOWN:
            self.hover = preview.mouse_to_frame(x,y)
            if flags & cv.EVENT_FLAG_SHIFTKEY:
                super().select(True)
        else:
            super().mouse(event,x,y,flags,data)

    def blank(self):
        self.clear()
        canvas = np.empty((848,1280,3),np.uint8)
        canvas[:] = (32,21,13)
        cv.putText(canvas,"D5    WAIT FOR VIDEO    /    RELEASE D-PAD",(240,426),
                   cv.FONT_HERSHEY_DUPLEX,1,(255,225,66),2,cv.LINE_AA)
        cv.imshow(TITLE,canvas)

    def show(self,view,fps,hold=None):
        canvas = draw(view,fps,self.hover,hold)
        if stale(view.frame,monotonic()):
            self.blank()
            return
        cv.imshow(TITLE,canvas)
        if view.status!="READY" or hold=="SYNC":
            self.selectable = self.arm = None
        elif self.selectable is None:
            self.arm = view.frame.index
        else:
            self.selectable = view.frame.index


class Live:
    def __init__(self):
        self.done = Event()
        self.lock = Lock()
        self.last_ui = monotonic()
        self.reset = False
        self.click = self.latest = self.hover = None

    def worker(self,source,practice,link,matches,workers):
        trial = Trial(practice,link,matches)
        trial.preview.prefetch = Prefetch(workers,matches)
        rate = preview.Rate()
        index,paused,last = 0,0,None
        reason = ""
        try:
            while not self.done.is_set():
                pts,received,_,image = source.read_color(timeout=.2 if index else 2.,
                                                        latest=not trial.preview.tracking)
                frame = Frame(index,pts,image,received,source.dropped)
                index += 1
                with self.lock:
                    click,reset,hover = self.click,self.reset,self.hover
                    self.click,self.reset = None,False
                def healthy():
                    return (not self.done.is_set() and not self.reset
                            and monotonic()-self.last_ui<=.1 and source.dropped==frame.drops)
                if reset:
                    view = trial.stop(frame,"CLEAR")
                elif monotonic()<paused:
                    link.poll()
                    view = View(frame,"STOP",reason=reason)
                else:
                    def grant_ready():
                        return healthy() and source.trim_ready(
                            received,monotonic(),dropped_at_start=frame.drops)
                    view = trial.step(frame,click,healthy=grant_ready)
                    if not healthy():
                        view = trial.stop(frame,"STALE")
                if view.status=="CHECK" and link.hint_blocked:
                    view = trial.stop(frame,"PI WAIT")
                hold = link.hold_hint() if view.status=="READY" else None
                if view.status=="READY" and hold!="SYNC":
                    trial.preview.prefetch.ready(frame,hover)
                if view.status=="STOP" and monotonic()>=paused:
                    reason = view.reason
                    paused = monotonic()+.5
                key = view.status,"PI WAIT" if hold=="SYNC" else view.reason
                if key!=last:
                    if hold=="SYNC":
                        print("[D5] PI WAIT 先押し表示の応答待ち。十字右を離し、READYに戻ってから選び直してください。")
                    elif view.reason=="REJECTED" and trial.rejection:
                        print("[D5]",*key,trial.rejection)
                    else:
                        print("[D5]",*key)
                    last = key
                with self.lock:
                    if not self.reset:
                        self.latest = view,rate.tick(),hold
        finally:
            trial.reset()

    def run(self,source,practice,link):
        ui = Screen()
        # Window.poll on macOS uses the exact Cocoa title for close events.
        preview.TITLE = TITLE
        cv.namedWindow(TITLE,cv.WINDOW_AUTOSIZE)
        ui.blank()
        ui.reset = False
        displayed = None
        cv.setMouseCallback(TITLE,ui.mouse)
        with (ThreadPoolExecutor(4) as matches, ThreadPoolExecutor(3) as workers,
              ThreadPoolExecutor(1) as pool):
            task = pool.submit(self.worker,source,practice,link,matches,workers)
            try:
                while not task.done():
                    ui.poll()
                    with self.lock:
                        self.last_ui = monotonic()
                        self.hover = ui.hover
                        if ui.reset:
                            self.latest = self.click = None
                            self.reset = True
                        elif ui.click and not self.reset and self.click is None:
                            self.click = ui.click
                        ui.reset,ui.click = False,None
                        result,self.latest = self.latest,None
                    if result:
                        displayed = result[0].frame
                        ui.show(*result)
                    if displayed is not None and (stale(displayed,monotonic()) or
                                                  source.dropped!=displayed.drops):
                        ui.blank()
                        displayed = None
                task.result()
            finally:
                self.done.set()
                cv.destroyAllWindows()


def run(practice,host):
    from capture import LiveCapture
    with FollowLink(host) as link:
        print(f"[D5] SSH時刻照合 OK（最短往復 {link.rtt:.1f}ms）。別のターミナルで次の1行を実行してください。")
        print(shlex.join(["bash",str(HERE/"run.sh"),"pi",host]))
        print("[D5] Piの準備完了後、試し撃ち場でプロコンを2秒平置き。十字キーは離してください。")
        if input("[D5] 試し撃ち場にいることを確認し、半角で D5 と入力してReturn > ").strip()!="D5":
            return
        link.attach()
        with LiveCapture(color=True) as source:
            print("[D5] READYで十字キー右だけを押し、緑の SHIFT + CLICK が出たら押したまま黄色の移動バルーンをShift＋左クリック。離すと解除。終了はEsc。")
            Live().run(source,practice,link)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--practice",action="store_true")
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--ssh")
    args = parser.parse_args(argv)
    if (args.practice and not (args.live and args.ssh)) or (args.check and (args.live or args.ssh is not None)):
        parser.error("録画確認は --check のみ、試し撃ちは --practice --live --ssh user@host を指定してください。")
    cv.setNumThreads(2)
    try:
        practice = Practice(REFERENCE)
        if args.check:
            check(practice)
        else:
            run(practice,args.ssh)
    except (KeyboardInterrupt,preview.Quit):
        pass
    except (ValueError,RuntimeError,ImportError,EOFError,OSError,cv.error) as exc:
        print(f"[D5] {exc}",file=sys.stderr)
        return 1
    finally:
        if args.practice:
            print("[D5] 十字キーを離し、別端末のPi試験をCtrl+Cで終了してサービスの復帰を確認してください。")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
