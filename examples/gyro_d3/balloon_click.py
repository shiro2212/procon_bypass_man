"""Pick one confirmed practice balloon. All operation requires --live and --ssh."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2 as cv
import numpy as np

from click_lock import History, Lock, assess, choose, same_axes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"gyro_d1"))
import point
import point_view as view
from point_session import Session, _save
from point_control import EVAL_START, EVAL_END

SCALE = 2
LEFT, UPPER = 960-view.W,540-view.H
WIDTH, HEIGHT = view.W*view.K,view.H*view.K
PALETTE = dict(PICK=view.BLUE, RANGE=view.AMBER, CENTER=view.GREEN, WAIT=view.MUTED)


def mouse_to_frame(x,y):
    if 0<=x<WIDTH and view.TOP<=y<view.TOP+HEIGHT:
        return LEFT+x//SCALE, UPPER+(y-view.TOP)//SCALE


def render(frame, candidates, ready, hover=None, last=None, monitor=False):
    image = np.full((view.TOP+HEIGHT+55,WIDTH,3),view.INK,dtype=np.uint8)
    canvas = image[view.TOP:view.TOP+HEIGHT]
    cv.resize(frame[UPPER:UPPER+HEIGHT//2,LEFT:LEFT+WIDTH//2],
              (WIDTH,HEIGHT),dst=canvas,interpolation=cv.INTER_LINEAR)
    def put(label,xy,color=view.TEXT,size=.61):
        cv.putText(image,label,xy,cv.FONT_HERSHEY_DUPLEX,size,color,1,cv.LINE_AA)

    selected = choose(candidates,hover)
    any_pick = any(c.state=="PICK" for c in candidates)
    title = ("PREVIEW  /  NO OUTPUT" if monitor else "RELEASE D-PAD" if not ready else
             "CLICK BLUE BOX" if any_pick else "MOVE NEAR CENTER")
    put("D3    /    BALLOON",(20,38),view.TEXT,.68)
    put(title,(285,38),view.BLUE if ready else view.AMBER,.74)
    put("2x   /   ESC quit",(655,38),view.MUTED,.54)
    cv.rectangle(canvas, (WIDTH//2-120,HEIGHT//2-76),(WIDTH//2+120,HEIGHT//2+66),view.MUTED,1)
    for candidate in candidates:
        d = candidate.box
        x,y = round(SCALE*(d.x-LEFT)), round(SCALE*(d.y-UPPER))
        u,v = round(d.w),round(d.h)
        color = PALETTE[candidate.state]
        cv.rectangle(canvas,(x-u,y-v),(x+u,y+v),color,3 if candidate is selected else 1)
        cv.circle(canvas,(x,y),10,color,2,cv.LINE_AA)
        cv.circle(canvas,(x,y),2,color,-1)
        label = dict(PICK="CLICK", RANGE="RANGE", CENTER="CENTERED", WAIT="...")[candidate.state]
        cv.putText(canvas,label,(max(1,x-u+3),max(19,y-v+20)),cv.FONT_HERSHEY_DUPLEX,
                   .53,color,1,cv.LINE_AA)
    for color,w in ((view.INK,5),(view.TEXT,2)):
        cv.drawMarker(canvas,(WIDTH//2,HEIGHT//2),color,cv.MARKER_CROSS,24,w)
    foot = "ONLY CLICK BLUE   /   KEEP D-PAD RELEASED" if ready else "RELEASE AND WAIT"
    if monitor:
        foot = "CLICK TO INSPECT ONLY   /   NO PI CONNECTION"
    if selected:
        b = selected.box
        foot = f"CENTER    X{b.x-960:+.1f}    Y{b.y-540:+.1f} px"
    elif last:
        foot = "LAST    "+view.LABELS[last["verdict"]]
        if last.get("error") is not None:
            name = "EST." if last.get("estimate") else "GAP"
            foot += f"    {name}  {last['error']:.2f} px"
    put(foot,(20,view.TOP+HEIGHT+35),view.TEXT)
    return image


def _same_pick(previous, current):
    """Require agreement on the visible target and both center estimates."""
    if previous is None or not same_axes(previous.command_target,current.command_target):
        return False
    for a,b in ((previous.box,current.box),
                (previous.original or previous.box,current.original or current.box)):
        if not (np.hypot(a.x-b.x,a.y-b.y)<=4 and .8<=b.w/a.w<=1.25 and .8<=b.h/a.h<=1.25):
            return False
    return True


class Window(view.Window):
    def __init__(self):
        super().__init__(True)
        self.boxes = ()

    def _mouse(self,event,x,y,flags,param):
        if not self.picking:
            return
        self.hover = mouse_to_frame(x,y)
        if event==cv.EVENT_LBUTTONDOWN:
            candidate = choose(self.boxes,self.hover)
            if candidate:
                self.click = candidate,self.hover
                self.picking = False

    def show(self,preview=None):
        if preview and preview[1] in ("INSIDE","OUTSIDE","CHECK"):
            # The underlying integer D2 score never overrides D3 verification.
            verdict = "CHECK"
            if self.result and self.result["round"]==self.round_no:
                verdict = self.result["verdict"]
            preview = (preview[0],verdict,*preview[2:])
        super().show(preview)

    def picker(self,frame,candidates,ready,monitor=False):
        active = ready and any(c.state=="PICK" for c in candidates)
        entering = active and not self.picking
        previous = self.boxes
        self.boxes = tuple(candidates) if active else ()
        self.click = None
        if not active:
            self.picking = False
        cv.imshow(view.TITLE,render(frame,candidates,ready,self.hover,self.result,monitor))
        self.show()
        if entering:
            self.picking = True
        if self.click:
            # HighGUI can deliver a click on the preceding picture as it
            # pumps the next picture. Never transfer it to a newly blue box.
            current,mouse = self.click
            if not _same_pick(choose(previous,mouse),current):
                self.click = None
                self.picking = active
                print("[D3] 表示の切り替わりで対象を確認できません。水色の枠を選び直してください。")
        return self.click


def select(window,source,link,clock=time.monotonic,*,edges=False):
    history = History(edges=edges)
    dropped = source.dropped
    while True:
        pts,received,gray,bgr = source.read_color(latest=True,timeout=.5)
        ready = link.ready() if link else True
        if (not ready or dropped!=source.dropped or not 0<=received-pts<=.025
                or not 0<=clock()-received<=.025):
            history = History(edges=edges)
            dropped = source.dropped
            window.picker(bgr,[],False,link is None)
            continue
        candidates = history.feed(pts,bgr)
        pick = window.picker(bgr,candidates,True,link is None)
        if not pick:
            continue
        item,mouse = pick
        history = History(edges=edges)
        if (not 0<=clock()-received<=.025 or not source.trim_ready(
                received,clock(),dropped_at_start=dropped) or choose(candidates,mouse)!=item):
            print("[D3] クリック時の映像が古いため選び直してください。")
            continue
        label = point.describe(item.command_target,"precision")
        print(f"[D3] クリック {mouse} → 中心 ({item.box.x:.2f}, {item.box.y:.2f})")
        if link is None:
            print("[D3] 確認のみ。",label)
            continue
        window.show((gray,"WAIT",item.command_target))
        try:
            index = link.begin_trial()
        except ValueError as exc:
            print("[D3]",exc)
            continue
        print(f"[D3] {index:02d}　{label}　背景とバルーンを確認中")
        return index,Lock(item,mouse,bgr,source),gray


def describe_score(trial,score):
    state = score["state"]
    header = f"[D3] #{trial:02d} 画面中央　"
    if state=="CHECK":
        estimate = score.get("estimated_error")
        extra = "" if estimate is None else f"　背景からの推定誤差 {estimate:.2f}px（採点外）"
        if score.get("rim"):
            rim = score["rim"]
            extra += (f"　外周の推定誤差 {rim['error']:.2f}px"
                      f"（X{rim['dx']:+.2f} Y{rim['dy']:+.2f}、採点外）")
        return header+"参考　"+score["reason"]+extra
    if state=="ABORT":
        return header+"中断。次は別のクリックが必要です。"
    return (header+("範囲内" if state=="INSIDE" else "範囲外")
            +f"　中心の誤差 {score['error']:.2f}px　残り X{score['dx']:+.2f} Y{score['dy']:+.2f}"
             f"　5px以内 {score['inside']}/{score['frames']}枚　背景推定 {score['estimated_error']:.2f}px")


def describe_view(view_data):
    if not view_data:
        return "[D3] 照準表示との距離は未計測です。"
    if view_data.get("disagreement"):
        return "[D3] 参考値も保留。背景・直接検出・外周の推定位置と一致しません。"
    center, gap = view_data["screen"],view_data["relative"]
    detail = (f"色と輪郭の推定で画面中央まで {center['error']:.2f}px" if center else "色と輪郭の推定は不安定")
    if gap:
        detail += (f"　赤紫の点からバルーンまで {gap['error']:.2f}px"
                   f"（X{gap['dx']:+.2f} Y{gap['dy']:+.2f}）")
    else:
        detail += "　照準表示との距離は未計測"
    return "[D3] 参考　"+detail+"。着弾は未判定です。"


def measure_view(held_view,record,score):
    """Only after a clean release. No access to the link or control decisions."""
    try:
        if not record.get("complete") or "estimated_error" not in score:
            return None
        first = record["rows"][-1][1]["first"]
        times = [r[0][1] for r in record["rows"] if EVAL_START<=r[0][1]-first<=EVAL_END]
        diagnostic = held_view.after_release(times)
        if diagnostic and diagnostic["screen"]:
            # A similar silhouette can produce a plausible but wrong peak.
            # Background agreement is required, and every other available
            # estimate can veto the diagnostic. This never promotes a score.
            found = diagnostic["screen"]
            checks = [score.get("background")]
            if "dx" in score:
                checks.append(score)
            if score.get("rim"):
                checks.append(score["rim"])
            if not all(ref and np.hypot(found["dx"]-ref["dx"],found["dy"]-ref["dy"])<=3
                       for ref in checks):
                diagnostic.update(screen=None,relative=None,disagreement=True)
        return diagnostic
    finally:
        held_view.clear()


class TrialLog(Session):
    def save(self,record,lines):
        # Retain the original D2 trace and report in their own format.
        super().save(record,lines)
        obs = self.lock.export()
        score = assess(record,obs)
        if "estimated_error" in score:
            # This can only downgrade a score. Correlation runs after
            # physical release, without access to the command channel.
            rim = self.lock.rim.summarize(record["rows"][-1][1]["first"])
            if rim:
                score["rim"] = rim
                if "dx" in score and np.hypot(rim["dx"]-score["dx"],rim["dy"]-score["dy"])>3:
                    score.update(state="CHECK",reason="中心と外周の推定が不一致")
        self.lock.rim.samples.clear()
        diagnostic = measure_view(self.lock.held_view,record,score)
        trial = record["trial"]
        item = dict(round=trial,target=record["target"],verdict=score["state"],
                    error=score.get("error",score.get("estimated_error")),
                    estimate="error" not in score,arrival_ms=None)
        _save(self.folder/"balloon.json",json.dumps(dict(version=1,trial=trial,**obs,score=score,display_diagnostic=diagnostic),
                                                     ensure_ascii=False,allow_nan=False))
        print(describe_score(trial,score),flush=True)
        if record.get("complete"):
            print(describe_view(diagnostic),flush=True)
        self.scores.append(score)
        _save(self.root/"balloons.txt",self.totals()+"\n")
        return item

    def totals(self):
        c = Counter(s["state"] for s in self.scores)
        return (f"[D3] 全{len(self.scores)}回　画面中央5px以内 {c['INSIDE']}　範囲外 {c['OUTSIDE']}"
                f"　参考 {c['CHECK']}　中断 {c['ABORT']}　Pi集計と照合してください。")

    def __init__(self,root):
        super().__init__(root)
        self.scores = []
        self.lock = None


def series(window,source,link,tracker,session,clock=time.monotonic,*,edges=False):
    try:
        while len(session.scores)<9999:
            window.round_no = len(session.scores)+1
            index,lock,gray = select(window,source,link,clock,edges=edges)
            window.round_no = index
            session.lock = lock
            preview = point.one_click(session,window,source,link,tracker,index,
                                      lock.candidate.command_target,gray,"precision",verify=lock)
            session.lock = None
            del gray, lock
            window.show(preview)
            until = clock()+.85
            while clock()<until:
                _,_,frame = source.read(latest=True,timeout=.5)
                point._size(frame,{})
                link.ready()
                window.show()
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print(session.totals(),flush=True)


def live(host, *, edges=False):
    from adaptive import AdaptiveTracker
    from capture import LiveCapture
    from point_link import PointLink
    print("[D3] 試し撃ち専用。竹乙、感度＋4、平置き。自動射撃なし。")
    print("[D3] 白い十字は映像の中央。ゲームの照準表示との距離は別に確認します。")
    print("水色の枠内をクリック。緑の PRESS で十字右だけを押し、黄の RELEASE で離す。")
    print("異常時は即座に離す。EscでMac終了、PiはCtrl+C。")
    with PointLink(host) as link:
        print(f"[D3] SSH時刻照合OK　最短往復 {link.rtt_ms:.2f}ms")
        input("別端末でPiの --aim-point を起動し、2秒静置。十字キーに触れずMacでReturn。")
        root = Path.home()/"pbm-gyro-logs"
        root.mkdir(mode=0o700,exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("d3-click-%Y%m%d-%H%M%S-"),dir=root))
        print("[D3] 数値ログ",folder)
        with Window() as window:
            if link.attach()["startup"]:
                print("[D3] 起動時USB異常から復帰。今回は参考値です。")
            with LiveCapture(color=True) as source:
                series(window,source,link,AdaptiveTracker,TrialLog(folder),edges=edges)


def main(argv=None):
    cmd = argparse.ArgumentParser(description="試し撃ちの静止バルーンを1クリックずつ確認します。",allow_abbrev=False)
    cmd.add_argument("--live",action="store_true",required=True,help="BU113を使用")
    cmd.add_argument("--edges",action="store_true",help="正面の左右の輪郭で中心を最大4px補正する試験")
    mode = cmd.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview",action="store_true",help="BU113で認識だけを確認。Pi接続なし")
    mode.add_argument("--ssh",help="試し撃ち専用。Pi・十字右の押下が必要")
    args = cmd.parse_args(argv)
    if not (args.preview or args.ssh):
        cmd.error("接続先が空です。")
    cv.setNumThreads(2)
    if args.edges:
        print("[D3] 正面の輪郭補正あり。元の検出から最大4px。")
    if args.ssh:
        live(args.ssh, edges=args.edges)
    else:
        from capture import LiveCapture
        print("[D3] 認識確認のみ。クリックで中心を表示。Escで終了。")
        with Window() as window, LiveCapture(color=True) as source:
            select(window,source,None,edges=args.edges)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        sys.exit("終了。十字右を離し、Piの試験中はCtrl+C。")
    except (OSError,RuntimeError,ValueError,ImportError,LookupError,TypeError,cv.error) as exc:
        sys.exit(f"保留。{exc}\n十字右を離し、Piの試験中はCtrl+C。")
