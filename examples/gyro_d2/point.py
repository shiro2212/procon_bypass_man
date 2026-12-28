"""One tabletop press per selected point. Offline by default."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time

from point_control import LIFT, Sample, Shot
from point_model import PROFILES, plan, predict
from point_session import Session, review, summary

CENTER = (960, 540)
PHRASE = dict(PRESS="\033[1;32m▶ 十字キー右だけを押し続ける\033[0m", HOLD="そのまま保持",
              RELEASE="\033[1;33m■ 離す\033[0m")


def describe(target, profile="standard"):
    x,y = target
    nx,gz,ny,gy = plan(x,y,profile)
    return (f"目標 ({960+x}, {540+y})  中央から X{x:+d}, Y{y:+d}px（右・下が正）"
            f"  GZ {gz:+d}×{nx}  GY {gy:+d}×{ny}  [{profile}]")


def report(target, status, score, requested, profile="standard"):
    verdict = '範囲内' if score['hit'] else '範囲外'
    arrival = score['arrival_ms']
    timing = 'なし' if arrival is None else f'{arrival:.1f}ms'
    result = [describe(target,profile),
              f"保持中の推定移動 ({score['x']:+.1f}, {score['y']:+.1f})px"
              f"  残り ({score['dx']:+.1f}, {score['dy']:+.1f})px",
              f"誤差 {score['error']:.2f}px　半径5px以内 {score['inside']}/{score['frames']}枚　{verdict}",
              f"USB初回書込→100ms以上続く最初の範囲内映像の受信 {timing}　"
              f"目標方向の最大超過 {score['overshoot']:.1f}px　±5pxをまたぐ通過 {score['crossings']}回",
              f"初回書込 横{status['x']}件 縦{status['y']}件　横微調整 要求{requested:+d} 実書込{status['trim']:+d}"]
    if status['startup']:
        result.append(f"起動時USB異常{status['startup']}件。復帰後の参考値、全体は保留。")
    if requested != status['trim']:
        result.append("微調整の書込を確認できず、全体は保留。")
    result.append("背景移動からの推定。終了後のPi集計も確認してください。")
    return result


def replay(record):
    if record.get('version') != 1 or not record.get('complete'):
        raise ValueError("完了した座標試験を指定してください。")
    shot = Shot(tuple(record['target']), record.get("trial", 1), record.get("profile", "standard"))
    if list(shot.command) != record['command']:
        raise ValueError("座標と指示内容が一致しません。")
    for frame, status, now, label, pulse in record['rows']:
        if shot.update(Sample(*frame),status,now) != (label,pulse):
            raise ValueError("再計算した指示と記録が一致しません。")
    if not shot.done:
        raise ValueError("解放記録がありません。")
    score = shot.score(status)
    if 'score' in record and record['score'] != score:
        raise ValueError("保持中の採点が記録と一致しません。")
    return report(shot.target,status,score,shot.trim,shot.profile)


def packet(image):
    # Stationary scenery can be still. Exact repeated samples across several
    # separate patches, despite advancing PTS, suggest a stalled video source.
    return image[120:960:13,80:1840:17].tobytes()


def _size(gray, capture):
    if gray.shape != (1080,1920):
        capture["bad_shape"] = list(gray.shape)
        raise ValueError(f"映像の解像度が変わりました。現在 {gray.shape[1]}×{gray.shape[0]}、必要 1920×1080。")


def _warmup(source, link, ui, capture, clock):
    # Nothing here sends a permit. Require a new continuous run after
    # selection. Keep the source's counters monotone for the whole session.
    start = clock()
    loss = capture["drops_at_start"] = source.dropped
    previous = None
    rates = []
    while True:
        ui.check()
        pts, received, gray = source.read(timeout=.25)
        _size(gray, capture)
        now = clock()
        if now-start > 3.0:
            raise ValueError("背景確認前に安定した60fpsの映像が25枚続きませんでした。")
        if link.status()["state"] != "idle":
            raise ValueError("緑の合図より前に操作を検出しました。")
        count = source.dropped
        if count != loss:
            previous, loss = None, count
            rates.clear()
        if (received < start or not 0 <= received-pts <= .025
                or not 0 <= now-received <= .025):
            previous = None
            rates.clear()
            continue
        if previous is not None:
            gap = pts-previous[0]
            if .009 <= gap <= .026 and 0 < received-previous[1] <= .035:
                rates.append(gap)
            else:
                rates.clear()
        previous = pts, received
        if len(rates) >= 24 and now-received <= .012:
            period = statistics.median(rates[-24:])
            if not .015 <= period <= .018:
                raise ValueError("映像は約60fpsが必要です。")
            capture.update(drops_before_tracking=loss, warmup_ms=round((now-start)*1000),
                           interval_ms=round(period*1000,3))
            return gray, loss


def _check_drops(source, baseline, capture):
    current = capture["drops_total"] = source.dropped
    if current != baseline:
        raise ValueError(f"背景追跡開始後に映像が欠落しました（開始前 {baseline}件、累計 {current}件）。")


def drive(source, link, shot, tracker_factory, ui, log, clock=time.monotonic, tell=print):
    """Single writer. UI delays never extend the lifetime of a video permit."""
    capture = log["capture"] = {}
    gray, baseline = _warmup(source, link, ui, capture, clock)
    if baseline:
        tell(f"[D2] 背景追跡前の映像欠落 {baseline}件。新しい映像25枚の連続受信を確認しました。")
    if getattr(ui, "clicked", None) is not None:
        from tracking import Tracker
        x, y, q = Tracker(ui.clicked).measure(gray)
        if q < .5 or x*x+y*y > 1.5**2:
            raise ValueError("座標を選んだときの背景から移動したため停止しました。")
    tracker = tracker_factory(gray)
    if not tracker.usable:
        raise ValueError("背景を識別できません。左右に模様の異なる壁や柱が必要です。")
    finish_frame = getattr(tracker, "finish_frame", None)
    if finish_frame is not None:
        tracker.defer_anchor = True
    initialized = clock()
    old = packet(gray)
    duplicates = 0
    last_label = ''
    last_hold = None
    while True:
        ui.check()
        pts, received, gray = source.read(timeout=.095)
        _size(gray, capture)
        _check_drops(source, baseline, capture)
        # Registration can take more than one frame. Never start the
        # stillness test on images queued during tracker initialization.
        if not shot.frames and received <= initialized:
            if clock()-initialized > .25:
                raise ValueError("背景確認後の新しい映像を取得できません。")
            continue
        pixels = packet(gray)
        duplicates = duplicates+1 if old == pixels else 0
        if duplicates >= 3:
            raise ValueError("同じ映像が連続したため停止しました。")
        old = pixels
        dx,dy,q = tracker.measure(gray)
        if getattr(tracker,"reason","ok") != "ok":
            raise ValueError("背景追跡を継続できません。")
        # AdaptiveTracker reports static background translation. Both axes
        # are negated so our coordinates increase to the right and down.
        f = Sample(pts, received, -float(dx), -float(dy), float(q),
                   0. if tracker.check_px is None else float(tracker.check_px))
        status = link.status()
        now = clock()
        if status["state"] == "aborted":
            # Keep the rejected status separate from accepted decision rows.
            log["pi_abort"] = status.copy()
        label, pulse = shot.update(f, status, now)
        # The optional D3 verifier can veto this observation. It cannot
        # create or alter a permit. Keep the original age checks below.
        verify = getattr(ui, "verify", None)
        if verify is not None and not shot.done:
            verify(f, shot.position(f), label, pulse)
            if not 0 <= clock()-received <= .025:
                raise ValueError("対象の確認中に映像の期限を超えました。")
        log['rows'].append((list(vars(f).values()),status,now,label,pulse))
        _check_drops(source, baseline, capture)
        if pulse is not None:
            ui.check()
            if (not source.trim_ready(received,clock(),dropped_at_start=baseline)
                    or not link.send(received,shot.trial,*shot.command,pulse)):
                raise ValueError("映像または通信が期限を超えました。")
        if finish_frame is not None:
            finish_frame()
        if label != last_label and label in PHRASE:
            tell(PHRASE[label])
        last_label = label
        if not shot.done:
            preview = (gray,label,shot.target,shot.position(f))
            if verify is not None and label in ("HOLD", "RELEASE"):
                # D3 only. Publish the countdown and frame atomically. Never
                # infer a release in the UI or extend a video permit.
                preview += (max(0., LIFT-(received-shot.first)),)
            ui.preview = preview
            if label == 'HOLD' and .78 <= received-shot.first <= .95:
                last_hold = gray
            continue
        score = shot.score(status)
        check = status['startup'] or shot.trim != status['trim']
        result = 'CHECK' if check else 'INSIDE' if score['hit'] else 'OUTSIDE'
        ui.preview = (last_hold,result,shot.target,(score['x'],score['y']))
        log['score'] = score
        log['complete'] = True
        return report(shot.target,status,score,shot.trim,shot.profile)


class Display:
    """OpenCV Cocoa stays on the main thread. No image leaves the Mac."""
    def __init__(self, window):
        self.window = window
        self.clicked = self.preview = None
        self.verify = None
        self.cancel = threading.Event()
        self.tick = time.monotonic()

    def check(self):
        if self.cancel.is_set() or time.monotonic()-self.tick > .18:
            raise RuntimeError("表示を閉じたか、更新が止まりました。")

    def run(self, source, link, shot, log, tracker_factory):
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            try:
                self.tick = time.monotonic()
                job = pool.submit(drive,source,link,shot,tracker_factory,self,log)
                last = None
                while not job.done():
                    self.tick = time.monotonic()
                    current = self.preview
                    self.window.show(current if current is not last else None)
                    last = current
                return job.result()
            finally:
                self.cancel.set()


def select_point(window,source,link, profile="standard"):
    print("拡大画面で狙いたい点を1回クリックしてください。十字キーにはまだ触れません。")
    start = time.monotonic()
    while time.monotonic()-start < 30:
        if link.status()['state'] != 'idle':
            raise ValueError("座標選択中に入力を検出しました。")
        pts,received,gray = source.read(latest=True)
        if gray.shape != (1080,1920):
            raise ValueError("映像は1920×1080が必要です。")
        window.show((gray,'PICK'))
        point, window.click = window.click, None
        if point is not None:
            try:
                print(describe(point,profile))
                return point, gray
            except ValueError as exc:
                print(exc)
    raise ValueError("指定時間を超えました。")


class Startup:
    """Mark the current step even if no coordinate was selected. No device data."""
    def __enter__(self):
        root = Path.home()/"pbm-gyro-logs"
        root.mkdir(mode=0o700,exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("d2-point-%Y%m%d-%H%M%S-"), dir=root))
        self.path = self.folder / "startup.txt"
        print("[D2] 数値ログ", self.folder, flush=True)
        return self

    def step(self, label):
        with self.path.open("a", encoding="utf8") as out:
            print(label,file=out)
        print(f"[D2] {label}",flush=True)

    def __exit__(self, kind, exc, tb):
        if kind:
            with self.path.open("a",encoding="utf8") as out:
                print("停止",kind.__name__,file=out)
                if isinstance(exc,(ValueError,RuntimeError)):
                    print(str(exc).splitlines()[0][:180] if str(exc) else "-",file=out)


def live(host,target,show,repeat=False, profile="standard"):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gyro_d1"))
    import cv2
    from adaptive import AdaptiveTracker
    from point_view import Window
    from point_link import PointLink
    from capture import LiveCapture
    cv2.setNumThreads(2)
    mode = "連続モード。毎回選び直します。Escで終了。" if repeat else "1回で終了。"
    print("[D2] 試し撃ち・感度＋4・平置き。緑で十字キー右だけを押し、黄で離す。"+mode)
    if show:
        print("白の十字は中央、水色の円は背景に合わせて動く目標。")
    print("異常時は即座に離して両方でCtrl+C。")
    with PointLink(host) as link:
        print(f"SSH時刻照合OK　最短往復 {link.rtt_ms:.2f}ms")
        input("Piで --aim-point を起動して2秒静置。十字キーに触れずMacでReturnを押してください。")
        with Startup() as startup:
            run_trial(link, target, show, startup, Window, LiveCapture, AdaptiveTracker, repeat=repeat, profile=profile)


def run_trial(link, target, show, startup, window_factory, capture_factory, tracker_factory, *, repeat=False, profile="standard"):
    folder = startup.folder
    startup.step("プレビューを準備中" if show else "端末表示を準備中")
    with window_factory(show) as window:
        startup.step("Piの座標試験と接続中")
        initial = link.attach()
        if initial['startup']:
            print("起動時のUSB異常から復帰。今回は参考値です。")
        startup.step("BU113の映像を準備中")
        with capture_factory() as source:
            if repeat:
                return run_series(window, source, link, startup, tracker_factory, profile=profile)
            ui = Display(window)
            if target is None:
                startup.step("クリック待ち")
                target, ui.clicked = select_point(window,source,link,profile)
            shot = Shot(target,profile=profile)
            startup.step("座標確定・背景を確認中")
            log = dict(version=1, profile=profile, target=target, command=list(shot.command), rows=[],
                       complete=False, rtt_ms=link.rtt_ms)
            try:
                lines = ui.run(source,link,shot,log,tracker_factory)
            except BaseException as exc:
                log.update(complete=False, failure=type(exc).__name__, drops_at_stop=source.dropped)
                raise
            finally:
                link.close()
                (folder/'point.json').write_text(json.dumps(log,allow_nan=False),encoding="utf8")
        if lines != replay(log):
            raise ValueError("判定を再現できません。")
        print(*lines,sep="\n")
        (folder/'summary.txt').write_text("\n".join(lines)+"\n", encoding="utf8")
        print("[D2] 1回終了。PiでCtrl+C。")
        if show:
            window.show(ui.preview)
            end = time.monotonic()+4.
            while time.monotonic()<end:
                window.show()


def next_click(window, source, link, clock=time.monotonic, profile="standard"):
    """No command while choosing. A stale click never carries to another shot."""
    window.click = None
    while True:
        pts, received, gray = source.read(latest=True, timeout=.5)
        _size(gray, {})
        ready = link.ready()
        fresh = 0 <= received-pts <= .025 and 0 <= clock()-received <= .025
        if not ready or not fresh:
            window.show((gray, 'RELEASE' if not ready else 'WAIT'))
            window.click = None
            continue
        window.show((gray, 'PICK'))
        target, window.click = window.click, None
        if target is None:
            continue
        window.show((gray, 'WAIT', target))
        try:
            label = describe(target,profile)
            index = link.begin_trial()
        except ValueError as exc:
            print("[D2]", exc)
            continue
        print(f"[D2] {index:02d}　{label}　背景確認中")
        return index, target, gray


def one_click(session, window, source, link, tracker_factory, index, target, clicked, profile="standard", *, verify=None):
    """Keep an interrupted click for diagnosis, never as an aim measurement."""
    session.begin(index)
    shot = Shot(target,index,profile)
    ui = Display(window)
    ui.clicked = clicked
    ui.verify = verify
    record = dict(version=1, profile=profile, trial=index, target=target, command=list(shot.command),
                  rows=[], complete=False, rtt_ms=link.rtt_ms)
    lines = ["中断。到達は未判定です。"]
    try:
        lines = ui.run(source,link,shot,record,tracker_factory)
        if lines != replay(record):
            raise ValueError("判定を再現できません。")
    except BaseException as exc:
        record.update(complete=False, failure=type(exc).__name__, drops_at_stop=source.dropped)
        record.pop("score", None)
        if isinstance(exc, (ValueError, RuntimeError)):
            lines = [f"中断。{exc}　十字キーを離してください。"]
        # Only a data rejection can return to the picker. A lost connection,
        # recording failure, closed UI or failed replay ends the session.
        if (not isinstance(exc, ValueError) or shot.done or not link.opened
                or "bad_shape" in record.get("capture", {})):
            link.close()
            raise
        print("[D2]", lines[0], flush=True)
    finally:
        window.result = session.save(record, lines)
    if record["complete"]:
        if verify is None:
            print(*lines[1:5], sep="\n")
        return ui.preview
    return (ui.preview[0] if ui.preview else clicked, "ABORT")


def run_series(window, source, link, startup, tracker_factory, *, clock=time.monotonic, profile="standard"):
    session = Session(startup.folder)
    startup.step("連続モード。水色の枠内をクリック。緑で十字右を押し続け、黄で離します。Escで終了。")
    try:
        while True:
            window.round_no = len(session.results)+1
            index, target, gray = next_click(window,source,link,clock,profile)
            window.round_no = index
            preview = one_click(session,window,source,link,tracker_factory,index,target,gray,profile)
            window.show(preview)
            end = clock()+.85
            # Drain the camera and status channel during the result display.
            # No permit is sent until a fresh, accepted click and a new cue.
            while clock() < end:
                _, _, frame = source.read(latest=True,timeout=.5)
                _size(frame, {})
                link.ready()
                window.show()
            if index == 9999:
                print("[D2] 試行番号の上限に達しました。")
                break
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print(*summary(session.results),sep="\n")
        print("[D2] 連続モード終了。十字キーを離し、PiでCtrl+C。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="D2 平置きの指定座標試験。オプションなしは計画表示だけ。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true')
    mode.add_argument('--replay',type=Path,metavar="DIR")
    option = parser.add_mutually_exclusive_group()
    option.add_argument('--pixel',nargs=2,type=int,metavar=('X','Y'))
    option.add_argument('--offset',nargs=2,type=int,metavar=('DX','DY'))
    option.add_argument('--pick',action='store_true',help="プレビューをクリックして選択")
    parser.add_argument('--repeat',action='store_true',help="--pick で1回ずつ選び直す。Escで終了")
    parser.add_argument('--profile', choices=PROFILES, help="precision は実験用。横30〜45pxを12件に分ける")
    parser.add_argument('--ssh')
    parser.add_argument('--no-window',action='store_true')
    args = parser.parse_args(argv)
    if args.repeat and not args.pick:
        parser.error("--repeat は --live --ssh 接続先 --pick と一緒に指定してください。")
    if ((args.live != bool(args.ssh)) or (args.pick and (not args.live or args.no_window))
            or (args.replay and (args.pixel or args.offset or args.profile)) or (args.no_window and not args.live)):
        parser.error("実機は --live と --ssh の両方が必要です。--pick には表示も必要です。再集計は --replay DIR のみ。")
    if args.replay:
        print(*review(args.replay,replay),sep='\n')
        return
    profile = args.profile or "standard"
    if args.pick:
        target = None
    else:
        target = tuple(v-c for v,c in zip(args.pixel,CENTER)) if args.pixel else tuple(args.offset or (30,-19))
        print(describe(target,profile))
    if args.live:
        return live(args.ssh,target,not args.no_window,repeat=args.repeat,profile=profile)
    print("計画のみ。機器への接続・操作なし。予測値 (%+.2f, %+.2f)px" % predict(*plan(*target,profile=profile)))


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        sys.exit("終了。十字キーを離し、Piで試験中ならCtrl+C。")
    except (ValueError,RuntimeError,ImportError,OSError,LookupError,TypeError) as exc:
        sys.exit(f"保留。{exc}\n十字キーを離し、Piで試験中ならCtrl+C。")
