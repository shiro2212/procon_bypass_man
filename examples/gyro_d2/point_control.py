"""One fixed screen target. Pure decision and scoring functions, no device I/O."""
from dataclasses import dataclass
from math import hypot, isfinite
from statistics import median

from point_model import plan

RADIUS = 5.0
EVAL_START, EVAL_END = .70, .95
LIFT = 1.00


@dataclass(frozen=True)
class Sample:
    pts: float
    received: float
    x: float                    # inferred aim, positive right and down
    y: float
    quality: float
    disagreement: float = 0.


def check_frame(frame, previous, now):
    if (not all(isfinite(v) for v in (*vars(frame).values(), now))
            or not .50 <= frame.quality <= 1.0 or not 0 <= frame.disagreement <= 3
            or hypot(frame.x, frame.y) > 95):
        raise ValueError("背景を見失ったか追跡が不一致です。")
    if (not 0 <= frame.received-frame.pts <= .025 or not 0 <= now-frame.received <= .025
            or (previous and not (.009 <= frame.pts-previous.pts <= .026
                                  and 0 < frame.received-previous.received <= .035))):
        raise ValueError("映像が遅れたか停止しました。")


def center(frames):
    return median(f.x for f in frames), median(f.y for f in frames)


def steady(frames, limit):
    if len(frames) < 5 or frames[-1].received-frames[0].received < .060:
        return False
    x, y = center(frames)
    return all(hypot(f.x-x, f.y-y) <= limit for f in frames)


class Shot:
    """One rising edge. Never infer completion from elapsed Mac time alone."""
    def __init__(self, target, trial=1, profile="standard"):
        if type(trial) is not int or not 1 <= trial <= 9999:
            raise ValueError("試行番号が範囲外です。")
        self.trial = trial
        self.target = target
        self.command = plan(*target, profile=profile)
        self.profile = profile
        self.frames = []
        self.cue = self.origin = self.first = self.stop = None
        self.trim = 0
        self.trim_request = None
        self.lift = None
        self.done = False

    def update(self, f, status, now):
        if self.done:
            raise ValueError("試験終了済みです。")
        check_frame(f, self.frames[-1] if self.frames else None, now)
        state = status['state']
        if state == "aborted":
            event = status.get("abort_event", "other")
            reason = {
                "point_stop": "操作許可の期限や新しい入力などにより補正を停止",
                "manual": "手動操作または平置き条件の変化を検出",
                "conflict": "ボタンや操作設定の競合を検出",
                "imu": "センサー値の異常または変更を検出",
                "gap": "コントローラーの受信間隔が範囲外",
                "stale": "コントローラー入力の遅れや重複を検出",
            }.get(event, "入力の中断を検出")
            raise ValueError(f"Pi #{status.get('abort_seq','?')} {event}　{reason}。"
                             f"初回書込 横{status.get('x',0)}件 縦{status.get('y',0)}件。到達は未判定です。")
        if not -.005 <= status["age"] <= .100:
            raise ValueError("Piの押下状態の時刻が範囲外です。")
        if (state not in ('idle','active','hold','release') or type(status['id']) is not int
                or status['id'] != (0 if state == 'idle' else self.trial)):
            raise ValueError("Piの試行番号または状態が不正です。")
        if state == 'idle' and self.first is not None:
            raise ValueError("Piの試行が変わりました。")
        if self.cue is None:
            if state != 'idle':
                raise ValueError("合図前に押下を検出しました。")
            self.frames.append(f)
            if f.received-self.frames[0].received < .45:
                return 'WAIT', None
            if not steady(self.frames, 1.5):
                raise ValueError("静止状態を確認できません。")
            self.cue, self.origin = now, center(self.frames)
        else:
            self.frames.append(f)
        if state == 'idle':
            if now-self.cue > 6:
                raise ValueError("6秒間押下なし。試験を終了します。")
            if hypot(*self.position(f)) > 2.5:
                raise ValueError("押下を確認する前に背景が動きました。")
            return 'PRESS', 0

        nx, _, ny, _ = self.command
        first = status['first']
        if (first is None or not self.cue-.005 <= first <= now+.005
                or self.first not in (None, first) or not 0 <= status['x'] <= nx
                or not 0 <= status['y'] <= ny or status['trim'] not in (0, self.trim)):
            raise ValueError("初回書込と押下の照合に失敗しました。")
        self.first = first
        if state == 'active':
            if self.stop is not None or now-first > .315 or status['trim']:
                raise ValueError("初回の移動終了を確認できません。")
            return 'HOLD', 0
        stop = status['stop']
        if (stop is None or self.stop not in (None, stop) or not first < stop <= now+.005
                or status['x'] != nx or status['y'] != ny):
            raise ValueError("初回の件数不足または途中解除です。")
        self.stop = stop
        if state == 'release':
            if self.lift is None or status['release'] is None or status['release'] < self.lift-.005:
                raise ValueError("判定前に解除されました。")
            self.done = True
            return 'DONE', None
        elapsed = f.received-first
        if elapsed > 1.46:
            raise ValueError("解除を確認できず、補正を停止しました。")
        if elapsed >= LIFT:
            if self.lift is None:
                self.lift = now
            return 'RELEASE', 0

        # Only correct horizontal error after actual coarse stop and a plateau.
        # Even a lost or unconfirmed request consumes the single trim opportunity.
        pulse = 0
        if nx and self.trim_request is None and f.received >= stop+.20 and elapsed <= .50:
            recent = self.frames[-6:]
            if recent[0].received >= stop+.125 and steady(recent, .85):
                x, y = center(recent)
                dx, dy = self.target
                measured = x-self.origin[0]
                error = dx-measured
                # In precision mode, leave an already stable hit alone.
                # Recheck each frame until the original trim deadline.
                if self.profile == "precision" and all(
                        hypot(dx-r.x+self.origin[0], dy-r.y+self.origin[1]) <= RADIUS
                        for r in recent):
                    return 'HOLD', 0
                if (abs(dy-y+self.origin[1]) <= 7 and measured*dx > 0
                        and 3.0 < abs(error) <= 12 and abs(measured) >= .45*abs(dx)):
                    self.trim_request = f.received
                    self.trim = pulse = -60 if error > 0 else 60
        return 'HOLD', pulse

    def position(self, f):
        ox, oy = self.origin or (0, 0)
        return f.x-ox, f.y-oy

    def score(self, status):
        if not self.done or status['state'] != 'release' or status['id'] != self.trial:
            raise ValueError("解除を確認できません。")
        if status['trim'] and (not self.trim_request or not status['trim_time']
                or not -.005 <= status['trim_time']-self.trim_request <= .055):
            raise ValueError("微調整と書込時刻の不一致です。")
        trace = [(f.received-self.first, *self.position(f)) for f in self.frames
                 if 0 <= f.received-self.first <= EVAL_END]
        return metrics(self.target, trace)


def metrics(target, trace):
    """Hold-window error vs the original target, never the post-release return."""
    tx, ty = target
    length = hypot(tx, ty)
    if (not length or not trace or not all(isfinite(v) for a in trace for v in a)
            or any(not 0 < b[0]-a[0] <= .035 for a,b in zip(trace, trace[1:]))):
        raise ValueError("軌跡の不足または欠測です。")
    samples = [(t, x, y, hypot(x-tx,y-ty), (x*tx+y*ty)/length-length)
               for t,x,y in trace if 0 <= t <= EVAL_END]
    hold = [a for a in samples if a[0] >= EVAL_START]
    if (len(hold) < 12 or hold[-1][0]-hold[0][0] < .20 or samples[0][0] > .035):
        raise ValueError("保持中の映像が不足しています。")
    x, y = (median(a[i] for a in hold) for i in (1,2))
    inside = sum(a[3] <= RADIUS for a in hold)
    error = hypot(x-tx, y-ty)
    entry = arrival = side = None
    crossings = 0
    for t, _, _, dist, along in samples:
        if dist <= RADIUS:
            if entry is None:
                entry = t
            if t-entry >= .100 and arrival is None:
                arrival = round(entry*1000, 1)
        else:
            entry = None
        if abs(along) > RADIUS:
            new = along > 0
            if side is not None and side != new:
                crossings += 1
            side = new
    return dict(x=x, y=y, dx=tx-x, dy=ty-y, error=error, inside=inside, frames=len(hold),
                hit=error <= RADIUS and inside*5 >= 4*len(hold), arrival_ms=arrival,
                overshoot=max(0., max(a[4] for a in samples)), crossings=crossings)
