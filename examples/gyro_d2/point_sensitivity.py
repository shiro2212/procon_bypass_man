"""Synthetic D2 horizontal trials. Runs the real decision/score loop, no I/O.

Use beside point_benchmark.py, which compares actual initial pulses. Here every
trajectory, timestamp and acknowledgement is generated. Nothing is sent.
"""
import argparse
from itertools import product
import json
from math import isfinite

from point_control import RADIUS, Sample, Shot
from point_model import PROFILES


# Historical moving-frame counts by USB report count. No frequency weights.
STEPS = {6: (4, 5, 6), 12: (9, 10, 11)}
# A nominal 30 px over 5 steps at 160 counts gives .0375 px/count/step.
# Low case assumes 27 px over 10 steps at 80 counts. High case approximates
# the per-step gain in the recent diagonal diagnostics. Neither transfer is
# validated across all strengths, directions, or report counts.
GAINS = (.03375, .03750, .04400)
# A confirmed write may have little visible effect. Observed plateau changes
# included near-zero and ~2.5-2.6 px. These are scenarios, not causal fits.
RESPONSES = (0., 2.5, 2.6)
NOTICE = (
    "水平のみの合成試験。実測の成功率や発生確率を示さない。",
    "過去の観測を参考に6件は4/5/6段、12件は9/10/11段。各条件を1回ずつ比較。",
    "仮定は60fps、初動100ms、微調整要求後16msで書込確認、書込後105msで指定量を反映。"
    "縦ずれ・測定ノイズ・通信障害なし。応答0pxも書込済みとして扱う。",
)


def simulate(x, profile, gain, steps, response):
    """Test one plateau and one possible trim through Shot.update and Shot.score."""
    if type(x) is not int or not 30 <= abs(x) <= 45:
        raise ValueError("比較対象は左右30〜45pxです。")
    shot = Shot((x, 0), profile=profile)
    count, gz, _, _ = shot.command
    if (type(steps) is not int or steps not in STEPS[count] or
            type(gain) not in (float, int) or not isfinite(gain) or gain <= 0 or
            type(response) not in (float, int) or not isfinite(response) or response < 0):
        raise ValueError("ゲイン・段数・微調整応答の指定が不正です。")
    first = 1.
    stop = first + count / 75
    release = first + 1.2
    trim = 0
    write = None
    initial = -gz * gain * steps
    for i in range(-36, 74):
        t = first + i / 60
        # First change at +6 frames. Each subsequent visible step adds
        # the same delta. The USB report count need not equal the step count.
        pos = -gz * gain * max(0, min(steps, i-5))
        if write is not None and t >= write + .105:
            pos -= trim / 60 * response
        state = ("idle" if i < 0 else "active" if t < stop else
                 "hold" if t < release else "release")
        ack = write is not None and t >= write
        status = dict(id=int(i >= 0), state=state, age=.0, y=0,
                      x=max(0, min(count, 1 + i*75//60)),
                      first=first if i >= 0 else None, stop=stop if t >= stop else None,
                      release=release if t >= release else None,
                      trim=trim if ack else 0, trim_time=write if ack else None)
        frame = Sample(t-.008, t, pos, 0., 1.)
        _, pulse = shot.update(frame, status, t+.002)
        if pulse:
            if write is not None or abs(pulse) != 60:
                raise ValueError("微調整の件数または強度が想定外です。")
            trim, write = pulse, t+.016
        if shot.done:
            score = shot.score(status)
            return dict(x=x, profile=profile, reports=count, gz=gz, gain=gain,
                        steps=steps, response_px=response, initial_px=initial,
                        before_px=abs(x-initial), trim=trim, after_px=score["error"],
                        hit=score["hit"], arrival_ms=score["arrival_ms"])
    raise ValueError("模擬試験が完了しませんでした。")


def sweep(x):
    for profile, gain, response in product(PROFILES, GAINS, RESPONSES):
        steps = STEPS[Shot((x, 0), profile=profile).command[0]]
        for n in steps:
            yield simulate(x, profile, gain, n, response)


def describe(rows):
    yield "目標px　方式　ゲイン(px/count/段)　微調整要求　初回圏内　保持圏内（応答0/2.5/2.6px）　2.5px応答時最大誤差"
    for x in dict.fromkeys(r["x"] for r in rows):
        for profile, gain in product(PROFILES, GAINS):
            group = [r for r in rows if (r["x"], r["profile"], r["gain"]) == (x,profile,gain)]
            by = [[r for r in group if r["response_px"] == v] for v in RESPONSES]
            n = len(by[0])
            trims = sum(bool(r["trim"]) for r in by[0])
            initial = sum(r["before_px"] <= RADIUS for r in by[0])
            hits = "  ".join(f"{sum(r['hit'] for r in b)}/{n}" for b in by)
            worst = max(r["after_px"] for r in by[1])
            yield f"{x:+3d}  {profile:9}  {gain:.5f}     {trims}/{n}     {initial}/{n}   {hits}   {worst:.2f}px"


def main(argv=None):
    parser = argparse.ArgumentParser(description="D2水平感度分析。合成映像座標と模擬応答のみ。")
    parser.add_argument("--x", type=int, help="右が正。±30〜45px。省略時は30、44、45。")
    parser.add_argument("--json", action="store_true", help="全仮定と試行別数値を出力")
    args = parser.parse_args(argv)
    targets = (30,44,45) if args.x is None else (args.x,)
    try:
        rows = [r for x in targets for r in sweep(x)]
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(synthetic=True, assumptions=NOTICE, rows=rows),
                         ensure_ascii=False, allow_nan=False))
    else:
        print(*NOTICE, *describe(rows), sep="\n")


if __name__ == "__main__":
    main()
