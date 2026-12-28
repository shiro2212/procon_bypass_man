"""Bounded initial pulse for a stationary target at 1080p, gyro +4, tabletop.

Relative *screen* pixels: X right, Y down. A right turn subtracts GZ, a
downward turn adds GY. Distances refer to the view while still holding.
No camera, SSH, or device access. The linear interpolations and independent
axes are hypotheses; predict() is not a measurement or a success check.
"""

# At |GY| = 160, D1 hold medians (two samples per cell, some with
# insufficient fixed-reference checks). Do not assume up/down symmetry.
_UP = {3: 19.33, 6: 38.41}
_DOWN = {3: 16.50, 6: 33.41}


PROFILES = ("standard", "precision")


def plan(x, y, profile="standard"):
    """Return (X report count, raw GZ delta, Y report count, raw GY delta)."""
    if profile not in PROFILES:
        raise ValueError("座標試験のモードを確認してください。")
    if type(x) is not int or type(y) is not int:
        raise ValueError("座標の差は整数pxで指定してください。")
    if not x and not y:
        raise ValueError("すでに中央です。補正はありません。")
    if x and not 6 <= abs(x) <= 60:
        raise ValueError("横は0または左右6〜60pxで指定してください。")
    if y and not (-38 <= y <= -8 or 8 <= y <= 33):
        raise ValueError("縦は0または上8〜38px・下8〜33pxで指定してください。")

    nx = gz = ny = gy = 0
    if x:
        # Preserve the D2 reference pulses 6x160, 6x240 and 12x160.
        # Use three reports only below the six-report minimum strength.
        nx = 3 if abs(x) < 12 else 6 if abs(x) <= 45 else 12
        # Precision is an opt-in experiment. Spread the same nominal
        # impulse over 12 reports in the measured 80..120 count band.
        if profile == "precision" and 30 <= abs(x) <= 45:
            nx = 12
        gz = round(-32 * x / nx)
    if y:
        heights = _UP if y < 0 else _DOWN
        ny = 3 if abs(y) <= heights[3] else 6
        gy = round(160 * y / heights[ny])
    return nx, gz, ny, gy


def _valid_axis(count, delta, upper):
    return 60 <= abs(delta) <= upper if count else delta == 0


def predict(nx, gz, ny, gy):
    """Nominal offset in pixels after the initial pulse, excluding any trim."""
    if (any(type(v) is not int for v in (nx, gz, ny, gy))
            or nx not in (0, 3, 6, 12) or ny not in (0, 3, 6) or not (nx or ny)
            or not _valid_axis(nx, gz, 160 if nx == 12 else 240)
            or not _valid_axis(ny, gy, 160)):
        raise ValueError("件数・強度が試験範囲を超えています。")
    heights = _UP if gy < 0 else _DOWN
    return -nx * gz / 32, heights[ny] * gy / 160 if ny else 0.0


def check_x(folders):
    """Re-score original untrimmed pulses at nominal distances.

    Shadow/gate can use shifted decision thresholds. They send the original
    C pulses anyway; do not label this as hitting those shifted targets.
    """
    import json
    import math
    from pathlib import Path
    from statistics import mean

    from latency import replay
    from targets import CODES, PLAN

    runs = [Path(folder).resolve() for folder in folders]
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("異なる試験ディレクトリを指定してください。")
    errors = []
    for folder in runs:
        data = json.loads((folder / "timing.json").read_text(encoding="utf8"))
        if (data["version"] != 2 or data["pi"]["idle_errors"] or "trim_test" in data
                or not ("targets_px" in data or "shadow_px" in data)):
            raise ValueError("USB異常がない水平単発・判定のみ・伝達のみの試験に限定します。")
        rows, _ = replay(folder)
        if tuple(row["trial"] for row in rows) != CODES:
            raise ValueError("試行順が一致しません。")
        for row, px in zip(rows, PLAN):
            nx, gz, ny, gy = plan(px, 0)
            if (nx, gz, ny, gy) != (12 if abs(px) == 60 else 6,
                                    (-1 if px > 0 else 1) * (240 if abs(px) == 45 else 160), 0, 0):
                raise ValueError("過去の実入力と現在のモデルが異なるため評価できません。")
            if (row["reason"] or row["count"] != nx or row["end"] != "timeout"
                    or not 0 <= row["sync_half_ms"] <= 2 or not math.isfinite(row["endpoint_px"])):
                continue
            # D1 stores displacement projected on the commanded direction.
            expected, _ = predict(nx, gz, ny, gy)
            errors.append((abs(px), abs(row["endpoint_px"] - abs(expected))))

    lines = ["過去の固定水平入力を公称距離で再採点。仮目標・追加補正・斜めは対象外。"]
    for size in (30, 45, 60, None):
        values = [error for nominal, error in errors if size in (nominal, None)]
        label = f"{size}px" if size else "全体"
        count = (4 if size else 12) * len(runs)
        line = f"{label}　有効{len(values)}/{count}"
        if values:
            line += (f"　5px以内{sum(e <= 5 for e in values)}件"
                     f"　平均絶対誤差{mean(values):.2f}px　最大{max(values):.2f}px")
        lines.append(line)
    return lines


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gyro_d1"))
    parser = argparse.ArgumentParser(description="D2の水平初回入力を数値ログだけで再採点します。")
    parser.add_argument("folders", nargs="+")
    args = parser.parse_args()
    try:
        print(*check_x(args.folders), sep="\n")
    except (OSError, ValueError, LookupError, TypeError) as exc:
        parser.error(str(exc))
