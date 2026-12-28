"""Read-only comparison of initial horizontal pulses on saved D1/D2 telemetry.

Re-use the empirical 12-report distribution, not an average camera response.
A matched pair shares the session, direction and round, not USB frame phase.
This is neither a live trial nor an independent validation of the new profile.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from point_model import plan
from targets import CODES, PLAN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gyro_d1"))
import latency
import low_strength


def sessions(folders):
    paths = [Path(f).resolve() for f in folders]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("異なる試験ディレクトリを指定してください。")
    seen = set()
    for folder in paths:
        data = json.loads((folder / "timing.json").read_text(encoding="utf8"))
        if (data["version"] != 2 or data["pi"]["idle_errors"] or "trim_test" in data
                or ("targets_px" in data) == ("shadow_px" in data)):
            raise ValueError("USB異常のない水平単発・判定のみ・伝達のみの試験に限定します。")
        rows, _ = latency.replay(folder)
        if tuple(r["trial"] for r in rows) != CODES:
            raise ValueError("水平試験の順番が一致しません。")
        stamp = tuple(e["write_us"] for e in data["pi"]["events"])
        if stamp in seen:
            raise ValueError("Piの書込時刻列が重複しています。")
        seen.add(stamp)
        yield rows


def eligible(row, count):
    return (not row["reason"] and row["count"] == count and row["end"] == "timeout"
            and 0 <= row["sync_half_ms"] <= 2 and math.isfinite(row["endpoint_px"])
            and math.isfinite(last_ms(row)) and last_ms(row) > 0)


def last_ms(row):
    return row["duration_ms"] + row["stop_to_last_ms"]


def metrics(errors):
    return (f"平均絶対誤差 {mean(map(abs, errors)):.2f}px　平均偏り {mean(errors):+.2f}px"
            f"　最大絶対誤差 {max(map(abs, errors)):.2f}px"
            f"　5px以内 {sum(abs(e) <= 5 for e in errors)}/{len(errors)}")


def benchmark(folders):
    runs = list(sessions(folders))
    lines = [f"水平初回のみ　{len(runs)}セッション　終点は指令方向を正とし、偏り＋は行き過ぎ。",
             "同じ周・同じ方向の6件と12件を比較。片方の欠測・途中解除・時刻不良は組ごと除外。",
             "12件×160の実測終点を強度に比例換算。30と45pxで同じ実測を再利用。"
             "微調整・縦・斜め・中間距離は未評価。"]
    for size in (30, 45):
        strength = 160 if size == 30 else 240
        proposed = abs(plan(size, 0, profile="precision")[1])
        pairs, session_diffs = [], []
        for rows in runs:
            start = len(pairs)
            for i, px in enumerate(PLAN):
                if abs(px) != size:
                    continue
                # C01/C09 -> C11, C02/C10 -> C12 in each round.
                sign = 1 if px > 0 else -1
                anchor = i // 6 * 6 + (4 if sign > 0 else 5)
                if (PLAN[anchor] != 60 * sign
                        or plan(px, 0, profile="standard") != (6, -sign * strength, 0, 0)
                        or plan(60 * sign, 0, profile="standard") != (12, -sign * 160, 0, 0)
                        or plan(px, 0, profile="precision") != (12, -sign * proposed, 0, 0)):
                    raise ValueError("入力モデルが比較対象と一致しません。")
                short, long = rows[i], rows[anchor]
                if eligible(short, 6) and eligible(long, 12):
                    pairs.append((short, long))
            if len(pairs) > start:
                # Report session spread without treating repeated anchors
                # as independent evidence of a population-wide gain.
                session_diffs.append(mean(abs(b["endpoint_px"] * proposed / 160 - size)
                                          - abs(a["endpoint_px"] - size)
                                          for a, b in pairs[start:]))
        lines.append(f"{size}px　有効 {len(pairs)}/{4*len(runs)}組")
        if not pairs:
            lines.append("比較保留。")
            continue
        observed = [a["endpoint_px"] - size for a, _ in pairs]
        projected = [b["endpoint_px"] * proposed / 160 for _, b in pairs]
        lines += [f"  standard 実測 6件×{strength}　" + metrics(observed),
                  f"  precision 推定 12件×{proposed}　" + metrics([x - size for x in projected])]
        lines.append(f"  有効{len(session_diffs)}セッションの平均絶対誤差の差（推定−実測）"
                     f"　{min(session_diffs):+.2f}〜{max(session_diffs):+.2f}px")
        # Transfer scenarios, not confidence intervals. Vary only the
        # extrapolated gain, leaving the historical observations untouched.
        # The low-strength series gave ~27/30; some later click trials
        # moved ~.044 instead of ~.0375 px/count per moving screen frame.
        for gain in (.90, 1.17):
            lines.append(f"    換算倍率を{gain:.2f}倍と仮定　" +
                         metrics([x * gain - size for x in projected]))
        extra = [last_ms(b) - last_ms(a) for a, b in pairs]
        lines.append(f"  USB初回→最終移動受信 実測中央値　6件 {median(last_ms(a) for a,_ in pairs):.1f}ms"
                     f"　12件×160 {median(last_ms(b) for _,b in pairs):.1f}ms"
                     f"　組ごとの差の中央値 {median(extra):+.1f}ms（{min(extra):+.1f}〜{max(extra):+.1f}ms）")
    lines.append("換算倍率の変更は非線形性・条件差の感度例。信頼区間や新方式の実測精度・時間ではありません。")
    return lines


def low_check(folder, pi_line=None):
    """Separate, direct observation at |GZ|=80. Never pool with timing pairs."""
    keys = low_strength.IDS
    groups, size = low_strength.read_groups(Path(folder) / "frames.csv", keys, key=str)
    if (size != (1920, 1080) or tuple(groups) != keys or any(
            groups[a][-1].pts >= groups[b][0].pts for a, b in zip(keys, keys[1:]))):
        raise ValueError("1080pの低強度20試行を時系列順に指定してください。")
    rows = [low_strength.sample(k, groups[k], size[0]) for k in keys]
    if pi_line is not None:
        rows = low_strength.matched_rows(rows, pi_line)
    _, threshold = low_strength.summarize(rows, size[0], matched=pi_line is not None)
    values = [r["move"] * (1 if r["command"] > 0 else -1)
              for r in rows if abs(r["command"]) == 80 and not r["reason"]]
    status = "Pi集計照合済み" if pi_line is not None else "Pi件数未照合"
    if threshold is None or not values:
        return [f"別試験 12件予定×80（{status}）　ゼロ対照または有効試行不足で保留。"]
    return [f"別試験 12件予定×80（{status}）　実測 {len(values)}/4件　"
            f"終点平均 {mean(values):.2f}px（{min(values):.2f}〜{max(values):.2f}px）",
            "  30px基準で再採点　" + metrics([v - 30 for v in values]),
            "  別の測定条件のため合算せず。強度120での応答や非線形性の原因は未確定。"]


def main():
    parser = argparse.ArgumentParser(description="水平の標準入力と精度優先案を保存済み数値だけで比較します。")
    parser.add_argument("folders", nargs="+", type=Path, help="USB異常・微調整なしのD2水平試験")
    parser.add_argument("--low", type=Path, help="別のD1低強度 L01〜L20 のフォルダ")
    parser.add_argument("--pi-stdin", action="store_true", help="--low 用のPi終了集計「D1低強度」1行を標準入力から照合")
    args = parser.parse_args()
    if args.pi_stdin and not args.low:
        parser.error("--pi-stdin は --low と併用してください。")
    try:
        lines = benchmark(args.folders)
        if args.low:
            lines.extend(low_check(args.low, input() if args.pi_stdin else None))
    except (OSError, ValueError, LookupError, TypeError, csv.Error, EOFError) as exc:
        parser.error(f"比較できません。{exc}")
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
