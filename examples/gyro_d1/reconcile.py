"""Read-only pairing of a D1 repeat session and the Pi's last 12 D0 checks."""
import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
import re
import statistics

from measure import ORDER, group_summary
from review import review


@dataclass(frozen=True)
class Input:
    trial: int
    count: int
    elapsed_ms: int = None
    flag: str = ""

    @property
    def reason(self):
        if self.flag:
            return self.flag
        if self.count != (12 if self.trial > 10 else 6):
            return "件数違い"
        if not self.elapsed_ms:
            return "時刻不明"
        return ""


def parse(line):
    # Only consume the explicitly identified summary. Never infer IDs by
    # sliding a list of counts when a press is missing or interrupted.
    if not line.startswith("D0チェック ") or len(line.splitlines()) != 1:
        raise ValueError("D0チェックの1行だけを指定してください")
    tokens = line.split()[2:]
    result = []
    for token in tokens:
        m = re.fullmatch(r"(\d{2})=(\d{1,2})件/(?:(\d{1,6})ms|\?)(時間上限|中断|不足)?", token)
        if not m:
            raise ValueError("D0チェックの書式を確認してください")
        trial, count, elapsed, flag = m.groups()
        result.append(Input(int(trial), int(count), int(elapsed) if elapsed else None, flag or ""))
    if tuple(v.trial for v in result) != ORDER * 2:
        raise ValueError("Piの水平6回×2周が揃っていません")
    return result


def load_rounds(folder):
    results, size, last = [], None, None
    for n in (1, 2):
        path = folder / f"round-{n}" / "frames.csv"
        block = review(path)
        if tuple(r.trial for r in block) != ORDER:
            raise ValueError("Macの6回が揃っていません")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                shape = (int(row["width"]), int(row["height"]))
                pts = float(row["pts_s"])
                if (size and size != shape) or (last is not None and pts <= last):
                    raise ValueError("周の間で映像時刻または解像度が不整合です")
                size, last = shape, pts
        results.extend(block)
    return results


def _fit(x, y):
    # A single gain through the origin. Score each observation using a
    # coefficient estimated from all the other observations in this batch.
    xy = sum(a*b for a,b in zip(x,y))
    xx = sum(a*a for a in x)
    errors = [abs(b - a*(xy - a*b)/(xx - a*a)) for a,b in zip(x,y)]
    return xy/xx, statistics.mean(errors)


def model_lines(readings, inputs):
    observations = [(240 if r.trial in (9, 10) else 160, p.count, p.elapsed_ms, abs(r.move))
                    for r, p in zip(readings, inputs) if r.valid and not p.reason]
    if len(observations) < 6 or len({(g,n) for g,n,_,_ in observations}) < 3:
        return ["入力と移動量の近似は試行不足で保留"]
    y = [v for _,_,_,v in observations]
    count_gain, count_error = _fit([g*n for g,n,_,_ in observations], y)
    time_gain, time_error = _fit([g*t for g,_,t,_ in observations], y)
    return [f"探索用の近似　{len(y)}回　原点を通る直線。1回ずつ除外して予測した平均絶対誤差。",
            f"距離 ≈ {count_gain:.6f} × 強度 × 補正件数　誤差 {count_error:.2f}px",
            f"距離 ≈ {time_gain:.6f} × 強度 × 受信時刻差ms　誤差 {time_error:.2f}px",
            "同じ測定内の比較です。実行前の時間指定や独立試験の精度には換算できません。"]


def reconcile(readings, inputs):
    if any(tuple(r.trial for r in seq) != ORDER * 2 for seq in (readings, inputs)):
        raise ValueError("12回の試行順を照合できません")
    kept, lines, speeds = [], [], {160: [], 240: []}
    for i, (r, p) in enumerate(zip(readings, inputs)):
        reason = r.reason or p.reason
        kept.append(replace(r, reason=reason))
        elapsed = f"{p.elapsed_ms}ms" if p.elapsed_ms else "時刻不明"
        end = f"{r.move:+.2f}px" if r.valid else "映像保留"
        msg = f"{1+i//6}周目 C{r.trial:02d}　Pi {p.count}件/{elapsed}　画面 {end}"
        if r.valid and r.movement:
            m = r.movement
            msg += f"　{m.steps}区間/{m.duration_ms:.1f}ms　{m.speed:+.1f}px/s"
            if not reason:
                speeds[240 if r.trial in (9,10) else 160].append(abs(m.speed))
        lines.append(msg + (f"　除外（{reason}）" if reason else ""))
    for i in (0, 1):
        lines.append(f"{i+1}周目　" + " ｜ ".join(group_summary(kept[6*i:6*i+6])))
    if all(speeds.values()):
        a, b = (statistics.median(speeds[s]) for s in (160, 240))
        lines.append(f"初動速度の絶対値中央値　160 {a:.1f}px/s（通常と長、{len(speeds[160])}回）"
                     f"　240 {b:.1f}px/s（{len(speeds[240])}回）　比 {b/a:.3f}倍")
    lines.extend(model_lines(readings, inputs))
    lines.append("同じ試験の順序を仮定。Pi受信時刻差と映像初動の長さは別の量です。操作遅延は未計測。")
    return lines


def main():
    parser = argparse.ArgumentParser(description="Pi終了集計のD0チェック1行を標準入力から読み、Macの2周分を再集計")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        inputs = parse(input().strip())
        lines = reconcile(load_rounds(args.folder), inputs)
    except (ValueError, TypeError, EOFError, OSError, KeyError, csv.Error) as exc:
        parser.error(f"照合できません。{exc}")
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
