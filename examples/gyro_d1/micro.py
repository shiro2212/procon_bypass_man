"""D1 short horizontal pulses. The report count and the strength are independent."""
from statistics import median

IDS = tuple(f"M{i:02d}" for i in range(1, 21))
ORDER = (0, 20, -20, 20, -20, 0, 20, -20, 20, -20,
         0, -20, 20, -20, 20, 0, -20, 20, -20, 20)
LIMITS = (4, 4, 4, 3, 3, 4, 2, 2, 1, 1,
          4, 1, 1, 2, 2, 4, 3, 3, 4, 4)
PLANNED = dict(zip(IDS, LIMITS))


def aligned(row):
    return row["move"] if row["command"] > 0 else -row["move"]


def response_counts(rows, bound):
    counts = []
    for sign, direction in ((1,"右"), (-1,"左")):
        side = [r for r in rows if r["command"]*sign > 0]
        count = sum(aligned(r) > bound for r in side)
        counts.append(f"{direction}{count}/{len(side)}" if side else f"{direction}欠測")
    return "・".join(counts)


def summarize(rows, bound, width, matched):
    """Do not infer packet loss from a sub-threshold screen displacement."""
    lines = ["水平強度20固定。件数ごとに指定方向を正として集計。ゼロ対照は各4件。"]
    if bound is not None and bound >= width/1920.:
        lines.append("判定幅が1px相当以上のため、1px付近の比較精度に注意。")
    for n in range(1, 5):
        group = [r for r in rows if r["command"] and not r["reason"] and PLANNED[r["id"]] == n]
        moves = [aligned(r) for r in group]
        label = "保留"
        if len(group) == 4 and bound is not None:
            if min(moves) > bound:
                label = "左右で再現"
            elif max(map(abs,moves)) <= bound:
                label = "判定幅内"
            else:
                label = "ばらつきあり"
        details = [f"{n}件　{label}　有効 {len(group)}/4"]
        if bound is not None:
            details.append(response_counts(group, bound))
        if group:
            details.append(f"中央値 {median(moves):+.2f}px（{min(moves):+.2f}〜{max(moves):+.2f}）")
            if matched:
                ms = [r["duration_ms"] for r in group]
                details.append(f"Pi受信時刻差 {min(ms)}〜{max(ms)}ms")
        lines.append("　".join(details))
    lines.append("判定幅内の移動、ゲームでの取りこぼし、無反応はこの測定だけでは区別できません。"
                 "Piの時刻差は画面反映までの遅延を示しません。")
    return lines
