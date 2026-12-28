"""Predeclared horizontal distances. Operator starts each existing Pi pulse."""
from statistics import mean, median


PLAN = (30, -30, 45, -45, 60, -60) * 2
CODES = ("C01", "C02", "C09", "C10", "C11", "C12") * 2


def label(pixels):
    return ("右" if pixels > 0 else "左") + f"{abs(pixels)}px"


def score(rows, data):
    if (data.get("version") != 2 or tuple(data["targets_px"]) != PLAN or
            tuple(r["trial"] for r in rows) != CODES):
        raise ValueError("事前指定の水平目標と試行が一致しません。")
    results = []
    for row, target in zip(rows, PLAN):
        expected = 12 if abs(target) == 60 else 6
        note = row["reason"]
        if not note and (row["count"] != expected or row["end"] != "timeout"):
            note = "途中解除または予定件数未達"
        if not note and row["sync_half_ms"] > 2:
            note = "時計の推定幅が大きい"
        item = dict(id=row["id"],target_px=target,reason=note)
        if not note:
            sign = 1 if target > 0 else -1
            item.update(x_px=sign*row["endpoint_px"],
                        error_px=sign*row["endpoint_px"]-target,
                        over_px=max(0., row["endpoint_px"]-abs(target)),
                        last_ms=row["duration_ms"]+row["stop_to_last_ms"])
        results.append(item)
    return results


def describe(rows, data):
    items = score(rows, data)
    valid = [item for item in items if not item["reason"]]
    lines = [f"D2 水平の単発入力　評価対象 {len(valid)}/12　5px以内は比較用の目安"]
    for item in items:
        value = item["reason"] or (f'終点 {item["x_px"]:+.1f}px  横誤差 {item["error_px"]:+.1f}px'
                                  f'  最終移動受信 {item["last_ms"]:.1f}ms')
        lines.append(f'{item["id"]} {label(item["target_px"])}  {value}')
    for size in (30,45,60):
        subset = [i for i in valid if abs(i["target_px"]) == size]
        if subset:
            errors = [abs(i["error_px"]) for i in subset]
            lines.append(f"{size}px  有効{len(subset)}/4  平均絶対誤差 {mean(errors):.2f}px"
                         f"  最大 {max(errors):.2f}px  5px以内 {sum(e<=5 for e in errors)}件"
                         f'  終点での最大行き過ぎ {max(i["over_px"] for i in subset):.2f}px')
    if valid:
        lines.append(f'初回補正USB書込から最終移動受信の中央値 {median(i["last_ms"] for i in valid):.2f}ms')
    if data["pi"]["idle_errors"] or len(valid) != len(PLAN):
        lines.append("USB異常または評価対象外の試行あり。セッション全体は保留。")
    lines.append("右が正。開始位置からの相対距離。自動の再補正なし。Piの最終集計も確認してください。")
    return lines
