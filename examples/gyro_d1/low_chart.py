"""Offline D1 low-strength report. All plotted coordinates are measured values."""
from html import escape
from math import ceil, isfinite
from pathlib import Path
from statistics import median


STYLE = """
*{box-sizing:border-box}
body{margin:0;padding:3vw;background:#f2f5f5;color:#173040;
 font:16px/1.65 -apple-system,BlinkMacSystemFont,"Hiragino Sans",sans-serif;
 font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto}header{padding:16px 0;border-top:5px solid #116d63}
h1{margin:6px 0 16px;font-size:clamp(24px,4vw,36px);line-height:1.35}
h2{font-size:20px;margin:0 0 8px}p{margin:4px 0}
section{margin:10px 0 20px;padding:clamp(12px,2.4vw,26px);background:white;border-radius:14px}
small,.note{font-size:14px;color:#425d6b}.status{color:#805014}.checked{color:#116d63}
.summary{display:flex;flex-wrap:wrap;gap:10px 36px;color:#425d6b}
.summary b{color:#173040;font-size:21px;margin-left:10px}
.scroll{overflow-x:auto}svg{display:block}.chart{width:100%;min-width:720px}
text{fill:#294657;font:14px -apple-system,"Hiragino Sans",sans-serif}
.left{color:#a34520;fill:#a34520}.right{color:#007266;fill:#007266}
.zero{color:#465e83;fill:#465e83}.missing{color:#8b3936;fill:#8b3936}
.soft{color:#506678}.notes{list-style:none;padding:0;margin:0;overflow-wrap:anywhere}
.notes li{white-space:pre-wrap;padding:5px 0}.notes li+li{border-top:1px solid #e9efef}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:6px 10px;border-bottom:1px solid #e4ebed}
thead th{background:#edf2f3;color:#385060}th:first-child,td:last-child{text-align:left}
td:last-child{min-width:120px;white-space:normal;overflow-wrap:anywhere}
td svg{margin:auto}tr:nth-child(5n) td,tr:nth-child(5n) th{border-bottom:2px solid #b2c3c6}
@media print{body{padding:0;background:white}section{padding:0}.scroll{overflow:visible}
.chart{min-width:0;break-inside:avoid}tr{break-inside:avoid}th,td{padding:3px;font-size:11px}}
"""


def _valid(value):
    return value is not None and isfinite(value)


def _move(row):
    return row["move"] if not row["reason"] and _valid(row["move"]) else None


def _color(command):
    return "right" if command > 0 else "left" if command < 0 else "zero"


def _label(row):
    command = row["command"]
    if "planned_reports" in row:
        direction = "右" if command > 0 else "左" if command < 0 else "対照"
        return f"{direction} {int(row['planned_reports'])}件"
    if command == 0:
        return "対照 0"
    return f"{'右' if command > 0 else '左'} {command:+g}"


def _status(row, threshold):
    value = _move(row)
    if value is None:
        return "missing", "欠測" + ("・" + row["reason"] if row["reason"] else "")
    if threshold is None:
        return "soft", "判定保留"
    if abs(value) <= threshold:
        return "soft", "判定幅内"
    if row["command"] == 0:
        return "status", "対照・幅外"
    if row["command"] * value < 0:
        return "missing", "逆方向"
    return _color(row["command"]), "指定方向"


def _chart(rows, threshold):
    # Give every repeat its own lane, including the four zero controls.
    ordered = sorted(rows, key=lambda row: row["command"] * row.get("planned_reports", 1))
    limit = max([1., threshold or 0.] + [abs(_move(r)) for r in rows if _move(r) is not None])
    bound = ceil(limit * 1.1)
    bottom = 46 + 22 * len(rows)
    center, scale = 468, 280 / bound
    parts = [f'<svg class="chart" viewBox="0 0 900 {bottom+28}" role="img" '
             'aria-label="指令別の水平移動量。左が負、右が正。各点は1試行。">',
             '<text x="10" y="23">指令</text><text x="112" y="23">試行</text>',
             '<text x="889" y="23" text-anchor="end">水平移動（px）</text>']
    if threshold is not None:
        radius = threshold * scale
        parts.append(f'<rect x="{center-radius:.2f}" y="45" width="{2*radius:.2f}" '
                     f'height="{bottom-45}" fill="#e4edf4"/>')
    for fraction in (-1, -.5, 0, .5, 1):
        x = center + 280 * fraction
        stroke = "#637986" if not fraction else "#dce5e7"
        parts.append(f'<path d="M{x} 45V{bottom}" stroke="{stroke}"/>')
        for y in (27, bottom + 21):
            parts.append(f'<text x="{x}" y="{y}" text-anchor="middle">{bound*fraction:g}</text>')
    previous = None
    for i, row in enumerate(ordered):
        command, value = row["command"], _move(row)
        y, color = 57 + 22 * i, _color(command)
        if _label(row) != previous:
            parts.append(f'<path d="M8 {y-11}H890" stroke="#d8e3e5"/>'
                         f'<text x="10" y="{y+5}" class="{color}">{_label(row)}</text>')
            previous = _label(row)
        parts.append(f'<text x="112" y="{y+5}">{escape(row["id"])}</text>')
        if value is None:
            label, color = "欠測", "missing"
        else:
            label = f"{value:+.2f}"
            x = center + value * scale
            parts.append(f'<path d="M{center} {y}H{x:.2f}" stroke="#9fb1b7" stroke-width="2"/>'
                         f'<circle cx="{x:.2f}" cy="{y}" r="5" class="{color}"/>')
        parts.append(f'<text x="889" y="{y+5}" class="{color}" text-anchor="end">{label}</text>')
    return "".join(parts) + "</svg>"


def _trace(trace, extent):
    times = [t for t, _ in trace if _valid(t)]
    if len(times) < 2 or max(times) <= min(times):
        return "—"
    lo, hi = min(times), max(times)
    scale = 144 / (hi - lo)
    gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
    if not gaps:
        return "—"
    gap = min(.10, 1.75 * median(gaps))
    path, previous = [], None
    for t, v in trace:
        if not _valid(t) or not _valid(v):
            previous = None
            continue
        op = "L" if previous is not None and 0 < t - previous <= gap else "M"
        path.append(f"{op}{3+(t-lo)*scale:.1f},{20-17*v/extent:.1f}")
        previous = t
    if not path:
        return "—"
    cue = f'<path d="M{3-lo*scale:.1f} 2V38" stroke="#8fa5af"/>' if lo <= 0 <= hi else ""
    return ('<svg width="150" height="40" viewBox="0 0 150 40" aria-hidden="true">'
            '<path d="M3 20H147" stroke="#d2dfe3"/>' + cue +
            f'<path d="{" ".join(path)}" fill="none" stroke="#2a546c" stroke-width="1.6"/></svg>')


def draw_low(folder, rows, lines, width, height, threshold, matched=False):
    """Write a static report without loading any external resources."""
    if not _valid(threshold) or threshold <= 0:
        threshold = None
    state = "Piログと照合済み" if matched else "Mac映像のみ・Pi未照合"
    band = f"±{threshold:.2f}px" if threshold is not None else "保留"
    count = sum(_move(row) is not None for row in rows)
    extent = max([1.] + [abs(v) for r in rows for _, v in r["trace"] if _valid(v)])
    short = bool(rows and "planned_reports" in rows[0])
    title = "強度20での微調整" if short else "小さな入力での水平移動"
    detail = ("<th>書込件数</th><th>揺れ px</th><th>初期ピーク px</th><th>最大差分 px</th>" if short else "")
    parts = ['<!doctype html><html lang="ja"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>D1 低強度の水平移動</title>', f'<style>{STYLE}</style></head><body><main>',
             f'<header><b class="{"checked" if matched else "status"}">D1　{state}</b>',
             f'<h1>{title}</h1><div class="summary">',
             f'<span>有効試行<b>{count}/{len(rows)}</b></span><span>判定幅<b>{band}</b></span>',
             f'<span>映像<b>{int(width)}×{int(height)}</b></span></div></header>',
             '<section><h2>集計結果</h2><ul class="notes">',
             *(f'<li>{escape(line)}</li>' for line in lines),
             '</ul></section><section><h2>指令ごとの移動量</h2>',
             '<p>左が負、右が正。<span class="left">左指令</span>、'
             '<span class="zero">対照（加算なし）</span>、<span class="right">右指令</span>の順です。</p>']
    if threshold is not None:
        parts.append('<p class="note">中央の帯は判定幅です。帯の中でも実測値を表示し、欠測には点を打ちません。</p>')
    else:
        parts.append('<p class="note">判定幅が定まらないため、小さな変化の判定を保留しています。</p>')
    if short:
        parts.append('<p class="note">件数は試験の予定値。対照は補正なし。書込件数はPi照合後の成功数。'
                     '揺れは合図前・終盤の各中央値からの偏差の90パーセンタイルのうち大きい方です。</p>')
        parts.append('<p class="note">初期ピークと最大差分は合図から1.5秒間の変位と隣接フレーム差の最大値。'
                     '指令方向を正とし、対照は絶対値を使います。水平列と軌跡では右を正とします。</p>')
    parts.extend(['<div class="scroll">', _chart(rows, threshold), '</div></section>',
                  '<section><h2>試行順の記録</h2>',
                  f'<p class="note">水平の推移は上が右、下が左。全試行で縦軸は±{extent:.1f}pxです。'
                  '縦線はMacの合図です。追跡できなかった区間は線を切っています。</p>',
                  '<p class="note">縦移動は上が正です。Piの受信時刻差は画面反映までの遅延を表しません。</p>',
                  '<div class="scroll"><table><thead><tr><th>試行</th><th>指令</th>'
                  f'{detail}<th>水平 px</th><th>縦 px</th><th>Pi受信時刻差 ms</th>'
                  '<th>水平の推移</th><th>判定</th></tr></thead><tbody>'])
    for row in rows:
        value, vertical, duration = _move(row), row["vertical"], row["duration_ms"]
        color, status = _status(row, threshold)
        dx = f"{value:+.2f}" if value is not None else "—"
        dy = f"{vertical:+.2f}" if value is not None and _valid(vertical) else "—"
        ms = f"{duration:.1f}" if matched and _valid(duration) else "—"
        data = ""
        if short:
            reports = int(row["reports"]) if matched and _valid(row["reports"]) else "—"
            jitter = f"{row['jitter']:.2f}" if value is not None else "—"
            data = f"<td>{reports}</td><td>{jitter}</td>"
            for field in ("early_peak", "max_step"):
                measured = row.get(field)
                data += f"<td>{measured:.2f}</td>" if _valid(measured) else "<td>—</td>"
        parts.append(f'<tr><th scope="row">{escape(row["id"])}</th>'
                     f'<td class="{_color(row["command"])}">{_label(row)}</td>'
                     f'{data}<td>{dx}</td><td>{dy}</td><td>{ms}</td><td>{_trace(row["trace"], extent)}</td>'
                     f'<td class="{color}">{escape(status)}</td></tr>')
    parts.append('</tbody></table></div></section></main></body></html>')
    path = Path(folder) / ("matched.html" if matched else "report.html")
    path.write_text("".join(parts), encoding="utf-8")
