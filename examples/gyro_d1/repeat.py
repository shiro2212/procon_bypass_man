"""Compare two successive runs. Held trials never contribute to a ratio."""
import csv
from html import escape


def pair_mean(pair):
    if len(pair) != 2 or not all(r.valid for r in pair):
        return None
    a, b = (abs(r.move) for r in pair)
    mean = (a + b) / 2
    if mean <= 0 or abs(a-b) > max(1., .35*mean):
        return None
    return mean


def compare(blocks, order, labels):
    if len(blocks) != 2 or any(tuple(r.trial for r in block) != order for block in blocks):
        raise ValueError("全12試行の入力番号が揃っていません。")
    lines, base = [], None
    for i, label in enumerate(labels):
        means = [pair_mean(block[2*i:2*i+2]) for block in blocks]
        if None in means:
            lines.append(f"{label}　左右の有効な組が2周揃わず保留")
            continue
        if i == 0:
            base = means
        text = f"{label}　左右平均 {means[0]:.2f} / {means[1]:.2f}px"
        if i > 0:
            text += (f"　同じ周の基準比 {means[0]/base[0]:.2f} / {means[1]/base[1]:.2f}倍"
                     if base else "　基準比保留")
        lines.append(text)
    return lines


def _detail(r):
    if not r.valid:
        return f"保留（{r.reason}）"
    text = f"{r.move:+.2f}px"
    if r.movement:
        text += f"　{r.movement.steps}区間　{r.movement.speed:+.0f}px/s"
    return text


def write_comparison(folder, blocks, order, labels, shape, drops):
    totals = compare(blocks, order, labels)
    good = sum(r.valid for b in blocks for r in b)
    lines = [f"D1 水平移動 2周　{shape[1]}×{shape[0]}　採用 {good}/12　取得側の破棄 {drops}件",
             "1周目 / 2周目　区間数は映像で連続して視点が動いた回数。"]
    rows = []
    with (folder / "measurements.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["round", "trial", "status", "aim_dx_px", "aim_dy_px", "image_intervals",
                         "motion_ms", "speed_px_s", "px_per_interval", "settle_delta_px"])
        for i, block in enumerate(blocks, 1):
            for r in block:
                m = r.movement if r.valid else None
                writer.writerow([i, r.trial, r.reason or "ok", r.move if r.valid else None,
                                 r.vertical if r.valid else None,
                                 *([m.steps, m.duration_ms, m.speed, m.per_step, m.settle_delta]
                                   if m else [None]*5)])
    for i, (a, b) in enumerate(zip(*blocks)):
        title = f"C{a.trial:02d}　{labels[i//2]}{'右' if i%2 == 0 else '左'}"
        diff = f"{abs(a.move-b.move):.2f}px" if a.valid and b.valid else "保留"
        lines.append(f"{title}　{_detail(a)} / {_detail(b)}　差 {diff}")
        cells = "".join(f"<td>{escape(s)}</td>" for s in (_detail(a), _detail(b), diff))
        rows.append(f'<tr><th scope="row">{escape(title)}</th>{cells}</tr>')
    lines.extend(totals)
    lines.append("Piの補正件数・受信時刻差と照合すること。映像だけでは操作の遅延や取りこぼしは確定できません。")
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    page = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>D1 水平移動の反復</title>
<style>body{max-width:980px;margin:5vw auto;padding:0 4vw;color:#192f39;
font:16px/1.6 -apple-system,BlinkMacSystemFont,sans-serif}h1{border-top:5px solid #09685c;
padding-top:1rem;font-size:1.5rem}table{width:100%;border-collapse:collapse;
font-variant-numeric:tabular-nums}th,td{padding:.7rem .4rem;text-align:left;border-bottom:1px solid #d7e2e2}
thead,tr:nth-child(even){background:#eef5f4}a{color:#09685c}section{overflow:auto}
footer{color:#465d68;margin-top:1.5rem}</style><main>"""
    page += f'<h1>{escape(lines[0])}</h1><p>{escape(lines[1])}　右を正、左を負とします。</p>'
    page += ('<section><table><thead><tr><th>条件</th><th>1周目</th><th>2周目</th><th>移動量の差</th>'
             '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></section>')
    page += '<h2>左右の移動量の絶対値平均</h2>' + "".join(f'<p>{escape(s)}</p>' for s in totals)
    page += ('<a href="round-1/report.html">1周目のグラフ</a>　<a href="round-2/report.html">2周目のグラフ</a>'
             f'<footer>{escape(lines[-1])}</footer></main></html>')
    (folder / "report.html").write_text(page, encoding="utf-8")
    return lines
