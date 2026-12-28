"""Self-contained numeric report. The input consists only of measured traces."""
import html
from pathlib import Path

import numpy as np


def draw(folder, groups, labels, results, totals, resolution):
    # Same vertical scale and time scale for all three conditions. Leftward
    # trials are sign-inverted so both traces represent intended progress.
    paths, all_y = [], []
    for frames, r in zip(groups, results):
        baseline = [f.x for f in frames if f.t < -.03 and f.quality >= .5]
        x0 = float(np.median(baseline)) if baseline else 0.0
        sign = 1 if r.trial % 2 else -1
        series = [(f.t, sign * (x0 - f.x) if f.quality >= .5 and np.isfinite(f.x) else None)
                  for f in frames]
        paths.append(series)
        all_y.extend(y for _, y in series if y is not None)
    top = 5 * np.ceil(max([6] + all_y) / 5)
    low = 5 * np.floor(min([-3] + all_y) / 5)

    def x(t):
        return 56 + 580 * (t + .8) / 3.4

    def y(v):
        return 18 + 174 * (top - v) / (top - low)

    safe = html.escape
    parts = ['''<!DOCTYPE html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>D1 水平移動の計測</title>
<style>
*{box-sizing:border-box}body{margin:0;padding:4vw;background:#f3f5f5;color:#162b37;
font:16px/1.6 -apple-system,BlinkMacSystemFont,"Hiragino Sans",sans-serif}
main{max-width:960px;margin:auto}header{border-top:5px solid #09685c}
h1{font-weight:740;letter-spacing:-.035em;margin:20px 0 0;font-size:clamp(25px,4vw,38px)}
p{margin:8px 0}section{margin:22px 0;background:white;padding:20px;border-radius:14px}
h2{margin:0;font-size:20px}.legend{display:flex;flex-wrap:wrap;gap:20px;font-weight:650}
svg{width:100%;display:block;margin-top:6px}text{fill:#415c6b;font:13px sans-serif}
small{display:block;color:#40616e;margin-top:10px}footer{padding-bottom:18px}
</style><main><header><h1>水平移動を比較する</h1>''',
             f'<p>D1　{safe(resolution)}　各方向1回</p></header>',
             '<p>縦軸は視点が指定方向へ動いた量（px）。横軸はMacの合図を基準にした映像時刻（秒）。左移動は符号を反転しています。</p>',
             '<small>数値は照準付近の背景の動きから推定。合図からの時間には人の反応が含まれます。入力遅延の測定には使えません。</small>']
    colors = ("#00776b", "#a2441b")
    for i, label in enumerate(labels):
        parts.append(f'<section><h2>{safe(totals[i])}</h2><div class="legend">')
        for j, name in enumerate(("右", "左")):
            r = results[2*i+j]
            label_text = f"{abs(r.move):.2f}px" if r.valid else "保留・" + r.reason
            parts.append(f'<span style="color:{colors[j]}">{name} {safe(label_text)}</span>')
        parts.append(f'</div><svg role="img" aria-label="{safe(label)}の移動量" viewBox="0 0 680 228">')
        for v in sorted({low, 0, top / 2, top}):
            parts.append(f'<path d="M56 {y(v)}H636" stroke="#d5e0e1"/>')
            if v != low or y(low)-y(0)>16:
                parts.append(f'<text x="48" y="{y(v)+5}" text-anchor="end">{v:g}</text>')
        for t in (-.5, 0, .5, 1, 1.5, 2, 2.5):
            ink = "#596f7a" if t == 0 else "#edf1f3"
            parts.append(f'<path d="M{x(t)} 18V192" stroke="{ink}"/><text x="{x(t)}" y="214" text-anchor="middle">{t:g}</text>')
        for j in range(2):
            path, prev = [], None
            for t, v in paths[2*i+j]:
                if v is None:
                    prev = None
                    continue
                op = "M" if prev is None or t-prev > .10 else "L"
                path.append(f"{op}{x(t):.1f},{y(v):.1f}")
                prev = t
            dash = ' stroke-dasharray="7 4"' if j else ""
            parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{colors[j]}" stroke-width="2.6"{dash}/>')
        parts.append('</svg><small>右は実線、左は破線。追跡できなかった区間は線を切っています。</small>')
        for r in results[2*i:2*i+2]:
            parts.append(f'<small>C{r.trial:02d}　{safe(r.diagnostic)} {safe(r.note)}</small>')
        parts.append('</section>')
    parts.append('<footer>Pi側の押下番号と補正件数を照合してから結果を採用してください。保留の回は倍率に使用しません。</footer></main></html>')
    Path(folder, "report.html").write_text("".join(parts), encoding="utf-8")
