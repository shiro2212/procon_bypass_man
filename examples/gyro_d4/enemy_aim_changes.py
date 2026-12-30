"""Build review strips for rapid ID changes; an ID change is not proof of a different enemy."""
from math import ceil
import json

import cv2 as cv
import numpy as np

from enemy_aim_track import RETURN_GAP
from enemy_validation import require


def switches(rows, first_scored):
    previous = None
    for r in rows:
        if r["id"] is None:
            continue
        if previous is not None and r["id"] != previous["id"] and r["frame"] >= first_scored:
            gap = r["pts"] - previous["pts"]
            if gap <= RETURN_GAP:
                require(r["event"] == "switch", "Inconsistent transition")
                yield previous, r
        previous = r


def region(a, b):
    # Keep the same field of view for all five consecutive panels.
    margin = max(120, a[3]-a[1], b[3]-b[1])
    x, y, u, v = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
    width = max(320, u-x+2*margin, (v-y+2*margin)*1.5)
    w = min(960, ceil(width/2))
    h = min(540, ceil(w/1.5))
    left = min(960-w, max(0, round((x+u)/4-w/2)))
    top = min(540-h, max(0, round((y+v)/4-h/2)))
    return left, top, w, h


def panel(frames, index, rect, box, color):
    x, y, w, h = rect
    image = cv.imread(str(frames.picture(index)))
    patch = image[y:y+h, x:x+w]
    canvas = cv.resize(patch, (300, 200), interpolation=cv.INTER_LINEAR)
    if box is not None:
        p, q, r, s = box
        start = round((p/2-x)*300/w), round((q/2-y)*200/h)
        end = round((r/2-x)*300/w), round((s/2-y)*200/h)
        cv.rectangle(canvas, start, end, color, 1, cv.LINE_AA)
    cv.rectangle(canvas, (0, 0), (68, 21), (30, 22, 20), -1)
    cv.putText(canvas, str(index), (4, 16), cv.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv.LINE_AA)
    return canvas


def evidence(log, frames, start, dest):
    rows = log["rows"]
    lookup = {r["frame"]: r for r in rows}
    result = []
    for old, new in switches(rows, start):
        a, b = old["frame"], new["frame"]
        rect = region(old["box"], new["box"])
        panels = []
        for t in (max(a-3, rows[0]["frame"]), a, (a+b)//2, b, min(b+3, rows[-1]["frame"])):
            r = lookup[t]
            color = (255, 228, 28) if t <= a else (0, 194, 255)
            panels.append(panel(frames, t, rect, r["box"], color))
        key = f'{new["window"]}-{b}'
        path = dest / (key+".jpg")
        require(cv.imwrite(str(path), np.hstack(panels), [cv.IMWRITE_JPEG_QUALITY, 96]), "Save failed")
        result.append(dict(key=key, window=new["window"], before=a, after=b, old=old["id"], new=new["id"],
                           gap_ms=round(1000*(new["pts"]-old["pts"]), 3), distance_px=round(float(
                               np.linalg.norm(np.subtract(old["center"], new["center"]))), 2),
                           old_box=json.dumps(old["box"]), new_box=json.dumps(new["box"]),
                           image="changes/"+path.name))
    return result


LABELS = dict(wrong="誤切り替え", same="同じ敵を再捕捉", different="別の敵・元の敵は見えず",
              false="敵以外を含む", unknown="判定保留")


def generate(plan, root, work):
    from enemy_aim_score import Frames
    from enemy_validation import write
    dest = root / "changes"
    dest.mkdir()
    events = []
    for w, (start, end) in plan.items():
        log = json.loads((root/"records"/(w+".json")).read_text())
        events.extend(evidence(log, Frames(work, w, start, end), start, dest))
    write(root/"switches.csv", events)
    return events


def review(root, events, decisions=(), *, version=40):
    """Decisions are independent observations for a frozen run. Never feed back into selection."""
    from html import escape
    from enemy_validation import unique
    lookup = unique(decisions, lambda d: d["key"])
    require(not lookup or lookup.keys() == {e["key"] for e in events}, "Review does not match replay")
    articles, counts = [], dict.fromkeys(LABELS, 0)
    for e in events:
        key = e["key"]
        require(key == f'{e["window"]}-{e["after"]}' and e["image"] == f"changes/{key}.jpg",
                "Unexpected event path")
        decision = lookup.get(key, dict(classification="unknown", note=""))
        name = decision["classification"]
        counts[name] += 1
        label = LABELS[name]
        href = f'review.html?window={e["window"]}&amp;frame={e["after"]}'
        articles.append(f"""<article data-kind="{name}" id="{key}">
<header><b>{label}</b><strong>{key}</strong>　ID {e['old']} → {e['new']}　{float(e['gap_ms']):.1f} ms
<a href="{href}">録画で見る ↗</a></header>
<p>{escape(decision["note"])}</p>
<a href="{e["image"]}"><img loading="lazy" width="1500" height="200" src="{e["image"]}" alt="{key} の変更前後"></a>
</article>""")
    options = "".join(f'<option value="{k}">{label}　{counts[k]}件</option>' for k, label in LABELS.items())
    page = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>追跡IDの変更前後｜D4 第""" + str(int(version)) + """版</title>
<style>
body{background:#f1f4f8;color:#17243a;font:15px/1.6 -apple-system,'Hiragino Sans',sans-serif;
margin:auto;max-width:1360px;padding:18px}article,section{background:white;border:1px solid #dbe2ef;
padding:16px;border-radius:12px;margin:14px 0}section{position:sticky;top:0}h1{margin:0;font-size:26px}
select,a{color:#5334a7;font:inherit}select{padding:5px}img{width:100%;height:auto;display:block}
b{display:inline-block;padding:3px 10px;margin-right:14px;border-radius:5px;background:#edf1f8}
[data-kind=wrong] b{background:#ffe0d1;color:#973012}header a{float:right}p{margin:6px 0}
</style><h1>追跡IDが変わった場面</h1>
<p>直前の追跡から0.5秒以内に新しいIDを選んだ場面です。左から変更前の2枚、中間、変更後の2枚です。
青枠は変更前、橙枠は変更後の選択位置です。枠がない画像では対象を見失っています。</p>
<p>以前の敵がまだ見えているのに別の敵を選んだ場合を誤切り替えとしました。
分類は録画を見たAIの判断です。分類表を読み込まない場合、全て判定保留になります。切り出し範囲外も「録画で見る」で確認できます。</p>
<section><a href="review.html">録画の比較へ</a>　<label>分類
<select id="kind"><option value="all">すべて　""" + str(len(events)) + "件</option>" + options + """
</select></label></section>""" + "".join(articles) + """
<script>
const select=document.getElementById('kind');
select.onchange=()=>{
 for(const item of document.querySelectorAll('article'))
  item.hidden=select.value!=='all'&&select.value!==item.dataset.kind;
 window.scrollTo(0,0);
};
</script></html>"""
    (root/"changes.html").write_text(page, encoding="utf-8")
