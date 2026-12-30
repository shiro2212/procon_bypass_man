"""Supplementary checks on the paired v41 replay. No tracking or selection feedback."""
from collections import Counter
from html import escape
from statistics import median

from enemy_aim_score import inside
from enemy_aim_track import LATENCY, cursor
from enemy_validation import read, require, unique, write

LABELS = dict(same="同じ敵を継続", partial="一部で継続", false="敵以外", wrong="別の敵", unknown="判別保留")


def delay_stats(rows, version, delay, matched):
    """Use the complete timeline including warm-up, never stitch around an unscored gap."""
    from enemy_aim_replay import STEP
    result = Counter()
    positions = cursor(rows, delay)
    for i, (r, (point, identity)) in enumerate(zip(rows, positions)):
        if delay == LATENCY:
            require(tuple(r["delayed"]) == tuple(point) and r["aim_id"] == identity, "Cursor mismatch")
        if i < STEP or not r["refs"]:
            continue
        result["scored_s"] += r["dt"]
        hits = {ref["ref"] for ref in r["refs"] if inside(point, ref["box"])}
        if not hits:
            continue
        result["inside_s"] += r["dt"]
        if identity is not None:
            result["active_s"] += r["dt"]
            pair = matched(r)
            if pair and pair[0] == identity and pair[1] in hits:
                result["aligned_same_id_s"] += r["dt"]
    return dict(version=version, delay_ms=delay*1000, window=rows[0]["window"],
                **{k:result[k] for k in ("scored_s", "inside_s", "active_s", "aligned_same_id_s")})


def audit_delays(base, root, plan, refs, matched):
    import json
    measured = median(float(r["ms"]) for w in plan for r in read(base/"detections"/(w+".csv")))/1000
    table = []
    for w in plan:
        log = json.loads((root/"records"/(w+".json")).read_text())
        for version, key in ((40, "before"), (41, "rows")):
            rows = log[key]
            for r in rows:
                r["refs"] = refs.get((w, r["frame"]), [])
            for delay in (0., .1, LATENCY, measured):
                table.append(delay_stats(rows, version, delay, matched))
    write(root/"latency.csv", table)


def gallery(root, extensions, checks):
    def key(r):
        return r["window"], int(r["start"]), int(r["end"])
    lookup = unique(checks, key)
    require(not lookup or lookup.keys() == {key(r) for r in extensions}, "Review span mismatch")
    stats, items = Counter(), []
    for r in extensions:
        w, first, last = key(r)
        note = lookup.get(key(r), dict(classification="unknown", note="未分類"))
        kind = note["classification"]
        stats[kind] += 1
        href = f"review.html?window={w}&amp;frame={first}"
        items.append(f"""<tr data-kind="{kind}" id="{w}-{first}">
<td><a href="{href}">{w}　{first}–{last} ↗</a></td>
<td>{1000*r['seconds']:.1f}</td><td>{LABELS[kind]}</td><td>{escape(note['note'])}</td></tr>""")
    menu = "".join(f'<option value="{k}">{LABELS[k]}　{stats[k]}件</option>' for k in LABELS)
    page = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>追跡を延長した場面｜D4 第41版</title>
<style>
body{max-width:1100px;margin:32px auto;padding:0 16px;background:#f0f5f8;color:#152c43;
font:15px/1.6 -apple-system,'Hiragino Sans',sans-serif}h1{font-size:24px}
a{color:#53409f}select{font:inherit;border-radius:6px;padding:6px}
table{width:100%;border-collapse:collapse;background:white}td,th{text-align:left;
padding:12px;border-bottom:1px solid #dee4ed}th{background:#18354b;color:white}
td:first-child{font-weight:bold}td:nth-child(2){text-align:right}
[data-kind=same] td:nth-child(3){color:#00716c}
[data-kind=false] td:nth-child(3),[data-kind=wrong] td:nth-child(3){color:#ad4200}
section{overflow-x:auto}table{min-width:700px}td:nth-child(-n+3){white-space:nowrap}
</style><h1>第41版だけが対象を選択していた場面</h1>
<p>区間を選ぶと、最初のフレームを両版の枠と照準で比較できます。分類は前後の映像を見たAIによる推定です。
「同じ敵を継続」は選択枠が元の敵に重なっているという判断です。枠の中心や照準が敵に合うことは保証しません。</p>
<p><a href="review.html">全区間を再生</a>　<a href="changes.html">ID変更を見る</a>　
<label>分類　<select id="kind"><option value="all">すべて</option>""" + menu + """</select></label></p>
<section><table><thead><tr><th>区間とフレーム</th><th>時間（ms）</th><th>判定</th><th>映像での観察</th></tr></thead>
<tbody>""" + "".join(items) + """</tbody></table></section>
<script>
const select=document.getElementById("kind");
select.onchange=()=>{
 for(const item of document.querySelectorAll("tbody tr"))
  item.hidden=select.value!=="all"&&select.value!==item.dataset.kind;
};
</script></html>"""
    (root/"extensions.html").write_text(page, encoding="utf-8")
