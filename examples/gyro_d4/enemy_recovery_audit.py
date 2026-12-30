"""Match offline, post-run visual reviews to explicit frame keys for D4 v42."""
from collections import Counter
from html import escape
from itertools import groupby
from statistics import median

from enemy_aim_track import LATENCY
from enemy_lock_replay import pinned
from enemy_lock_score import durations
from enemy_validation import read, require, unique

CATEGORIES = ("enemy", "false", "unknown")
WORDS = dict(enemy="敵本体", false="敵以外", unknown="保留", same="同じ敵", wrong="別の敵")
REASONS = dict(no_ink="敵色不足", off_hue="色相差", ally="自軍色優勢", dark="明部不足", resume="画像で再捕捉")


def key(r):
    return r["window"], int(r["frame"])


def verdicts(rows, data, allowed):
    table = unique(data, key)
    require(table.keys() == {key(r) for r in rows}, "Inconsistent visual audit frame keys")
    require(all(d["classification"] in allowed for d in data), "Unknown audit category")
    return table


def classify(traces, checks):
    """The same visible box at the same instant gets a single assessment across versions."""
    first = [a for a in traces[41] if a["box"]]
    extra = [b for a,b in zip(traces[41], traces[42]) if b["box"] and not a["box"]]
    shared = verdicts(first, read(checks/"labels.csv"), CATEGORIES)
    returns = verdicts(extra, read(checks/"returns.csv"), ("same","wrong","false","unknown")) if extra else {}
    for a,b in zip(traces[41],traces[42]):
        if a["box"]:
            a["review"] = shared[key(a)]
            if b["box"]:
                require(a["box"] == b["box"], "Unreviewed position change")
                b["review"] = a["review"]
        elif b["box"]:
            b["review"] = returns[key(b)]


def reviewed_stats(rows):
    times, counts = Counter(), Counter()
    for r in rows:
        if r["box"]:
            category = r["review"]["classification"]
            # A wrong return still points at an enemy, and is counted separately as a switch.
            if category in ("same","wrong"):
                category = "enemy"
            times[category] += r["dt"]
            counts[category] += 1
    return {**{k+"_s":times[k] for k in CATEGORIES}, **{k+"_frames":counts[k] for k in CATEGORIES}}


def differences(traces):
    def change(pair):
        a,b = pair
        if bool(a["box"]) == bool(b["box"]):
            return None
        source = a if a["box"] else b
        return (a["window"], source["id"], b["audit"].get("blocked","resume"))
    for tag, pairs in groupby(zip(traces[41],traces[42]), change):
        if tag is None:
            continue
        w,identity,reason = tag
        rows = [a if a["box"] else b for a,b in pairs]
        observations = list(dict.fromkeys((r["review"]["classification"],r["review"]["note"])
                                          for r in rows if "review" in r))
        text = " ／ ".join(WORDS[k]+"・"+note for k,note in observations)
        yield dict(window=w, start=rows[0]["frame"], end=rows[-1]["frame"], id=identity,
                   reason=reason, frames=len(rows), seconds=sum(r["dt"] for r in rows), note=text)


def continuity(traces):
    """Split runs on any missing frame. The filter-only control removes just the image returns."""
    control = [b if a["box"] else a for a,b in zip(traces[41],traces[42])]
    for name, rows in (("v41",traces[41]), ("filter_only",control), ("v42",traces[42])):
        for category in ("all", *CATEGORIES):
            def identity(row):
                if not row["box"]:
                    return None
                label = row["review"]["classification"]
                if label in ("wrong","same"):
                    label = "enemy"
                return row["id"] if category in ("all",label) else None
            times = [r["seconds"] for r in durations(rows,identity)]
            yield dict(mode=name, subset=category, runs=len(times),
                       median_ms=1000*median(times) if times else None, seconds=sum(times),
                       over_latency=sum(t >= LATENCY for t in times))


def return_times(previous, traces, warmup):
    """Fixed denominator: every v41 same-person reacquisition, even if the new gate vetoed it."""
    pinned([previous/"decisions.csv"], "3c503682b35fc8033438355ba0becf617dd14aac52f8916f63ae6bea625b5519")
    pinned([previous/"switches.csv"], "b5a594195133af9dfd67c65913b01c12e35df68ee8c72cdbf27c487ab87f5997")
    events = unique(read(previous/"switches.csv"),lambda r:r["key"])
    seq = unique(traces[42], key)
    for d in read(previous/"decisions.csv"):
        if d["classification"] != "same":
            continue
        e = events[d["key"]]
        w,i,j = e["window"],int(e["before"]),int(e["after"])
        gap = [seq[w,n] for n in range(i+1,j) if (w,n) in seq]
        earlier = [r for r in gap if r["id"] == int(e["old"]) and
                   r["review"]["classification"] == "same"]
        first = earlier[0] if earlier else None
        yield dict(key=e["key"], before=i, next_detection=j, previous_gap_ms=e["gap_ms"],
                   first_return=first["frame"] if first else None,
                   earlier_ms=1000*(seq[w,j]["pts"]-first["pts"]) if first else 0.,
                   same_s=sum(r["dt"] for r in earlier),
                   through_next=bool(first) and len(earlier)==j-first["frame"],
                   old_kept=bool((seq.get((w,i)) or warmup[w,i])["box"]), next_kept=bool(seq[w,j]["box"]))


def gallery(root, events):
    rows = []
    counts = Counter()
    for e in events:
        w,first,last = e["window"],e["start"],e["end"]
        reason = e["reason"]
        counts[reason] += 1
        rows.append(f"""<tr data-kind="{reason}" id="{w}-{first}">
<td><a href="review.html?window={w}&amp;frame={first}">{w}　{first}–{last} ↗</a></td>
<td>{1000*e['seconds']:.1f}</td><td>{REASONS[reason]}</td><td>{escape(e['note'] or "未確認")}</td></tr>""")
    menu = "".join(f'<option value="{k}">{name}　{counts[k]}件</option>' for k,name in REASONS.items())
    page = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第42版で選択が変わった場面</title>
<style>
body{max-width:1100px;margin:32px auto;padding:0 16px;background:#f0f5f8;color:#152c43;
font:15px/1.6 -apple-system,'Hiragino Sans',sans-serif}h1{font-size:24px}
a{color:#53409f}select{font:inherit;border-radius:6px;padding:6px}
table{width:100%;border-collapse:collapse;background:white}td,th{text-align:left;
padding:12px;border-bottom:1px solid #dee4ed}th{background:#18354b;color:white}
td:first-child{font-weight:bold}td:nth-child(2){text-align:right}
td:nth-child(3){color:#99295c}[data-kind=resume] td:nth-child(3){color:#53409f}
section{overflow-x:auto}table{min-width:720px}td:nth-child(-n+3){white-space:nowrap}
</style><h1>第42版で選択が変わった場面</h1>
<p>区間を選ぶと両版を重ねて再生できます。紫の「画像で再捕捉」は第42版だけが枠を出した区間です。
赤は第41版の枠を抑制した理由です。区間をまたいで理由やIDが変わると行を分けます。</p>
<p>右端は選択枠が何に重なったかをAIが映像で確認した結果です。人手未確認の推定を含みます。
抑制した区間の「敵本体」は敵を見逃した可能性を示します。</p>
<p><a href="review.html">両版を再生</a>　<a href="changes.html">ID変更を見る</a>　
<label>理由　<select id="kind"><option value="all">すべて</option>""" + menu + """</select></label></p>
<section><table><thead><tr><th>区間とフレーム</th><th>時間（ms）</th><th>処理</th><th>映像での観察</th></tr></thead>
<tbody>""" + "".join(rows) + """</tbody></table></section>
<script>
const select=document.getElementById("kind");
select.onchange=()=>{
 for(const item of document.querySelectorAll("tbody tr"))
  item.hidden=select.value!=="all"&&select.value!==item.dataset.kind;
};
</script></html>"""
    (root/"differences.html").write_text(page,encoding="utf-8")
