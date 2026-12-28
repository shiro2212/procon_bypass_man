# Read the existing 13-column report log after tee, outside the USB worker.
# Only start/play rows own the generated B. A manual B at abort is unrelated.
BEGIN {
    FS = ","
    degrees = 180 / atan2(0, -1)
}
function show(line) {
    if (live) {
        print line
        fflush()
    } else {
        recent[n++ % 12] = line
    }
}
function finish(status,    elapsed,desc) {
    if (!active) return
    active = 0
    if (status != "done" || gap || !saw_b) {
        desc = "[ROLL] " name " / " status
        if (gap) desc = desc " / ログ欠落または不整合"
        if (!saw_b) desc = desc " / B記録なし"
        show(desc wait_note)
        return
    }
    elapsed = (now - start) / 1000
    show(sprintf("[ROLL] %s / B開始 %.1fms / B保持 %.1fms / B時 %+.1f° / 復帰 %.1fms",
                 name, delay, held / 1000, angle, elapsed) wait_note)
    if (!(name in count)) order[++k] = name
    count[name]++
    total[name] += delay
}
# Sideband data belongs only to the immediately following matching report.
# A nonblocking log write may be dropped, so never reuse an older reason.
$1 == "ROLL_REASON" || $1 == "ROLL_WAIT" {
    sub(/\r$/, "")
    if ($2 !~ /^[0-9]+$/ || $3 !~ /^[a-zA-Z0-9_-]+$/) next
    if ($1 == "ROLL_REASON" && NF == 4 && $4 != "") {
        detail = $4
    } else if ($1 == "ROLL_WAIT" && NF == 5 && $4 ~ /^(release|limit)$/ && $5 ~ /^[0-9]+$/) {
        detail = sprintf(" / 追加待ち %.1fms（%s）", $5 / 1000, $4 == "release" ? "離した" : "上限")
    } else next
    meta_row = NR + 1
    meta_type = $1
    meta_time = $2
    meta_name = $3
    next
}
$1 != "ROLL" {
    if ($0 ~ /^\[ROLL\] mode=[a-zA-Z0-9_-]+ GP[0-9]+( --(no-)?reject)?$/) mode = $0
    if (index($0, "[ROLL] 切替未成立 / ") == 1) {
        missed++
        if ($0 == "[ROLL] 切替未成立 / マイナス（−）が足りません") no_minus++
    }
    if (live) {
        print
        fflush()
    }
    next
}
{ sub(/\r$/, "") }
NF != 13 || $2 !~ /^[0-9]+$/ || $3 !~ /^-?[0-9]+$/ ||
$4 !~ /^[a-zA-Z0-9_-]+$/ || $6 !~ /^[01]$/ ||
$9 !~ /^-?[0-9]+([.][0-9]+)?$/ || $12 !~ /^[0-9]+$/ || $13 !~ /^[0-9]+$/ {
    if (active) gap = 1
    next
}
{
    now = $2 + 0
    event = $7
    matched = (NR == meta_row && $2 == meta_time && $4 == meta_name)
    if (!live) {
        if (!($4 in samples)) names[++patterns] = $4
        samples[$4]++
        if (event == "start") started[$4]++
        if (event == "reject") rejected[$4]++
    }
    if (event == "start") {
        finish("途中終了")
        active = 1
        name = $4
        start = now
        wait_note = ""
        held = gap = saw_b = prev_b = 0
    } else if (active) {
        if (now <= prev || now - prev != $3 || name != $4) gap = 1
        if (prev_b) held += now - prev
        if (event != "play" && event != "wait") finish(event == "done" || event == "abort" || event == "error" ? event : "途中終了")
    }
    if (event == "reject") {
        reason = matched && meta_type == "ROLL_REASON" ? detail : "発動条件外"
        show("[ROLL] " $4 " / reject（" reason "）")
        if (!live) {
            sub(/( |（).*/, "", reason)
            if (!(reason in refusals)) reasons[++groups] = reason
            refusals[reason]++
        }
    }
    if (!active) next
    if ($6 && !saw_b) {
        saw_b = 1
        if (matched && meta_type == "ROLL_WAIT") wait_note = detail
        delay = (now - start) / 1000
        angle = atan2($13 - 2114, $12 - 2080) * degrees - $9
        angle = (angle + 540) % 360 - 180
    }
    prev = now
    prev_b = $6 + 0
}
END {
    if (!live) {
        finish("末尾未完了")
        if (mode) print mode
        if (missed) printf "[切替] 組み合わせ不足 %d件（うちマイナスのみ不足 %d件）\n", missed, no_minus
        for (i = 1; i <= patterns; i++) {
            id = names[i]
            printf "[記録] %s / 入力 %d件 / 開始 %d件 / 拒否 %d件\n", id, samples[id], started[id], rejected[id]
        }
        for (i = 1; i <= groups; i++) {
            reason = reasons[i]
            printf "[拒否理由] %s / %d件\n", reason, refusals[reason]
        }
        if (!n) print "[ROLL] 発動・受付拒否の記録がありません。"
        for (i = n > 12 ? n - 12 : 0; i < n; i++) print recent[i % 12]
        for (i = 1; i <= k; i++) {
            id = order[i]
            printf "[集計] %s / 再生完了 %d件 / B開始平均 %.1fms\n", id, count[id], total[id] / count[id]
        }
    }
}
