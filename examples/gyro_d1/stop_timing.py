"""D1 tap test. Controller stop and visible motion are measured separately."""
from bisect import bisect_right
from statistics import median

from stop_motion import measure_stop


STOP_COLUMNS = ("id","trial","count","end","early","duration_ms","release_processing_ms",
                "last_to_stop_ms","sync_half_ms","usb_to_capture_ms","stop_to_last_ms",
                "steps","endpoint_px","tail_px","pending_min_px","pending_max_px","reason")


def at_stop(motion, start_bounds, stop_bounds):
    """Do not interpolate across the boundary at which a new frame arrived."""
    a,b = start_bounds
    lo,hi = stop_bounds
    if motion["onset"] <= b:
        raise ValueError("初動とUSB書込の順序が不明です。")
    times,positions = zip(*motion["path"])
    j,k = bisect_right(times,lo)-1,bisect_right(times,hi)-1
    if j<0 or k>=len(times)-1 or lo-times[j]>.06 or hi-times[k]>.06:
        raise ValueError("無補正書込時の受信済み映像が不確かです。")
    pending = [motion["endpoint"]-x for x in positions[j:k+1]]
    return dict(usb_to_capture_ms=(motion["onset"]-(a+b)/2)*1000,
                stop_to_last_ms=(motion["last"]-(lo+hi)/2)*1000,
                steps=motion["steps"], endpoint_px=motion["endpoint"],tail_px=motion["tail"],
                pending_min_px=min(pending),pending_max_px=max(pending))


def stop_row(key, trial, event, frames, width, data, bounds, start):
    last,stop,up,up_write = (event[k] for k in ("last_us","stop_us","release_read_us","release_us"))
    first = event["write_us"]
    end = event["end"]
    count = event["count"]
    limit = 6 if trial<=10 else 12
    if (any(type(v) is not int for v in (last,stop,up,up_write)) or
            not first<=last<stop<=up_write<=data["pi"]["last_us"] or
            not last<up<=up_write or end not in ("release","timeout") or
            (end=="release" and stop!=up_write) or
            (end=="timeout" and stop>=up) or
            (count==1)!=(last==first)):
        raise ValueError(f"{key} 最終加算・無補正・解放の時刻または件数が不正です。")
    lo,hi = bounds(data,stop)
    if bounds(data,up_write)[1] >= frames[-1].received:
        raise ValueError(f"{key} 解放の記録が映像の区間外です。")
    early = end=="release" and count<limit and up-event["read_us"]<limit*15000
    result = dict(id=key,trial=f"C{trial:02d}",count=count,end=end,early=early,
                  duration_ms=(stop-first)/1000,release_processing_ms=(up_write-up)/1000,
                  last_to_stop_ms=(stop-last)/1000,
                  sync_half_ms=500*max(hi-lo,start[1]-start[0]),reason="")
    try:
        motion = measure_stop(frames,width,trial)
        result.update(at_stop(motion,start,(lo,hi)))
    except ValueError as exc:
        result["reason"] = str(exc)
    return result


def stop_summary(rows,data):
    manual=[r for r in rows if r["early"]]
    auto=sum(r["end"]=="timeout" for r in rows)
    accepted=[r for r in rows if not r["reason"]]
    lines=[f"D1 短押し　途中解除 {len(manual)}回　上限停止 {auto}回　"
           f"上限付近の解放 {len(rows)-auto-len(manual)}回　映像有効 {len(accepted)}/12回"]
    for r in rows:
        label="途中解除" if r["early"] else "上限停止" if r["end"]=="timeout" else "上限付近"
        msg = r["reason"] or (f'終点 {r["endpoint_px"]:.1f}px　'
                              f'無補正書込→最終移動受信 {r["stop_to_last_ms"]:.1f}ms')
        lines.append(f'{r["id"]} {r["trial"]} {label} {r["count"]}件　{msg}')
    if manual:
        lines.append(f"途中解除 {len(manual)}回で解放を受信したレポートから角速度加算なし。"
                     f"解放受信→書込完了の中央値 {median(r['release_processing_ms'] for r in manual):.2f}ms")
    else:
        lines.append("予定件数に達する前の解除がなく、途中解除の評価は保留。")
    for subset,title in ((manual,"途中解除"),([r for r in rows if r["end"]=="timeout"],"上限停止")):
        valid = [r for r in subset if not r["reason"]]
        if valid:
            lines.append(f"{title} 映像有効{len(valid)}/{len(subset)}回　無補正書込から最後の移動フレームの受信まで"
                         f" 中央値 {median(r['stop_to_last_ms'] for r in valid):.1f}ms")
    if data["pi"]["idle_errors"]:
        lines.append("初回前のUSB異常あり。セッション全体は保留。")
    lines.append("手を離した物理時刻とモニター表示は未計測。終点は指令方向を正とした推定。"
                 "1〜2区間だけの短い映像応答も含み、通常の初動統計とは別集計。Pi終了集計も確認してください。")
    return lines
