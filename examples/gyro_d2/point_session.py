"""Small, local-only records for a sequence of independent click trials."""
import csv
import io
import json
from statistics import median

from point_diagnostics import diagnose


def _save(path, content):
    # Parent directories are private and newly created for this session.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(path)


def result(record):
    score = record.get("score", {}) if record["complete"] else {}
    verdict = "ABORT"
    if score:
        status = record["rows"][-1][1]
        requested = next((pulse for *_,pulse in record["rows"] if pulse), 0)
        if status["startup"] or status["trim"] != requested:
            verdict = "CHECK"
        else:
            verdict = "INSIDE" if score["hit"] else "OUTSIDE"
    return dict(round=record["trial"], target=tuple(record["target"]), verdict=verdict,
                x=score.get("x"), y=score.get("y"), error=score.get("error"),
                arrival_ms=score.get("arrival_ms"))


def _diagnostic_line(item, diagnosis):
    parts = [f"[D2] 診断専用 #{item['round']}（{item['verdict']}のまま）"]
    if diagnosis["pre_trim"]:
        parts.append(f"微調整要求前 {diagnosis['pre_trim']['error']:.2f}px")
    h = diagnosis["hold"]
    if h:
        parts.append(f"保持中 {h['error']:.2f}px　残差 X{h['dx']:+.2f} Y{h['dy']:+.2f}px"
                     "（目標−移動量、右・下が正）")
    else:
        parts.append("保持中は評価不可　" + diagnosis["reason"])
    return "　".join(parts)


def summary(results):
    valid = [r for r in results if r['verdict'] in ("INSIDE","OUTSIDE")]
    hits = sum(r['verdict'] == "INSIDE" for r in valid)
    check = sum(r['verdict'] == "CHECK" for r in results)
    aborted = len(results)-len(valid)-check
    lines = [f"全{len(results)}回　採点{len(valid)}回　範囲内{hits}回　参考{check}回　中断{aborted}回"]
    if valid:
        err = median(r["error"] for r in valid)
        lines.append(f"保持誤差の中央値 {err:.2f}px　範囲内率 {100*hits/len(valid):.1f}%")
        times = [r["arrival_ms"] for r in valid if r["arrival_ms"] is not None]
        if times:
            lines.append(f"100ms連続で半径5px以内に入った試行 {len(times)}/{len(valid)}回"
                         f"　初回到達の中央値 {median(times):.1f}ms（Mac受信）")
    lines.append("静止背景からの推定。参考・中断は精度集計から除外。Piの終了集計は別途確認。")
    # Never merge provisional or interrupted windows into the scored population.
    observed = [r for r in results if r.get("diagnosis", {}).get("valid")]
    if any("diagnosis" in r for r in results):
        lines.append(f"診断専用　700〜950msの保持を確認 {len(observed)}/{len(results)}回"
                     "（採点・範囲内率は変更なし）")
        for verdict, name in (("CHECK", "参考"), ("ABORT", "中断")):
            errors = [r["diagnosis"]["hold"]["error"] for r in observed if r["verdict"] == verdict]
            if errors:
                lines.append(f"  {name}のうち保持を確認できた{len(errors)}回の誤差中央値 {median(errors):.2f}px")
    return lines


def _csv(results):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["trial","target_dx","target_dy","verdict","x","y","error_px","arrival_ms"])
    for r in results:
        writer.writerow([r["round"], *r["target"], r["verdict"], r["x"], r["y"],
                         r["error"], r["arrival_ms"]])
    return out.getvalue()


class Session:
    def __init__(self, root):
        self.root = root
        self.results = []
        self.folder = None

    def begin(self, trial):
        if self.results and trial <= self.results[-1]["round"]:
            raise ValueError("試行番号の再使用を検出しました。")
        self.folder = self.root / f"{trial:04d}"
        self.folder.mkdir(mode=0o700)

    def save(self, record, lines):
        _save(self.folder/"point.json", json.dumps(record, allow_nan=False, ensure_ascii=False))
        item = result(record)
        diagnosis = diagnose(record)
        detail = _diagnostic_line(item, diagnosis)
        _save(self.folder/"summary.txt", "\n".join([*lines, detail])+"\n")
        self.results.append(dict(item, diagnosis=diagnosis))
        _save(self.root/"trials.csv", _csv(self.results))
        _save(self.root/"summary.txt", "\n".join(summary(self.results))+"\n")
        _save(self.folder/"hold.json", json.dumps(diagnosis, allow_nan=False, ensure_ascii=False))
        print(detail, flush=True)
        # The window and all control code receive the original result alone.
        return item


def review(folder, replay):
    """Recompute from per-frame decisions. CSV and text are never inputs."""
    if (folder/"point.json").is_file():
        record = json.loads((folder/"point.json").read_text(encoding="utf8"))
        return replay(record)
    results = []
    for child in sorted(folder.glob("[0-9][0-9][0-9][0-9]")):
        record = json.loads((child/"point.json").read_text(encoding="utf8"))
        if record.get("version") != 1 or record.get("trial") != int(child.name):
            raise ValueError("フォルダーと試行番号が一致しません。")
        if record["complete"]:
            if not record.get("score"):
                raise ValueError("完了試行に採点データがありません。")
            replay(record)
        results.append(dict(result(record), diagnosis=diagnose(record)))
    if not results:
        raise ValueError("再集計できる座標試験がありません。")
    return summary(results)
