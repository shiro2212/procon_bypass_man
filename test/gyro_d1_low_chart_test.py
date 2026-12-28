"""Check both offline reports with synthetic low-strength observations."""
from html.parser import HTMLParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from low_chart import draw_low


class Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.dots = self.rows = self.gaps = 0
        self.text = []

    def handle_starttag(self, tag, attrs):
        assert tag not in {"script", "img", "iframe", "object", "link"}
        assert not {"src", "href", "onclick", "onload"}.intersection(dict(attrs))
        self.dots += tag == "circle"
        self.rows += tag == "tr"
        self.gaps += tag == "path" and dict(attrs).get("d", "").count("M") == 2

    def handle_data(self, text):
        self.text.append(text)


def verify():
    commands = [0, 80, -80, 40, -40, 0, 20, -20, 10, -10,
                0, -10, 10, -20, 20, 0, -40, 40, -80, 80]
    rows = []
    for i, command in enumerate(commands, 1):
        value = command / 10
        trace = [(-.04, 0), (-.02, .1), (0, None), (.02, value), (.04, value)]
        rows.append(dict(id=f"L{i:02d}", command=command, move=value, vertical=.12,
                         reason="", duration_ms=123.4, trace=trace))
    rows[1].update(move=None, reason="不可 <script> & 照合", trace=[])
    rows[2].update(move=0., reason="追跡不足", duration_ms=None)
    rows[3].update(move=-3.)
    rows[4].update(move=float("nan"), vertical=float("inf"))
    rows[5].update(move=3., trace=[])
    with TemporaryDirectory() as folder:
        lines = ["試験 <img> & 集計", "2行目"]
        draw_low(folder, rows, lines, 1280, 720, 1.25)
        original = (Path(folder) / "report.html").read_text(encoding="utf-8")
        audit = Audit()
        audit.feed(original)
        assert (audit.rows, audit.dots, audit.gaps) == (21, 17, 18)
        assert original.count("L01") == 2 and original.count("L20") == 2
        assert not any(s in original for s in ("http", "nan", "inf", "123.4"))
        for label in ("Pi未照合", "17/20", "±1.25px", "1280×720", "右 +80", "左 -80",
                      "対照 0", "欠測", "判定幅内", "指定方向", "逆方向", "対照・幅外"):
            assert label in original, label
        assert lines[0] in audit.text and "欠測・不可 <script> & 照合" in audit.text
        draw_low(folder, rows, lines, 1280, 720, None, matched=True)
        matched = (Path(folder) / "matched.html").read_text(encoding="utf-8")
        assert "Piログと照合済み" in matched and "123.4" in matched and "判定保留" in matched
        assert "判定幅内" not in matched and "指定方向" not in matched
        assert (Path(folder) / "report.html").read_text(encoding="utf-8") == original
        assert sorted(p.name for p in Path(folder).iterdir()) == ["matched.html", "report.html"]
        for row in rows:
            row.update(move=None, trace=[])
        draw_low(folder, rows, [], 1280, 720, None)
        empty = (Path(folder) / "report.html").read_text(encoding="utf-8")
        assert "0/20" in empty and "<circle" not in empty
    print("D1 low report, signed controls, missing traces, escaping and Pi comparison passed")


if __name__ == "__main__":
    verify()
