import json
from pathlib import Path

from pcv.site import build_html


def test_page_builds_from_committed_data():
    d = json.loads(Path("docs/data/splits.json").read_text())
    d["leak"] = json.loads(Path("docs/data/leak.json").read_text())
    d["feat"] = json.loads(Path("docs/data/features.json").read_text())
    d["check"] = json.loads(Path("docs/data/check.json").read_text())
    d["sizing"] = json.loads(Path("docs/data/sizing.json").read_text())
    d["paths"] = json.loads(Path("docs/data/paths.json").read_text())
    html = build_html(d)
    assert "$paths" not in html and len(d["paths"]["picks"]) == 4
    assert "$sizing" not in html
    assert "$check" not in html and len(d["check"]["real"]) == 48
    assert "$feat" not in html and len(d["feat"]) == 8
    assert "$leak" not in html and len({r["method"] for r in d["leak"]}) == 6
    for h in ("How far each method's score sits from the truth",
              "On real NSE stocks: two ways of testing, same days",
              "Which score predicted the real one", "How big the gap needs to be",
              "Seven paths per model, and what really happened"):
        assert h in html
    for c in ("c-leak", "c-feat", "c-check", "c-sizing", "c-paths"):
        assert f'id="{c}" class="sim-chart' in html
    assert 'id="pcv-charts" type="application/json"' in html
    assert "Split lab" in html and "$data" not in html
    assert set(d["layouts"]["21/5"]) == {"plain", "purged", "walk-forward", "combinatorial"}
    for segs in d["layouts"]["63/0"]["purged"]:  # every split covers every day once
        assert segs[0][0] == 0 and segs[-1][1] == d["n"] - 1
        assert all(a[1] + 1 == b[0] for a, b in zip(segs, segs[1:], strict=False))
