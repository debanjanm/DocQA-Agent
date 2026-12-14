import csv
import json

import evals.calibration as cal


def test_cohen_kappa_perfect_chance_and_empty():
    assert cal.cohen_kappa([("yes", "yes"), ("no", "no")]) == 1.0
    assert cal.cohen_kappa([("yes", "no"), ("no", "yes")]) == -1.0
    assert cal.cohen_kappa([]) is None
    assert cal.cohen_kappa([("yes", "yes")]) is None  # all one label: kappa undefined


def test_export_then_calibrate(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "RAW", tmp_path)
    report = tmp_path / "answer_report.json"
    claims = [
        {"mode": "instant", "question": "q", "claim": f"c{i}", "passages": {"1": "p"}, "supported": s}
        for i, s in enumerate(["yes", "no", "yes", "partial"])
    ]
    report.write_text(json.dumps({"claims": claims}))
    out = tmp_path / "labels.csv"
    assert cal.export_labels(report, 10, out) == 4
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["human"] = r["judge"] if r["judge"] != "partial" else "no"
    rows[0]["human"] = ""  # unlabelled rows are skipped
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cal.FIELDS)
        w.writeheader()
        w.writerows(rows)
    result = cal.calibrate(out)
    assert result["n"] == 3 and result["confusion"]["partial"]["no"] in (0, 1)
    assert (tmp_path / "judge_calibration.json").exists()
