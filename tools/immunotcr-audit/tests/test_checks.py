import csv
import random

from immunotcr_audit import auroc_midrank, audit, null_band
from immunotcr_audit import checks, cli


def _rows(n=600, seed=1, leak=False):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        y = 1 if rng.random() < 0.5 else 0
        rows.append({"y": y, "epitope": rng.choice("ABCDEFGH"),
                     "cdr3": "CASS" + "A" * rng.randint(3, 8) + "F",
                     "v_gene": ("TRBV7" if (y == 1 or not leak) else "") if rng.random() < 0.9 else "",
                     "source": rng.choice(["s1", "s2"])})
        if leak:
            rows[-1]["v_gene"] = "TRBV7" if y == 1 else ""
    return rows


def test_auroc_known_values():
    assert auroc_midrank([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert auroc_midrank([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5
    assert auroc_midrank([1, 2], [1, 1]) is None


def test_null_band_is_reproducible_and_small_on_noise():
    r = _rows()
    sc = [x["epitope"] for x in r]
    sc = [ord(s) for s in sc]
    ys = [x["y"] for x in r]
    assert null_band(sc, ys) == null_band(sc, ys)
    assert null_band(sc, ys) < 0.1


def test_presence_channel_detected():
    base = _rows()
    for i, r in enumerate(base):  # fill rate independent of label: blank every 10th row of each class
        r["v_gene"] = "" if (i // 2) % 10 == 0 else "TRBV7"
        r["y"] = i % 2
    clean = {x["check"]: x for x in audit(base, label="y", v_gene="v_gene")}
    leaky = {x["check"]: x for x in audit(_rows(leak=True), label="y", v_gene="v_gene")}
    assert clean["D1 annotation presence: v_gene"]["pass"] is True
    d1 = leaky["D1 annotation presence: v_gene"]
    assert d1["pass"] is False and d1["fill_rate_positive"] == 1.0 and d1["fill_rate_negative"] == 0.0


def test_source_at_rate_one_is_flagged():
    rows = _rows()
    for r in rows:
        r["source"] = "pos_only" if r["y"] == 1 else "neg_only"
    res = checks.d4_source_vs_label(rows, "source")
    assert res["pass"] is False and set(res["sources_at_rate_0_or_1"]) == {"pos_only", "neg_only"}


def test_epitope_rate_flatness():
    rows = _rows()
    for i, r in enumerate(rows):  # make every epitope exactly half positive
        r["y"] = i % 2
        r["epitope"] = "E%d" % (i // 2 % 5)
    assert checks.d5_epitope_rate_flatness(rows, "epitope")["pass"] is True
    for r in rows:
        r["y"] = 1 if r["epitope"] in ("E0", "E1") else 0
    assert checks.d5_epitope_rate_flatness(rows, "epitope")["pass"] is False


def test_epitope_baseline_finds_planted_rate_gap():
    rows = _rows(1500)
    for r in rows:
        r["y"] = 1 if r["epitope"] in "ABCD" else 0
    res = checks.d2_metadata_baseline(rows, "epitope", headline=0.9)
    assert res["value"] > 0.9


def test_length_channel_and_naming_format():
    rows = _rows(800)
    for r in rows:
        r["cdr3"] = "C" + "A" * (12 if r["y"] else 10) + "F"
        r["v_gene"] = "TCRBV07-02" if r["y"] else "TRBV7-2"
    assert checks.d6_length_channel(rows, "cdr3")["value"] == 1.0
    assert checks.d8_naming_format(rows, "v_gene")["pass"] is False


def test_cli_writes_json(tmp_path):
    p = tmp_path / "d.csv"
    rows = _rows(300)
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "epitope", "cdr3", "v_gene", "source"])
        for r in rows:
            w.writerow([r["y"], r["epitope"], r["cdr3"], r["v_gene"], r["source"]])
    out = tmp_path / "o.json"
    assert cli.main([str(p), "--label-col", "label", "--epitope-col", "epitope", "--cdr3-col", "cdr3",
                     "--v-col", "v_gene", "--source-col", "source", "--json", str(out)]) == 0
    assert out.exists()
