"""Command line: immunotcr-audit INPUT.csv --label-col label --epitope-col epitope ..."""
from __future__ import annotations

import argparse
import csv
import json
import sys

from .checks import audit


def main(argv=None):
    ap = argparse.ArgumentParser(prog="immunotcr-audit", description=__doc__)
    ap.add_argument("input", help="CSV file, one row per TCR-epitope pair")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--label-col", required=True, help="column with 0/1 labels (rows with other values are skipped)")
    ap.add_argument("--epitope-col")
    ap.add_argument("--cdr3-col")
    ap.add_argument("--v-col")
    ap.add_argument("--j-col")
    ap.add_argument("--hla-col")
    ap.add_argument("--source-col")
    ap.add_argument("--origin-col")
    ap.add_argument("--headline-auroc", type=float, help="a model's AUROC on this file, for the D2 gap")
    ap.add_argument("--json", help="write results here as well")
    a = ap.parse_args(argv)
    rows = []
    with open(a.input, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh, delimiter=a.sep):
            y = str(r.get(a.label_col, "")).strip()
            if y in ("0", "1"):
                r["y"] = int(y)
                rows.append(r)
    if not rows:
        sys.exit("no rows with a 0/1 label in column %r" % a.label_col)
    res = audit(rows, label="y", epitope=a.epitope_col, cdr3=a.cdr3_col, v_gene=a.v_col, j_gene=a.j_col,
                hla=a.hla_col, source=a.source_col, origin=a.origin_col, headline=a.headline_auroc)
    npos = sum(r["y"] for r in rows)
    print(f"{a.input}: {len(rows)} rows, {npos} positive ({npos / len(rows):.4f})")
    for x in res:
        flag = {True: "pass", False: "FLAG", None: "n/a"}[x["pass"]]
        extra = "" if x.get("null_band") is None else f"  band {x['null_band']}"
        print(f"  [{flag:4}] {x['check']}: {x['value']}{extra}")
    if a.json:
        json.dump({"input_rows": len(rows), "positives": npos, "results": res}, open(a.json, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
