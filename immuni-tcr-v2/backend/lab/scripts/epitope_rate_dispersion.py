#!/usr/bin/env python3
"""Is the epitope-identity shortcut explained by single-class epitopes?

Usage:
    python lab/scripts/epitope_rate_dispersion.py \
        --train <train.csv> --test <test*.csv> [--label-col binder] [--json o.json]

Why this is needed
------------------
`epitope_identity_baseline.py` shows that the reported performance can be
obtained without reading the CDR3b at all. The obvious objection is:

    "Single-class epitopes cannot contribute to AUROC; drop them and the
    problem goes away."

This script tests that objection: for every test subset it measures AUROC
(a) over all rows and (b) over the rows of genuinely two-class epitopes
only.

Measured result (epiTCR, 2026-12-02)
------------------------------------
    withMHC    (9 subsets):  0.9625 -> 0.9180  (66.01% of rows)
    withoutMHC (15 subsets): 0.9764 -> 0.9110  (59.19% of rows)

It does NOT collapse to 0.5. So the source of the shortcut is not
single-class-NESS; single-class epitopes are only the tail of the
distribution. The real mechanism is the dispersion of the per-epitope
positive rate: even among two-class epitopes the rates run from 0.0002 to
0.2141, a range of roughly 700-fold.

The limit of this finding: it is not a flaw of any TOOL but a property of
the DATASET. epiTCR's own peptide-held-out split gives 0.75 (see
EVAL_FIELD_LEAKAGE_TABLE.md section 3b.4).
"""
from __future__ import annotations
import argparse, collections, csv, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakage_table import auroc_midrank  # noqa: E402


def read(path: str, ecol: str, lcol: str) -> list[tuple[str, int]]:
    out = []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            try:
                y = int(float(r[lcol]))
            except (KeyError, TypeError, ValueError):
                continue
            if y in (0, 1) and r.get(ecol):
                out.append((r[ecol].strip(), y))
    return out


def counts(rows) -> dict[str, list[int]]:
    agg: dict = collections.defaultdict(lambda: [0, 0])
    for e, y in rows:
        agg[e][y] += 1
    return agg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--epitope-col", default="epitope")
    ap.add_argument("--label-col", default="binder")
    ap.add_argument("--json")
    a = ap.parse_args()

    tr = read(a.train, a.epitope_col, a.label_col)
    if not tr:
        print("ERROR: no rows could be read from the training file", file=sys.stderr)
        return 1
    agg = counts(tr)
    rate = {e: p / (n + p) for e, (n, p) in agg.items()}
    glob = sum(y for _, y in tr) / len(tr)
    single = sum(1 for n, p in agg.values() if n == 0 or p == 0)
    two_rates = sorted(p / (n + p) for n, p in agg.values() if n > 0 and p > 0)

    print(f"TRAIN {os.path.basename(a.train)}: n={len(tr)} epitopes={len(agg)} "
          f"single-class={single} ({single/len(agg):.1%}) global rate={glob:.4f}")
    if two_rates:
        q = lambda f: two_rates[min(len(two_rates) - 1, int(f * len(two_rates)))]
        print(f"  two-class epitope rates: min={two_rates[0]:.4f} "
              f"p25={q(.25):.4f} median={q(.5):.4f} p75={q(.75):.4f} max={two_rates[-1]:.4f}"
              f"  ({two_rates[-1]/two_rates[0]:.0f}x range)")
    print()
    print(f"{'file':14s}{'n':>8s}{'epitope':>9s}{'2cls':>6s}{'ALL':>9s}{'TWO-CLASS':>11s}{'2cls row%':>13s}")
    print("-" * 68)

    per, alls, twos, shares = [], [], [], []
    for t in a.test:
        rs = read(t, a.epitope_col, a.label_col)
        if not rs:
            print(f"{os.path.basename(t):14s}  SKIPPED (no rows)")
            continue
        ea = counts(rs)
        two = {e for e, (n, p) in ea.items() if n > 0 and p > 0}
        a_all = auroc_midrank([(rate.get(e, glob), y) for e, y in rs])
        sub = [(rate.get(e, glob), y) for e, y in rs if e in two]
        a_two = auroc_midrank(sub) if sub else None
        share = len(sub) / len(rs)
        if a_all is not None:
            alls.append(a_all)
        if a_two is not None:
            twos.append(a_two)
        shares.append(share)
        per.append({"file": os.path.basename(t), "n": len(rs), "n_epitope": len(ea),
                    "n_two_class": len(two), "auroc_all": a_all,
                    "auroc_two_class_only": a_two, "two_class_row_share": round(share, 4)})
        print(f"{os.path.basename(t):14s}{len(rs):8d}{len(ea):9d}{len(two):6d}"
              f"{a_all:9.4f}{(f'{a_two:.4f}' if a_two is not None else "-"):>11s}{share:13.2%}")

    print("-" * 68)
    if alls and twos:
        print(f"{'MEAN':14s}{'':8s}{'':9s}{'':6s}{statistics.fmean(alls):9.4f}"
              f"{statistics.fmean(twos):11.4f}{statistics.fmean(shares):13.2%}")
        print(f"\nALL rows     : {statistics.fmean(alls):.4f}  "
              f"(min {min(alls):.4f} max {max(alls):.4f})")
        print(f"TWO-CLASS    : {statistics.fmean(twos):.4f}  "
              f"(min {min(twos):.4f} max {max(twos):.4f})  n={len(twos)}")
        print("\nIf the TWO-CLASS value is NEAR 0.5 the shortcut comes from single-class epitopes;")
        print("if it stays HIGH the shortcut comes from rate dispersion (the actual case).")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"train": a.train, "n_train": len(tr), "n_epitope": len(agg),
                       "n_single_class": single, "global_rate": round(glob, 6),
                       "two_class_rate_min": two_rates[0] if two_rates else None,
                       "two_class_rate_max": two_rates[-1] if two_rates else None,
                       "per_test": per,
                       "mean_auroc_all": statistics.fmean(alls) if alls else None,
                       "mean_auroc_two_class_only": statistics.fmean(twos) if twos else None,
                       "mean_two_class_row_share": statistics.fmean(shares) if shares else None},
                      fh, indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
