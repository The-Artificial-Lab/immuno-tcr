#!/usr/bin/env python3
"""How well does epitope identity alone predict the label, ignoring the TCR?

Usage:
    python lab/scripts/epitope_identity_baseline.py \
        --train YOL/train.csv --test YOL/test01.csv [YOL/test02.csv ...] \
        [--epitope-col epitope] [--label-col binder] [--json out.json]

What it does
----------
It computes two baselines, neither of which ever looks at the CDR3b:

1. **LEARNED** -- the per-epitope positive rate is learned from the TRAINING
   file and applied to the test file. An epitope unseen in training falls
   back to the global rate. This is information a real model could reach,
   so **this is the defensible claim.**

2. **ORACLE** -- the rates are taken from the test file's OWN labels. An
   upper bound, not learnable; it shows only the channel's theoretical
   capacity.

Separating the two is essential: across epiTCR's 15 subsets the oracle
gives 0.9801 while the learned version gives 0.9363, so the oracle
overstates by 0.044.

Why it matters
------------
This baseline says how much of a reported performance comes from **epitope
composition**. If it is close to the reported score, that score is not
evidence of TCR-epitope recognition.

Pozitif kontrol
---------------
On a set whose per-epitope rate is balanced it must give **exactly
0.5000**. NetTCR-2.0 (1:5 at every epitope): measured **0.5000**. The
method does not produce a high number everywhere.

Prior work: the LIT-PCBA audit (arXiv 2507.21404) set up the same form in
drug discovery -- *"a trivial memorization-based baseline with no learnable
parameters ... match or exceed the reported performance"*. Our contribution
is carrying it into the TCR field and separating learned from oracle.
"""
from __future__ import annotations
import argparse, collections, csv, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakage_table import auroc_midrank  # noqa: E402

POS = {"1", "1.0", "true", "yes"}


def _read(path, ecol, lcol):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")))
    out = []
    for r in rows:
        y = str(r.get(lcol, "")).strip().lower()
        if y in POS:
            out.append((r.get(ecol, ""), 1))
        elif y in {"0", "0.0", "false", "no"}:
            out.append((r.get(ecol, ""), 0))
    return out


def _rates(pairs):
    ep = collections.defaultdict(lambda: [0, 0])
    for e, y in pairs:
        ep[e][y ^ 1] += 1          # [0]=positive, [1]=negative
    pos = sum(p for p, _ in ep.values())
    tot = sum(p + n for p, n in ep.values())
    return {e: p / (p + n) for e, (p, n) in ep.items()}, (pos / tot if tot else 0.5), ep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--epitope-col", default="epitope")
    ap.add_argument("--label-col", default="binder")
    ap.add_argument("--json")
    a = ap.parse_args()

    tr = _read(a.train, a.epitope_col, a.label_col)
    learned, global_rate, ep_tr = _rates(tr)
    print(f"TRAIN: {os.path.basename(a.train)} | {len(tr):,} rows | "
          f"{len(ep_tr)} epitopes | global positive rate {global_rate:.4f}")
    print(f"\n{'file':14s}{'rows':>9s}{'epitope':>9s}{'train-shared':>14s}"
          f"{'LEARNED':>12s}{'ORACLE':>9s}{'pos rate':>11s}")
    print("-" * 75)
    rows_out = []
    for path in a.test:
        te = _read(path, a.epitope_col, a.label_col)
        eps = {e for e, _ in te}
        rate_te, pr, _ = _rates(te)
        a_learn = auroc_midrank([(learned.get(e, global_rate), y) for e, y in te])
        a_or = auroc_midrank([(rate_te[e], y) for e, y in te])
        rows_out.append({"file": os.path.basename(path), "n": len(te),
                         "n_epitopes": len(eps),
                         "overlap_with_train": len(eps & set(learned)),
                         "learned_auroc": round(a_learn, 4),
                         "oracle_auroc": round(a_or, 4),
                         "positive_rate": round(pr, 4)})
        print(f"{os.path.basename(path)[:13]:14s}{len(te):9d}{len(eps):9d}"
              f"{len(eps & set(learned)):8d}/{len(eps):<5d}{a_learn:12.4f}{a_or:9.4f}{pr:11.4f}")
    print("-" * 75)
    L = [r["learned_auroc"] for r in rows_out]
    O = [r["oracle_auroc"] for r in rows_out]
    print(f"LEARNED  mean {statistics.mean(L):.4f}  min {min(L):.4f}  max {max(L):.4f}")
    print(f"ORACLE   mean {statistics.mean(O):.4f}  min {min(O):.4f}  max {max(O):.4f}")
    print("\nThe defensible number is the LEARNED one. The oracle is an upper bound.")
    if a.json:
        json.dump({"train": a.train, "global_rate": round(global_rate, 4),
                   "learned_mean": round(statistics.mean(L), 4),
                   "oracle_mean": round(statistics.mean(O), 4),
                   "per_file": rows_out},
                  open(a.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"JSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
