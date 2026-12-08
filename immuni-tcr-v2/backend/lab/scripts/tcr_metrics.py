"""Which question does this document answer: under which SINGLE definition are
TCR-epitope evaluation metrics computed?

CANONICAL METRICS MODULE. The denominator of macro-AUROC went undocumented in
this project for a long time, and that produced a direct inconsistency in the
manuscript draft:

    Draft text      : "62 epitopes with >=5 positives"  ->  no such set EXISTS
    Actual filter   : ">=1 positive, >=1 negative"       ->  n=62,  macro=0.6860
    What the text says: ">=5 positives, >=1 negative"    ->  n=47,  macro=0.6418

held_out_v1 contains 191 unique epitopes; 77 of them have >=5 positives, of
which 47 have a mathematically defined AUROC (i.e. also have >=1 negative),
leaving 30 single-class ones. So the reported 62 corresponds to the "at least
one positive AND at least one negative" filter -- the loosest of all the
definitions and the one that yields the largest count.

THE RULE OF THIS MODULE: you cannot compute macro-AUROC without stating its
definition. `min_pos` and `min_neg` are required arguments with no defaults.
The returned `MacroResult` carries its definition with it, and its `__str__`
prints the definition alongside the number. The point: a number can never be
copied anywhere apart from its definition.

No dependencies (sklearn is not installed in this environment); pure stdlib.

Usage:
    from tcr_metrics import load_rowlevel, macro_auroc, SPEC_REPORTED, SPEC_STRICT
    groups, scores, labels = load_rowlevel("...__held_out_v1.csv")
    print(macro_auroc(groups, **SPEC_REPORTED))   # the definition the project reports
    print(macro_auroc(groups, **SPEC_STRICT))     # the definition the text describes
"""

from __future__ import annotations

import collections
import csv
import math
import statistics
from dataclasses import dataclass

# --- Named definitions ---------------------------------------------------------
# When you report a number, say by name which definition you used.

SPEC_REPORTED = dict(min_pos=1, min_neg=1, single_class="skip")
"""The definition the project actually reports (n=62). The loosest one: an
epitope with 1 positive carries the same weight as one with 491 positives."""

SPEC_STRICT = dict(min_pos=5, min_neg=1, single_class="skip")
"""The definition described in the text of the manuscript draft (n=47). More
defensible statistically; requires at least 5 positives per epitope."""

SPEC_ALL = dict(min_pos=5, min_neg=0, single_class="half")
"""Variant that counts single-class epitopes as 0.5 (n=77). For sensitivity
analysis only; AUROC is undefined on a single class, and 0.5 is an assumption."""


# --- Core metrics -------------------------------------------------------------

def _avg_ranks(values: list[float]) -> list[float]:
    """Ranking that assigns average ranks to tied values (required for AUROC)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def auroc(scores: list[float], labels: list[int]) -> float | None:
    """AUROC via Mann-Whitney U. Returns None on a single class -- it is
    undefined there, and it does NOT return 0.5 (0.5 is an assumption and must
    not slip silently into an average)."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    r = _avg_ranks(scores)
    s_pos = sum(r[i] for i in range(len(labels)) if labels[i] == 1)
    return (s_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auprc(scores: list[float], labels: list[int]) -> float | None:
    """Average precision (step interpolation). None when there are no positives."""
    n_pos = sum(labels)
    if n_pos == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):          # tied scores are processed as one block
            if pairs[k][1] == 1:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return ap


def mcc_at(scores: list[float], labels: list[int], threshold: float) -> float:
    """Matthews correlation coefficient at a fixed threshold."""
    tp = fp = tn = fn = 0
    for s, y in zip(scores, labels):
        pred = 1 if s >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1:
            fp += 1
        elif y == 0:
            tn += 1
        else:
            fn += 1
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return ((tp * tn - fp * fn) / den) if den else 0.0


def best_mcc(scores: list[float], labels: list[int],
             max_candidates: int = 400) -> tuple[float, float]:
    """The (mcc, threshold) pair that maximizes MCC. The threshold sweep must be
    reported -- "MCC at the best threshold" is a different claim from MCC at a
    fixed threshold."""
    cands = sorted(set(scores))
    if len(cands) > max_candidates:
        step = len(cands) / max_candidates
        cands = [cands[int(i * step)] for i in range(max_candidates)]
    best = (-2.0, 0.5)
    for t in cands:
        m = mcc_at(scores, labels, t)
        if m > best[0]:
            best = (m, t)
    return best


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return (num / den) if den else None


# --- macro-AUROC: the definition is inseparable from the number ---------------

@dataclass(frozen=True)
class MacroResult:
    """A macro-AUROC number together with the definition that produced it."""
    value: float | None
    n_epitopes: int
    min_pos: int
    min_neg: int
    single_class: str
    n_skipped_single_class: int
    n_skipped_too_few: int

    @property
    def spec(self) -> str:
        pol = {"skip": "skip", "half": "count as 0.5"}[self.single_class]
        return f">={self.min_pos} positive, >={self.min_neg} negative, single-class: {pol}"

    def __str__(self) -> str:
        v = "undefined" if self.value is None else f"{self.value:.4f}"
        return (f"macro-AUROC = {v}  (n={self.n_epitopes} epitopes)\n"
                f"  definition : {self.spec}\n"
                f"  skipped    : {self.n_skipped_too_few} (too few samples), "
                f"{self.n_skipped_single_class} (single class)")


def macro_auroc(groups: dict[str, list[tuple[float, int]]], *,
                min_pos: int, min_neg: int,
                single_class: str = "skip") -> MacroResult:
    """Mean of the per-epitope AUROCs.

    `min_pos` and `min_neg` are REQUIRED -- they have no defaults, because in
    this project an undocumented default produced a published inconsistency.

    single_class:
      "skip" -- single-class epitopes stay out of the average (AUROC undefined)
      "half" -- counted as 0.5 (AN ASSUMPTION; for sensitivity analysis only)
    """
    if single_class not in ("skip", "half"):
        raise ValueError("single_class must be 'skip' or 'half'")
    vals: list[float] = []
    skipped_single = skipped_few = 0
    for _epitope, rows in groups.items():
        labels = [y for _s, y in rows]
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos < min_pos or n_neg < min_neg:
            skipped_few += 1
            continue
        if n_pos == 0 or n_neg == 0:
            skipped_single += 1
            if single_class == "half":
                vals.append(0.5)
            continue
        a = auroc([s for s, _y in rows], labels)
        if a is not None:
            vals.append(a)
    return MacroResult(
        value=statistics.mean(vals) if vals else None,
        n_epitopes=len(vals), min_pos=min_pos, min_neg=min_neg,
        single_class=single_class,
        n_skipped_single_class=skipped_single, n_skipped_too_few=skipped_few,
    )


# --- Data loading -------------------------------------------------------------

def load_rowlevel(path: str, *, score_col: str = "model_score",
                  label_col: str = "label", epitope_col: str = "epitope"):
    """Row-level prediction CSV -> (epitope groups, flat scores, flat labels)."""
    groups: dict[str, list[tuple[float, int]]] = collections.defaultdict(list)
    scores: list[float] = []
    labels: list[int] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s = float(row[score_col])
            y = int(float(row[label_col]))
            groups[row[epitope_col]].append((s, y))
            scores.append(s)
            labels.append(y)
    return dict(groups), scores, labels


def describe_benchmark(groups: dict[str, list[tuple[float, int]]]) -> str:
    """The epitope structure of the benchmark -- context you need when reading a
    macro number."""
    total = len(groups)
    ge5 = sum(1 for r in groups.values() if sum(y for _s, y in r) >= 5)
    ge5_ok = sum(1 for r in groups.values()
                 if sum(y for _s, y in r) >= 5 and any(y == 0 for _s, y in r))
    both = sum(1 for r in groups.values()
               if any(y == 1 for _s, y in r) and any(y == 0 for _s, y in r))
    return (f"unique epitopes: {total}\n"
            f"  >=1 pos AND >=1 neg (AUROC defined)  : {both}\n"
            f"  >=5 positives                        : {ge5}\n"
            f"  >=5 positives AND >=1 negative       : {ge5_ok}\n"
            f"  >=5 positives but single-class       : {ge5 - ge5_ok}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(__doc__)
        print("Usage: python3 tcr_metrics.py <rowlevel.csv> [...]")
        raise SystemExit(1)
    for path in sys.argv[1:]:
        groups, scores, labels = load_rowlevel(path)
        print("=" * 78)
        print(path)
        print("=" * 78)
        print(describe_benchmark(groups))
        print()
        for name, spec in (("SPEC_REPORTED", SPEC_REPORTED),
                           ("SPEC_STRICT", SPEC_STRICT),
                           ("SPEC_ALL", SPEC_ALL)):
            print(f"[{name}]")
            print(macro_auroc(groups, **spec))
            print()
        po = auroc(scores, labels)
        ap = auprc(scores, labels)
        mb, tb = best_mcc(scores, labels)
        print(f"pooled AUROC = {po:.4f}   (all rows together; can read higher than "
              f"macro because of between-epitope score variance)")
        print(f"pooled AUPRC = {ap:.4f}   (sensitive to the base rate)")
        print(f"MCC @0.50    = {mcc_at(scores, labels, 0.5):.4f}")
        print(f"MCC best     = {mb:.4f}  (threshold={tb:.4f}; the sweep must be reported)")
        print()
