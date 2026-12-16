"""Seven dataset checks. Each returns one number, the dataset's own null band and a pass flag.

No model, no GPU, no prediction file. Standard library only. D7 (masking delta between published
weights) needs a model and is therefore not part of this package.

A score is a per-row value derived from a metadata field; AUROC(score, label) tells how well the label
can be read from that field alone. The null band is the largest |AUROC - 0.5| over 200 label
permutations (seed 17), so a check passes when its measure falls inside what chance produces on that
very file.
"""
from __future__ import annotations

import collections
import random
import statistics

SEED = 17
N_PERM = 200


def auroc_midrank(scores, labels):
    """AUROC with ties counted half (mid-rank). None when a class is empty."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    c = collections.Counter(neg)
    below, run = {}, 0
    for v in sorted(set(pos) | set(neg)):
        below[v] = run
        run += c.get(v, 0)
    return sum(below[s] + c.get(s, 0) / 2 for s in pos) / (len(pos) * len(neg))


def null_band(scores, labels, n_perm=N_PERM, seed=SEED):
    rng = random.Random(seed)
    ys = list(labels)
    m = 0.0
    for _ in range(n_perm):
        rng.shuffle(ys)
        a = auroc_midrank(scores, ys)
        if a is not None:
            m = max(m, abs(a - 0.5))
    return m


def _group_rate(keys, labels):
    cnt, pos = collections.Counter(), collections.Counter()
    for k, y in zip(keys, labels):
        cnt[k] += 1
        pos[k] += y
    return {k: pos[k] / cnt[k] for k in cnt}, cnt


def _cv_rate_scores(keys, labels, k=5, seed=11):
    """Rate of each key learned on the other k-1 folds (the 'learned' score, no peeking)."""
    idx = list(range(len(keys)))
    random.Random(seed).shuffle(idx)
    out = [None] * len(keys)
    for f in range(k):
        fold = set(idx[f::k])
        tr_keys = [keys[i] for i in range(len(keys)) if i not in fold]
        tr_y = [labels[i] for i in range(len(keys)) if i not in fold]
        rate, _ = _group_rate(tr_keys, tr_y)
        g = sum(tr_y) / len(tr_y)
        for i in fold:
            out[i] = rate.get(keys[i], g)
    return out


def _result(name, value, band, passed, **extra):
    d = {"check": name, "value": None if value is None else round(value, 4),
         "null_band": round(band, 4), "pass": passed}
    d.update(extra)
    return d


def _auc_check(name, scores, labels, **extra):
    a = auroc_midrank(scores, labels)
    if a is None:
        return {"check": name, "value": None, "pass": None, "note": "one class only"}
    band = null_band(scores, labels)
    return _result(name, a, band, abs(a - 0.5) <= band, **extra)


def d1_annotation_presence(rows, field, label="y"):
    """D1: is the field filled in more often for one class? Passes if AUROC of 'filled' is inside the null band
    AND the fill rates of the two classes differ by less than 0.02."""
    ys = [r[label] for r in rows]
    filled = [1 if str(r.get(field, "")).strip() else 0 for r in rows]
    res = _auc_check(f"D1 annotation presence: {field}", filled, ys)
    pos = [f for f, y in zip(filled, ys) if y == 1]
    neg = [f for f, y in zip(filled, ys) if y == 0]
    if pos and neg:
        fr_p, fr_n = sum(pos) / len(pos), sum(neg) / len(neg)
        res["fill_rate_positive"], res["fill_rate_negative"] = round(fr_p, 4), round(fr_n, 4)
        res["pass"] = bool(res["pass"] and abs(fr_p - fr_n) < 0.02)
    return res


def d2_metadata_baseline(rows, epitope, label="y", headline=None):
    """D2: AUROC of a baseline that never sees the receptor (per-epitope positive rate, learned across folds).
    With `headline` given, also reports headline - baseline; it passes only if that exceeds both 0.05 and the band."""
    ys = [r[label] for r in rows]
    keys = [r[epitope] for r in rows]
    sc = _cv_rate_scores(keys, ys)
    a = auroc_midrank(sc, ys)
    if a is None:
        return {"check": "D2 epitope-rate baseline", "value": None, "pass": None, "note": "one class only"}
    band = null_band(sc, ys)
    res = _result("D2 epitope-rate baseline (cross-fold)", a, band, None)
    if headline is not None:
        gap = headline - a
        res["headline_auroc"], res["headline_minus_baseline"] = headline, round(gap, 4)
        res["pass"] = bool(gap > 0.05 and gap > band)
    return res


def d3a_cohort_separability(rows, fields, label="y", name="D3a cohort separability"):
    """D3a: AUROC of the cross-fold label rate of the tuple of `fields` (a capacity measure, not decisive alone)."""
    ys = [r[label] for r in rows]
    keys = [tuple(str(r.get(f, "")) for f in fields) for r in rows]
    sc = _cv_rate_scores(keys, ys)
    res = _auc_check(f"{name}: {'+'.join(fields)}", sc, ys)
    res["decisive_alone"] = False
    return res


def d3b_origin_vs_label(rows, origin, label="y"):
    """D3b: label rate by pair origin; passes if the cross-fold AUROC of origin is inside the null band."""
    ys = [r[label] for r in rows]
    keys = [str(r.get(origin, "")) for r in rows]
    sc = _cv_rate_scores(keys, ys)
    return _auc_check(f"D3b origin against label: {origin}", sc, ys)


def d4_source_vs_label(rows, source, label="y"):
    """D4: cross-fold AUROC of source; also fails if any source sits at a positive rate of exactly 0 or 1."""
    ys = [r[label] for r in rows]
    keys = [str(r.get(source, "")) for r in rows]
    rate, cnt = _group_rate(keys, ys)
    sc = _cv_rate_scores(keys, ys)
    res = _auc_check(f"D4 source against label: {source}", sc, ys)
    extreme = sorted(k for k, v in rate.items() if v in (0.0, 1.0))
    res["sources_at_rate_0_or_1"] = extreme
    if res["pass"] is not None:
        res["pass"] = bool(res["pass"] and not extreme)
    return res


def d5_epitope_rate_flatness(rows, epitope, label="y"):
    """D5: IQR of the per-epitope positive rate (rows weighted once per epitope). Passes if it is 0.
    Not decisive alone: a flat rate does not close the annotation-availability channel (D1)."""
    ys = [r[label] for r in rows]
    rate, _ = _group_rate([r[epitope] for r in rows], ys)
    v = sorted(rate.values())
    if len(v) < 2:
        return {"check": "D5 per-epitope rate IQR", "value": 0.0, "pass": True, "n_epitopes": len(v),
                "decisive_alone": False}
    q = statistics.quantiles(v, n=4, method="inclusive")
    iqr = q[2] - q[0]
    return {"check": "D5 per-epitope rate IQR", "value": round(iqr, 4), "pass": iqr == 0,
            "n_epitopes": len(v), "decisive_alone": False}


def d6_length_channel(rows, cdr3, label="y"):
    """D6: AUROC of len(CDR3b). Read as a channel, not as a pass/fail on signal-free data."""
    ys = [r[label] for r in rows]
    sc = [len(str(r[cdr3])) for r in rows]
    return _auc_check("D6 length channel: len(CDR3b)", sc, ys)


def d8_naming_format(rows, gene, label="y"):
    """D8: AUROC of the gene-name prefix (IMGT 'TRBV' vs Adaptive 'TCRBV') as a source proxy."""
    ys = [r[label] for r in rows]
    sc = [1 if str(r.get(gene, "")).upper().startswith("TCR") else 0 for r in rows]
    return _auc_check(f"D8 naming format: {gene}", sc, ys)


def audit(rows, label="y", epitope=None, cdr3=None, v_gene=None, j_gene=None, hla=None, source=None,
          origin=None, gene_name=None, headline=None):
    """Run every check whose columns are supplied. `rows` is a list of dicts; `label` holds 0/1."""
    out = []
    for f in (v_gene, j_gene, hla):
        if f:
            out.append(d1_annotation_presence(rows, f, label))
    if epitope:
        out.append(d2_metadata_baseline(rows, epitope, label, headline))
        out.append(d5_epitope_rate_flatness(rows, epitope, label))
    if v_gene:
        out.append(d3a_cohort_separability(rows, [v_gene], label))
        if j_gene:
            out.append(d3a_cohort_separability(rows, [v_gene, j_gene], label))
    if origin:
        out.append(d3b_origin_vs_label(rows, origin, label))
    if source:
        out.append(d4_source_vs_label(rows, source, label))
    if cdr3:
        out.append(d6_length_channel(rows, cdr3, label))
    if gene_name or v_gene:
        out.append(d8_naming_format(rows, gene_name or v_gene, label))
    return out
