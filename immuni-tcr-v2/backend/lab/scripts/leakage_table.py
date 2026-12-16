#!/usr/bin/env python3
"""Multi-dataset metadata-leakage table -- 8 channels, closed form plus empirical,
with exact finite-sample tie-adjusted Mann-Whitney permutation SDs and joint
Westfall-Young max-|z| family-wise error rate (FWER) bands.

Usage:
    python lab/scripts/leakage_table.py [PATH ...] [--json out.json] [--quiet-map] [--perm N]

With no path given, the local sets are scanned. For an external dataset,
pass its path as an argument (downloaded data is untrusted: each set stays
in its own directory, the script is called from here and the path is passed
in).

The eight channels
------------------
| # | Channel                            | Score type   | Closed form |
|---|------------------------------------|--------------|-------------|
| 1 | is v_gene annotated                | binary       | yes |
| 2 | is j_gene annotated                | binary       | yes |
| 3 | is hla annotated                   | binary       | yes |
| 4 | source positive-rate oracle        | multi-valued | yes |
| 5 | epitope positive-rate oracle       | multi-valued | yes |
| 6 | naming format (IMGT/Adaptive)      | multi-valued | yes |
| 7 | TCR repeat count                   | continuous   | no, empirical |
| 8 | len(CDR3b) -- signal-free control  | continuous   | no, empirical |

The closed forms are NOT OURS
-----------------------------
The binary case: Muschelli, J Classif 2019, DOI 10.1007/s00357-019-09345-1,
section 2.1.2 (`AUCw/ties = (sensitivity+specificity)/2`).
The multi-valued case: standard **mid-rank AUC** (ties count half), in the
Fay & Proschan 2010 / Hanley & McNeil 1982 tradition. Our contribution is
the application and the measurement, not the algebra.

Note: the multi-valued form groups ties by **discrete score value**, NOT by
source or epitope. The first version counted within-source ties and blew up
on NetTCR-2.0's training data (seven epitopes all at pi=0.167: empirical
0.5000, faulty form 0.2140).

The threshold is on the absolute deviation
------------------------------------------
Leakage can sit on EITHER side of 0.5 (`held_out_v1` HLA = 0.3505, the
reverse direction). A scan that only looks for `>0.55` misses the reversed
channels.
"""
from __future__ import annotations

import argparse, collections, csv, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcr_schema import (annotation_class, describe_mapping, is_real,  # noqa: E402
                        map_columns, naming_format, parse_label)

LEAK_THRESHOLD = 0.05          # FLOOR threshold; the real decision uses the per-set null band
NULL_PERM = 200                # number of permutations (for the null band)
DEFAULT_ROOTS = ("data/sources", "data/processed", "data/benchmarks")


# ---------------------------------------------------------------- metrics

def auroc_midrank(pairs) -> float | None:
    """Standard AUROC with ties counted half. pairs = [(score, label)]."""
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    cneg = collections.Counter(neg)
    below, run = {}, 0
    for v in sorted(set(pos) | set(neg)):
        below[v] = run
        run += cneg.get(v, 0)
    tot = sum(below[s] + cneg.get(s, 0) / 2 for s in pos)
    return tot / (len(pos) * len(neg))


def auroc_null_sd(n_pos: int, n_neg: int, values) -> float:
    """Exact finite-sample tie-adjusted Mann-Whitney permutation null SD."""
    n = n_pos + n_neg
    if n_pos <= 0 or n_neg <= 0 or n <= 1:
        return 0.0
    counts = collections.Counter(values)
    tie_sum = sum(t * t * t - t for t in counts.values() if t > 1)
    denom = n * n * n - n
    if denom <= 0:
        return 0.0
    tie_factor = 1.0 - (tie_sum / denom)
    if tie_factor <= 0.0:
        return 0.0
    var = ((n + 1.0) / (12.0 * n_pos * n_neg)) * tie_factor
    return math.sqrt(var) if var > 0.0 else 0.0


def null_bands_fwer(labels, channel_values: dict[str, list[float]],
                    observed: dict[str, float], n_perm: int = 200,
                    seed: int = 17) -> dict:
    """Westfall-Young max-|z| family-wise null bands across active channels."""
    import random as _r

    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    sds = {c: auroc_null_sd(n_pos, n_neg, vals)
           for c, vals in channel_values.items()}
    active = [c for c, sd in sds.items() if sd > 0.0]

    max_z_perm: list[float] = []
    if active and n_perm > 0:
        rng = _r.Random(seed)
        ys = list(labels)
        for _ in range(n_perm):
            rng.shuffle(ys)
            z_vals = []
            for c in active:
                a = auroc_midrank(list(zip(channel_values[c], ys)))
                if a is not None:
                    z_vals.append(abs(a - 0.5) / sds[c])
            if z_vals:
                max_z_perm.append(max(z_vals))

    z_band = max(max_z_perm) if max_z_perm else 0.0
    per_channel: dict[str, dict] = {}
    any_above = False
    for c in channel_values:
        sd = sds[c]
        if sd > 0.0:
            obs_z = abs(observed[c] - 0.5) / sd
            fwer_band = z_band * sd
            if max_z_perm:
                ge = sum(1 for m in max_z_perm if m >= obs_z)
                fwer_p = (1 + ge) / (len(max_z_perm) + 1)
                above = bool(obs_z > z_band)
            else:
                fwer_p = 1.0
                above = False
        else:
            obs_z = 0.0
            fwer_band = 0.0
            fwer_p = 1.0
            above = False
        if above:
            any_above = True
        per_channel[c] = {
            "null_sd": round(sd, 6),
            "z_exact": round(obs_z, 4),
            "fwer_null_band": round(fwer_band, 4),
            "fwer_above_null": above,
            "fwer_p": round(fwer_p, 6),
        }

    return {
        "method": "westfall_young_max_abs_z",
        "n_perm": n_perm,
        "seed": seed,
        "n_active_channels": len(active),
        "max_z_band": round(z_band, 4),
        "any_above_fwer": any_above,
        "per_channel": per_channel,
    }


def null_band(labels, values, n_perm: int = 200, seed: int = 17) -> float:
    """The chance threshold for this channel: the maximum |AUROC-0.5| under
    label permutation.

    A fixed 0.05 threshold is NOT safe on small sets: at n~1000 a single
    channel has P(|d|>0.05)=0.06, which is a family-wise error of 0.39 across
    eight channels. Each set must be compared against its own band.
    """
    import random as _r
    rng = _r.Random(seed)
    ys = list(labels)
    worst = 0.0
    for _ in range(n_perm):
        rng.shuffle(ys)
        a = auroc_midrank(list(zip(values, ys)))
        if a is not None:
            worst = max(worst, abs(a - 0.5))
    return worst


def closed_form_binary(p: float, n: float) -> float:
    """Muschelli 2019, section 2.1.2."""
    return 0.5 + (p - n) / 2.0


def closed_form_grouped(group_pos: dict, group_neg: dict, score: dict) -> float | None:
    """Mid-rank AUC, grouped by DISCRETE SCORE VALUE.

    group_pos/group_neg: group -> number of positives/negatives in it
    score: group -> that group's score
    """
    P = sum(group_pos.values())
    N = sum(group_neg.values())
    if P == 0 or N == 0:
        return None
    U: dict = collections.defaultdict(float)
    V: dict = collections.defaultdict(float)
    for g in score:
        U[score[g]] += group_pos.get(g, 0)
        V[score[g]] += group_neg.get(g, 0)
    tot, below = 0.0, 0.0
    for val in sorted(U):
        tot += U[val] * (below + V[val] / 2)
        below += V[val]
    return tot / (P * N)


# ---------------------------------------------------------------- channels

def _rate_oracle(rows, key, pos_idx) -> dict | None:
    """The positive-rate oracle of a grouping key.

    `pure_groups` counts the groups whose rate is exactly 0 or exactly 1. If
    **all** groups are pure, the column is most likely a CONSTRUCTION LABEL
    -- bookkeeping that records how the row was generated -- and not a
    shortcut, because nobody feeds it to a model.

    A real example: NetTCR-2.1 `origin` in {`true_neg` (0/1102), `swapped`
    (0/676), `tenx` (227/0)} gives AUROC 1.0000, and that is NOT a finding.
    The first version mistook it for a shortcut (a false alarm, fixed on
    2026-12-02).
    """
    tot = collections.Counter(r[key] for r in rows if r[key] is not None)
    pos = collections.Counter(rows[i][key] for i in pos_idx if rows[i][key] is not None)
    if len(tot) < 2:
        return None
    rate = {g: pos[g] / tot[g] for g in tot}
    emp = auroc_midrank([(rate[r[key]], r["_y"]) for r in rows if r[key] is not None])
    gp = {g: pos[g] for g in tot}
    gn = {g: tot[g] - pos[g] for g in tot}
    pure = sum(1 for g in tot if rate[g] in (0.0, 1.0))
    return {"empirical": round(emp, 4) if emp is not None else None,
            "closed_form": (lambda c: round(c, 4) if c is not None else None)(
                closed_form_grouped(gp, gn, rate)),
            "n_groups": len(tot), "pure_groups": pure,
            "construction_label": pure == len(tot)}


def audit(path: str, show_map: bool = True, n_perm: int = NULL_PERM, seed: int = 17) -> dict:
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh)
        mapping, missing = map_columns(rd.fieldnames)
        raw = list(rd)
    out: dict = {"path": path, "mapping": mapping, "missing": missing,
                 "n_rows": len(raw), "channels": {}}
    if show_map:
        print(describe_mapping(os.path.basename(path), mapping, missing))
    if "label" not in mapping or not raw:
        out["kind"] = "unlabelled"
        return out

    rows = []
    for r in raw:
        y = parse_label(r.get(mapping["label"]))
        if y is None:
            continue
        rows.append({
            "_y": y,
            "cdr3b": r.get(mapping.get("cdr3b", ""), "") or "",
            "epitope": r.get(mapping.get("epitope", ""), "") or "",
            "source": (r.get(mapping["source"]) if "source" in mapping else None),
            "vfmt": naming_format(r.get(mapping["v_gene"])) if "v_gene" in mapping else None,
        })
    if not rows:
        out["kind"] = "label unresolved"
        return out
    pos_idx = [i for i, r in enumerate(rows) if r["_y"] == 1]
    npos, nneg = len(pos_idx), len(rows) - len(pos_idx)
    out.update(n_pos=npos, n_neg=nneg,
               kind="two-class" if npos and nneg else "single-class")
    if not (npos and nneg):
        return out

    ch = out["channels"]
    ch_values: dict = {}       # channel -> list of scores; used for the null band

    # 1-3: presence of annotation (binary)
    for fld in ("v_gene", "j_gene", "hla"):
        if fld not in mapping:
            continue
        col = mapping[fld]
        cls = [annotation_class(r.get(col)) for r in raw if parse_label(r.get(mapping["label"])) is not None]
        p = sum(1 for c, r in zip(cls, rows) if r["_y"] == 1 and c == "REAL") / npos
        n = sum(1 for c, r in zip(cls, rows) if r["_y"] == 0 and c == "REAL") / nneg
        dist = collections.Counter(cls)
        ch[f"{fld} annotated"] = {
            "empirical": round(auroc_midrank(
                [(1.0 if c == "REAL" else 0.0, r["_y"]) for c, r in zip(cls, rows)]), 4),
            "closed_form": round(closed_form_binary(p, n), 4),
            "p": round(p, 4), "n": round(n, 4),
            "distribution": {k: dist.get(k, 0) for k in ("REAL", "AMBIGUOUS", "EMPTY")},
        }
        ch_values[f"{fld} annotated"] = [1.0 if c == "REAL" else 0.0 for c in cls]

    # 4-6: rate oracles (multi-valued)
    for key, label in (("source", "source positive rate"),
                       ("epitope", "epitope positive rate"),
                       ("vfmt", "naming format")):
        res = _rate_oracle(rows, key, pos_idx)
        if res is None or res["empirical"] is None:
            continue
        ch[label] = res
        if key in ("source", "epitope", "vfmt"):
            tot_k = collections.Counter(r[key] for r in rows if r[key] is not None)
            pos_k = collections.Counter(rows[i][key] for i in pos_idx if rows[i][key] is not None)
            rate_k = {g: pos_k[g] / tot_k[g] for g in tot_k}
            ch_values[label] = [rate_k.get(r[key], 0.5) for r in rows]

    # 7-8: continuous (empirical only)
    if "cdr3b" in mapping:
        rep = collections.Counter(r["cdr3b"] for r in rows)
        ch["TCR repeat count"] = {
            "empirical": round(auroc_midrank([(float(rep[r["cdr3b"]]), r["_y"]) for r in rows]), 4),
            "closed_form": None}
        ch_values["TCR repeat count"] = [float(rep[r["cdr3b"]]) for r in rows]
        ch["len(CDR3b) [control]"] = {
            "empirical": round(auroc_midrank([(float(len(r["cdr3b"])), r["_y"]) for r in rows]), 4),
            "closed_form": None}
        ch_values["len(CDR3b) [control]"] = [float(len(r["cdr3b"])) for r in rows]

    # a PER-SET null band for every channel + family-wise Westfall-Young max-|z|
    ys = [r["_y"] for r in rows]
    for cname, vals in ch_values.items():
        if cname in ch and len(vals) == len(ys):
            nb = null_band(ys, vals, n_perm=n_perm, seed=seed)
            ch[cname]["null_band"] = round(nb, 4)
            ch[cname]["above_null"] = bool(abs(ch[cname]["empirical"] - 0.5) > nb)

    fwer_vals = {
        cname: vals for cname, vals in ch_values.items()
        if cname in ch and len(vals) == len(ys) and not ch[cname].get("construction_label")
    }
    fwer_obs = {cname: ch[cname]["empirical"] for cname in fwer_vals}
    fwer = null_bands_fwer(ys, fwer_vals, fwer_obs, n_perm=n_perm, seed=seed)
    for cname, stats in fwer["per_channel"].items():
        ch[cname].update(stats)
    out["fwer"] = {k: v for k, v in fwer.items() if k != "per_channel"}
    return out


# ---------------------------------------------------------------- output

def collect(paths) -> list[str]:
    if paths:
        out = []
        for p in paths:
            if os.path.isdir(p):
                for dirpath, _, files in os.walk(p):
                    out += [os.path.join(dirpath, f) for f in sorted(files)
                            if f.endswith((".csv", ".tsv"))]
            else:
                out.append(p)
        return out
    out = []
    for d in DEFAULT_ROOTS:
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d))
                    if f.endswith(".csv") and "tcga" not in f]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--quiet-map", action="store_true")
    ap.add_argument("--perm", type=int, default=NULL_PERM)
    a = ap.parse_args()

    results = []
    for p in collect(a.paths):
        try:
            results.append(audit(p, show_map=not a.quiet_map, n_perm=a.perm))
        except Exception as e:                                   # noqa: BLE001
            print(f"  !! {p}: {type(e).__name__}: {e}")
    if not a.quiet_map:
        print()

    hdr = (f"{'dataset':28s}{'channel':26s}{'empirical':>9s}{'closed':>9s}"
           f"{'|d0.5|':>8s}{'null':>8s}{'mismatch':>9s}")
    print(hdr); print("-" * len(hdr))
    for r in results:
        if not r.get("channels"):
            continue
        name = os.path.basename(r["path"])[:29]
        first = True
        for cname, c in r["channels"].items():
            emp, cf = c["empirical"], c.get("closed_form")
            dev = abs(emp - 0.5)
            mism = abs(emp - cf) if cf is not None else None
            nb = c.get("null_band")
            if c.get("construction_label"):
                flag = (f"  <-- CONSTRUCTION LABEL ({c['pure_groups']}/{c['n_groups']} "
                        "groups label-pure), NOT a shortcut")
            elif nb is not None and c.get("above_null"):
                flag = "  <-- LEAKS (above the null band)"
            elif nb is not None:
                flag = "  (within the null band)"
            elif dev > LEAK_THRESHOLD:
                flag = "  <-- above threshold (no null band)"
            else:
                flag = ""
            print(f"{name if first else '':28s}{cname:26s}{emp:9.4f}"
                  f"{(f'{cf:9.4f}' if cf is not None else '        -')}"
                  f"{dev:8.4f}{(f'{nb:8.4f}' if nb is not None else '       -')}"
                  f"{(f'{mism:9.1e}' if mism is not None else '        -')}{flag}")
            first = False
    if a.json:
        json.dump(results, open(a.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
