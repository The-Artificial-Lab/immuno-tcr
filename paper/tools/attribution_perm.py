#!/usr/bin/env python3
"""Epitope-level permutation confidence bands for Test 2 component attribution.

Measures Test 2 (shortcut availability S(e) vs per-epitope AUROC gain Delta(e))
using `shortcut_audit` and `tcr_metrics` (pure Python stdlib), and computes an
epitope-level permutation null distribution by shuffling Delta(e) across epitopes
while holding S(e) fixed.

Usage:
    # Verify the committed derived output offline (works without row-level CSVs):
    python paper/tools/attribution_perm.py --check

    # Run on a user-rebuilt benchmark CSV and two row-level model prediction CSVs:
    python paper/tools/attribution_perm.py --benchmark held_out_v1.csv \
        --model-a path/to/v4_preds.csv --model-b path/to/v4b_preds.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS_DIR = os.path.join(ROOT, "immuni-tcr-v2", "backend", "lab", "scripts")
sys.path.insert(0, SCRIPTS_DIR)
from tcr_metrics import SPEC_REPORTED, SPEC_STRICT, auroc, pearson, load_rowlevel  # noqa: E402
from shortcut_audit import (  # noqa: E402
    load_benchmark,
    group_by_epitope,
    shortcut_availability,
)

DEFAULT_JSON = os.path.join(HERE, "data", "attribution_perm.json")


def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _compute_pair_spec(grp: dict[str, list[dict]], ga: dict, gb: dict,
                       spec: dict, pair_key: str, spec_label: str,
                       annot_col: str, n_perm: int, seed: int) -> dict:
    pts: list[tuple[float, float, str, int, int]] = []
    for ep in sorted(grp):
        rs = grp[ep]
        labels = [1 if r["label"] == "1" else 0 for r in rs]
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos < spec["min_pos"] or n_neg < spec["min_neg"] or n_pos == 0 or n_neg == 0:
            continue
        if ep not in ga or ep not in gb:
            continue
        aa = auroc([s for s, _ in ga[ep]], [y for _, y in ga[ep]])
        ab = auroc([s for s, _ in gb[ep]], [y for _, y in gb[ep]])
        av = shortcut_availability(rs, annot_col)
        if None in (aa, ab, av):
            continue
        pts.append((av, aa - ab, ep, n_pos, n_neg))

    pts.sort(key=lambda t: (t[0], t[2]))
    s_vals = [p[0] for p in pts]
    deltas = [p[1] for p in pts]
    r_obs = pearson(s_vals, deltas)
    if r_obs is None:
        raise SystemExit(f"ERROR: undefined correlation for {pair_key} [{spec_label}]")

    h = len(pts) // 2
    mean_gain_no_shortcut = statistics.fmean(deltas[:h]) if h else 0.0
    mean_gain_with_shortcut = statistics.fmean(deltas[-h:]) if h else 0.0

    rng = random.Random(f"{seed}:{pair_key}:{spec_label}")
    perms: list[float] = []
    perm_deltas = list(deltas)
    for _ in range(n_perm):
        rng.shuffle(perm_deltas)
        rp = pearson(s_vals, perm_deltas)
        if rp is not None:
            perms.append(rp)

    perms_sorted = sorted(perms)
    k_pos = sum(1 for x in perms if x >= r_obs)
    k_abs = sum(1 for x in perms if abs(x) >= abs(r_obs))
    p_one = (1 + k_pos) / (len(perms) + 1)
    p_two = (1 + k_abs) / (len(perms) + 1)

    return {
        "n_epitopes": len(pts),
        "r_obs": round(r_obs, 4),
        "r_obs_3dec": round(r_obs, 3),
        "mean_gain_low_shortcut_half": round(mean_gain_no_shortcut, 4),
        "mean_gain_high_shortcut_half": round(mean_gain_with_shortcut, 4),
        "n_perm": len(perms),
        "seed": seed,
        "null_mean": round(statistics.fmean(perms), 4) if perms else None,
        "null_sd": round(statistics.stdev(perms), 4) if len(perms) > 1 else None,
        "null_q025": round(_quantile(perms_sorted, 0.025), 4),
        "null_q975": round(_quantile(perms_sorted, 0.975), 4),
        "null_min": round(perms_sorted[0], 4) if perms_sorted else None,
        "null_max": round(perms_sorted[-1], 4) if perms_sorted else None,
        "null_max_abs": round(max(abs(x) for x in perms), 4) if perms else None,
        "n_perm_ge_obs": k_pos,
        "n_perm_ge_abs": k_abs,
        "p_perm_one_sided": round(p_one, 6),
        "p_perm_two_sided": round(p_two, 6),
    }


def compute_pairs(bench_path: str, pairs: list[tuple[str, str, str, str, str]],
                  annot_col: str, n_perm: int, seed: int) -> dict:
    """Run Test 2 epitope permutation analysis for one or more (model_a, model_b) pairs."""
    if not os.path.isfile(bench_path):
        raise SystemExit(f"ERROR: missing benchmark CSV: {bench_path}")
    bench_rows = load_benchmark(bench_path)
    grp = group_by_epitope(bench_rows)
    specs = ((">=1pos", SPEC_REPORTED), (">=5pos", SPEC_STRICT))

    loaded: dict[str, dict] = {}
    comparisons = {}
    matching_pair = None

    for pair_key, name_a, path_a_raw, name_b, path_b_raw in pairs:
        path_a = path_a_raw if os.path.isabs(path_a_raw) else os.path.join(ROOT, *path_a_raw.split("/"))
        path_b = path_b_raw if os.path.isabs(path_b_raw) else os.path.join(ROOT, *path_b_raw.split("/"))
        for p in (path_a, path_b):
            if not os.path.isfile(p):
                raise SystemExit(f"ERROR: missing rowlevel CSV: {p}")
        if path_a not in loaded:
            loaded[path_a] = load_rowlevel(path_a)[0]
        if path_b not in loaded:
            loaded[path_b] = load_rowlevel(path_b)[0]

        spec_out = {}
        for spec_label, spec_cfg in specs:
            spec_out[spec_label] = _compute_pair_spec(
                grp, loaded[path_a], loaded[path_b], spec_cfg,
                pair_key, spec_label, annot_col, n_perm, seed,
            )
        r1 = spec_out[">=1pos"]["r_obs_3dec"]
        r5 = spec_out[">=5pos"]["r_obs_3dec"]
        reproduces = (r1 == 0.638 and r5 == 0.764)
        if reproduces and matching_pair is None:
            matching_pair = pair_key
        comparisons[pair_key] = {
            "model_a": name_a,
            "model_b": name_b,
            "path_a": path_a_raw,
            "path_b": path_b_raw,
            "reproduces_manuscript_r": reproduces,
            "specs": spec_out,
        }

    return {
        "generated_by": "paper/tools/attribution_perm.py",
        "benchmark": bench_path if os.path.isabs(bench_path) else bench_path.replace("\\", "/"),
        "annot_col": annot_col,
        "n_perm": n_perm,
        "seed": seed,
        "primary_pair": matching_pair or pairs[0][0],
        "comparisons": comparisons,
    }


def _verify_aggregate_json(old: dict, check_path: str) -> int:
    """Verify internal invariants of the derived JSON when row-level CSVs are absent."""
    errs: list[str] = []
    if old.get("generated_by") != "paper/tools/attribution_perm.py":
        errs.append(f"unexpected generated_by={old.get('generated_by')!r}")
    if old.get("primary_pair") != "v4_vs_v4b":
        errs.append(f"expected primary_pair='v4_vs_v4b', got {old.get('primary_pair')!r}")
    n_perm = old.get("n_perm")
    seed = old.get("seed")
    if n_perm != 10000 or seed != 17:
        errs.append(f"expected n_perm=10000, seed=17; got {n_perm}, {seed}")

    comps = old.get("comparisons", {})
    for pair_key in ("v4_vs_v4b", "v4_vs_combo1"):
        if pair_key not in comps:
            errs.append(f"missing comparison {pair_key}")
            continue
        specs = comps[pair_key].get("specs", {})
        for spec_label, exp_n in ((">=1pos", 62), (">=5pos", 47)):
            if spec_label not in specs:
                errs.append(f"{pair_key} missing spec {spec_label}")
                continue
            s = specs[spec_label]
            if s.get("n_epitopes") != exp_n:
                errs.append(f"{pair_key}[{spec_label}] n_epitopes={s.get('n_epitopes')} != {exp_n}")
            if s.get("n_perm") != n_perm or s.get("seed") != seed:
                errs.append(f"{pair_key}[{spec_label}] n_perm/seed mismatch")
            if round(s["r_obs"], 3) != s["r_obs_3dec"]:
                errs.append(f"{pair_key}[{spec_label}] r_obs_3dec mismatch")
            exp_p_one = round((1 + s["n_perm_ge_obs"]) / (s["n_perm"] + 1), 6)
            exp_p_two = round((1 + s["n_perm_ge_abs"]) / (s["n_perm"] + 1), 6)
            if s["p_perm_one_sided"] != exp_p_one:
                errs.append(f"{pair_key}[{spec_label}] p_perm_one_sided={s['p_perm_one_sided']} != {exp_p_one}")
            if s["p_perm_two_sided"] != exp_p_two:
                errs.append(f"{pair_key}[{spec_label}] p_perm_two_sided={s['p_perm_two_sided']} != {exp_p_two}")
            if not (s["null_q025"] < 0.0 < s["null_q975"]):
                errs.append(f"{pair_key}[{spec_label}] invalid 95% null band [{s['null_q025']}, {s['null_q975']}]")
            if not (abs(s["r_obs"]) > s["null_max_abs"]):
                errs.append(f"{pair_key}[{spec_label}] |r_obs| <= null_max_abs")

    if "v4_vs_v4b" in comps:
        v = comps["v4_vs_v4b"]
        if not v.get("reproduces_manuscript_r"):
            errs.append("v4_vs_v4b reproduces_manuscript_r must be True")
        sp1 = v.get("specs", {}).get(">=1pos", {})
        sp5 = v.get("specs", {}).get(">=5pos", {})
        if sp1.get("r_obs") != 0.6378 or sp1.get("r_obs_3dec") != 0.638:
            errs.append(f"v4_vs_v4b >=1pos r_obs={sp1.get('r_obs')} != 0.6378")
        if sp5.get("r_obs") != 0.7639 or sp5.get("r_obs_3dec") != 0.764:
            errs.append(f"v4_vs_v4b >=5pos r_obs={sp5.get('r_obs')} != 0.7639")

    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    p_info = comps["v4_vs_v4b"]["specs"]
    print(
        f"OK: {check_path} verified (offline aggregate invariants; primary=v4_vs_v4b, "
        f">=1pos r={p_info['>=1pos']['r_obs']:+.4f} "
        f"[95% null {p_info['>=1pos']['null_q025']:+.4f}..{p_info['>=1pos']['null_q975']:+.4f}, "
        f"p_two={p_info['>=1pos']['p_perm_two_sided']:.6f}], "
        f">=5pos r={p_info['>=5pos']['r_obs']:+.4f} "
        f"[95% null {p_info['>=5pos']['null_q025']:+.4f}..{p_info['>=5pos']['null_q975']:+.4f}, "
        f"p_two={p_info['>=5pos']['p_perm_two_sided']:.6f}] @ n_perm={n_perm})."
    )
    return 0


def _recompute_if_present(old: dict, check_path: str) -> int:
    bench_rel = old["benchmark"]
    bench_abs = bench_rel if os.path.isabs(bench_rel) else os.path.join(ROOT, *bench_rel.split("/"))
    comps = old.get("comparisons", {})
    needed = [bench_abs]
    pairs: list[tuple[str, str, str, str, str]] = []
    for k, c in comps.items():
        pa = os.path.join(ROOT, *c["path_a"].split("/"))
        pb = os.path.join(ROOT, *c["path_b"].split("/"))
        needed.extend((pa, pb))
        pairs.append((k, c["model_a"], c["path_a"], c["model_b"], c["path_b"]))

    if all(os.path.isfile(p) for p in needed):
        now = compute_pairs(bench_abs, pairs, old["annot_col"], int(old["n_perm"]), int(old["seed"]))
        now["benchmark"] = bench_rel
        if now != old:
            print(f"ERROR: exact recomputation drift vs {check_path}", file=sys.stderr)
            return 1
        p_info = now["comparisons"][now["primary_pair"]]["specs"]
        print(
            f"OK: {check_path} verified (exact recomputation on local CSVs; primary={now['primary_pair']}, "
            f">=1pos r={p_info['>=1pos']['r_obs']:+.4f} p_two={p_info['>=1pos']['p_perm_two_sided']:.6f}, "
            f">=5pos r={p_info['>=5pos']['r_obs']:+.4f} p_two={p_info['>=5pos']['p_perm_two_sided']:.6f})."
        )
        return 0
    return _verify_aggregate_json(old, check_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", help="rebuilt benchmark CSV (for live computation)")
    ap.add_argument("--model-a", help="row-level score CSV for full model")
    ap.add_argument("--model-b", help="row-level score CSV for ablated/baseline model")
    ap.add_argument("--annot-col", default="v_gene", help="annotation column (default: v_gene)")
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--json", nargs="?", const=DEFAULT_JSON)
    ap.add_argument("--check", metavar="PATH", nargs="?", const=DEFAULT_JSON)
    a = ap.parse_args()

    if a.check:
        if not os.path.isfile(a.check):
            print(f"ERROR: missing JSON: {a.check}", file=sys.stderr)
            return 1
        with open(a.check, encoding="utf-8") as fh:
            old = json.load(fh)
        return _recompute_if_present(old, a.check)

    if not (a.benchmark and a.model_a and a.model_b):
        raise SystemExit("ERROR: pass either --check, or (--benchmark, --model-a, and --model-b)")

    pairs = [("model_a_vs_model_b", os.path.basename(a.model_a), a.model_a,
              os.path.basename(a.model_b), a.model_b)]
    rec = compute_pairs(a.benchmark, pairs, a.annot_col, a.perm, a.seed)
    for pair_key, comp in rec["comparisons"].items():
        print(f"Pair: {pair_key}")
        for spec_label, s in comp["specs"].items():
            print(
                f"  [{spec_label}] n={s['n_epitopes']} eps | r={s['r_obs']:+.4f} ({s['r_obs_3dec']:+.3f}) | "
                f"95% null=[{s['null_q025']:+.4f}, {s['null_q975']:+.4f}] | "
                f"max|null|={s['null_max_abs']:.4f} | p_two={s['p_perm_two_sided']:.6f} "
                f"(k_abs={s['n_perm_ge_abs']}/{s['n_perm']})"
            )

    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        print(f"written JSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
