#!/usr/bin/env python3
"""Family-wise error rate (FWER) verification and CSV audit tool (pure stdlib).

Provides two standalone modes:
1. `--check [PATH]`: offline verification of `paper/tools/data/fwer_audit.json`,
   confirming exact finite-sample Mann-Whitney analytical/tie-adjusted invariants
   across all 23 benchmark files (69 active channels, max p_FWER <= 4.922e-08),
   conservative untied upper-bound agreement (22/23), and 1,000-permutation joint
   Westfall-Young max-|z| results (3 local + 2 tightest external files).
2. `--audit-csv CSV`: runs `leakage_table.audit()` with exact tie-adjusted SDs and
   joint Westfall-Young max-|z| FWER bounds on any user-supplied CSV.

Usage:
    python paper/tools/fwer_audit.py --check
    python paper/tools/fwer_audit.py --audit-csv path/to/benchmark.csv --perm 1000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS_DIR = os.path.join(ROOT, "immuni-tcr-v2", "backend", "lab", "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import leakage_table  # noqa: E402

DEFAULT_JSON = os.path.join(HERE, "data", "fwer_audit.json")
FORBIDDEN_TURKISH_SUBSTRINGS = (
    "tekrar",
    "pozitif-oran",
    "kontrol",
    "anotasyonu",
    "biçimi",
    "kanonik",
    "kampanya",
    "yeni_setler",
)


def untied_sigma_max(n_pos: int, n_neg: int) -> float:
    """Distribution-free untied Mann-Whitney null SD upper bound."""
    return math.sqrt((n_pos + n_neg + 1.0) / (12.0 * n_pos * n_neg))


def two_sided_normal_p(z: float) -> float:
    """Two-sided normal tail probability using stdlib math.erfc."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def verify_fwer_json(json_path: str) -> int:
    """Verify mathematical invariants and schema cleanliness of fwer_audit.json."""
    if not os.path.isfile(json_path):
        print(f"ERROR: missing JSON: {json_path}", file=sys.stderr)
        return 1

    with open(json_path, encoding="utf-8") as fh:
        raw_text = fh.read()

    low_text = raw_text.lower()
    for tok in FORBIDDEN_TURKISH_SUBSTRINGS:
        if tok in low_text:
            print(f"ERROR: non-English token {tok!r} found in {json_path}", file=sys.stderr)
            return 1

    data = json.loads(raw_text)
    errs: list[str] = []

    ana = data.get("analytical_23")
    if not isinstance(ana, dict):
        print(f"ERROR: missing analytical_23 in {json_path}", file=sys.stderr)
        return 1

    ana_ds = ana.get("datasets", [])
    if len(ana_ds) != 23:
        errs.append(f"analytical_23 dataset count={len(ana_ds)} != 23")
    if ana.get("total_channels_measured") != 110:
        errs.append(f"analytical_23 total_channels_measured={ana.get('total_channels_measured')} != 110")
    total_active = ana.get("total_channels_active")
    if total_active != 69:
        errs.append(f"analytical_23 total_channels_active={total_active} != 69")
    if ana.get("pass_corpus_bonf_0_001") != 22:
        errs.append(f"analytical_23 pass_corpus_bonf_0_001={ana.get('pass_corpus_bonf_0_001')} != 22")

    ana_by_label: dict[str, dict] = {}
    for d in ana_ds:
        lbl = d["label"]
        ana_by_label[lbl] = d
        sig_max = untied_sigma_max(int(d["n_pos"]), int(d["n_neg"]))
        if abs(round(sig_max, 6) - float(d["sigma_max"])) > 1e-6:
            errs.append(f"analytical_23 {lbl} sigma_max mismatch: {d['sigma_max']} vs {sig_max:.6f}")
        z_cons = abs(float(d["strongest_empirical"]) - 0.5) / sig_max
        if abs(round(z_cons, 4) - float(d["strongest_z_cons"])) > 2e-4:
            errs.append(f"analytical_23 {lbl} z_cons mismatch: {d['strongest_z_cons']} vs {z_cons:.4f}")
        p_cons = two_sided_normal_p(z_cons)
        if not math.isclose(p_cons, float(d["strongest_p_cons"]), rel_tol=1e-6, abs_tol=1e-15):
            errs.append(f"analytical_23 {lbl} p_cons mismatch")
        p_bonf = min(1.0, total_active * p_cons)
        if not math.isclose(p_bonf, float(d["strongest_p_bonf_corpus"]), rel_tol=1e-6, abs_tol=1e-15):
            errs.append(f"analytical_23 {lbl} p_bonf_corpus mismatch")

    ex = data.get("exact_23")
    if not isinstance(ex, dict):
        errs.append("missing exact_23")
        ex_ds = []
    else:
        ex_ds = ex.get("datasets", [])
    if len(ex_ds) != 23:
        errs.append(f"exact_23 dataset count={len(ex_ds)} != 23")
    if isinstance(ex, dict):
        if ex.get("total_channels_measured") != 110 or ex.get("total_channels_active") != 69:
            errs.append("exact_23 committed channel totals != (110, 69)")
        if ex.get("pass_corpus_bonf_0_001") != 23 or ex.get("pass_corpus_bonf_all_0_001") != 23:
            errs.append("exact_23 expected 23/23 pass under M=69 and M_all")
        if float(ex.get("max_strongest_p_bonf_corpus", 1.0)) > 5.0e-8:
            errs.append(f"exact_23 max_strongest_p_bonf_corpus={ex.get('max_strongest_p_bonf_corpus')} > 5.0e-8")

    ex_labels = {d["label"] for d in ex_ds}
    if ex_labels != set(ana_by_label):
        errs.append("exact_23 labels do not match analytical_23")

    m_all = int(ex.get("total_channels_active_all", 74)) if isinstance(ex, dict) else 74
    for d in ex_ds:
        lbl = d["label"]
        d_ana = ana_by_label.get(lbl)
        if d_ana is None:
            continue
        if int(d["n_pos"]) != int(d_ana["n_pos"]) or int(d["n_neg"]) != int(d_ana["n_neg"]):
            errs.append(f"exact_23 {lbl} count mismatch vs analytical_23")
        sig_ex = float(d["strongest_sigma_exact"])
        if not (0.0 < sig_ex <= float(d_ana["sigma_max"]) + 1e-6):
            errs.append(f"exact_23 {lbl} strongest_sigma_exact={sig_ex} > sigma_max={d_ana['sigma_max']}")
        z_approx = abs(float(d["strongest_empirical"]) - 0.5) / sig_ex
        z_ex = float(d["strongest_z_exact"])
        if abs(z_ex - z_approx) > 0.05:
            errs.append(f"exact_23 {lbl} z_exact={z_ex} inconsistent with empirical/sigma_exact ({z_approx:.4f})")
        p_ex = two_sided_normal_p(z_ex)
        if not math.isclose(p_ex, float(d["strongest_p_exact"]), rel_tol=1e-4, abs_tol=1e-15):
            errs.append(f"exact_23 {lbl} p_exact mismatch")
        p_bonf = min(1.0, 69 * p_ex)
        if not math.isclose(p_bonf, float(d["strongest_p_bonf_corpus"]), rel_tol=1e-4, abs_tol=1e-15):
            errs.append(f"exact_23 {lbl} p_bonf_corpus mismatch")
        if float(d["strongest_p_bonf_corpus"]) >= 0.001:
            errs.append(f"exact_23 {lbl} fails Bonferroni alpha=0.001: {d['strongest_p_bonf_corpus']}")
        if float(d["strongest_p_bonf_corpus_all"]) >= 0.001:
            errs.append(f"exact_23 {lbl} fails Bonferroni (M_all={m_all}): {d['strongest_p_bonf_corpus_all']}")

    loc_fwer = data.get("local_joint_fwer", {})
    ext_fwer = data.get("external_joint_fwer", {})
    if len(loc_fwer.get("datasets", [])) != 3 or loc_fwer.get("n_perm") != 1000:
        errs.append("local_joint_fwer expected 3 datasets at n_perm=1000")
    if len(ext_fwer.get("datasets", [])) != 2 or ext_fwer.get("n_perm") != 1000:
        errs.append("external_joint_fwer expected 2 datasets at n_perm=1000")

    for block_name, block in (("local_joint_fwer", loc_fwer), ("external_joint_fwer", ext_fwer)):
        for item in block.get("datasets", []):
            lbl = item["label"]
            if not item.get("fwer", {}).get("any_above_fwer"):
                errs.append(f"{block_name} {lbl} any_above_fwer is not True")
            st = item.get("strongest", {})
            if not st.get("fwer_above_null"):
                errs.append(f"{block_name} {lbl} strongest.fwer_above_null is not True")
            if st.get("fwer_p") != 0.000999:
                errs.append(f"{block_name} {lbl} strongest.fwer_p={st.get('fwer_p')} != 0.000999")

    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"OK: {json_path} verified (exact_23 23/23 pass Bonf M=69, "
        f"max p_bonf={ex['max_strongest_p_bonf_corpus']:.3e}, "
        f"min_z={ex['min_strongest_z_exact']:.2f} on {ex['min_strongest_z_exact_dataset']}; "
        f"cons_pass=22/23; joint Westfall-Young 3 local + 2 external @ n_perm=1000)."
    )
    return 0


def audit_csv(csv_path: str, n_perm: int, seed: int, corpus_m: int) -> int:
    """Run exact tie-adjusted + joint Westfall-Young FWER audit on a user-supplied CSV."""
    if not os.path.isfile(csv_path):
        print(f"ERROR: missing CSV: {csv_path}", file=sys.stderr)
        return 1
    res = leakage_table.audit(csv_path, show_map=True, n_perm=n_perm, seed=seed)
    channels = {
        k: v for k, v in (res.get("channels") or {}).items()
        if not v.get("construction_label")
    }
    if not channels:
        print("No evaluable two-class channels found.")
        return 0
    fwer = res.get("fwer", {})
    print(f"\nDataset: {csv_path} (n_pos={res.get('n_pos')}, n_neg={res.get('n_neg')}, "
          f"WY max_z_band={fwer.get('max_z_band')} @ n_perm={n_perm})")
    hdr = (f"{'channel':26s}{'empirical':>10s}{'sigma_ex':>10s}{'z_exact':>9s}"
           f"{'p_exact':>11s}{f'p_bonf(M={corpus_m})':>15s}{'fwer_band':>11s}{'fwer_p':>10s}{'above':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for cname, c in channels.items():
        z_ex = float(c.get("z_exact", 0.0))
        sig_ex = float(c.get("null_sd", 0.0))
        p_ex = two_sided_normal_p(z_ex) if sig_ex > 0.0 else 1.0
        p_bonf = min(1.0, corpus_m * p_ex)
        print(
            f"{cname[:25]:26s}{c['empirical']:10.4f}{sig_ex:10.6f}{z_ex:9.2f}"
            f"{p_ex:11.3e}{p_bonf:15.3e}{c.get('fwer_null_band', 0.0):11.4f}"
            f"{c.get('fwer_p', 1.0):10.6f}{str(bool(c.get('fwer_above_null'))):>7s}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", metavar="PATH", nargs="?", const=DEFAULT_JSON,
                    help="verify committed fwer_audit.json offline")
    ap.add_argument("--audit-csv", metavar="CSV",
                    help="audit a single user CSV with exact tie-adjusted SD + Westfall-Young FWER")
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--corpus-m", type=int, default=69,
                    help="active corpus channels for Bonferroni scaling (default: 69)")
    a = ap.parse_args()

    if a.check:
        return verify_fwer_json(a.check)
    if a.audit_csv:
        return audit_csv(a.audit_csv, a.perm, a.seed, a.corpus_m)
    raise SystemExit("ERROR: pass either --check or --audit-csv CSV")


if __name__ == "__main__":
    sys.exit(main())
