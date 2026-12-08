#!/usr/bin/env python3
"""Epitop-kimligi kisayolu tek sinifli epitoplarla aciklaniyor mu?

Kullanim:
    python lab/scripts/epitope_rate_dispersion.py \
        --train <train.csv> --test <test*.csv> [--label-col binder] [--json o.json]

Niçin gerekli
-------------
`epitope_identity_baseline.py` raporlanan performansin CDR3b okunmadan
alinabildigini gosteriyor. Buna karsi en bariz itiraz:

    "Tek sinifli epitoplar AUROC'a katki veremez; onlari atin, sorun biter."

Bu betik itirazi test eder: her test alt kumesinde AUROC'u (a) tum satirlarda,
(b) YALNIZCA gercekten iki sinifli epitoplarin satirlarinda olcer.

Olculen sonuc (epiTCR, 2026-12-02)
----------------------------------
    withMHC    (9 alt kume): 0.9625 -> 0.9180  (satirlarin %66.01'i)
    withoutMHC (15 alt kume): 0.9764 -> 0.9110 (satirlarin %59.19'u)

0.5'e COKMUYOR. Yani kisayolun kaynagi tek sinifliLIK degil; tek sinifliLIK
dagilimin yalnizca uc noktasi. Asil mekanizma epitop-basina pozitif oraninin
dagınıklığı: iki sinifli epitoplarda bile oranlar 0.0002 - 0.2141 arasinda,
~700 kat aralikta.

Siniri: bu bir ARACIN kusuru degil, VERI SETININ ozelligi. epiTCR'in kendi
peptid-tutulan ayrimi 0.75 veriyor (bkz. EVAL_FIELD_LEAKAGE_TABLE.md §3b.4).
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
        print("HATA: egitim dosyasindan satir okunamadi", file=sys.stderr)
        return 1
    agg = counts(tr)
    rate = {e: p / (n + p) for e, (n, p) in agg.items()}
    glob = sum(y for _, y in tr) / len(tr)
    single = sum(1 for n, p in agg.values() if n == 0 or p == 0)
    two_rates = sorted(p / (n + p) for n, p in agg.values() if n > 0 and p > 0)

    print(f"EGITIM {os.path.basename(a.train)}: n={len(tr)} epitop={len(agg)} "
          f"tek-sinifli={single} ({single/len(agg):.1%}) global oran={glob:.4f}")
    if two_rates:
        q = lambda f: two_rates[min(len(two_rates) - 1, int(f * len(two_rates)))]
        print(f"  iki-sinifli epitop oranlari: min={two_rates[0]:.4f} "
              f"%25={q(.25):.4f} medyan={q(.5):.4f} %75={q(.75):.4f} max={two_rates[-1]:.4f}"
              f"  ({two_rates[-1]/two_rates[0]:.0f}x aralik)")
    print()
    print(f"{'dosya':14s}{'n':>8s}{'epitop':>7s}{'2sin':>6s}{'TUM':>9s}{'2-SINIFLI':>11s}{'2sin satir%':>13s}")
    print("-" * 68)

    per, alls, twos, shares = [], [], [], []
    for t in a.test:
        rs = read(t, a.epitope_col, a.label_col)
        if not rs:
            print(f"{os.path.basename(t):14s}  ATLANDI (satir yok)")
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
        print(f"{os.path.basename(t):14s}{len(rs):8d}{len(ea):7d}{len(two):6d}"
              f"{a_all:9.4f}{(f'{a_two:.4f}' if a_two is not None else '—'):>11s}{share:13.2%}")

    print("-" * 68)
    if alls and twos:
        print(f"{'ORTALAMA':14s}{'':8s}{'':7s}{'':6s}{statistics.fmean(alls):9.4f}"
              f"{statistics.fmean(twos):11.4f}{statistics.fmean(shares):13.2%}")
        print(f"\nTUM satirlar : {statistics.fmean(alls):.4f}  "
              f"(min {min(alls):.4f} max {max(alls):.4f})")
        print(f"2-SINIFLI    : {statistics.fmean(twos):.4f}  "
              f"(min {min(twos):.4f} max {max(twos):.4f})  n={len(twos)}")
        print("\n2-SINIFLI deger 0.5'e YAKIN ise kisayol tek sinifliliktan geliyor;")
        print("YUKSEK kalirsa kisayol oran dagınıklığından geliyor (asil durum).")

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
