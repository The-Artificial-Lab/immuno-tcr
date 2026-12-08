#!/usr/bin/env python3
"""Bir popülasyonun yüzde kaçı için TCR-epitop benchmark'larında
DEĞERLENDİRİLEBİLİR veri yok?

Kullanım:
    python lab/scripts/hla_population_coverage.py [--json cikti.json]

Yöntem
------
1. Popülasyon alel frekansları `src/core/features/hla.py::TURKEY_HLA_FREQ`'ten
   okunur (4 birincil kaynak, N≈10.700 — bkz. o dosyanın başlığı).
2. Her benchmark için, epitop `>=1 pozitif VE >=1 negatif` taşıyorsa
   "değerlendirilebilir" sayılır (tek sınıflı epitopta AUROC tanımsızdır).
3. Bir alel, hiçbir benchmark'ta değerlendirilebilir epitop taşımıyorsa
   o alel için performans ÖLÇÜLEMEZ.
4. Nüfus karşılığı Hardy-Weinberg taşıyıcı frekansıyla:
       P(en az bir kopya) = 1 - prod_i (1 - f_i)^2

ÖNEMLİ — iddianın sınırı
------------------------
Bu "nüfusun %X'i için model kötü çalışıyor" DEMEZ. "Nüfusun %X'i,
performansın ölçülemediği en az bir alel taşıyor" der. Ölçülemezlik,
ölçülmüş kötü performanstan FARKLI bir iddiadır ve daha zayıf değil,
farklıdır: model kötü de olabilir iyi de — bilinmiyor.

Önceki iş: HLAequity (Conev ve ark., iScience 2023, 10.1016/j.isci.2023.108613
+ 2024) bu yöntemi pan-allel PEPTID-HLA tahmin edicileri için kurdu. O iki
makalede TCR/CDR3/VDJdb/McPAS **hiç geçmiyor** (grep=0). Yapısal fark:
pan-allel tahmin ediciler HLA pseudo-dizisiyle az verili alele interpolasyon
yapabilir; TCR-epitop modellerinin alel genelleme mekanizması YOKTUR.
"""
from __future__ import annotations
import argparse, collections, csv, json, os, re, sys

BENCHMARKS = {
    "held_out_v1": "data/benchmarks/held_out_v1.csv",
    "immrep23": "data/sources/immrep23_benchmark.csv",
    "annotation_balanced_v2": "data/benchmarks/annotation_balanced_v2.csv",
}
HLA_PY = "src/core/features/hla.py"


def load_population_freq(path: str = HLA_PY) -> dict[str, float]:
    src = open(path, encoding="utf-8").read()
    m = re.search(r"TURKEY_HLA_FREQ\s*[:=].*?\{(.*?)\n\}", src, re.S)
    if not m:
        raise SystemExit(f"TURKEY_HLA_FREQ bulunamadi: {path}")
    return {k: float(v) for k, v in re.findall(r'"([^"]+)"\s*:\s*([0-9.]+)', m.group(1))
            if k != "UNKNOWN"}


IMGT_2FIELD = re.compile(r"^(?:HLA-)?([ABC])\*(\d+):(\d+)")


def normalize_allele(value: str) -> str | None:
    """IMGT alan-derinligini 2 alana indir: 'A*02:01:01:01' ve 'HLA-A*02:01'
    AYNI aleldir. Normalize edilmezse ayni alel iki kez sayilir (bkz. X6)."""
    m = IMGT_2FIELD.match((value or "").strip())
    return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}" if m else None


def evaluable_alleles(path: str, strict: bool = True) -> collections.Counter:
    """Alel -> o alelde degerlendirilebilir epitop sayisi.

    strict=True  (VARSAYILAN, savunulabilir): alelin KENDI satirlari ayni
                 epitopta >=1 pozitif VE >=1 negatif tasiyacak.
    strict=False (eski/gevsek): epitop global olarak iki sinifliysa, o epitopu
                 goren HER alel degerlendirilebilir sayilir. Bu, bir aleli
                 BASKA bir alelin etiketleri sayesinde "olculebilir" gosterir;
                 tek satirlik aleller (A*02:14, A*02:15: GILGFVFTL'de 1 pozitif)
                 bu yolla listeye girmisti.
    """
    if not os.path.exists(path):
        return collections.Counter()
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")))
    out: collections.Counter = collections.Counter()
    if strict:
        pair: dict = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            try:
                y = int(float(r["label"]))
            except (KeyError, ValueError):
                continue
            a = normalize_allele(r.get("hla") or "")
            if a is None or y not in (0, 1):
                continue
            pair[(r["epitope"], a)][y] += 1
        for (_e, a), (n, p) in pair.items():
            if p >= 1 and n >= 1:
                out[a] += 1
        return out
    ep: dict = collections.defaultdict(lambda: {"pos": 0, "neg": 0, "hla": collections.Counter()})
    for r in rows:
        try:
            y = int(float(r["label"]))
        except (KeyError, ValueError):
            continue
        e = r["epitope"]
        ep[e]["pos" if y == 1 else "neg"] += 1
        a = normalize_allele(r.get("hla") or "")
        if a is not None:
            ep[e]["hla"][a] += 1
    for d in ep.values():
        if d["pos"] >= 1 and d["neg"] >= 1:
            for a in d["hla"]:
                out[a] += 1
    return out


def hw_carrier(alleles, freq: dict[str, float]) -> float:
    """Hardy-Weinberg: en az bir kopya tasima olasiligi."""
    prod = 1.0
    for a in alleles:
        prod *= (1 - freq.get(a, 0.0)) ** 2
    return 1 - prod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--loose", action="store_true",
                    help="eski gevsek yontem (X6 oncesi); karsilastirma icin")
    a = ap.parse_args()

    freq = load_population_freq()
    per_bench = {k: evaluable_alleles(v, strict=not a.loose) for k, v in BENCHMARKS.items()}
    print("YONTEM:", "GEVSEK (X6 oncesi)" if a.loose else "KATI (alel-basina, IMGT 2-alan)")
    union: collections.Counter = collections.Counter()
    for c in per_bench.values():
        union.update(c)

    hdr = f"{'alel':20s}{'frek':>8s}" + "".join(f"{k[:11]:>12s}" for k in BENCHMARKS)
    print(hdr)
    print("-" * len(hdr))
    for al, f in sorted(freq.items(), key=lambda x: -x[1]):
        line = f"{al:20s}{f:8.4f}" + "".join(f"{per_bench[k].get(al,0):12d}" for k in BENCHMARKS)
        print(line + ("   <-- OLCULEMEZ" if union.get(al, 0) == 0 else ""))

    have = [a for a in freq if union.get(a, 0) > 0]
    lack = [a for a in freq if union.get(a, 0) == 0]
    res = {
        "n_alleles": len(freq),
        "evaluable_alleles": sorted(have),
        "unevaluable_alleles": sorted(lack, key=lambda x: -freq[x]),
        "hw_carrier_evaluable": round(hw_carrier(have, freq), 4),
        "hw_carrier_unevaluable": round(hw_carrier(lack, freq), 4),
        "hw_carrier_a0201_only": round(hw_carrier(["HLA-A*02:01"], freq), 4),
        "hw_carrier_all": round(hw_carrier(list(freq), freq), 4),
        "per_benchmark": {k: dict(v) for k, v in per_bench.items()},
    }
    print(f"\nOLCULEBILIR alel : {len(have)}/{len(freq)}  -> tasiyici nufus %{100*res['hw_carrier_evaluable']:.1f}")
    print(f"OLCULEMEZ  alel  : {len(lack)}/{len(freq)}  -> tasiyici nufus %{100*res['hw_carrier_unevaluable']:.1f}")
    print(f"Yalniz A*02:01   : %{100*res['hw_carrier_a0201_only']:.1f}")
    print(f"Tum aleller      : %{100*res['hw_carrier_all']:.1f}")
    loci = collections.Counter(a.split("*")[0] for a in lack)
    print(f"\nOlculemez alellerin lokus dagilimi: {dict(loci)}")

    if a.json:
        json.dump(res, open(a.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
