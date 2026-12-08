#!/usr/bin/env python3
"""Dünyanın hangi popülasyonu için TCR–epitop benchmark'larında
değerlendirilebilir veri yok?

Kullanım:
    python lab/scripts/population_evaluability.py \
        --iedb-pickle YOL/population_genotype_map.p \
        --bench data/benchmarks/held_out_v1.csv:hla \
                YOL/epitcr/test01.csv:HLA ... \
        [--json cikti.json] [--top 30]

Yöntem
------
1. **Değerlendirilebilir alel kümesi:** bir alel, herhangi bir benchmark'ta
   `>=1 pozitif VE >=1 negatif` taşıyan bir epitopta görünüyorsa
   "değerlendirilebilir"dir. Tek sınıflı epitopta AUROC tanımsızdır.
2. **Popülasyon frekansları:** IEDB Population Coverage aracının resmi
   veri dosyası (239 popülasyon, HLA sınıf I). Pickle **kısıtlı
   yükleyiciyle** açılır — yalnızca `collections.OrderedDict` kabul edilir.
3. **Nüfus karşılığı:** Hardy-Weinberg taşıyıcı frekansı,
   `P(en az bir kopya) = 1 - prod_i (1-f_i)^2`.

İddianın sınırı
---------------
Çıktı "bu popülasyon için model kötü çalışıyor" DEMEZ. "Bu popülasyonun
%X'i, performansın ölçülemediği en az bir alel taşıyor" der. Ölçülemezlik,
ölçülmüş kötü performanstan farklı bir iddiadır.

Önceki iş: HLAequity (Conev ve ark., iScience 2023, 10.1016/j.isci.2023.108613)
bu zinciri pan-allel PEPTID-HLA tahmin edicileri için kurdu; o makalelerde
TCR/CDR3/VDJdb hiç geçmiyor (grep=0). Yapısal fark: pan-allel tahmin ediciler
pseudo-diziyle interpolasyon yapar, TCR-epitop modellerinin alel genelleme
mekanizması YOKTUR — arıza yanlılık değil YOKLUK.
"""
from __future__ import annotations
import argparse, collections, csv, json, os, pickle, re, sys

ALLELE_RE = re.compile(r"^(?:HLA-)?([ABC])\*?(\d{2,3}):(\d{2,3})")


class _SafeUnpickler(pickle.Unpickler):
    """Yalnızca OrderedDict; başka her sınıf reddedilir (kod çalıştırma riski)."""
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"REDDEDILDI: {module}.{name}")


def norm_allele(v) -> str | None:
    """`A*02:01:01:01`, `HLA-A*02:01`, `A0201` → `HLA-A*02:01` (iki alan)."""
    s = str(v or "").strip()
    if not s or s.upper() == "UNKNOWN":
        return None
    m = ALLELE_RE.match(s)
    if not m:
        return None
    return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}"


def evaluable_alleles(spec: str) -> tuple[set[str], str]:
    """`yol:hla_kolonu` → o benchmark'ta değerlendirilebilir alel kümesi."""
    path, _, col = spec.rpartition(":")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")))
    lab = next((c for c in ("label", "binder", "Label") if c in rows[0]), None)
    if lab is None or col not in rows[0]:
        return set(), f"{os.path.basename(path)}: etiket veya '{col}' kolonu yok"
    ep: dict = collections.defaultdict(lambda: {"p": 0, "n": 0, "al": set()})
    for r in rows:
        y = str(r[lab]).strip()
        e = r.get("epitope") or r.get("Epitope") or r.get("peptide") or ""
        if y in ("1", "1.0"):
            ep[e]["p"] += 1
        elif y in ("0", "0.0"):
            ep[e]["n"] += 1
        else:
            continue
        a = norm_allele(r.get(col))
        if a:
            ep[e]["al"].add(a)
    out: set[str] = set()
    for d in ep.values():
        if d["p"] >= 1 and d["n"] >= 1:
            out |= d["al"]
    return out, f"{os.path.basename(path)}: {len(out)} alel"


def hw_carrier(alleles, freq: dict[str, float]) -> float:
    prod = 1.0
    for a in alleles:
        prod *= (1 - freq.get(a, 0.0)) ** 2
    return 1 - prod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iedb-pickle", required=True)
    ap.add_argument("--bench", nargs="+", required=True, help="yol:hla_kolonu")
    ap.add_argument("--json")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    ok: set[str] = set()
    print("=== Değerlendirilebilir alel kümesi ===")
    for spec in a.bench:
        s, msg = evaluable_alleles(spec)
        ok |= s
        print("  " + msg)
    print(f"  BIRLESIM: {len(ok)} alel\n")

    with open(a.iedb_pickle, "rb") as fh:
        data = _SafeUnpickler(fh).load()
    pops = data["I"]

    rows = []
    for pop, loci in pops.items():
        freq: dict[str, float] = {}
        for locus, pairs in loci.items():
            for al, f in pairs:
                n = norm_allele(al)
                if n:
                    freq[n] = freq.get(n, 0.0) + float(f)
        if not freq:
            continue
        lack = [x for x in freq if x not in ok]
        have = [x for x in freq if x in ok]
        rows.append({"population": pop, "n_alleles": len(freq),
                     "n_evaluable": len(have), "n_unevaluable": len(lack),
                     "carrier_unevaluable": round(hw_carrier(lack, freq), 4),
                     "carrier_evaluable": round(hw_carrier(have, freq), 4)})
    rows.sort(key=lambda r: -r["carrier_unevaluable"])

    print(f"=== {len(rows)} popülasyon · ölçülemeyen alel taşıyan nüfus oranı ===")
    print(f"{'popülasyon':40s}{'alel':>6s}{'ölçülebilir':>12s}{'ÖLÇÜLEMEZ %':>13s}")
    print("-" * 71)
    for r in rows[:a.top]:
        print(f"{r['population'][:39]:40s}{r['n_alleles']:6d}{r['n_evaluable']:12d}"
              f"{100*r['carrier_unevaluable']:12.1f}%")
    print("-" * 71)
    vals = [r["carrier_unevaluable"] for r in rows]
    import statistics as st
    print(f"ortalama {100*st.mean(vals):.1f}%  medyan {100*st.median(vals):.1f}%  "
          f"min {100*min(vals):.1f}%  max {100*max(vals):.1f}%")
    n95 = sum(1 for v in vals if v >= 0.95)
    print(f"%95'in üzerinde olan popülasyon: {n95}/{len(rows)}")
    if a.json:
        json.dump({"evaluable_alleles": sorted(ok), "populations": rows},
                  open(a.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
