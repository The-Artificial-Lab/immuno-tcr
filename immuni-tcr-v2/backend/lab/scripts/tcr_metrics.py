"""Bu belge hangi soruya cevap veriyor: TCR-epitop değerlendirme metrikleri
hangi TEK tanımla hesaplanır?

KANONİK METRİK MODÜLÜ. Projede macro-AUROC'un paydası uzun süre belgelenmemişti
ve bu, yayın taslağında doğrudan bir tutarsızlık üretti:

    Taslak metni  : "≥5 pozitifi olan 62 epitop"  →  böyle bir küme YOK
    Gerçek filtre : ">=1 pozitif, >=1 negatif"    →  n=62,  macro=0.6860
    Metnin dediği : ">=5 pozitif, >=1 negatif"    →  n=47,  macro=0.6418

held_out_v1'de 191 benzersiz epitop var; >=5 pozitifi olan 77, bunlardan
AUROC'u matematiksel olarak tanımlı olan (>=1 negatifi de olan) 47, tek-sınıflı
30. Yani raporlanan 62, "en az bir pozitif VE en az bir negatif" filtresine
karşılık geliyor — tüm tanımların en gevşeği ve en yüksek sayıyı vereni.

BU MODÜLÜN KURALI: macro-AUROC'u tanımını belirtmeden hesaplayamazsınız.
`min_pos` ve `min_neg` zorunlu argümanlardır, varsayılanı yoktur. Dönen
`MacroResult` tanımı kendisiyle taşır ve `__str__`'i sayıyla birlikte tanımı
basar. Amaç: bir sayı hiçbir yere tanımından ayrı kopyalanamasın.

Bağımlılık yok (bu ortamda sklearn kurulu değil); saf stdlib.

Kullanım:
    from tcr_metrics import load_rowlevel, macro_auroc, SPEC_REPORTED, SPEC_STRICT
    groups, scores, labels = load_rowlevel("...__held_out_v1.csv")
    print(macro_auroc(groups, **SPEC_REPORTED))   # projenin raporladigi tanim
    print(macro_auroc(groups, **SPEC_STRICT))     # metnin tarif ettigi tanim
"""

from __future__ import annotations

import collections
import csv
import math
import statistics
from dataclasses import dataclass

# --- Adlandırılmış tanımlar ----------------------------------------------------
# Bir sayıyı raporlarken hangisini kullandığınızı adıyla söyleyin.

SPEC_REPORTED = dict(min_pos=1, min_neg=1, single_class="skip")
"""Projenin fiilen raporladığı tanım (n=62). En gevşek: 1 pozitifli bir epitop,
491 pozitifli bir epitopla eşit ağırlık alır."""

SPEC_STRICT = dict(min_pos=5, min_neg=1, single_class="skip")
"""Yayın taslağının metninde tarif edilen tanım (n=47). İstatistiksel olarak
daha savunulabilir; epitop başına en az 5 pozitif ister."""

SPEC_ALL = dict(min_pos=5, min_neg=0, single_class="half")
"""Tek-sınıflı epitopları 0.5 sayan varyant (n=77). Yalnızca duyarlılık
analizi için; AUROC tek sınıfta tanımsızdır, 0.5 bir varsayımdır."""


# --- Temel metrikler ----------------------------------------------------------

def _avg_ranks(values: list[float]) -> list[float]:
    """Bağlı değerlere ortalama rank veren sıralama (AUROC için gerekli)."""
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
    """Mann-Whitney U ile AUROC. Tek sınıfta None döner — tanımsızdır,
    0.5 DÖNMEZ (0.5 bir varsayımdır ve sessizce ortalamaya karışmamalı)."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    r = _avg_ranks(scores)
    s_pos = sum(r[i] for i in range(len(labels)) if labels[i] == 1)
    return (s_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auprc(scores: list[float], labels: list[int]) -> float | None:
    """Average precision (basamak interpolasyonu). Pozitif yoksa None."""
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
        for k in range(i, j + 1):          # bagli skorlar tek blok islenir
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
    """Sabit eşikte Matthews korelasyon katsayısı."""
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
    """MCC'yi maksimize eden (mcc, eşik). Eşik taraması raporlanmalı —
    'en iyi eşikte MCC' sabit eşikteki MCC'den farklı bir iddiadır."""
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


# --- macro-AUROC: tanım sayıdan ayrılamaz -------------------------------------

@dataclass(frozen=True)
class MacroResult:
    """Bir macro-AUROC sayısı ve onu üreten tanım. Birlikte taşınırlar."""
    value: float | None
    n_epitopes: int
    min_pos: int
    min_neg: int
    single_class: str
    n_skipped_single_class: int
    n_skipped_too_few: int

    @property
    def spec(self) -> str:
        pol = {"skip": "atla", "half": "0.5 say"}[self.single_class]
        return f">={self.min_pos} pozitif, >={self.min_neg} negatif, tek-sinif: {pol}"

    def __str__(self) -> str:
        v = "tanimsiz" if self.value is None else f"{self.value:.4f}"
        return (f"macro-AUROC = {v}  (n={self.n_epitopes} epitop)\n"
                f"  tanim    : {self.spec}\n"
                f"  atlanan  : {self.n_skipped_too_few} (yeterli ornek yok), "
                f"{self.n_skipped_single_class} (tek sinif)")


def macro_auroc(groups: dict[str, list[tuple[float, int]]], *,
                min_pos: int, min_neg: int,
                single_class: str = "skip") -> MacroResult:
    """Epitop-başına AUROC'ların ortalaması.

    `min_pos` ve `min_neg` ZORUNLUDUR — varsayılanı yoktur, çünkü bu projede
    belgelenmemiş bir varsayılan doğrudan bir yayın tutarsızlığı üretti.

    single_class:
      "skip" — tek sınıflı epitop ortalamaya girmez (AUROC tanımsız)
      "half" — 0.5 sayılır (BİR VARSAYIM; yalnızca duyarlılık analizi için)
    """
    if single_class not in ("skip", "half"):
        raise ValueError("single_class 'skip' veya 'half' olmali")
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


# --- Veri yükleme -------------------------------------------------------------

def load_rowlevel(path: str, *, score_col: str = "model_score",
                  label_col: str = "label", epitope_col: str = "epitope"):
    """Satır-seviyesi tahmin CSV'si → (epitop grupları, düz skorlar, düz etiketler)."""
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
    """Benchmark'ın epitop yapısı — macro sayısı okunurken gerekli bağlam."""
    total = len(groups)
    ge5 = sum(1 for r in groups.values() if sum(y for _s, y in r) >= 5)
    ge5_ok = sum(1 for r in groups.values()
                 if sum(y for _s, y in r) >= 5 and any(y == 0 for _s, y in r))
    both = sum(1 for r in groups.values()
               if any(y == 1 for _s, y in r) and any(y == 0 for _s, y in r))
    return (f"benzersiz epitop: {total}\n"
            f"  >=1 poz VE >=1 neg (AUROC tanimli)   : {both}\n"
            f"  >=5 pozitif                          : {ge5}\n"
            f"  >=5 pozitif VE >=1 negatif           : {ge5_ok}\n"
            f"  >=5 pozitif ama tek sinifli          : {ge5 - ge5_ok}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(__doc__)
        print("Kullanim: python3 tcr_metrics.py <rowlevel.csv> [...]")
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
        print(f"pooled AUROC = {po:.4f}   (tum satirlar birlikte; epitop-arasi "
              f"skor varyansi nedeniyle macro'dan yuksek okunabilir)")
        print(f"pooled AUPRC = {ap:.4f}   (taban orana duyarli)")
        print(f"MCC @0.50    = {mcc_at(scores, labels, 0.5):.4f}")
        print(f"MCC en iyi   = {mb:.4f}  (esik={tb:.4f}; esik taramasi raporlanmali)")
        print()
