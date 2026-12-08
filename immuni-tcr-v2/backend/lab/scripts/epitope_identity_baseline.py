#!/usr/bin/env python3
"""Epitop kimliği tek başına etiketi ne kadar tahmin ediyor? (TCR'ı yok sayarak)

Kullanım:
    python lab/scripts/epitope_identity_baseline.py \
        --train YOL/train.csv --test YOL/test01.csv [YOL/test02.csv ...] \
        [--epitope-col epitope] [--label-col binder] [--json cikti.json]

Ne yapıyor
----------
İki baseline hesaplar, ikisi de **CDR3β'ya hiç bakmaz**:

1. **ÖĞRENİLMİŞ** — epitop-başına pozitif oranı EĞİTİM dosyasından öğrenir,
   test dosyasına uygular. Eğitimde görülmeyen epitop genel orana düşer.
   Bu, gerçek bir modelin erişebileceği bilgidir → **savunulabilir iddia budur.**

2. **ORACLE** — oranları test dosyasının KENDİ etiketlerinden alır. Üst sınır;
   öğrenilebilir değil. Yalnızca kanalın teorik kapasitesini gösterir.

İkisini ayırmak şart: epiTCR'ın 15 altkümesinde oracle 0.9801 verirken
öğrenilmiş hâli 0.9363 veriyor — oracle 0.044 fazla söylüyor.

Neden önemli
------------
Bu baseline, raporlanan performansın ne kadarının **epitop bileşiminden**
geldiğini söyler. Raporlanan skora yakınsa, o skor TCR–epitop tanımasının
kanıtı değildir.

Pozitif kontrol
---------------
Epitop-başına oranı dengelenmiş bir sette **tam 0.5000** vermelidir.
NetTCR-2.0 (her epitopta 1:5): ölçülen **0.5000**. Yöntem her yerde yüksek
sayı üretmiyor.

Önceki iş: LIT-PCBA denetimi (arXiv 2507.21404) aynı biçimi ilaç keşfinde
kurdu — *"a trivial memorization-based baseline with no learnable parameters…
match or exceed the reported performance"*. Katkı, TCR alanına taşımak ve
öğrenilmiş/oracle ayrımını yapmak.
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
        ep[e][y ^ 1] += 1          # [0]=pozitif, [1]=negatif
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
    print(f"EĞİTİM: {os.path.basename(a.train)} | {len(tr):,} satır | "
          f"{len(ep_tr)} epitop | genel pozitif oranı {global_rate:.4f}")
    print(f"\n{'dosya':14s}{'satır':>9s}{'epitop':>8s}{'train-ortak':>12s}"
          f"{'ÖĞRENİLMİŞ':>12s}{'ORACLE':>9s}{'poz oranı':>11s}")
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
        print(f"{os.path.basename(path)[:13]:14s}{len(te):9d}{len(eps):8d}"
              f"{len(eps & set(learned)):7d}/{len(eps):<4d}{a_learn:12.4f}{a_or:9.4f}{pr:11.4f}")
    print("-" * 75)
    L = [r["learned_auroc"] for r in rows_out]
    O = [r["oracle_auroc"] for r in rows_out]
    print(f"ÖĞRENİLMİŞ  ortalama {statistics.mean(L):.4f}  min {min(L):.4f}  max {max(L):.4f}")
    print(f"ORACLE      ortalama {statistics.mean(O):.4f}  min {min(O):.4f}  max {max(O):.4f}")
    print("\n⚠️ Savunulabilir sayı ÖĞRENİLMİŞ olandır. Oracle üst sınırdır.")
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
