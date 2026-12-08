"""Bu belge hangi soruya cevap veriyor: V/J gen kanalının kazancı, anotasyon
varlığı kısayolu yapısal olarak kaldırıldığında hayatta kalıyor mu?

SORUN
    `held_out_v1`'de gerçek V geni taşıyan 4.157 satırın HEPSİ pozitif, hiçbiri
    negatif değil (kaynak verinin kendisinde: VDJdb/MIRA-pos/mcpas/neotcr %100
    pozitif ve gen-anotasyonlu; mira_neg/tdc'de negatifler var ama sıfır gerçek
    gen). Yani "gerçek gen var mı?" sorusu etiketi birebir ele veriyor ve gen
    kanalı bedava bir kısayol buluyor. Kanıt: `shortcut_audit.py` Test 2'de
    kazanç ile kısayol-uygunluğu arasında r = +0.76.

    Bu yüzden `held_out_v1` üzerinde V/J sinyali ÖLÇÜLEMEZ — anotasyon-tam bir
    alt küme kurulamaz, çünkü anotasyonlu negatif yok.

ÇÖZÜM
    Negatifleri, gen-anotasyonlu TCR havuzunun KENDİSİNDEN üret. Her iki sınıf
    da gerçek V/J taşır, dolayısıyla anotasyon varlığı etiket hakkında sıfır
    bilgi taşır. Gen kanalı artık yalnızca GERÇEK V/J sinyalini kullanarak
    kazanabilir — ve o sinyalin var olduğu bağımsız olarak ölçüldü:
    kaynak-içi I(V-gen; epitop) permütasyon testi z = +6.9 (MIRA),
    +46.2 (VDJdb), +84.8 (mcpas).

İKİ KRİTİK TASARIM KARARI
    1. Negatifler POZİTİFLE AYNI KAYNAKTAN çekilir. Aksi halde adlandırma
       biçimi yeni bir kısayol olur: MIRA `TCRBV12-03/12-04` (Adaptive),
       VDJdb/mcpas/neotcr `TRBV12-3*01` (IMGT) kullanıyor ve biçim ile kaynak
       birebir örtüşüyor (sıfır karışım). Kaynak-içi örnekleme bu izi siler.
    2. Negatif epitop, pozitifin **TAM AYNI HLA alelinde** kısıtlı olmalı —
       allel-GRUBU düzeyinde eşleme YETMEZ. Bu, v1'de yapılan hatadır:
       `CategoricalHLANegativeSampler`'ın kademeli mantığı (allel-grubu →
       locus → rastgele) izlendiğinde pozitif ile negatif tam alel düzeyinde
       ayrışıyor ve HLA alanı yeni bir kısayol oluyor. Ölçüldü: "HLA epitobun
       kanonik aleli mi" tek-satırlık kuralı v1 setinde macra-AUROC **0.6619**
       alıyor, yani eğitilmiş modelden (0.579) iyi. 104 epitobun 14'ünde
       pozitif/negatif alel kümeleri hiç kesişmiyordu.
       Tam-alel eşlemesi pozitiflerin %96'sı için mümkün (HLA-A*02:01'de tek
       başına 56 epitop / 3373 pozitif); eşleşme bulunamayan anchor ATLANIR,
       gevşetilmez. Ek olarak minimum Levenshtein epitop mesafesi korunur
       (`Levenshtein` paketi bu ortamda kurulu olmadığı için stdlib ile).

YANLIŞ-NEGATİF KORUMASI
    Bir CDR3β'nin kaynak veride bağlandığı BİLİNEN hiçbir epitop, o TCR için
    negatif olarak seçilmez.

SINIRLAMA — açıkça
    Bu bir GENELLEME testi değildir. Görülmemiş-epitop sorusu ayrıdır ve o
    duvar durmaktadır (ImmRep23 ~0.50). Bu set tek bir soruyu sorar: kısayol
    kaldırıldığında gen kanalının avantajı kalıyor mu?
    Ayrıca negatifler hesaplamalı olarak üretilmiştir, deneysel olarak
    doğrulanmış non-binder değildir.

Kullanım:
    python3 lab/scripts/build_annotation_balanced_eval.py \
        --benchmark data/benchmarks/held_out_v1.csv \
        --out data/benchmarks/annotation_balanced_v1.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import random
import sys

REAL_GENE_EXCLUDE = {"", "UNKNOWN", "NA", "nan", "None"}


def is_real_gene(v: str) -> bool:
    return v not in REAL_GENE_EXCLUDE


def levenshtein(a: str, b: str) -> int:
    """stdlib Levenshtein (mevcut sampler'ın `Levenshtein` paketi yerine)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def hla_locus(h: str) -> str | None:
    h = str(h)
    if h in ("UNKNOWN", "nan", "None", "") or "*" not in h:
        return None
    return h.split("*")[0]


def hla_allele_group(h: str) -> str | None:
    h = str(h)
    if h in ("UNKNOWN", "nan", "None", "") or "*" not in h or ":" not in h:
        return None
    return h.split(":")[0]


def build(bench_path: str, k: int, min_edit: int, seed: int,
          min_pool: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    with open(bench_path, newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    # Bilinen baglanmalar — yanlis-negatif korumasi (TUM satirlardan, sadece
    # anotasyonlu olanlardan degil)
    known_binding: dict[str, set[str]] = collections.defaultdict(set)
    for r in all_rows:
        if r["label"] == "1":
            known_binding[r["cdr3b"]].add(r["epitope"])

    anchors = [r for r in all_rows
               if r["label"] == "1" and is_real_gene(r.get("v_gene", ""))]
    if not anchors:
        raise SystemExit("gen-anotasyonlu pozitif bulunamadi")

    # Epitop -> KANONIK alel (pozitiflerinin modu). Tam-alel eslemesi bunu
    # kullanir: negatif epitop, pozitifin aleliyle AYNI alele kisitli olmali.
    epi_hlas: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in anchors:
        epi_hlas[r["epitope"]][r["hla"]] += 1
    epi_canon = {e: c.most_common(1)[0][0] for e, c in epi_hlas.items()}
    epi_all_hlas = {e: set(c) for e, c in epi_hlas.items()}

    # KARAR 1: kaynak-ici havuzlar
    by_source: dict[str, list[dict]] = collections.defaultdict(list)
    for r in anchors:
        by_source[r["source"]].append(r)
    src_epitopes = {s: sorted({r["epitope"] for r in rows})
                    for s, rows in by_source.items()}

    stats = collections.Counter()
    out: list[dict] = []
    for a in anchors:
        src = a["source"]
        pool = src_epitopes[src]
        if len(pool) < min_pool:
            stats["atlanan_kaynak_havuzu_kucuk"] += 1
            continue
        out.append({**a, "pair_origin": "real"})
        stats["pozitif"] += 1

        target = a["epitope"]
        banned = known_binding[a["cdr3b"]]
        cands = [e for e in pool
                 if e != target and e not in banned
                 and levenshtein(e, target) >= min_edit]
        if not cands:
            stats["atlanan_aday_epitop_yok"] += 1
            out.pop()           # pozitifi de cikar, dengeyi koru
            stats["pozitif"] -= 1
            continue
        # TAM-ALEL esleme — gevsetme YOK. Negatif epitop, bu satirin HLA'sina
        # kisitli olmali; bulunamazsa anchor atlanir (v1'in hatasi burasiydi).
        h = a["hla"]
        chosen = [e for e in cands if h in epi_all_hlas.get(e, set())
                  or epi_canon.get(e) == h]
        if not chosen:
            stats["atlanan_tam_alel_eslesmesi_yok"] += 1
            out.pop()
            stats["pozitif"] -= 1
            continue
        stats["kademe_tam_alel"] += 1
        picks = rng.sample(chosen, min(k, len(chosen)))
        for e in picks:
            out.append({**a, "epitope": e, "label": "0",
                        "pair_origin": "mispair_exact_hla"})
            stats["negatif"] += 1
    return out, dict(stats)


def audit(rows: list[dict]) -> str:
    """Setin GERÇEKTEN temiz olduğunun kanıtı."""
    def cat(v: str) -> str:
        return "BOS" if v == "" else ("UNKNOWN" if v == "UNKNOWN" else "GERCEK_GEN")
    L = ["=" * 72, "ANOTASYON-DENGE KANITI", "=" * 72]
    c = collections.Counter((cat(r.get("v_gene", "")), r["label"]) for r in rows)
    L.append(f"{'durum':12s}{'pozitif':>9s}{'negatif':>9s}{'pos_orani':>11s}")
    ok = True
    for key in ("GERCEK_GEN", "UNKNOWN", "BOS"):
        p, n = c[(key, "1")], c[(key, "0")]
        if p + n == 0:
            continue
        rate = p / (p + n)
        warn = ""
        if key == "GERCEK_GEN":
            if n == 0:
                warn = "  <- HATA: anotasyonlu negatif yok"; ok = False
            elif not (0.3 <= rate <= 0.7):
                warn = f"  <- UYARI: dengesiz"
        L.append(f"{key:12s}{p:9d}{n:9d}{rate:11.3f}{warn}")
    # kaynak basina sinif dengesi (KARAR 1'in kaniti)
    L.append("\nkaynak basina (negatifler ayni kaynaktan cekildi mi):")
    s = collections.Counter((r["source"], r["label"]) for r in rows)
    L.append(f"  {'kaynak':12s}{'pozitif':>9s}{'negatif':>9s}{'pos_orani':>11s}")
    for src in sorted({r["source"] for r in rows}):
        p, n = s[(src, "1")], s[(src, "0")]
        L.append(f"  {src:12s}{p:9d}{n:9d}{(p/(p+n) if p+n else 0):11.3f}")
    # adlandirma biciminin bilgisizligi
    fmt = lambda v: "IMGT" if v.startswith("TRBV") else ("Adaptive" if v.startswith("TCRBV") else "diger")
    f = collections.Counter((fmt(r.get("v_gene", "")), r["label"]) for r in rows)
    L.append("\nadlandirma bicimi etiket hakkinda bilgi tasiyor mu:")
    for key in ("IMGT", "Adaptive", "diger"):
        p, n = f[(key, "1")], f[(key, "0")]
        if p + n:
            L.append(f"  {key:10s} pos_orani={p/(p+n):.3f}  (n={p+n})")
    # --- MODELSIZ TEMEL CIZGILER -------------------------------------------
    # v1'de ATLANAN kontrol: HLA alani etiketi ele veriyor mu? v1'de bu kural
    # 0.6619 aliyordu, yani egitilmis modelden (0.579) iyi. Bu test o hatanin
    # sessizce tekrarlanmasini onler.
    import statistics as _st
    byep: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        byep[r["epitope"]].append(r)

    def _auroc(sc: list[float], lb: list[int]) -> float | None:
        p = sum(lb); q = len(lb) - p
        if not p or not q:
            return None
        o = sorted(range(len(sc)), key=lambda i: sc[i])
        rk = [0.0] * len(sc); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and sc[o[j + 1]] == sc[o[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for t in range(i, j + 1):
                rk[o[t]] = avg
            i = j + 1
        return (sum(rk[i] for i in range(len(lb)) if lb[i] == 1) - p * (p + 1) / 2) / (p * q)

    def _lev_sim(a: str, b: str) -> float:
        return 1 - levenshtein(a, b) / max(len(a), len(b))

    canon = {e: collections.Counter(r["hla"] for r in rs if r["label"] == "1").most_common(1)[0][0]
             for e, rs in byep.items()
             if any(r["label"] == "1" for r in rs)}
    hla_vals, sim_vals, nonoverlap, n_pairs = [], [], 0, 0
    for e, rs in byep.items():
        lb = [int(r["label"]) for r in rs]
        if sum(lb) < 1 or len(lb) - sum(lb) < 1:
            continue
        n_pairs += 1
        P = {r["hla"] for r in rs if r["label"] == "1"}
        N = {r["hla"] for r in rs if r["label"] == "0"}
        if not (P & N):
            nonoverlap += 1
        a = _auroc([1.0 if r["hla"] == canon.get(e) else 0.0 for r in rs], lb)
        if a is not None:
            hla_vals.append(a)
        pos = [r["cdr3b"] for r in rs if r["label"] == "1"]
        # EN AZ 2 POZITIF sarti: tek pozitifli epitopta leave-one-out tanimsiz
        # (pozitifin kiyaslanacak baska pozitifi yok -> skor 0, negatifler >0 ->
        # AUROC mekanik olarak 0). Dahil edilirse temel cizgi yapay olarak duser.
        if len(pos) >= 2 and len(lb) - sum(lb) >= 2:
            sc = [max((_lev_sim(r["cdr3b"], p) for p in pos if p != r["cdr3b"]), default=0.0)
                  for r in rs]
            a2 = _auroc(sc, lb)
            if a2 is not None:
                sim_vals.append(a2)

    L.append("\nMODELSIZ TEMEL CIZGILER (model bunlari GECMEK zorunda):")
    if hla_vals:
        hv = _st.mean(hla_vals)
        bad = hv > 0.55
        L.append(f"  HLA-kanonik-alel kurali     macro-AUROC = {hv:.4f}"
                 + ("   <- HATA: HLA alani etiketi ele veriyor" if bad else "   (bilgisiz, iyi)"))
        if bad:
            ok = False
    L.append(f"  pozitif/negatif alel kumeleri hic kesismeyen epitop: {nonoverlap}/{n_pairs}"
             + ("   <- HATA" if nonoverlap > n_pairs * 0.05 else ""))
    if sim_vals:
        L.append(f"  dizi-benzerligi (en yakin baglayici) macro-AUROC = {_st.mean(sim_vals):.4f}")
        L.append("    not: bu bir HATA degil — klonal yakinsama gercek biyolojidir. Ama")
        L.append("    modelin GECMESI gereken bir temel cizgidir, geciyor mu raporlanmali.")

    L.append("\nSONUC: " + ("TEMIZ — anotasyon, kaynak, adlandirma ve HLA kisayollari elendi"
                            if ok else "BASARISIZ — set kullanilamaz, yukaridaki HATA satirlarina bak"))
    L.append("=" * 72)
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-k", type=int, default=1,
                    help="pozitif basina negatif (1 = dengeli set, varsayilan)")
    ap.add_argument("--min-edit", type=int, default=1,
                    help="hedef epitopa minimum Levenshtein mesafesi")
    ap.add_argument("--min-pool", type=int, default=3,
                    help="bir kaynakta en az bu kadar epitop olmali")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    rows, stats = build(a.benchmark, a.k, a.min_edit, a.seed, a.min_pool)
    print(f"girdi : {a.benchmark}")
    print(f"cikti : {a.out}  ({len(rows)} satir)\n")
    print("uretim istatistigi:")
    for key in sorted(stats):
        print(f"  {key:34s} {stats[key]:7d}")
    print()
    print(audit(rows))

    fields = ["cdr3b", "epitope", "hla", "label", "source", "v_gene", "j_gene",
              "pair_origin"]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nyazildi: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
