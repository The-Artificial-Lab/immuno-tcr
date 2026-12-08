"""Bu belge hangi soruya cevap veriyor: iki skorlama koşusu arasındaki fark,
istatistiksel olarak sıfırdan ayırt edilebilir mi?

NEDEN AYRI BİR ARAÇ
    İki macro-AUROC'u çıkarıp "fark +0.007" demek yetmez; o fark gürültüden
    ayırt edilemiyorsa iddia yok demektir. Bu script eşleştirilmiş (aynı
    epitop, aynı satırlar) karşılaştırma yapar ve üç şeyi birlikte basar:
      · epitop-başına eşleştirilmiş fark ve ortalaması
      · bootstrap %95 güven aralığı (epitoplar yeniden örneklenerek)
      · permütasyon p-değeri (iki koşunun etiketi epitop başına rastgele
        değiştirilerek — eşleştirilmiş işaret testi)
    Ayrıca her koşu için TEK BAŞINA bir etiket-permütasyon null bandı verir:
    "bu macro-AUROC şanstan ayırt edilebiliyor mu".

KURAL
    Her sayı kendisini üreten tanımla birlikte basılır. macro-AUROC tanımı
    `tcr_metrics.py`'den adıyla gelir (SPEC_REPORTED / SPEC_STRICT).

Kullanım:
    python3 lab/scripts/compare_runs.py \
        --a "v4=lab/results/.../v4__annot_balanced_v2.csv" \
        --b "v4_nogene=lab/results/.../v4_nogene__annot_balanced_v2.csv" \
        --baseline-csv data/benchmarks/annotation_balanced_v2.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import random
import statistics
import sys

from tcr_metrics import (SPEC_REPORTED, SPEC_STRICT, auroc, load_rowlevel,
                         macro_auroc)


def per_epitope(groups: dict, min_pos: int, min_neg: int) -> dict[str, float]:
    out = {}
    for ep, rows in groups.items():
        lb = [y for _s, y in rows]
        p, n = sum(lb), len(lb) - sum(lb)
        if p < min_pos or n < min_neg or p == 0 or n == 0:
            continue
        a = auroc([s for s, _y in rows], lb)
        if a is not None:
            out[ep] = a
    return out


def null_band(groups: dict, spec: dict, n_perm: int, seed: int) -> tuple[float, float, float]:
    """Etiketleri epitop içinde karıştırarak null macro-AUROC dağılımı."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n_perm):
        shuffled = {}
        for ep, rows in groups.items():
            lb = [y for _s, y in rows]
            rng.shuffle(lb)
            shuffled[ep] = [(s, y) for (s, _o), y in zip(rows, lb)]
        m = macro_auroc(shuffled, **spec)
        if m.value is not None:
            vals.append(m.value)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return statistics.mean(vals), lo, hi


def paired(a: dict[str, float], b: dict[str, float], n_boot: int,
           n_perm: int, seed: int) -> dict:
    shared = sorted(set(a) & set(b))
    d = [a[e] - b[e] for e in shared]
    if len(d) < 4:
        return {"n": len(d)}
    rng = random.Random(seed)
    obs = statistics.mean(d)
    boots = []
    for _ in range(n_boot):
        s = [d[rng.randrange(len(d))] for _ in range(len(d))]
        boots.append(statistics.mean(s))
    boots.sort()
    # esleştirilmiş isaret-permutasyonu: her epitopta farkin isaretini cevir
    cnt = 0
    for _ in range(n_perm):
        s = statistics.mean([x if rng.random() < 0.5 else -x for x in d])
        if abs(s) >= abs(obs):
            cnt += 1
    return {
        "n": len(d), "mean": obs,
        "ci_lo": boots[int(0.025 * n_boot)], "ci_hi": boots[int(0.975 * n_boot)],
        "p": (cnt + 1) / (n_perm + 1),
        "kazandi": sum(1 for x in d if x > 0), "kaybetti": sum(1 for x in d if x < 0),
        "en_buyuk": sorted(zip(d, shared), reverse=True)[:5],
        "en_kucuk": sorted(zip(d, shared))[:5],
    }


def baselines(path: str, spec: dict) -> dict[str, float]:
    """Modelsiz temel cizgiler — modelin GECMESI gereken bar."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    byep = collections.defaultdict(list)
    for r in rows:
        byep[r["epitope"]].append(r)
    canon = {e: collections.Counter(r["hla"] for r in rs if r["label"] == "1").most_common(1)[0][0]
             for e, rs in byep.items() if any(r["label"] == "1" for r in rs)}

    def lev(x: str, y: str) -> int:
        if x == y:
            return 0
        if len(x) < len(y):
            x, y = y, x
        prev = list(range(len(y) + 1))
        for i, cx in enumerate(x, 1):
            cur = [i]
            for j, cy in enumerate(y, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cx != cy)))
            prev = cur
        return prev[-1]

    out = {}
    for name, fn in (
        ("HLA-kanonik-alel kurali",
         lambda r, e: 1.0 if r["hla"] == canon.get(e) else 0.0),
        ("len(CDR3b) (sinyalsiz kontrol)",
         lambda r, e: float(len(r["cdr3b"]))),
    ):
        g = {e: [(fn(r, e), int(r["label"])) for r in rs] for e, rs in byep.items()}
        m = macro_auroc(g, **spec)
        out[name] = m.value
    # dizi-benzerligi (leave-one-out en yakin baglayici)
    #
    # DIKKAT — bu temel cizgi EN AZ 2 POZITIF ister. Tek pozitifli bir epitopta
    # leave-one-out TANIMSIZDIR: pozitifin kiyaslanacak baska pozitifi yoktur
    # (skor 0.0'a duser) ama negatifler o tek pozitife kiyaslanip >0 alir, yani
    # AUROC mekanik olarak 0.0 cikar. v2 setinde 95 epitobun 35'i (%37) tek
    # pozitifli; bu epitoplar dahil edilirse temel cizgi 0.59'dan 0.35'e duser
    # ve "negatifler baglayicilara daha cok benziyor" gibi YANLIS okunur.
    # Bu hata bir kez hem bu araca hem GPU oturumuna girdi (0.350 bildirildi).
    g = {}
    skipped_1pos = 0
    for e, rs in byep.items():
        pos = [r["cdr3b"] for r in rs if r["label"] == "1"]
        if len(pos) < 2:
            skipped_1pos += 1
            continue
        g[e] = [(max((1 - lev(r["cdr3b"], p) / max(len(r["cdr3b"]), len(p))
                      for p in pos if p != r["cdr3b"]), default=0.0),
                 int(r["label"])) for r in rs]
    m = macro_auroc(g, **spec)
    out[f"dizi-benzerligi (>=2 poz; {skipped_1pos} tek-pozitifli epitop atlandi, n={m.n_epitopes})"] = m.value
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, metavar="ETIKET=YOL")
    ap.add_argument("--b", required=True, metavar="ETIKET=YOL")
    ap.add_argument("--baseline-csv", default=None,
                    help="modelsiz temel cizgiler icin benchmark CSV'si")
    ap.add_argument("--spec", default="reported", choices=("reported", "strict"))
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    spec = SPEC_REPORTED if a.spec == "reported" else SPEC_STRICT
    spec_name = "SPEC_REPORTED" if a.spec == "reported" else "SPEC_STRICT"
    (la, pa), (lb, pb) = (x.split("=", 1) for x in (a.a, a.b))

    ga, _, _ = load_rowlevel(pa)
    gb, _, _ = load_rowlevel(pb)
    ma, mb = macro_auroc(ga, **spec), macro_auroc(gb, **spec)

    print("=" * 74)
    print(f"KARSILASTIRMA  ({spec_name}: {ma.spec})")
    print("=" * 74)
    print(f"{la:22s} macro-AUROC = {ma.value:.4f}  (n={ma.n_epitopes})")
    print(f"{lb:22s} macro-AUROC = {mb.value:.4f}  (n={mb.n_epitopes})")

    print(f"\nNULL BANDI ({a.n_perm} etiket permutasyonu, epitop icinde):")
    above_null: dict[str, bool] = {}
    for lbl, g in ((la, ga), (lb, gb)):
        mu, lo, hi = null_band(g, spec, a.n_perm, a.seed)
        m = macro_auroc(g, **spec).value
        above_null[lbl] = m > hi
        verdict = "SANSTAN AYIRT EDILEBILIR" if m > hi else "NULL BANDININ ICINDE — sinyal yok"
        print(f"  {lbl:20s} null ort={mu:.4f}  %95 band=[{lo:.4f}, {hi:.4f}]  "
              f"gozlenen={m:.4f}  -> {verdict}")
    # Olcum gucu uyarisi: band genis ise "sinyal yok" = "bu setin cozunurlugunde
    # gorulemiyor", "kesin sifir" DEGIL.
    _, _lo, _hi = null_band(ga, spec, max(100, a.n_perm // 5), a.seed + 1)
    band_w = _hi - _lo
    if band_w > 0.06:
        print(f"\n  OLCUM GUCU UYARISI: null bandi {band_w:.3f} genisliginde. Bu set")
        print(f"  {band_w/2:.3f}'ten kucuk gercek bir etkiyi GOREMEZ. 'Sinyal yok' burada")
        print("  'bu setin cozunurluguyle sanstan ayirt edilemiyor' demektir, 'kesin")
        print("  sifir' demek DEGILDIR. Band genisliginin baslica sebebi epitop basina")
        print("  az pozitif olmasidir — epitop basina >=5 pozitif hedefleyin.")

    pe_a = per_epitope(ga, spec["min_pos"], spec["min_neg"])
    pe_b = per_epitope(gb, spec["min_pos"], spec["min_neg"])
    r = paired(pe_a, pe_b, a.n_boot, a.n_perm, a.seed)
    print(f"\nESLESTIRILMIS FARK ({la} − {lb}), epitop basina:")
    if r["n"] < 4:
        print(f"  yeterli ortak epitop yok (n={r['n']})")
    else:
        sig = "SIFIRDAN AYIRT EDILEMIYOR" if r["ci_lo"] <= 0 <= r["ci_hi"] else "ANLAMLI"
        print(f"  n={r['n']} epitop   ortalama fark = {r['mean']:+.4f}")
        print(f"  bootstrap %95 GA = [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]   -> {sig}")
        print(f"  permutasyon p = {r['p']:.3f}   ({la} {r['kazandi']} epitopta "
              f"onde, {r['kaybetti']} epitopta geride)")
        print(f"  en buyuk 5 fark:")
        for d, e in r["en_buyuk"]:
            print(f"     {e:16s} {d:+.4f}")
        print(f"  en kucuk 5 fark:")
        for d, e in r["en_kucuk"]:
            print(f"     {e:16s} {d:+.4f}")

    if a.baseline_csv:
        print(f"\nMODELSIZ TEMEL CIZGILER ({a.baseline_csv}):")
        bl = baselines(a.baseline_csv, spec)
        for name, v in sorted(bl.items(), key=lambda kv: -(kv[1] or 0)):
            print(f"  {name:38s} {v:.4f}")
        bar = next((v for k, v in bl.items() if k.startswith("dizi-benzerligi")), None)
        if bar is not None:
            print(f"\n  MODELIN GECMESI GEREKEN BAR = {bar:.4f} (dizi-benzerligi)")
            for lbl, m in ((la, ma.value), (lb, mb.value)):
                # Null bandinin ICINDE kalan bir sayinin baska bir sayiyi
                # "gecmesi" HICBIR SEY ifade etmez. Bu satir bir kez yanlis
                # basildi (v4 0.5457 vs bar 0.5417 -> "GECTI" dedi, oysa 0.5457
                # null bandinin [.., 0.5478] icindeydi). Artik once sansla
                # kiyaslanir, ancak oradan gecerse bar'la kiyaslanir.
                if not above_null.get(lbl, False):
                    print(f"    {lbl:20s} {m:.4f}  -> KARSILASTIRILAMAZ "
                          "(sayi null bandinin icinde; sansla ayirt edilemeyen bir "
                          "deger bar'i 'gecemez')")
                else:
                    print(f"    {lbl:20s} {m:.4f}  -> "
                          f"{'GECTI' if m > bar else 'GECEMEDI'}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
