"""Bu belge hangi soruya cevap veriyor: bir TCR-epitop benchmark'ında model
olmadan ulaşılabilen metadata kısayolları var mı, ve bir model bileşeninin
kazancı o kısayolu mu sömürüyor yoksa gerçek sinyal mi?

İKİ TESTLİ TANISAL PROTOKOL
===========================

TEST 1 — Trivial baseline denetimi
    Benchmark'ı, hiçbir model kullanmadan, yalnızca metadata'dan türetilen
    skorlarla değerlendir: anotasyon var/yok bayrakları, dizi uzunluğu,
    kaynak veritabanının pozitif oranı (bir oracle).
    Kabul kriteri: eğitilmiş model HER trivial baseline'ı geçmelidir.
    Geçemiyorsa benchmark o modeli değerlendirmek için uygun değildir.

TEST 2 — Kısayol-atfetme (falsifikasyon) testi
    Epitop başına "kısayol-uygunluğu" tanımla: pozitiflerin ve negatiflerin
    anotasyon-tamlık oranları arasındaki mutlak fark. Fark büyükse o epitopta
    "anotasyonu var mı" sorusu etiketi ele verir, yani kısayol kullanılabilir.
    Sonra bu uygunluğu, iki model arasındaki epitop-başına AUROC farkıyla
    korele et.
        r > 0  →  bileşenin kazancı kısayolla birlikte artıyor: SÖMÜRÜ ŞÜPHESİ
        r <= 0 →  kazanç kısayolun yokluğunda yoğunlaşıyor: KISAYOLDAN BAĞIMSIZ

    Kısayol hipotezi r > 0 öngörür. Ölçülen r negatifse hipotez reddedilir.

NEDEN BU PROTOKOL
    Alan, benchmark'ların bozuk olduğunu biliyor (Lu 2025 Nature Methods;
    IMMREP23 retrospektifi 2024 — peptidi yok sayan bir TCR-sayım baseline'ı
    AUC_0.1 > 0.7 almış). Ama "benchmark bozuk olduğuna göre BENİM bileşenimin
    kazancı gerçek mi" sorusunun yapıcı bir cevabı yok. Test 2 o cevap.

SINIRLAMA — açıkça
    Test 2 yalnızca TEK bir kısayol kanalını ölçer: anotasyon eksikliği
    (missingness). Epitop frekansı, TCR tekrar sayısı, near-duplicate'ler gibi
    bilinen diğer kanallar bu testin kapsamında DEĞİLDİR. Negatif bir r,
    "hiçbir kısayol yok" demez; "ölçülen kısayol bu kazancı açıklamıyor" der.

KURAL: her sayı, kendisini üreten tanımla birlikte basılır.

Kullanım:
    python3 shortcut_audit.py --benchmark data/benchmarks/held_out_v1.csv \\
        --model  lab/results/.../categorical_negs_v4_refrozen__held_out_v1.csv \\
        --baseline lab/results/.../combo1__held_out_v1.csv \\
        --compare lab/results/.../categorical_only_v4b__held_out_v1.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import statistics
import sys

from tcr_metrics import (SPEC_REPORTED, SPEC_STRICT, auroc, macro_auroc,
                         pearson, load_rowlevel)

ANNOT_MISSING = {"UNKNOWN", "", "NA", "nan", "None"}


# --- Benchmark yükleme ---------------------------------------------------------

def load_benchmark(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def group_by_epitope(rows: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        g[r["epitope"]].append(r)
    return dict(g)


# --- TEST 1: trivial baseline'lar ---------------------------------------------

def trivial_scorers(rows: list[dict]) -> list[tuple[str, str, callable]]:
    """(ad, tanım, skorlayıcı). Hiçbiri modele dokunmaz."""
    pos = collections.Counter()
    tot = collections.Counter()
    for r in rows:
        tot[r["source"]] += 1
        if r["label"] == "1":
            pos[r["source"]] += 1
    src_rate = {s: pos[s] / tot[s] for s in tot}

    out = []
    for col in ("v_gene", "j_gene", "hla"):
        if col in rows[0]:
            out.append((
                f"[{col} anotasyonu YOK]",
                f"skor = 1 if {col} in {{UNKNOWN,...}} else 0  (tek bit)",
                lambda r, c=col: 1.0 if r.get(c, "") in ANNOT_MISSING else 0.0,
            ))
    out.append(("len(CDR3b)", "skor = len(cdr3b)  (dizi uzunlugu, sinyalsiz kontrol)",
                lambda r: float(len(r["cdr3b"]))))
    out.append(("kaynak pozitif-orani (ORACLE)",
                "skor = o kaynagin benchmark'taki pozitif orani  (saf metadata)",
                lambda r, m=src_rate: m[r["source"]]))
    return out


def run_test1(bench_rows: list[dict], model_paths: dict[str, str], specs: dict) -> None:
    grp = group_by_epitope(bench_rows)
    print("=" * 78)
    print("TEST 1 — TRIVIAL BASELINE DENETIMI")
    print("=" * 78)
    print("Kabul kriteri: egitilmis model HER trivial baseline'i gecmeli.\n")

    rows_out: list[tuple[str, dict, str]] = []
    for name, defn, fn in trivial_scorers(bench_rows):
        vals = {}
        for sname, spec in specs.items():
            g = {ep: [(fn(r), int(r["label"])) for r in rs] for ep, rs in grp.items()}
            vals[sname] = macro_auroc(g, **spec)
        rows_out.append((name, vals, defn))

    for label, path in model_paths.items():
        g, _s, _l = load_rowlevel(path)
        vals = {sn: macro_auroc(g, **sp) for sn, sp in specs.items()}
        rows_out.append((f"MODEL: {label}", vals, path))

    w = max(len(n) for n, _v, _d in rows_out) + 2
    hdr = "".join(f"{sn:>14s}" for sn in specs)
    print(f"{'skorlayici':{w}s}{hdr}")
    print("-" * (w + 14 * len(specs)))
    for name, vals, _d in rows_out:
        cells = "".join(
            f"{(f'{vals[sn].value:.4f}' if vals[sn].value is not None else '-'):>8s}"
            f"{'/' + str(vals[sn].n_epitopes):>6s}" for sn in specs)
        print(f"{name:{w}s}{cells}")
    print(f"\n  (hucre bicimi: macro-AUROC / n_epitop)")
    for sn, sp in specs.items():
        r = macro_auroc({"x": [(0.0, 0), (1.0, 1)]}, **sp)
        print(f"  {sn:14s} tanim: {r.spec}")
    print("\n  tanimlar:")
    for name, _v, defn in rows_out:
        if not name.startswith("MODEL:"):
            print(f"    {name:34s} {defn}")

    # Kabul kriteri degerlendirmesi
    print("\n  SONUC:")
    models = [(n, v) for n, v, _d in rows_out if n.startswith("MODEL:")]
    trivs = [(n, v) for n, v, _d in rows_out if not n.startswith("MODEL:")]
    for sn in specs:
        for mn, mv in models:
            if mv[sn].value is None:
                continue
            beaten = [tn for tn, tv in trivs
                      if tv[sn].value is not None and tv[sn].value >= mv[sn].value]
            verdict = "GECTI" if not beaten else "GECEMEDI: " + ", ".join(beaten)
            print(f"    [{sn}] {mn} -> {verdict}")


# --- TEST 2: kısayol-atfetme ---------------------------------------------------

def shortcut_availability(rows: list[dict], annot_col: str = "v_gene") -> float | None:
    """Epitop başına kısayol-uygunluğu:
        | (anotasyonlu pozitif orani) - (anotasyonlu negatif orani) |
    0.0 = kisayol kullanilamaz (iki sinif da ayni anotasyon durumunda)
    1.0 = kisayol etiketi tam ele verir
    """
    pos = [r for r in rows if r["label"] == "1"]
    neg = [r for r in rows if r["label"] == "0"]
    if not pos or not neg or annot_col not in rows[0]:
        return None
    fp = sum(1 for r in pos if r.get(annot_col, "") not in ANNOT_MISSING) / len(pos)
    fn = sum(1 for r in neg if r.get(annot_col, "") not in ANNOT_MISSING) / len(neg)
    return abs(fp - fn)


def run_test2(bench_rows: list[dict], path_a: str, path_b: str,
              label_a: str, label_b: str, specs: dict,
              annot_col: str = "v_gene") -> None:
    grp = group_by_epitope(bench_rows)
    ga, _, _ = load_rowlevel(path_a)
    gb, _, _ = load_rowlevel(path_b)
    print("\n" + "=" * 78)
    print(f"TEST 2 — KISAYOL-ATFETME: {label_a} vs {label_b}")
    print("=" * 78)
    print(f"kisayol kanali   : '{annot_col}' anotasyon eksikligi")
    print(f"uygunluk tanimi  : |anotasyonlu_poz_orani - anotasyonlu_neg_orani|")
    print(f"kazanc tanimi    : AUROC({label_a}) - AUROC({label_b}), epitop basina")
    print(f"hipotez          : kisayol somuruluyorsa r > 0 beklenir\n")

    for sname, spec in specs.items():
        pts: list[tuple[float, float, str, int, int]] = []
        for ep, rs in grp.items():
            labels = [1 if r["label"] == "1" else 0 for r in rs]
            n_pos, n_neg = sum(labels), len(labels) - sum(labels)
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
        if len(pts) < 4:
            print(f"[{sname}] yeterli epitop yok (n={len(pts)})")
            continue
        r = pearson([p[0] for p in pts], [p[1] for p in pts])
        pts.sort(key=lambda t: t[0])
        h = len(pts) // 2
        lo = statistics.mean([p[1] for p in pts[:h]])
        hi = statistics.mean([p[1] for p in pts[-h:]])
        verdict = ("KISAYOLDAN BAGIMSIZ (hipotez reddedildi)" if r is not None and r <= 0
                   else "SOMURU SUPHESI (hipotez reddedilemedi)")
        print(f"[{sname}]  n={len(pts)} epitop")
        print(f"  r(kisayol-uygunlugu, kazanc) = {r:+.3f}   -> {verdict}")
        print(f"  kisayol YOK yarisi  (uygunluk <= {pts[h-1][0]:.2f}): ortalama kazanc {lo:+.4f}")
        print(f"  kisayol VAR yarisi  (uygunluk >= {pts[-h][0]:.2f}): ortalama kazanc {hi:+.4f}")
        top = sorted(pts, key=lambda t: -t[1])[:5]
        print(f"  en buyuk 5 kazanc (epitop, kazanc, uygunluk, poz/neg):")
        for av, d, ep, np_, nn in top:
            print(f"     {ep:14s} {d:+.3f}  uygunluk={av:.2f}  {np_}/{nn}")
        print()


# --- Benchmark yapı denetimi ---------------------------------------------------

def run_structure(bench_rows: list[dict]) -> None:
    print("=" * 78)
    print("BENCHMARK YAPI DENETIMI")
    print("=" * 78)
    pos = collections.Counter(); tot = collections.Counter(); ann = collections.Counter()
    has_gene = "v_gene" in bench_rows[0]
    for r in bench_rows:
        s = r["source"]; tot[s] += 1
        if r["label"] == "1":
            pos[s] += 1
        if has_gene and r.get("v_gene", "") not in ANNOT_MISSING:
            ann[s] += 1
    print(f"{'kaynak':20s}{'pozitif':>9s}{'negatif':>9s}{'pos_orani':>11s}"
          f"{'anot_tam':>10s}")
    print("-" * 59)
    single = []
    for s in sorted(tot):
        p, n = pos[s], tot[s] - pos[s]
        if n == 0 or p == 0:
            single.append(s)
        print(f"{s:20s}{p:9d}{n:9d}{p/tot[s]:11.3f}"
              f"{(ann[s]/tot[s] if has_gene else float('nan')):10.3f}")
    print(f"\n  {len(single)}/{len(tot)} kaynak TEK SINIFLI: {', '.join(single)}")
    print("  -> kaynak kimligi etiketle koreleyse, kaynak izi tasiyan her ozellik")
    print("     etiket hakkinda bilgi tasir. Test 1 bunu olcer.")
    if has_gene:
        # UC YOLLU kirilim. Bu ayrim kritik: bu projede 'bos dize' ile 'UNKNOWN'
        # ayni sayildiginda Test 2'nin isareti TERS DONDU (r=-0.655 -> r=+0.764).
        # Bos dize anotasyon YOKLUGUDUR; ayri bir kategori olarak basilir.
        def cat(v: str) -> str:
            if v == "":
                return "BOS"
            return "UNKNOWN" if v == "UNKNOWN" else "GERCEK_GEN"
        c = collections.Counter((cat(r.get("v_gene", "")), r["label"]) for r in bench_rows)
        print(f"\n  v_gene anotasyon durumu (UC YOLLU — bos dize ayri kategori):")
        print(f"    {'durum':12s}{'pozitif':>9s}{'negatif':>9s}{'pos_orani':>11s}")
        for k in ("GERCEK_GEN", "UNKNOWN", "BOS"):
            p, n = c[(k, "1")], c[(k, "0")]
            if p + n:
                flag = ""
                if p and not n:
                    flag = "   <- SADECE POZITIF: anotasyon varligi etiketi ele veriyor"
                elif n and not p:
                    flag = "   <- SADECE NEGATIF"
                print(f"    {k:12s}{p:9d}{n:9d}{p/(p+n):11.3f}{flag}")
        if c[("GERCEK_GEN", "0")] == 0 and c[("GERCEK_GEN", "1")] > 0:
            print("\n    UYARI: gercek gen anotasyonu tasiyan HICBIR negatif satir yok.")
            print("    Bu benchmark uzerinde V/J geninin gercek baglanma sinyali")
            print("    OLCULEMEZ — anotasyon-tam bir alt kume kurulamaz.")
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True,
                    help="etiket + metadata iceren benchmark CSV (v_gene/hla/source)")
    ap.add_argument("--model", action="append", default=[], metavar="ETIKET=YOL",
                    help="Test 1'e girecek egitilmis model tahminleri")
    ap.add_argument("--compare", nargs=2, action="append", default=[],
                    metavar=("ETIKET_A=YOL", "ETIKET_B=YOL"),
                    help="Test 2: A ve B arasindaki kazanci kisayola karsi atfet")
    ap.add_argument("--annot-col", default="v_gene",
                    help="kisayol kanali olarak kullanilacak anotasyon kolonu")
    ap.add_argument("--spec", default="both", choices=("reported", "strict", "both"),
                    help="macro-AUROC tanimi (bkz. tcr_metrics.py)")
    a = ap.parse_args(argv)

    specs = {}
    if a.spec in ("reported", "both"):
        specs[">=1poz"] = SPEC_REPORTED
    if a.spec in ("strict", "both"):
        specs[">=5poz"] = SPEC_STRICT

    bench = load_benchmark(a.benchmark)
    print(f"benchmark: {a.benchmark}  ({len(bench)} satir)\n")
    run_structure(bench)

    def split(kv: str) -> tuple[str, str]:
        if "=" not in kv:
            raise SystemExit(f"--model/--compare bicimi 'ETIKET=YOL' olmali: {kv}")
        k, v = kv.split("=", 1)
        return k, v

    models = dict(split(m) for m in a.model)
    if models:
        run_test1(bench, models, specs)
    for pair in a.compare:
        (la, pa), (lb, pb) = split(pair[0]), split(pair[1])
        run_test2(bench, pa, pb, la, lb, specs, a.annot_col)

    print("=" * 78)
    print("SINIRLAMA: Test 2 yalnizca anotasyon-eksikligi kanalini olcer.")
    print("Epitop frekansi, TCR tekrar sayisi ve near-duplicate kanallari kapsam")
    print("DISINDADIR. Negatif r 'hicbir kisayol yok' demez; 'olculen kisayol bu")
    print("kazanci aciklamiyor' der.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
