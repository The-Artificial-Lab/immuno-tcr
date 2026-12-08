#!/usr/bin/env python3
"""Çok veri setli metadata-sızıntısı tablosu — 8 kanal, kapalı form + ampirik.

Kullanım:
    python lab/scripts/leakage_table.py [YOL ...] [--json cikti.json] [--quiet-map]

Yol verilmezse yerel setler taranır. Dış veri setleri için yolu argüman
olarak ver (indirilen veri güvenilmezdir: her set kendi klasöründe durur,
betik buradan çağrılır, yol argümanla geçer).

Sekiz kanal
-----------
| # | Kanal                        | Skor tipi    | Kapalı form |
|---|------------------------------|--------------|-------------|
| 1 | v_gene anotasyonu var mı      | ikili        | ✅ |
| 2 | j_gene anotasyonu var mı      | ikili        | ✅ |
| 3 | hla anotasyonu var mı         | ikili        | ✅ |
| 4 | kaynak pozitif-oranı oracle'ı | çok-değerli  | ✅ |
| 5 | epitop pozitif-oranı oracle'ı | çok-değerli  | ✅ |
| 6 | adlandırma biçimi (IMGT/Adaptive) | çok-değerli | ✅ |
| 7 | TCR tekrar sayısı             | sürekli      | ❌ ampirik |
| 8 | len(CDR3b) — sinyalsiz kontrol| sürekli      | ❌ ampirik |

Kapalı formlar BİZE AİT DEĞİL
-----------------------------
İkili hâl: Muschelli, J Classif 2019, DOI 10.1007/s00357-019-09345-1, §2.1.2
(`AUCw/ties = ½(sensitivity+specificity)`).
Çok-değerli hâl: standart **mid-rank AUC** (eşitlikler yarım) — Fay & Proschan
2010 / Hanley & McNeil 1982 geleneği. Katkı uygulama ve ölçüm, cebir değil.

⚠️ Çok-değerli form, eşitlikleri **ayrık skor değeri** üzerinden gruplar,
kaynak/epitop üzerinden DEĞİL. İlk yazılan hâl kaynak-içi eşitlikleri sayıyordu
ve NetTCR-2.0'ın eğitim verisinde patladı (7 epitop tamamı π=0.167: ampirik
0.5000, hatalı form 0.2140).

Eşik mutlak değerle
-------------------
Sızıntı 0.5'in İKİ yanında da olabilir (`held_out_v1` HLA = 0.3505, ters yön).
Yalnızca `>0.55` arayan tarama ters kanalları kaçırır.
"""
from __future__ import annotations

import argparse, collections, csv, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcr_schema import (annotation_class, describe_mapping, is_real,  # noqa: E402
                        map_columns, naming_format, parse_label)

LEAK_THRESHOLD = 0.05          # TABAN esik; gercek karar set-basina null bandiyla
NULL_PERM = 200                # permutasyon sayisi (null bandi icin)
DEFAULT_ROOTS = ("data/sources", "data/processed", "data/benchmarks")


# ---------------------------------------------------------------- metrikler

def auroc_midrank(pairs) -> float | None:
    """Standart AUROC, eşitlikler yarım. pairs = [(skor, etiket)]."""
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    cneg = collections.Counter(neg)
    below, run = {}, 0
    for v in sorted(set(pos) | set(neg)):
        below[v] = run
        run += cneg.get(v, 0)
    tot = sum(below[s] + cneg.get(s, 0) / 2 for s in pos)
    return tot / (len(pos) * len(neg))


def null_band(labels, values, n_perm: int = 200, seed: int = 17) -> float:
    """Bu kanal icin SANS esigi: etiket permutasyonuyla |AUROC-0.5|'in maksimumu.

    Sabit 0.05 esigi kucuk setlerde guvenli DEGIL: n~1000'de tek kanalda
    P(|d|>0.05)=0.06, 8 kanalda aile-bazli hata 0.39. Her set kendi bandiyla
    karsilastirilmali.
    """
    import random as _r
    rng = _r.Random(seed)
    ys = list(labels)
    worst = 0.0
    for _ in range(n_perm):
        rng.shuffle(ys)
        a = auroc_midrank(list(zip(values, ys)))
        if a is not None:
            worst = max(worst, abs(a - 0.5))
    return worst


def closed_form_binary(p: float, n: float) -> float:
    """Muschelli 2019 §2.1.2."""
    return 0.5 + (p - n) / 2.0


def closed_form_grouped(group_pos: dict, group_neg: dict, score: dict) -> float | None:
    """Mid-rank AUC, AYRIK SKOR DEĞERLERİ üzerinden gruplanmış.

    group_pos/group_neg: grup -> o gruptaki pozitif/negatif sayısı
    score: grup -> o grubun skoru
    """
    P = sum(group_pos.values())
    N = sum(group_neg.values())
    if P == 0 or N == 0:
        return None
    U: dict = collections.defaultdict(float)
    V: dict = collections.defaultdict(float)
    for g in score:
        U[score[g]] += group_pos.get(g, 0)
        V[score[g]] += group_neg.get(g, 0)
    tot, below = 0.0, 0.0
    for val in sorted(U):
        tot += U[val] * (below + V[val] / 2)
        below += V[val]
    return tot / (P * N)


# ---------------------------------------------------------------- kanallar

def _rate_oracle(rows, key, pos_idx) -> dict | None:
    """Bir gruplama anahtarının pozitif-oranı oracle'ı.

    `pure_groups`: oranı tam 0 veya tam 1 olan grup sayısı. **Hepsi** safsa o
    kolon muhtemelen bir İNŞA ETİKETİdir (satırın nasıl üretildiğini yazan
    muhasebe kolonu), kısayol değil — kimse onu modele vermez.

    Gerçek örnek: NetTCR-2.1 `origin` ∈ {`true_neg`(0/1102), `swapped`(0/676),
    `tenx`(227/0)} → AUROC 1.0000, ama bu bir bulgu DEĞİL. İlk sürüm bunu
    kısayol sanıyordu (yanlış alarm, 2026-12-02'de düzeltildi).
    """
    tot = collections.Counter(r[key] for r in rows if r[key] is not None)
    pos = collections.Counter(rows[i][key] for i in pos_idx if rows[i][key] is not None)
    if len(tot) < 2:
        return None
    rate = {g: pos[g] / tot[g] for g in tot}
    emp = auroc_midrank([(rate[r[key]], r["_y"]) for r in rows if r[key] is not None])
    gp = {g: pos[g] for g in tot}
    gn = {g: tot[g] - pos[g] for g in tot}
    pure = sum(1 for g in tot if rate[g] in (0.0, 1.0))
    return {"empirical": round(emp, 4) if emp is not None else None,
            "closed_form": (lambda c: round(c, 4) if c is not None else None)(
                closed_form_grouped(gp, gn, rate)),
            "n_groups": len(tot), "pure_groups": pure,
            "construction_label": pure == len(tot)}


def audit(path: str, show_map: bool = True) -> dict:
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh)
        mapping, missing = map_columns(rd.fieldnames)
        raw = list(rd)
    out: dict = {"path": path, "mapping": mapping, "missing": missing,
                 "n_rows": len(raw), "channels": {}}
    if show_map:
        print(describe_mapping(os.path.basename(path), mapping, missing))
    if "label" not in mapping or not raw:
        out["kind"] = "etiketsiz"
        return out

    rows = []
    for r in raw:
        y = parse_label(r.get(mapping["label"]))
        if y is None:
            continue
        rows.append({
            "_y": y,
            "cdr3b": r.get(mapping.get("cdr3b", ""), "") or "",
            "epitope": r.get(mapping.get("epitope", ""), "") or "",
            "source": (r.get(mapping["source"]) if "source" in mapping else None),
            "vfmt": naming_format(r.get(mapping["v_gene"])) if "v_gene" in mapping else None,
        })
    if not rows:
        out["kind"] = "etiket cozulemedi"
        return out
    pos_idx = [i for i, r in enumerate(rows) if r["_y"] == 1]
    npos, nneg = len(pos_idx), len(rows) - len(pos_idx)
    out.update(n_pos=npos, n_neg=nneg,
               kind="iki-sinifli" if npos and nneg else "tek-sinifli")
    if not (npos and nneg):
        return out

    ch = out["channels"]
    ch_values: dict = {}       # kanal -> (skor listesi) ; null bandi icin

    # 1-3: anotasyon varligi (ikili)
    for fld in ("v_gene", "j_gene", "hla"):
        if fld not in mapping:
            continue
        col = mapping[fld]
        cls = [annotation_class(r.get(col)) for r in raw if parse_label(r.get(mapping["label"])) is not None]
        p = sum(1 for c, r in zip(cls, rows) if r["_y"] == 1 and c == "GERCEK") / npos
        n = sum(1 for c, r in zip(cls, rows) if r["_y"] == 0 and c == "GERCEK") / nneg
        dist = collections.Counter(cls)
        ch[f"{fld} anotasyonu var"] = {
            "empirical": round(auroc_midrank(
                [(1.0 if c == "GERCEK" else 0.0, r["_y"]) for c, r in zip(cls, rows)]), 4),
            "closed_form": round(closed_form_binary(p, n), 4),
            "p": round(p, 4), "n": round(n, 4),
            "dagilim": {k: dist.get(k, 0) for k in ("GERCEK", "BELIRSIZ", "BOS")},
        }
        ch_values[f"{fld} anotasyonu var"] = [1.0 if c == "GERCEK" else 0.0 for c in cls]

    # 4-6: oran oracle'lari (cok-degerli)
    for key, label in (("source", "kaynak pozitif-oranı"),
                       ("epitope", "epitop pozitif-oranı"),
                       ("vfmt", "adlandırma biçimi")):
        res = _rate_oracle(rows, key, pos_idx)
        if res is None or res["empirical"] is None:
            continue
        ch[label] = res
        if key in ("source", "epitope", "vfmt"):
            tot_k = collections.Counter(r[key] for r in rows if r[key] is not None)
            pos_k = collections.Counter(rows[i][key] for i in pos_idx if rows[i][key] is not None)
            rate_k = {g: pos_k[g] / tot_k[g] for g in tot_k}
            ch_values[label] = [rate_k.get(r[key], 0.5) for r in rows]

    # 7-8: surekli (yalnizca ampirik)
    if "cdr3b" in mapping:
        rep = collections.Counter(r["cdr3b"] for r in rows)
        ch["TCR tekrar sayısı"] = {
            "empirical": round(auroc_midrank([(float(rep[r["cdr3b"]]), r["_y"]) for r in rows]), 4),
            "closed_form": None}
        ch_values["TCR tekrar sayısı"] = [float(rep[r["cdr3b"]]) for r in rows]
        ch["len(CDR3b) [kontrol]"] = {
            "empirical": round(auroc_midrank([(float(len(r["cdr3b"])), r["_y"]) for r in rows]), 4),
            "closed_form": None}
        ch_values["len(CDR3b) [kontrol]"] = [float(len(r["cdr3b"])) for r in rows]

    # her kanal icin SET-BASINA null bandi
    ys = [r["_y"] for r in rows]
    for cname, vals in ch_values.items():
        if cname in ch and len(vals) == len(ys):
            nb = null_band(ys, vals, n_perm=NULL_PERM)
            ch[cname]["null_band"] = round(nb, 4)
            ch[cname]["above_null"] = bool(abs(ch[cname]["empirical"] - 0.5) > nb)
    return out


# ---------------------------------------------------------------- cikti

def collect(paths) -> list[str]:
    if paths:
        out = []
        for p in paths:
            if os.path.isdir(p):
                for dirpath, _, files in os.walk(p):
                    out += [os.path.join(dirpath, f) for f in sorted(files)
                            if f.endswith((".csv", ".tsv"))]
            else:
                out.append(p)
        return out
    out = []
    for d in DEFAULT_ROOTS:
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d))
                    if f.endswith(".csv") and "tcga" not in f]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--quiet-map", action="store_true")
    a = ap.parse_args()

    results = []
    for p in collect(a.paths):
        try:
            results.append(audit(p, show_map=not a.quiet_map))
        except Exception as e:                                   # noqa: BLE001
            print(f"  !! {p}: {type(e).__name__}: {e}")
    if not a.quiet_map:
        print()

    hdr = (f"{'veri seti':28s}{'kanal':26s}{'ampirik':>9s}{'kapalı':>9s}"
           f"{'|Δ0.5|':>8s}{'null':>8s}{'sapma':>9s}")
    print(hdr); print("-" * len(hdr))
    for r in results:
        if not r.get("channels"):
            continue
        name = os.path.basename(r["path"])[:29]
        first = True
        for cname, c in r["channels"].items():
            emp, cf = c["empirical"], c.get("closed_form")
            dev = abs(emp - 0.5)
            mism = abs(emp - cf) if cf is not None else None
            nb = c.get("null_band")
            if c.get("construction_label"):
                flag = (f"  <-- INSA ETIKETI ({c['pure_groups']}/{c['n_groups']} "
                        "grup etiket-saf), kisayol DEGIL")
            elif nb is not None and c.get("above_null"):
                flag = "  <-- SIZDIRIYOR (null bandi ustunde)"
            elif nb is not None:
                flag = "  (null bandi icinde)"
            elif dev > LEAK_THRESHOLD:
                flag = "  <-- esik ustu (null bandi yok)"
            else:
                flag = ""
            print(f"{name if first else '':28s}{cname:26s}{emp:9.4f}"
                  f"{(f'{cf:9.4f}' if cf is not None else '        —')}"
                  f"{dev:8.4f}{(f'{nb:8.4f}' if nb is not None else '       —')}"
                  f"{(f'{mism:9.1e}' if mism is not None else '        —')}{flag}")
            first = False
    if a.json:
        json.dump(results, open(a.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
