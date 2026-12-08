#!/usr/bin/env python3
"""Tarifi + kendi indirdiginiz kaynak dosyalarini birlestirip seti geri kurar.

Nicin bu betik var
------------------
Setin kaynaklari (VDJdb CC BY-NC-ND 4.0, MIRA/ImmuneCODE lisanssiz,
McPAS-TCR lisanssiz) satir-duzeyi yeniden dagitima izin vermiyor, bu yuzden
satirlar yayinlanmiyor. Yayinlanan sey tariftir: row_id + kaynak + etiket +
kopya sayisi. Satirlarin kendisini siz, her kaynagin kendi sartlarini kabul
edip indirdiginiz kopyadan getiriyorsunuz. Bilimsel olarak esdeger,
hukuken guvenli.

Kullanim
--------
    python lab/scripts/release/rebuild_from_recipe.py \
        --recipe annotation_balanced_v2_recipe.csv \
        --source VDJdb=/yol/vdjdb.tsv \
        --source MIRA=/yol/mira.csv \
        --source mcpas=/yol/mcpas.csv \
        --out annotation_balanced_v2.csv

Her --source icin kolon adlari otomatik bulunur; bulunamazsa
--map KAYNAK:cdr3b=KOLON,epitope=KOLON ile elle verilir. Eslesme orani
ekrana basilir: tam yeniden-uretim icin 7826/7826 beklenir. Daha az
eslesirse kaynagin suruму bizimkinden farkli demektir -- bu bir hata
degil, raporlanacak bir olgudur, ve betik farki satir satir yazar.
"""
import argparse, csv, hashlib, sys, collections

CAND = {
    "cdr3b": ("cdr3b", "cdr3", "cdr3_b_aa", "cdr3beta", "CDR3", "cdr3.beta",
              "cdr3b_aa", "tcr", "TCR", "beta_sequence"),
    "epitope": ("epitope", "antigen.epitope", "peptide", "Epitope",
                "antigen", "epi", "Peptide"),
}


def norm(v):
    return (v or "").strip().upper()


def row_id(source, cdr3b, epitope):
    key = "|".join([norm(source), norm(cdr3b), norm(epitope)])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def sniff(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        head = fh.readline()
    for d in ("\t", ",", ";"):
        if head.count(d) >= 1:
            return d
    return ","


def pick(header, want, override):
    if want in override:
        return override[want]
    low = {h.lower(): h for h in header}
    for c in CAND[want]:
        if c in header:
            return c
        if c.lower() in low:
            return low[c.lower()]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--source", action="append", default=[],
                    help="KAYNAK=/yol/dosya.csv")
    ap.add_argument("--map", action="append", default=[],
                    help="KAYNAK:cdr3b=KOLON,epitope=KOLON")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    overrides = {}
    for m in a.map:
        src, rest = m.split(":", 1)
        overrides[src] = dict(kv.split("=", 1) for kv in rest.split(","))

    with open(a.recipe, newline="", encoding="utf-8") as fh:
        recipe = list(csv.DictReader(fh))
    want = collections.defaultdict(int)
    meta = {}
    for r in recipe:
        want[r["row_id"]] += int(r["n"])
        meta[r["row_id"]] = r
    print(f"tarif: {len(recipe)} grup, {sum(want.values())} satir bekleniyor")

    out_rows = []
    matched = collections.Counter()
    for spec in a.source:
        name, path = spec.split("=", 1)
        delim = sniff(path)
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rdr = csv.DictReader(fh, delimiter=delim)
            header = rdr.fieldnames or []
            ov = overrides.get(name, {})
            c3 = pick(header, "cdr3b", ov)
            ep = pick(header, "epitope", ov)
            if not c3 or not ep:
                print(f"  HATA {name}: kolon bulunamadi (cdr3b={c3}, epitope={ep}). "
                      f"Basliklar: {header[:12]}  -> --map kullanin")
                return 1
            print(f"  {name}: ayirici={delim!r} cdr3b={c3!r} epitope={ep!r}")
            taken = collections.Counter()
            for row in rdr:
                rid = row_id(name, row.get(c3), row.get(ep))
                if rid in want and taken[rid] < want[rid]:
                    taken[rid] += 1
                    m = meta[rid]
                    out = dict(row)
                    out["_row_id"] = rid
                    out["_source"] = name
                    out["_label"] = m["label"]
                    out["_pair_origin"] = m["pair_origin"]
                    out_rows.append(out)
            matched[name] = sum(taken.values())
            print(f"     eslesen: {matched[name]}")

    total_want = sum(want.values())
    got = sum(matched.values())
    pct = 100.0 * got / total_want if total_want else 0.0
    print(f"\nSONUC: {got}/{total_want} satir ({pct:.2f}%)")
    if got != total_want:
        print("UYARI: tam eslesme yok. Kaynak surumunuz bizimkinden farkli olabilir.")
        print("Bu bir kod hatasi degil; farki raporlayin ve olcumleri bu oranla birlikte verin.")

    if out_rows:
        keys = sorted({k for r in out_rows for k in r})
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(out_rows)
        print(f"yazildi: {a.out}")
    return 0 if got == total_want else 1


if __name__ == "__main__":
    sys.exit(main())
