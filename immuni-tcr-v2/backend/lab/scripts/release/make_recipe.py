#!/usr/bin/env python3
"""Bir degerlendirme setini, satir icermeyen bir TARIFE cevirir.

Nicin boyle
-----------
Setin kaynaklari satir-duzeyi yeniden dagitima izin vermiyor: VDJdb
CC BY-NC-ND 4.0 (ND = turev dagitilamaz), MIRA/ImmuneCODE lisans beyan
etmemis, McPAS-TCR lisans beyan etmemis. Ayrinti: depo kokundeki
DATA_LICENSE.md. Karar (2026-12-05, H1-31): satir yerine TARIF yayinlanir.

Tarif ne icerir
---------------
Her grup icin: row_id (anahtarin sha256'sinin ilk 16 hanesi), kaynak adi,
etiket, pair_origin ve kac kopya oldugu. CDR3, epitop, HLA ve gen alanlari
tarifte YOKTUR -- onlari kullanici kendi indirdigi kaynaktan getirir.

Anahtar = kaynak|cdr3b|epitop (hepsi strip + upper). Bu uc alan uzerinde
7.826 satir 7.816 benzersiz anahtara dusuyor ve hicbir anahtarda etiket
celismesi yok (olculdu), bu yuzden kopya sayisi tasiniyor.

Kullanim:
    python lab/scripts/release/make_recipe.py <set.csv> <tarif.csv>
"""
import csv, hashlib, sys, collections

FIELDS = ("row_id", "source", "label", "pair_origin", "n")


def norm(v: str) -> str:
    return (v or "").strip().upper()


def row_key(r: dict) -> str:
    return "|".join([norm(r["source"]), norm(r["cdr3b"]), norm(r["epitope"])])


def row_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def build(path: str):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    groups = collections.Counter()
    for r in rows:
        groups[(row_id(row_key(r)), r["source"], r["label"], r.get("pair_origin", ""))] += 1
    return rows, groups


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, out = sys.argv[1], sys.argv[2]
    rows, groups = build(src)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for (rid, source, label, origin), n in sorted(groups.items()):
            w.writerow({"row_id": rid, "source": source, "label": label,
                        "pair_origin": origin, "n": n})
    print(f"{src}: {len(rows)} satir -> {len(groups)} tarif grubu")
    print(f"toplam kopya: {sum(groups.values())} (satir sayisina esit olmali)")
    per = collections.Counter(k[1] for k in groups)
    for s, c in sorted(per.items()):
        print(f"  {s:10s} {c} grup")
    print(f"yazildi: {out}")
    print("Tarifte CDR3/epitop/HLA/gen alani YOK -- kontrol: basliklar =", ",".join(FIELDS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
