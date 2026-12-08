#!/usr/bin/env python3
"""Turns an evaluation set into a RECIPE that contains no rows.

Why this way
------------
The sources of the set do not permit row-level redistribution: VDJdb is
CC BY-NC-ND 4.0 (ND = no derivatives may be distributed), MIRA/ImmuneCODE
declares no license, McPAS-TCR declares no license. Details: DATA_LICENSE.md
at the repository root. Decision (2026-12-05, H1-31): publish a RECIPE
instead of rows.

What the recipe contains
------------------------
For each group: row_id (first 16 hex digits of the sha256 of the key), source
name, label, pair_origin and how many copies there are. The CDR3, epitope,
HLA and gene fields are NOT in the recipe -- the user brings those from the
copy of each source they downloaded themselves.

Key = source|cdr3b|epitope (all stripped + uppercased). Over these three
fields 7,826 rows collapse into 7,816 unique keys, and no key carries a label
conflict (measured), which is why the copy count is carried along.

Usage:
    python lab/scripts/release/make_recipe.py <set.csv> <recipe.csv>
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
    print(f"{src}: {len(rows)} rows -> {len(groups)} recipe groups")
    print(f"total copies: {sum(groups.values())} (must equal the row count)")
    per = collections.Counter(k[1] for k in groups)
    for s, c in sorted(per.items()):
        print(f"  {s:10s} {c} groups")
    print(f"written: {out}")
    print("No CDR3/epitope/HLA/gene field in the recipe -- check: headers =", ",".join(FIELDS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
