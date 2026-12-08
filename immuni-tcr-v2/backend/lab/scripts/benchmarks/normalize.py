"""Converts foreign sets into the schema that leakage_table.py expects.
The column mapping IS PRINTED TO THE SCREEN (never silent) - tcr_schema.py rule."""
import csv, sys, os

def write(out, rows):
    cols = ["cdr3b", "epitope", "hla", "v_gene", "j_gene", "source", "label"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"  written {out}  n={len(rows)}")

def titan(path, tcrmap, epimap, out):
    seq = {}
    for line in open(tcrmap, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) == 2: seq[p[1]] = p[0]
    epi = {}
    for line in open(epimap, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) == 2: epi[p[1]] = p[0]
    print(f"TITAN mapping: sequence_id->tcr_full ({len(seq)} records), ligand_name->epitope ({len(epi)} records)")
    print("  WARNING: tcr_full is the FULL chain sequence, not the bare CDR3b -> the len() channel reads as 'full chain length'")
    rows, miss_s, miss_e = [], 0, 0
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        s = seq.get(r["sequence_id"]); e = epi.get(r["ligand_name"])
        miss_s += s is None; miss_e += e is None
        rows.append({"cdr3b": s or "", "epitope": e or r["ligand_name"], "label": r["label"]})
    print(f"  unmatched sequence_id={miss_s}  ligand_name={miss_e}")
    write(out, rows)

def panpep(path, out):
    print("PanPep mapping: binding_TCR->cdr3b, peptide->epitope, label->label (NO HLA/V/J column)")
    rows = [{"cdr3b": r["binding_TCR"], "epitope": r["peptide"], "label": r["label"]}
            for r in csv.DictReader(open(path, newline="", encoding="utf-8"))]
    write(out, rows)

if __name__ == "__main__":
    k = sys.argv[1]
    if k == "titan": titan(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif k == "panpep": panpep(sys.argv[2], sys.argv[3])
