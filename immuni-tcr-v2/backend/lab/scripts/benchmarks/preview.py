import csv, collections, sys
for path in sys.argv[1:]:
    with open(path, newline='', encoding='utf-8', errors='replace') as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        rows = list(rd)
    lab = next((c for c in cols if c.lower() in ('label','binder','y','class')), None)
    print(f"{path.split('recon/')[-1]:62s} n={len(rows):>7} columns={cols}")
    if lab:
        c = collections.Counter(r[lab] for r in rows)
        print(f"   label '{lab}': {dict(c)}")
    else:
        print("   NO label column -> |p-n| undefined")
