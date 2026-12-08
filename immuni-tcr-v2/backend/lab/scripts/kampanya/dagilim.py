"""Her set icin epitop-basina pozitif orani dagilimi: sizintinin SINIR KOSULU budur."""
import csv, collections, statistics, sys
print(f"{'set':42s} {'n':>7} {'epitop':>7} {'global':>7} {'oran min':>9} {'oran max':>9} {'IQR':>7} {'tek-sinifli':>11}")
for spec in sys.argv[1:]:
    path, ecol, lcol = spec.split("::")
    pos = collections.Counter(); tot = collections.Counter()
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        for r in csv.DictReader(f):
            y = str(r.get(lcol, "")).strip()
            if y not in ("0", "1"): continue
            e = r.get(ecol, "")
            tot[e] += 1; pos[e] += (y == "1")
    if not tot: print(f"{path.split('/')[-1]:42s}  OLCULEMEDI"); continue
    rates = [pos[e] / tot[e] for e in tot]
    single = sum(1 for r in rates if r in (0.0, 1.0))
    qs = statistics.quantiles(rates, n=4) if len(rates) > 3 else [min(rates), 0, max(rates)]
    g = sum(pos.values()) / sum(tot.values())
    print(f"{path.split('/')[-1][:42]:42s} {sum(tot.values()):>7} {len(tot):>7} {g:>7.4f} {min(rates):>9.4f} {max(rates):>9.4f} {qs[2]-qs[0]:>7.4f} {single:>5}/{len(tot):<5}")
