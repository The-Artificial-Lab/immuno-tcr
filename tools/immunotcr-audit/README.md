# immunotcr-audit

CPU-only audit of a TCR-epitope benchmark file. It asks whether the label can be read from something
other than the receptor-epitope pair, and each check reports one number next to the null band that chance
produces on that same file. No model, GPU or prediction file is needed; the package depends on the
standard library only.

    pip install ./tools/immunotcr-audit
    immunotcr-audit data.csv --label-col label --epitope-col epitope --cdr3-col cdr3b \
        --v-col v_gene --j-col j_gene --hla-col hla --source-col source --origin-col pair_origin \
        [--headline-auroc 0.74] [--json out.json]

| Check | What it measures | Passes when |
|---|---|---|
| D1 | annotation presence (V, J, HLA filled in) against the label | AUROC inside the null band and class fill rates differ by < 0.02 |
| D2 | AUROC of a receptor-free per-epitope-rate baseline (cross-fold); with `--headline-auroc`, the gap to a model | gap exceeds both 0.05 and the band |
| D3a | cross-fold separability by V (and V+J); a capacity measure, not decisive alone | inside the band |
| D3b | pair origin against label | inside the band |
| D4 | source against label | inside the band and no source at positive rate 0 or 1 |
| D5 | IQR of the per-epitope positive rate; not decisive alone | IQR = 0 |
| D6 | AUROC of len(CDR3b), a channel, not a signal-free control | inside the band |
| D8 | gene-name prefix (IMGT `TRBV` vs Adaptive `TCRBV`) as a source proxy | inside the band |

D7 (masking delta between published weights) needs a trained model and is not part of this package.
Rows whose label is not exactly `0` or `1` are skipped. Run the tests with `pip install ./tools/immunotcr-audit[test]` and `pytest tools/immunotcr-audit`.
Method and definitions: the accompanying paper; the null band is the largest |AUROC - 0.5| over 200 label permutations (seed 17).
