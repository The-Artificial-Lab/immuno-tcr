# Why the released set is distributed as a recipe, not as rows

**Decision: 2026-12-05, `H1-31`.** The source licences do not permit
row-level redistribution (`DATA_LICENSE.md`, repository root):

- **VDJdb -- CC BY-NC-ND 4.0.** The ND clause forbids distributing a
  derivative, and a filtered, merged set is a derivative.
- **MIRA / ImmuneCODE -- no licence declared**, registration-gated.
- **McPAS-TCR -- no licence declared**, citation requested.

So what is published is a **recipe**, not the rows.

## What the recipe contains, and what it does not

| Present | Absent |
|---|---|
| `row_id` -- first 16 hex of `sha256(source\|cdr3b\|epitope)` | CDR3b sequence |
| `source` -- source name | epitope sequence |
| `label` -- our label | HLA allele |
| `pair_origin` -- how the negative was constructed (ours) | V/J gene names |
| `n` -- how many copies that group has | |

So no third-party content is in the recipe. `row_id` is one-way: turning it
back into a row requires the source itself, which you already have once you
have accepted its terms and downloaded it.

## How to rebuild

```bash
python lab/scripts/release/rebuild_from_recipe.py \
    --recipe data/release/annotation_balanced_v2_recipe.csv \
    --source VDJdb=/your/download/vdjdb.tsv \
    --source MIRA=/your/download/mira.csv \
    --source mcpas=/your/download/mcpas.csv \
    --out annotation_balanced_v2.csv
```

Column names are detected automatically; if detection fails, give them by
hand with `--map`.

## Expected result and verification

| Set | Rows | Recipe groups | Source distribution |
|---|---:|---:|---|
| `annotation_balanced_v2` | **7,826** | 7,816 | MIRA 3,236 / VDJdb 2,814 / McPAS 1,776 |
| `held_out_v1` | **15,715** | 15,707 | MIRA 8,838 / Weber 2,000 / PanPep 1,729 / McPAS 1,594 / VDJdb 1,477 / NeoTCR 57 / CEDAR 20 |

The script prints the match rate. **Full reproduction means 7,826/7,826.**
Anything less means your snapshot of a source differs from ours. That is not
a code bug but a fact to be reported: give your measurements together with
that rate.

**Round-trip test (2026-12-05):** the recipe was rebuilt with the original
set itself as the source, matched 7,826/7,826, and **multiset equality** was
verified over eight columns (`cdr3b`, `epitope`, `hla`, `label`, `source`,
`v_gene`, `j_gene`, `pair_origin`). The recipe is therefore lossless.

## Known limit -- this set is not "clean"

`annotation_balanced_v2` leaks **0.9343 in the epitope positive-rate
channel** (null band 0.0193), while sitting at exactly 0.5000 in the other
seven channels. The name is misleading: the annotation balancing worked, but
the per-epitope rate was never balanced at all. Our own trained model scores
0.5457 on this set, which means it fails our own acceptance criterion.
Detail: `EVAL_FIELD_LEAKAGE_TABLE.md` section 1.1. This number will also
appear on the data card (`H1-10`/`H1-11`).

## Citation

The citation each source asks for must be given separately (`H1-32`, not yet
complete).
