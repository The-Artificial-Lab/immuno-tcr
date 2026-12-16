# ImmunO-TCR -- audit, boundary conditions and release recipes

This repository holds the code and the measurement outputs behind the
ImmunO-TCR manuscript: an audit of TCR-epitope binding benchmarks, the
boundary condition a benchmark has to meet before a reported AUROC means
anything, and the recipes that let anyone rebuild our evaluation sets from
the original sources.

It is a **clean publication repository**: it contains only what the paper
needs for reproducibility. Files were copied without git history, so no
earlier state of the project is carried over. The private development
repository is not published.

> Status: submission-ready (v1.3.0; archived on Zenodo). Numbers below are produced
> by the scripts in this repository; see `paper/tools/data/*.json` for the raw
> outputs they read.

## No row-level data is distributed here

The three sources behind our evaluation sets (VDJdb, Adaptive MIRA /
ImmuneCODE, McPAS-TCR) do not permit redistribution of derived row-level
data -- VDJdb's licence carries an ND clause, Adaptive MIRA / ImmuneCODE
declares no open licence and is governed by Terms of Use (controlling
COVID-19 IR Terms unread), and McPAS-TCR declares no open licence
(citation requested). See `DATA_LICENSE.md` for the full chain, with the
file and date each licence was read from.

So we publish a **recipe, not the data**:

| In the recipe | Not in the recipe |
|---|---|
| `row_id` -- first 16 hex of `sha256(source\|cdr3b\|epitope)` | CDR3b sequence |
| `source` -- source name | epitope sequence |
| `label` -- our label | HLA allele |
| `pair_origin` -- how a negative was constructed (ours) | V/J gene names |
| `n` -- group multiplicity | |

`row_id` is one-way. To turn it back into rows you need the source itself --
which you already have once you have accepted its terms and downloaded it.

Rebuild:

```bash
python immuni-tcr-v2/backend/lab/scripts/release/rebuild_from_recipe.py \
    --recipe immuni-tcr-v2/backend/data/release/annotation_balanced_v2_recipe.csv \
    --source VDJdb=/your/vdjdb.tsv \
    --source MIRA=/your/mira.csv \
    --source mcpas=/your/mcpas.csv \
    --out annotation_balanced_v2.csv
```

The script prints the match rate. Full reproduction is **7,826/7,826** for
`annotation_balanced_v2` and **15,715/15,715** for `held_out_v1`; a lower
rate means your source snapshot differs from ours, which is a fact to
report alongside your numbers, not a bug. A round-trip test on 2026-12-05
matched 7,826/7,826 with multiset equality over eight columns, so the
recipe is lossless. Details: `immuni-tcr-v2/backend/data/release/README.md`.

> **Known limit (`annotation_balanced_v2`):** While all seven metadata-availability and TCR channels sit inside chance on this recipe (e.g. V-gene-only baseline `0.5000`), per-epitope positive rates were not balanced: an oracle per-epitope-rate predictor scores **`0.9343`** against a null band of `0.0193` (see manuscript §3.3). Do not evaluate seen-epitope models on it silently without reporting this capacity.

## Layout

```
immuni-tcr-v2/backend/
  lab/scripts/            audit scripts (stdlib only, no torch needed)
    leakage_table.py                per-epitope positive-rate dispersion, null bands & Westfall-Young FWER
    shortcut_audit.py               metadata-only shortcut channels
    epitope_identity_baseline.py    learnable epitope-identity baseline
    epitope_rate_dispersion.py      rate dispersion (IQR) of a set
    cohort_separability.py          D3a capacity / D3b overlap
    hla_population_coverage.py      population coverage of an HLA panel
    hla_coverage_sensitivity.py     sensitivity of that coverage
    population_evaluability.py      how much of a population is evaluable
    tcr_metrics.py, tcr_schema.py   shared metrics and schema
    compare_runs.py                 compare evaluation runs
    build_annotation_balanced_eval.py  build an annotation-balanced set
    score_checkpoint_on_csv.py      score a checkpoint (needs torch, see below)
    release/                make_recipe.py, rebuild_from_recipe.py
    benchmarks/             third-party benchmark normalisation and inspection
  data/release/           the two recipe CSVs + their README
  lab/graf/, src/core/    model graph and feature code, only as needed by
                          score_checkpoint_on_csv.py
  configs/experiments/    the single production config (v4)
paper/tools/
  afnd_carrier_rates.py   per-population AFND carrier rates + 95% CIs (derived JSON only)
  fwer_audit.py           corpus-wide 23-dataset exact FWER checker & CSV audit CLI
  attribution_perm.py     Test 2 epitope-permutation confidence bands (10,000 perms)
  requirements.txt        plotting dependencies (audit scripts are stdlib-only)
  make_figure1.py         manuscript Figure 1: 23-file leakage scan + boundary heuristic
  make_figure2.py         manuscript Figure 2: 7-model CDR3b and V/J shuffle dumbbell
  check_figures.py        figure acceptance tests (contrast, greyscale, colour blindness)
  data/                   our own measurement outputs (no third-party rows)
    afnd_carrier_rates.json   derived 18-population AFND HLA coverage outputs & 95% CIs
    attribution_perm.json     derived 10,000-perm Test 2 component-attribution null bands
    boundary_table.json       derived 7-pair boundary-heuristic summary
    boundary_extension.json   derived 12-pair boundary-rule extension + diagnostic summary
    external_sets_batch1.json derived leakage channels for external splits (batch 1)
    external_sets_batch2.json derived leakage channels for external splits (batch 2)
    fwer_audit.json           derived 23-dataset unified exact FWER & Westfall-Young outputs
    leakage_null_bands.json   derived leakage channels for core 14 datasets
    vj_perm/                  50--10,000 permutation CDR3b and V/J-only shuffles
tools/immunotcr-audit/    pip-installable stdlib CLI package for D1--D6 & D8
```

## Running the audits

Everything in `lab/scripts/` other than `score_checkpoint_on_csv.py` is
Python standard library only -- no torch, no model, no GPU:

```bash
python paper/tools/fwer_audit.py --check
python paper/tools/attribution_perm.py --check
python paper/tools/afnd_carrier_rates.py --check

cd immuni-tcr-v2/backend
python lab/scripts/leakage_table.py --help
python lab/scripts/shortcut_audit.py --csv <your rebuilt set> --json out.json
```

They take a CSV you rebuilt from a recipe (or any benchmark of your own in
the same schema), so you can run the boundary condition against your data
without ever touching ours.

Figures:

```bash
pip install -r paper/tools/requirements.txt
python paper/tools/make_figure1.py
python paper/tools/make_figure2.py
python paper/tools/check_figures.py
```

### The one heavy path

`score_checkpoint_on_csv.py` scores a trained checkpoint on a CSV. It needs
`torch`, `transformers`, the feature code under `src/core/`, the graph code
under `lab/graf/`, and a checkpoint. Checkpoints are not in git -- they are
deposited separately (Zenodo record, DOI to be added here on publication).
Install from `immuni-tcr-v2/backend/requirements.txt`.

This is the only path that reproduces the paper's number about our own
model, so it is published even though the rest of the training stack is not.

## Licences

- **Code** -- MIT, see `LICENSE`.
- **Our own measurement outputs** (`paper/tools/data/*.json`, composition
  tables, null bands) and **the recipes** -- CC BY 4.0. They contain no
  third-party rows.
- **Source data** -- not redistributed. `DATA_LICENSE.md` records the chain.

## Citation

See `CITATION.cff`. The manuscript reference will be added here when it is
available.

Archived releases are deposited on Zenodo. Cite the **concept DOI**,
[10.5281/zenodo.25050512](https://doi.org/10.5281/zenodo.25050512), which
always resolves to the newest archived version.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25050512.svg)](https://doi.org/10.5281/zenodo.25050512)

## A note on language

Everything in this repository is in English: code, comments, docstrings,
command-line help and printed output. The project's internal development
documents, which are not published here, are in Turkish.
