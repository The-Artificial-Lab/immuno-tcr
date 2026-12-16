# Release notes

## v1.1.0 — corrected within-locus HWE, global 18-AFND coverage, V/J and high-permutation shuffles, and CLI audit package

- **Corrected within-locus Hardy--Weinberg carrier formula:** `hw_carrier()` in `hla_population_coverage.py` and `population_evaluability.py` now sums mutually exclusive alleles per locus ($1 - \prod_L (1 - u_L)^2$) instead of treating same-locus alleles as independent draws, updating `hla_coverage_strict.json` (`0.8086` $\to$ `0.8537`) and `hla_sensitivity.json` (`ci95: [0.8485, 0.8588]`, cumulative `0.578` at 3 fixed alleles, `0.354` at 6).
- **Global 18-population AFND HLA evaluability analysis:** added `paper/tools/afnd_carrier_rates.py` and derived coverage output `paper/tools/data/afnd_carrier_rates.json` (each population's own 2-field HLA-A/B/C alleles outside the global 13 strictly evaluable alleles: ABC HWE `99.99–100.0%`, single-locus Fréchet–Hoeffding lower bounds `99.7–100.0%`, HLA-A+B sensitivity `94.8–99.95%`, and carriers of any globally evaluable allele `58.7–97.4%`; raw AFND tables are not redistributed).
- **Expanded permutation and V/J-only shuffle outputs:** added 50–10,000 permutation CDR3$\beta$ and V/J-only shuffle JSONs under `paper/tools/data/vj_perm/` and 10,000-permutation $I(\text{V-gene}; \text{epitope})$ results in `paper/tools/data/mi_vgene_perm.json`.
- **Standalone stdlib CLI audit package & plotting dependencies:** added `tools/immunotcr-audit/` (CPU-only, Python standard library, unit tests) and `paper/tools/requirements.txt`.
- **Updated authorship and release metadata:** updated `.zenodo.json` and `CITATION.cff` with all three authors and verified ORCIDs, and documented the `0.9343` oracle epitope-rate known limit of `annotation_balanced_v2` in `README.md`.

## v1.0.0 — first archived release

The state of the code as submitted with the manuscript.

### What this release contains

- **12 audit scripts** (standard library only, no model dependency) that measure
  eight metadata channels per evaluation set, each against its own permutation
  null band, and separate a usable shortcut from a construction label.
- **Two hashed release recipes** (`data/release/`) for `held_out_v1` and
  `annotation_balanced_v2`, plus `rebuild_from_recipe.py`, which reconstructs the
  sets from a user's own copies of the original sources. Lossless round trip
  measured at 7,826/7,826 rows.
- **Figure tools** (`paper/tools/`) that regenerate all six manuscript figures
  from the measurement JSONs in this repository, with a mechanical checker for
  the figure standard (contrast, colour-blind separation, label geometry).
- **One heavy path** (`score_checkpoint_on_csv.py` with `lab/graf` and
  `src/core`) for scoring a checkpoint on a CSV.

### What this release does not contain

- Row-level third-party data. Licence terms per source, including the
  inconsistency between the two VDJdb licence files and the sources that declare
  no licence, are in `DATA_LICENSE.md`.
- Model checkpoints, the training stack, the inference services and the
  dashboard. None of the manuscript's numbers depend on the parts left out,
  with one exception: the checkpoint needed by the heavy path is distributed
  separately, not from this repository.

### Verification run before this release

- `compileall` clean across 51 Python files.
- All six figures regenerate byte-identically, and the mechanical figure checker
  passes every test.
- The four channel-audit scripts run end to end on synthetic input.
- Secret scan clean, in this tree and in every commit of the development
  repository it was copied from. The tree was copied without history.

### Known rough edges

- No installable package yet: scripts are run directly and three of them import
  siblings through `sys.path`.
- The command-line contract is not uniform: most scripts use `argparse`, five
  take positional arguments. The default label column is `binder`; sets that use
  `label` need `--label-col label`.
- `epitope_identity_baseline.py` raises a `TypeError` instead of reporting a
  clean message when AUROC is undefined for the given columns (single-class
  input).
- `requirements.txt` still carries dependencies from an earlier phase of the
  project that the published code does not import.
