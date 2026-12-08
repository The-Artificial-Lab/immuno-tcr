"""Question this document answers: how do I score a checkpoint on an arbitrary
CSV using exactly the production inference path?

WHY THIS IS A SEPARATE SCRIPT
    `run_eval.py` expects tokenized `.pt` files, and `data/tokens/` is empty in
    the repo. `src/inference/model_service.py` already holds the complete path
    from raw sequence to score, but its CHECKPOINT/CONFIG constants are nailed
    to v4. This script reproduces that path EXACTLY (same tokenizer, same
    forward pass, same sigmoid) and only parameterizes the checkpoint/config.
    The result is therefore scored with the inference path that ships in
    production -- which is what the paper can claim.

THE SHARPEST EXPERIMENT: --mask-genes
    The cleanest way to measure the gene channel's contribution is NOT to
    compare two different checkpoints (v4 vs v4b) -- those are separate
    training runs and the gene channel is not the only thing that differs
    between them. The sharper design: score the SAME checkpoint twice, once
    with real genes and once with the genes masked to UNKNOWN. The difference
    is that model's contribution from the gene channel -- one training run, one
    set of weights, one variable.

    Run on `annotation_balanced_v1.csv`, this directly tests the project's
    headline claim:
      if the difference HOLDS UP -> the gene signal is real, the gain was not a shortcut
      if the difference VANISHES -> the +0.134 was entirely the annotation-presence shortcut

Usage (on the 5090):
    export PYTHONPATH=.
    python3 lab/scripts/score_checkpoint_on_csv.py \
        --checkpoint checkpoints/model_v3_generalist_combo_v4_categorical_negs/best_model.pt \
        --config configs/experiments/model_v3_generalist_combo_v4_categorical_negs.yaml \
        --input  data/benchmarks/annotation_balanced_v1.csv \
        --output lab/results/evaluations/rowlevel/v4__annotation_balanced_v1.csv

    # same checkpoint, genes masked (single variable):
    python3 lab/scripts/score_checkpoint_on_csv.py ... --mask-genes \
        --output lab/results/evaluations/rowlevel/v4_nogene__annotation_balanced_v1.csv

Then (no GPU needed):
    python3 lab/scripts/tcr_metrics.py lab/results/.../v4__annotation_balanced_v1.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

ESM_MODEL = "facebook/esm2_t12_35M_UR50D"
DEFAULT_BATCH = 256   # comfortable on the 5090; sequences are 8-25 amino acids


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True, help="cdr3b,epitope,hla,label[,v_gene,j_gene]")
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--mask-genes", action="store_true",
                    help="force v_gene/j_gene to UNKNOWN -- switches the gene channel off")
    a = ap.parse_args(argv)

    import pandas as pd
    import torch
    import yaml
    from src.core.data.tokenizer import DataTokenizer
    from lab.graf.factory import build_model

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        cap = torch.cuda.get_device_capability()
        print(f"GPU: {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}  "
              f"torch {torch.__version__}")
        if cap[0] >= 12 and tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 7):
            print("  WARNING: Blackwell (sm_120) requires PyTorch 2.7+ / CUDA 12.8+.")
    else:
        print(f"No GPU -- running on CPU (torch {torch.__version__}). This will be slow.")

    with open(a.config, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    model = build_model(config["model"]).to(dev)
    state = torch.load(a.checkpoint, map_location=dev)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()

    with open(a.input, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("input is empty")
    print(f"input: {a.input}  ({len(rows)} rows)")
    print(f"gene channel: {'MASKED (UNKNOWN)' if a.mask_genes else 'real v_gene/j_gene'}")

    def gene(r: dict, key: str) -> str | None:
        if a.mask_genes:
            return None
        v = r.get(key, "") or ""
        return v if v not in ("", "UNKNOWN", "NA", "nan", "None") else None

    # EXACTLY the same path as model_service.predict_pairs
    df = pd.DataFrame([{
        "cdr3b": r["cdr3b"], "epitope": r["epitope"], "hla": r.get("hla", "UNKNOWN"),
        "v_gene": gene(r, "v_gene"), "j_gene": gene(r, "j_gene"), "label": 0,
    } for r in rows])

    tok = DataTokenizer(esm_model_name=ESM_MODEL, compute_vj_gene=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = str(Path(tmp) / "tokens.pt")
        tok.tokenize_and_save(df, p)
        tokens = torch.load(p, map_location="cpu")

    scores: list[float] = []
    n = len(df)
    for start in range(0, n, a.batch_size):
        end = min(start + a.batch_size, n)
        chunk = {k: (v[start:end].to(dev) if torch.is_tensor(v) else v)
                 for k, v in tokens.items()}
        with torch.no_grad():
            out = model(chunk)
        probs = torch.sigmoid(out["binding_logit"]).reshape(-1).cpu()
        scores.extend(float(x) for x in probs)
        if (start // a.batch_size) % 20 == 0:
            print(f"  {end}/{n}", flush=True)

    if len(scores) != n:
        raise RuntimeError(f"{len(scores)} scores for {n} rows -- the tokenizer did "
                           "not preserve the row count, the result is unusable")

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    fields = ["cdr3b", "epitope", "hla", "label", "source", "v_gene", "j_gene",
              "model_score", "genes_masked"]
    with open(a.output, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r, s in zip(rows, scores):
            w.writerow({**r, "model_score": s, "genes_masked": int(a.mask_genes)})
    print(f"\nwritten: {a.output}")
    print(f"checkpoint: {a.checkpoint}")
    print("\nnext step (no GPU needed):")
    print(f"  python3 lab/scripts/tcr_metrics.py {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
