"""Bu belge hangi soruya cevap veriyor: bir checkpoint'i, üretim çıkarım
yolunun aynısıyla, herhangi bir CSV üzerinde nasıl skorlarım?

NEDEN AYRI BİR SCRIPT
    `run_eval.py` tokenize edilmiş `.pt` ister; `data/tokens/` repoda boş.
    `src/inference/model_service.py` ham diziden skora giden tam yolu zaten
    içeriyor ama CHECKPOINT/CONFIG sabitleri v4'e çivili. Bu script o yolu
    BİREBİR tekrarlar (aynı tokenizer, aynı ileri geçiş, aynı sigmoid) ve
    yalnızca checkpoint/config'i parametreleştirir. Böylece üretimde dağıtılan
    çıkarım yoluyla skorlanmış olur — makalede bu söylenebilir.

EN KESKİN DENEY: --mask-genes
    Gen kanalının katkısını ölçmenin en temiz yolu iki farklı checkpoint'i
    (v4 vs v4b) karşılaştırmak DEĞİL — onlar ayrı eğitimler, aralarındaki fark
    yalnızca gen kanalı değil. Daha keskin olan: AYNI checkpoint'i iki kez
    skorlamak, bir kez gerçek genlerle, bir kez genler UNKNOWN'a maskelenmiş.
    Aradaki fark, o modelin gen kanalından gelen katkısıdır — tek bir eğitim,
    tek bir ağırlık kümesi, tek değişken.

    `annotation_balanced_v1.csv` üzerinde koşulduğunda bu, projenin manşet
    iddiasını doğrudan sınar:
      fark BÜYÜK kalirsa  -> gen sinyali gercek, kazanc kisayol degildi
      fark KAYBOLURSA     -> +0.134 tamamen anotasyon-varligi kisayoluydu

Kullanım (5090'da):
    export PYTHONPATH=.
    python3 lab/scripts/score_checkpoint_on_csv.py \
        --checkpoint checkpoints/model_v3_generalist_combo_v4_categorical_negs/best_model.pt \
        --config configs/experiments/model_v3_generalist_combo_v4_categorical_negs.yaml \
        --input  data/benchmarks/annotation_balanced_v1.csv \
        --output lab/results/evaluations/rowlevel/v4__annotation_balanced_v1.csv

    # ayni checkpoint, genler maskeli (tek degisken):
    python3 lab/scripts/score_checkpoint_on_csv.py ... --mask-genes \
        --output lab/results/evaluations/rowlevel/v4_nogene__annotation_balanced_v1.csv

Sonra (GPU gerekmez):
    python3 lab/scripts/tcr_metrics.py lab/results/.../v4__annotation_balanced_v1.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

ESM_MODEL = "facebook/esm2_t12_35M_UR50D"
DEFAULT_BATCH = 256   # 5090'da rahat; diziler 8-25 aminoasit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True, help="cdr3b,epitope,hla,label[,v_gene,j_gene]")
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--mask-genes", action="store_true",
                    help="v_gene/j_gene'i UNKNOWN'a zorla — gen kanalini kapatir")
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
            print("  UYARI: Blackwell (sm_120) PyTorch 2.7+ / CUDA 12.8+ ister.")
    else:
        print(f"GPU yok — CPU'da koşuyor (torch {torch.__version__}). Yavaş olacak.")

    with open(a.config, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    model = build_model(config["model"]).to(dev)
    state = torch.load(a.checkpoint, map_location=dev)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()

    with open(a.input, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("girdi bos")
    print(f"girdi: {a.input}  ({len(rows)} satir)")
    print(f"gen kanali: {'MASKELI (UNKNOWN)' if a.mask_genes else 'gercek v_gene/j_gene'}")

    def gene(r: dict, key: str) -> str | None:
        if a.mask_genes:
            return None
        v = r.get(key, "") or ""
        return v if v not in ("", "UNKNOWN", "NA", "nan", "None") else None

    # model_service.predict_pairs ile BIREBIR ayni yol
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
        raise RuntimeError(f"{n} satir icin {len(scores)} skor — tokenizer satir "
                           "sayisini korumadi, sonuc kullanilamaz")

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    fields = ["cdr3b", "epitope", "hla", "label", "source", "v_gene", "j_gene",
              "model_score", "genes_masked"]
    with open(a.output, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r, s in zip(rows, scores):
            w.writerow({**r, "model_score": s, "genes_masked": int(a.mask_genes)})
    print(f"\nyazildi: {a.output}")
    print(f"checkpoint: {a.checkpoint}")
    print("\nsonraki adim (GPU gerekmez):")
    print(f"  python3 lab/scripts/tcr_metrics.py {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
