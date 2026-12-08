"""
TOKENIZER.PY -- universal tokenisation and feature-extraction module
================================================================
PURPOSE:
Converts cleaned, split DataFrames into the tensor format (.pt) that Model
D expects and writes them to disk.

RESPONSIBILITIES:
- Turn CDR3b and epitope sequences into token ids with the ESM-2 tokenizer.
- Vectorise the Atchley physicochemical matrix.
- Encode HLA alleles into the 714D flat encoding.
- Build 'off_target_labels' for sources such as BATCAVE.
- Save the result as `tokens_{split}.pt`.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Data Pipeline
- Uses: torch, pandas, transformers, src.core.features.hla, src.core.features.atchley
- Used by: lab.data_pipeline.builder
================================================================
"""
import pandas as pd
import torch
import logging
import os
from transformers import EsmTokenizer
from src.core.features.hla import encode_hla_flat, compute_sample_weight
from src.core.features.atchley import encode_batch
from src.core.features.gene import encode_gene_flat, GENE_ENCODED_DIM
from src.core.features.physicochemical import encode_physico_flat, PHYSICO_DIM
from src.core.features.sceptr_features import tokenise_sceptr_batch, MAX_SCEPTR_LEN, SCEPTR_TOKEN_DIM

logger = logging.getLogger(__name__)

class DataTokenizer:
    def __init__(self, esm_model_name: str = "facebook/esm2_t6_8M_UR50D", max_cdr3_len: int = 32,
                 max_epi_len: int = 17, compute_epitope_idx: bool = False,
                 compute_turkey_hla_weight: bool = False, gbm_epitopes: list | None = None,
                 gbm_oversample_factor: float = 2.0, compute_vj_gene: bool = False,
                 compute_physico: bool = False, compute_sceptr: bool = False):
        self.esm_model_name = esm_model_name
        self.max_cdr3_len = max_cdr3_len
        self.max_epi_len = max_epi_len
        self.compute_epitope_idx = compute_epitope_idx
        # V1->V2 migration: Turkey HLA population weighting (see CHANGELOG.md).
        # Defaults to False, so no existing config silently gains new behaviour.
        self.compute_turkey_hla_weight = compute_turkey_hla_weight
        self.gbm_epitopes = set(gbm_epitopes or [])
        self.gbm_oversample_factor = gbm_oversample_factor
        # Opportunity #2: categorical V/J gene encoding. Defaults to False and
        # is opt-in, so existing configs do not silently gain an input channel.
        self.compute_vj_gene = compute_vj_gene
        # Opportunity #33: whole-sequence physicochemical features. Opt-in, default False.
        self.compute_physico = compute_physico
        # Opportunity #3: SCEPTR backbone swap. Opt-in, default False.
        self.compute_sceptr = compute_sceptr
        self.tokenizer = EsmTokenizer.from_pretrained(esm_model_name)

    def tokenize_and_save(self, df: pd.DataFrame, output_path: str, batch_size: int = 256):
        logger.info(f"Starting tokenisation: {len(df):,} records -> {output_path}")
        n = len(df)
        
        # Pre-allocate the empty tensors (for speed and memory efficiency)
        cdr3b_ids = torch.zeros(n, self.max_cdr3_len, dtype=torch.long)
        cdr3b_mask = torch.zeros(n, self.max_cdr3_len, dtype=torch.long)
        epitope_ids = torch.zeros(n, self.max_epi_len, dtype=torch.long)
        epitope_mask = torch.zeros(n, self.max_epi_len, dtype=torch.long)
        
        cdr3b_atchley = torch.zeros(n, self.max_cdr3_len, 5, dtype=torch.float32)
        epitope_atchley = torch.zeros(n, self.max_epi_len, 5, dtype=torch.float32)
        hla_encoded = torch.zeros(n, 714, dtype=torch.float32)
        vj_gene_encoded = torch.zeros(n, GENE_ENCODED_DIM, dtype=torch.float32) if self.compute_vj_gene else None
        physico_encoded = torch.zeros(n, PHYSICO_DIM * 2, dtype=torch.float32) if self.compute_physico else None
        sceptr_tokens = torch.zeros(n, MAX_SCEPTR_LEN, SCEPTR_TOKEN_DIM, dtype=torch.long) if self.compute_sceptr else None
        
        labels = torch.tensor(df["label"].values, dtype=torch.float32)
        off_target = torch.zeros(n, dtype=torch.float32)
        
        # Off-target label logic (e.g. 1.0 for BATCAVE negatives)
        if "source" in df.columns:
            batcave_mask = (df["source"] == "BATCAVE").values
            off_target[batcave_mask & (df["label"] == 0).values] = 1.0

        # Physicochemical encoding is expensive (the peptides library, about
        # 2 ms per call), so it is cached per unique sequence. The epitope pool
        # is typically around 1,000 unique values while the row count can be
        # 100K+ after negative sampling, so without the cache the same
        # sequence would be recomputed thousands of times.
        physico_cache: dict[str, torch.Tensor] = {}

        def _cached_physico(seq: str) -> torch.Tensor:
            if seq not in physico_cache:
                physico_cache[seq] = encode_physico_flat(seq)
            return physico_cache[seq]

        # Batch processing
        unknown_hla_count = 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_df = df.iloc[start:end]
            
            # 1. ESM Tokenization
            c_enc = self.tokenizer(
                batch_df["cdr3b"].astype(str).tolist(),
                max_length=self.max_cdr3_len, padding="max_length",
                truncation=True, return_tensors="pt"
            )
            e_enc = self.tokenizer(
                batch_df["epitope"].astype(str).tolist(),
                max_length=self.max_epi_len, padding="max_length",
                truncation=True, return_tensors="pt"
            )
            cdr3b_ids[start:end] = c_enc["input_ids"]
            cdr3b_mask[start:end] = c_enc["attention_mask"]
            epitope_ids[start:end] = e_enc["input_ids"]
            epitope_mask[start:end] = e_enc["attention_mask"]

            # 1b. SCEPTR tokenisation (opportunity #3) -- per batch, same pattern as ESM
            if self.compute_sceptr:
                v_col = batch_df["v_gene"] if "v_gene" in batch_df.columns else [None] * len(batch_df)
                j_col = batch_df["j_gene"] if "j_gene" in batch_df.columns else [None] * len(batch_df)
                sceptr_tokens[start:end] = tokenise_sceptr_batch(
                    batch_df["cdr3b"].astype(str).tolist(), list(v_col), list(j_col)
                )

            # 2. Atchley Encoding
            cdr3b_atchley[start:end] = encode_batch(batch_df["cdr3b"].astype(str).tolist(), self.max_cdr3_len)
            epitope_atchley[start:end] = encode_batch(batch_df["epitope"].astype(str).tolist(), self.max_epi_len)
            
            # 3. HLA Encoding
            for i, (_, row) in enumerate(batch_df.iterrows()):
                hla_str = str(row["hla"])
                if hla_str == "UNKNOWN":
                    unknown_hla_count += 1
                hla_encoded[start + i] = encode_hla_flat(hla_str)
                if self.compute_vj_gene:
                    vj_gene_encoded[start + i] = encode_gene_flat(
                        row.get("v_gene"), row.get("j_gene")
                    )
                if self.compute_physico:
                    physico_encoded[start + i] = torch.cat([
                        _cached_physico(row["cdr3b"]),
                        _cached_physico(row["epitope"]),
                    ])

        if unknown_hla_count > 0:
            logger.warning(
                f"  HLA=UNKNOWN: {unknown_hla_count:,}/{n:,} records "
                f"({100*unknown_hla_count/n:.1f}%) -- the Turkey-population weighted "
                f"soft-prior encoding was used (see hla.py::_get_unknown_soft_embedding)"
            )

        # 4. Save
        tokens_dict = {
            "cdr3b_ids": cdr3b_ids, "cdr3b_mask": cdr3b_mask,
            "epitope_ids": epitope_ids, "epitope_mask": epitope_mask,
            "cdr3b_atchley": cdr3b_atchley, "epitope_atchley": epitope_atchley,
            "hla_encoded": hla_encoded, "labels": labels, "off_target_labels": off_target
        }
        if self.compute_vj_gene:
            tokens_dict["vj_gene_encoded"] = vj_gene_encoded
        if self.compute_physico:
            tokens_dict["physico_encoded"] = physico_encoded
        if self.compute_sceptr:
            tokens_dict["sceptr_tokens"] = sceptr_tokens

        # 4b. Epitope index (for EpitopeRankingLoss / EpitopeStratifiedSampler)
        if self.compute_epitope_idx:
            epitope_seqs = df["epitope"].astype(str).tolist()
            unique_epitopes = sorted(set(epitope_seqs))
            epi_to_idx = {e: i for i, e in enumerate(unique_epitopes)}
            tokens_dict["epitope_idx"] = torch.tensor(
                [epi_to_idx[e] for e in epitope_seqs], dtype=torch.long
            )

        # 4c. OOD flag (phase 1.4): if builder.py precomputed an "is_ood"
        # column it is passed through; it marks validation rows whose CDR3b was
        # never seen in training.
        if "is_ood" in df.columns:
            tokens_dict["is_ood"] = torch.tensor(df["is_ood"].values, dtype=torch.bool)

        # 4d. Turkey HLA sample weight (V1->V2 migration, for
        # EpitopeStratifiedSampler's optional `weights` parameter). Computed
        # while df["hla"] and df["epitope"] are still strings: once converted
        # to tensors the allele cannot be recovered.
        if self.compute_turkey_hla_weight:
            is_gbm = df["epitope"].isin(self.gbm_epitopes).tolist()
            hla_vals = df["hla"].astype(str).tolist()
            weights = [
                compute_sample_weight(h, g, self.gbm_oversample_factor) for h, g in zip(hla_vals, is_gbm)
            ]
            # Opportunity #16 (LIT_08, MixTCRpred): the optional contam_weight
            # multiplier (0.3/1.0) added to
            # data/processed/vdjdb_clean_master.csv for VDJdb's
            # 10x-Genomics-derived rows (about 85% likely contamination).
            # Other sources have no such column (preserve_columns fills NaN),
            # so fillna(1.0) changes nothing for them: this targets VDJdb's 10x
            # rows only.
            if "contam_weight" in df.columns:
                contam = df["contam_weight"].fillna(1.0).tolist()
                weights = [w * c for w, c in zip(weights, contam)]
            tokens_dict["sample_weight"] = torch.tensor(weights, dtype=torch.float32)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torch.save(tokens_dict, output_path)
        size_mb = os.path.getsize(output_path) / 1024 / 1024
        logger.info(f"Kaydedildi: {output_path} ({size_mb:.1f} MB)")