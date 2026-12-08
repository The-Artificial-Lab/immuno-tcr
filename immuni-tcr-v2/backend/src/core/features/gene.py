"""
GENE.PY — V/J Gen Kategorik Kodlama (Fırsat #2, LIT_04/LIT_06)
================================================================
AMAÇ:
CDR3b'nin V ve J gen segmentlerini bir-hot düzleştirilmiş vektöre çevirir.
`hla.py::encode_hla_flat` ile aynı desen -- mlp_block'a doğrudan beslenen
sabit-boyutlu bir vektör, öğrenilebilir bir nn.Embedding değil.

Veri kaynakları arasında gen isimlendirmesi TUTARSIZ (örn. "TCRBV27-01" vs
"TRBV19*01" vs "TRBJ2-7" vs "TCRBJ02-07" aynı geni farklı yazıyor).
`normalize_gene()` bunu hafifçe birleştirir: TCRBV/TCRBJ->TRBV/TRBJ
önek birleştirme, alel eki (*NN) atma, aile/alt-aile numaralarını
2-haneli sıfır-doldurma. Tam bir IMGT ontoloji eşlemesi DEĞİL -- 7
kaynağın birleşik verisinden 280->104 (V) ve 55->28 (J) benzersiz
kategoriye indiriyor, kalan artık kabul edilebilir düzeyde.

V_GENE_VOCAB/J_GENE_VOCAB, combo1'in 6 kaynağının (CEDAR hariç, o sütun
içermiyor) birleşik train verisinden BİR KEZ hesaplanıp buraya sabitlendi
(TURKEY_HLA_FREQ ile aynı desen) -- tokenizasyon sırasında yeniden
hesaplanmıyor, train/val/test arasında tutarlılık garanti.

MİMARİ KONUMU & BAĞIMLILIKLAR:
Katman: Core Features
Kullanılır by: src.core.data.tokenizer (vj_gene_encoded üretimi)
================================================================
"""
import re

import torch

V_GENE_VOCAB = [
    "TRBV01", "TRBV01-01", "TRBV01-04", "TRBV01-05", "TRBV02", "TRBV02-01",
    "TRBV02-02", "TRBV02-03", "TRBV02-05", "TRBV03", "TRBV03-01",
    "TRBV03-01/03-02", "TRBV03-02", "TRBV04-01", "TRBV04-02", "TRBV04-03",
    "TRBV04-X", "TRBV05-01", "TRBV05-02", "TRBV05-03", "TRBV05-04",
    "TRBV05-05", "TRBV05-06", "TRBV05-07", "TRBV05-08", "TRBV05-X",
    "TRBV06", "TRBV06-01", "TRBV06-02", "TRBV06-02/06-03", "TRBV06-03",
    "TRBV06-04", "TRBV06-05", "TRBV06-06", "TRBV06-07", "TRBV06-08",
    "TRBV06-09", "TRBV06-X", "TRBV07-01", "TRBV07-02", "TRBV07-03",
    "TRBV07-04", "TRBV07-05", "TRBV07-06", "TRBV07-07", "TRBV07-08",
    "TRBV07-09", "TRBV07-X", "TRBV08-01", "TRBV08-02", "TRBV08-03",
    "TRBV09", "TRBV09-01", "TRBV09-02", "TRBV10-01", "TRBV10-02",
    "TRBV10-03", "TRBV11-01", "TRBV11-02", "TRBV11-03", "TRBV11-X",
    "TRBV12", "TRBV12-01", "TRBV12-02", "TRBV12-03", "TRBV12-03/12-04",
    "TRBV12-04", "TRBV12-05", "TRBV12-X", "TRBV13", "TRBV13-01",
    "TRBV13-02", "TRBV13-03", "TRBV13-06", "TRBV14", "TRBV14-01",
    "TRBV15", "TRBV15-01", "TRBV15-02", "TRBV16", "TRBV16-01", "TRBV18",
    "TRBV18-01", "TRBV19", "TRBV19-01", "TRBV20-01", "TRBV20-X",
    "TRBV201-01", "TRBV21-01", "TRBV21-03", "TRBV22-01", "TRBV23-01",
    "TRBV24-01", "TRBV25-01", "TRBV25-X", "TRBV27", "TRBV27-01", "TRBV28",
    "TRBV28-01", "TRBV29-01", "TRBV30", "TRBV30-01", "X",
]

J_GENE_VOCAB = [
    "TRBJ01-01", "TRBJ01-02", "TRBJ01-03", "TRBJ01-04", "TRBJ01-05",
    "TRBJ01-06", "TRBJ01-07", "TRBJ02-01", "TRBJ02-02", "TRBJ02-03",
    "TRBJ02-04", "TRBJ02-05", "TRBJ02-06", "TRBJ02-07", "TRBJ02-X",
    "TRBJ05-01", "TRBJ05-02", "TRBJ05-06", "TRBJ10-01", "TRBJ10-03",
    "TRBJ17-01", "TRBJ19-01", "TRBJ20-01", "TRBJ21-01", "TRBJ24-01",
    "TRBJ2S1", "TRBJ2S3",
]

_V_TO_IDX = {g: i for i, g in enumerate(V_GENE_VOCAB)}
_J_TO_IDX = {g: i for i, g in enumerate(J_GENE_VOCAB)}

GENE_ENCODED_DIM = len(V_GENE_VOCAB) + len(J_GENE_VOCAB)

_GENE_PATTERN = re.compile(r"^(TRBV|TRBJ)(\d+)(-(\d+|X))?$")


def normalize_gene(gene) -> str:
    """Kaynaklar-arası gen isimlendirme tutarsızlığını hafifçe birleştirir."""
    if gene is None or str(gene) in ("UNKNOWN", "nan", "None", ""):
        return "UNKNOWN"
    g = str(gene).strip().upper()
    g = g.split("*")[0]  # alel ekini at: TRBV19*01 -> TRBV19
    g = g.replace("TCRBV", "TRBV").replace("TCRBJ", "TRBJ")
    m = _GENE_PATTERN.match(g)
    if m:
        prefix, fam, _, sub = m.groups()
        fam = fam.zfill(2)
        if sub:
            sub_part = sub.zfill(2) if sub.isdigit() else sub
            return f"{prefix}{fam}-{sub_part}"
        return f"{prefix}{fam}"
    return g


def encode_gene_flat(v_gene, j_gene) -> torch.Tensor:
    """(v_gene, j_gene) çifti -> (GENE_ENCODED_DIM,) bir-hot düzleştirilmiş vektör.
    Vocab dışı veya UNKNOWN değerler için ilgili bölüm sıfır kalır."""
    encoded = torch.zeros(GENE_ENCODED_DIM, dtype=torch.float32)
    v_norm = normalize_gene(v_gene)
    j_norm = normalize_gene(j_gene)
    if v_norm in _V_TO_IDX:
        encoded[_V_TO_IDX[v_norm]] = 1.0
    if j_norm in _J_TO_IDX:
        encoded[len(V_GENE_VOCAB) + _J_TO_IDX[j_norm]] = 1.0
    return encoded
