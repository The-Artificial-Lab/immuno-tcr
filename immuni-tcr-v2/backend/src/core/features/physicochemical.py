"""
PHYSICOCHEMICAL.PY — Dizi-Geneli Fizikokimyasal Özellik Kodlama (Fırsat #33, LIT_15)
================================================================
AMAÇ:
CDR3b ve epitop dizilerinin TAMAMI üzerinden hesaplanan agregat
fizikokimyasal özellikleri (moleküler ağırlık, hidrofobik moment,
Boman index, Kidera/Z-scale/FASGAI/BLOSUM indeksleri vb.) sabit-boyutlu
bir vektöre çevirir. `hla.py::encode_hla_flat` / `gene.py::encode_gene_flat`
ile aynı desen -- mlp_block'a doğrudan beslenen bir vektör.

TCR-H'nin (LIT_15) SHAP analizi bu özellik ailesinin unseen-epitope
tahmininde güçlü, bağımsız sinyal taşıdığını gösterdi -- Fırsat #32'nin
SVM baseline'ında (`scripts/evaluation/svm_physicochemical_baseline.py`)
zaten kullanılan `peptides.Peptide.descriptors()` (102 özellik/dizi)
burada model içi bir girdi kanalı olarak yeniden kullanılıyor.

Mevcut `atchley.py`'den farkı: Atchley PER-RESIDUE (her amino asit için
ayrı, sekans boyunca), bu modül ise DİZİ-GENELİ (tüm dizi için TEK bir
özet vektör) -- TCR-H'nin bulgusuna göre tamamlayıcı, bağımsız bir sinyal.

MİMARİ KONUMU & BAĞIMLILIKLAR:
Katman: Core Features
Kullanır: peptides (Kidera/Z-scale/FASGAI/BLOSUM/Boman/MW vb.)
Kullanılır by: src.core.data.tokenizer (physico_encoded üretimi)
================================================================
"""
import torch
import peptides

PHYSICO_DIM = 102  # peptides.Peptide(seq).descriptors() çıktı boyutu


def encode_physico_flat(sequence: str) -> torch.Tensor:
    """Bir dizi -> (PHYSICO_DIM,) fizikokimyasal özet vektörü.
    Geçersiz/boş dizi için sıfır vektör döner (UNKNOWN-benzeri fallback)."""
    try:
        values = list(peptides.Peptide(str(sequence)).descriptors().values())
        vec = torch.tensor(values, dtype=torch.float32)
        return torch.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return torch.zeros(PHYSICO_DIM, dtype=torch.float32)
