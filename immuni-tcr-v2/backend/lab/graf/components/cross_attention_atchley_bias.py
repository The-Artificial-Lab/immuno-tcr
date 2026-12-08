"""
CROSS_ATTENTION_ATCHLEY_BIAS.PY — Bilineer Atchley-Bias'lı Cross-Attention
================================================================
AMAÇ:
`AsymmetricBidirCrossAttn`'in (cross_attention.py) TCR-ECHO'nun (Ravi &
Ong, 2025 — bkz. docs/literature/LIT_13_TCR-ECHO.md) bulgusuna göre
düzeltilmiş versiyonu.

MOTİVASYON (LIT_13, Tablo 1, § Component contribution through Ablation):
TCR-ECHO'nun kendi ablasyonu, Atchley faktörlerini attention-öncesi
additive/concat olarak eklemenin (bizim mevcut `AtchleyFusion`'ımızın
yaptığı: `fused = hidden + alpha*proj(atchley)`), Atchley'i TAMAMEN
ÇIKARMAKTAN BİLE daha kötü olduğunu gösteriyor (unseen AUROC: additive=
0.61, atchley-yok=0.65, bilineer-bias=0.69). Doğru yaklaşım, Atchley
bilgisini cross-attention'ın SKORLAMA mekanizmasının içine, öğrenilebilir
bir bilineer uyumluluk terimi olarak enjekte etmek:

    Score_atchley[i,j] = A_tcr[i] · U · A_epi[j]^T     (U: öğrenilebilir 5x5)
    attn_logits = (Q K^T)/sqrt(d) + rho * Score_atchley
    attn_weights = softmax(attn_logits)

`rho` öğrenilebilir bir skaler (TCR-ECHO'nun karışım parametresi ρ'sunun
karşılığı) — 0'a yakın başlatılır ki eğitim başında sekans-attention'ı
bozmasın, model ne kadar güvendiğini kendi öğrensin.

`nn.MultiheadAttention`'ın `attn_mask` argümanı (float tensör verilirse)
softmax ÖNCESİ logit'lere additive olarak uygulanır — bu, U/rho'yu ayrı
bir modül olarak hesaplayıp attn_mask'e enjekte ederek, attention
modülünün kendisini yeniden yazmadan gerçekleştirilebilir.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
- İlişkili: cross_attention.py::AsymmetricBidirCrossAttn (aynı arayüz +
  atchley girdisi eklenmiş hâli — mevcut sınıf DEĞİŞTİRİLMEDİ, combo1
  reprodüktibilitesi korunuyor)
================================================================
"""
import torch
import torch.nn as nn


class AtchleyBilinearBias(nn.Module):
    """A_tcr · U · A_epi^T bilineer uyumluluk skoru — öğrenilebilir U (5x5) + rho."""

    def __init__(self, rho_init: float = 0.0):
        super().__init__()
        # Kimlik-yakını başlatma: egitim basinda sekans-attention'i bozmasin,
        # ama tamamen sifir da olmasin (gradyan akisi icin).
        self.U = nn.Parameter(torch.eye(5) * 0.1 + torch.randn(5, 5) * 0.01)
        self.rho = nn.Parameter(torch.tensor(float(rho_init)))

    def forward(self, atchley_a: torch.Tensor, atchley_b: torch.Tensor) -> torch.Tensor:
        """atchley_a: (B,La,5), atchley_b: (B,Lb,5) -> bias: (B,La,Lb)"""
        # (B,La,5) @ (5,5) -> (B,La,5); sonra (B,La,5) @ (B,5,Lb) -> (B,La,Lb)
        proj = atchley_a @ self.U
        bias = torch.bmm(proj, atchley_b.transpose(-1, -2))
        return self.rho * bias


def _expand_bias_for_heads(bias: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(B,L,S) -> (B*num_heads,L,S) — nn.MultiheadAttention'in float attn_mask beklediği format."""
    return bias.repeat_interleave(num_heads, dim=0)


def _build_float_attn_mask(bias: torch.Tensor, key_pad: torch.Tensor | None, num_heads: int) -> torch.Tensor:
    """Bilineer Atchley bias'ı (float) ile key_padding_mask'i (bool) TEK bir float
    attn_mask'te birleştirir — nn.MultiheadAttention'a farklı tipte iki maske
    vermek yerine (deprecated uyarısı), padded key pozisyonlarına -inf ekleyip
    tek bir additive float mask döndürür."""
    if key_pad is not None:
        bias = bias.masked_fill(key_pad.unsqueeze(1), float("-inf"))
    return _expand_bias_for_heads(bias, num_heads)


class AsymmetricBidirCrossAttnAtchleyBias(nn.Module):
    """`AsymmetricBidirCrossAttn` + TCR-ECHO tarzı bilineer Atchley attention-bias.

    Girdi/çıktı arayüzü `AsymmetricBidirCrossAttn` ile aynı, ek olarak
    `cdr3b_atchley`/`epitope_atchley` alıyor (artık ayrı bir `atchley_fusion`
    node'una gerek yok — Atchley bilgisi doğrudan attention skorlamasına
    giriyor, TCR-ECHO'nun tasarımıyla birebir).
    """

    INPUT_SPEC = {
        "cdr3b": "(B,L,D)",
        "epitope": "(B,L,D)",
        "cdr3b_mask": "(B,L)?",
        "epitope_mask": "(B,L)?",
        "cdr3b_atchley": "(B,L,5)",
        "epitope_atchley": "(B,L,5)",
    }
    OUTPUT_SPEC = {"cdr3b": "(B,L,D)", "epitope": "(B,L,D)"}

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        tcr_weight: float = 0.7,
        epi_weight: float = 0.3,
        rho_init: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.tcr_weight = tcr_weight
        self.epi_weight = epi_weight
        self.cdr3b_to_epi = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.epi_to_cdr3b = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cdr3b = nn.LayerNorm(hidden_dim)
        self.norm_epi = nn.LayerNorm(hidden_dim)
        # iki yon icin ayri U/rho -- TCR->Epi ve Epi->TCR farkli oğrenilebilir
        # bilesenler kullanabilir (biyolojik olarak da asimetrik zaten).
        self.atchley_bias_tcr_to_epi = AtchleyBilinearBias(rho_init=rho_init)
        self.atchley_bias_epi_to_tcr = AtchleyBilinearBias(rho_init=rho_init)

    def forward(
        self,
        cdr3b: torch.Tensor,
        epitope: torch.Tensor,
        cdr3b_atchley: torch.Tensor,
        epitope_atchley: torch.Tensor,
        cdr3b_mask: torch.Tensor | None = None,
        epitope_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        epitope_pad = (epitope_mask == 0) if epitope_mask is not None else None
        cdr3b_pad = (cdr3b_mask == 0) if cdr3b_mask is not None else None

        # TCR -> Epitop (baskın yön) + bilineer Atchley bias
        bias_tcr_to_epi = self.atchley_bias_tcr_to_epi(cdr3b_atchley, epitope_atchley)  # (B, Lcdr3, Lepi)
        attn_mask_tcr_to_epi = _build_float_attn_mask(bias_tcr_to_epi, epitope_pad, self.num_heads)
        cdr3b_attn, _ = self.cdr3b_to_epi(
            query=cdr3b, key=epitope, value=epitope, attn_mask=attn_mask_tcr_to_epi,
        )
        cdr3b_ctx = self.norm_cdr3b(cdr3b + self.tcr_weight * cdr3b_attn)

        # Epitop -> TCR (zayıf yön) + bilineer Atchley bias (ters yön)
        bias_epi_to_tcr = self.atchley_bias_epi_to_tcr(epitope_atchley, cdr3b_atchley)  # (B, Lepi, Lcdr3)
        attn_mask_epi_to_tcr = _build_float_attn_mask(bias_epi_to_tcr, cdr3b_pad, self.num_heads)
        epi_attn, _ = self.epi_to_cdr3b(
            query=epitope, key=cdr3b, value=cdr3b, attn_mask=attn_mask_epi_to_tcr,
        )
        epitope_ctx = self.norm_epi(epitope + self.epi_weight * epi_attn)

        return {"cdr3b": cdr3b_ctx, "epitope": epitope_ctx}
