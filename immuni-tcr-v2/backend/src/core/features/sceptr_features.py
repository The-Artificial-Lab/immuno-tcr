"""
SCEPTR_FEATURES.PY — SCEPTR Tokenizasyon Yardımcıları (Fırsat #3, LIT_06)
================================================================
AMAÇ:
CDR3b + V/J gen üçlüsünü, SCEPTR'in (`sceptr` paketi, `libtcrlm` bert'i)
beklediği sabit-boyutlu `(L,4)` token tensörüne çevirir ve `MAX_SCEPTR_LEN`'e
pad eder — `esm_backbone`'un `EsmTokenizer` ile yaptığının SCEPTR karşılığı.

SCEPTR yalnızca TCR'ı kodluyor (epitopu değil) — bu yüzden bu modül sadece
cdr3b/v_gene/j_gene alır, epitope kolonuna hiç dokunmaz. V/J gen eksikse
(kaynakların ~%46'sında yok, bkz. DATA_SOURCES_LOG.md), SCEPTR'in kendi
tokeniser'ı otomatik olarak CDR3-only moda düşer (ampirik doğrulandı) —
burada ayrı bir fallback kodu YAZILMADI, üst kütüphaneye güvenildi.

GEN NORMALİZASYONU: `tidytcells.tr.standardize(..., enforce_functional=True)`
ile — zaten `scripts/evaluation/sceptr_knn_baseline.py`'de doğrulanmış aynı
yaklaşım (bkz. o script'in GEN NORMALİZASYONU notu). Bilinçli olarak
`src.core.features.gene.normalize_gene()`'İN AYNISI KULLANILMADI — o,
projenin kendi one-hot vocab'ı için hafif bir birleştirme; burada gereken
tidytcells'in kendi katı IMGT şemasına uygunluk. Gerçek verinin ~%1-2'sinde
(nadir/pseudogene alel veya eski isimlendirme) standardizasyon başarısız
oluyor -- bu BEKLENEN, None'a düşüp SCEPTR'in CDR3-only fallback'ine
bırakılıyor, satır ATILMIYOR.

JUNCTION (CDR3B) NORMALİZASYONU: `tidytcells.junction.standardize(...,
on_fail="keep", log_failures=False)` ile -- gen normalizasyonuyla AYNI
disiplin, CDR3b için de uygulanıyor. `on_fail="keep"`: başarısız olursa
orijinal dizi KORUNUR (gen'den farklı olarak CDR3b None'a düşürülemez,
SCEPTR'in tek zorunlu girdisi). `log_failures=False`: `tidytcells`'in
resmi, per-çağrı susturma parametresi -- `warnings.simplefilter` (denendi,
İŞE YARAMADI çünkü mekanizma `logging`, `warnings` modülü değil) yerine.

MAX_SCEPTR_LEN=40: gerçek VDJdb örnekleminde (n=3.000, V/J gen dahil) token
uzunluğu p99=31, max=33 — CDR3_MAX_LEN=32'nin aynı "geniş pay" mantığıyla
40'a yuvarlandı (bkz. Metodoloji sayfası, CDR3_MAX_LEN gerekçesi).

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Features
- Kullanır: sceptr, libtcrlm, tidytcells, torch
- Kullanılır by: src.core.data.tokenizer (sceptr_tokens üretimi)
================================================================
"""
import logging

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

logger = logging.getLogger(__name__)

# libtcrlm.schema.generate_tcr_series(), her CDR3B junction'ı IMGT'ye göre
# doğrularken tidytcells.junction._standardize üzerinden SATIR BAŞINA bir
# INFO logu basıyor ("Unclear residue at position 118..., accepting either
# F or W") -- 300K+ satırlık gerçek eğitim verisinde bu terminali dolduruyor.
# `warnings.simplefilter` bunu SUSTURMUYOR çünkü mekanizma `logging`, `warnings`
# modülü değil -- gerçek düzeltme burada, logger seviyesini yükseltmek.
logging.getLogger("tidytcells").setLevel(logging.WARNING)

MAX_SCEPTR_LEN = 40
SCEPTR_TOKEN_DIM = 4  # (amino_acid_idx, position, cdr_length, compartment_idx) — libtcrlm.tokeniser çıktı şeması

_gene_cache: dict[str, str | None] = {}
_junction_cache: dict[str, str] = {}
_sceptr_model = None
_tokeniser = None


def _get_tokeniser():
    """SCEPTR'in varsayılan (alpha+beta, tüm CDR) varyantının tokeniser'ını,
    modül-seviyesinde bir kez yükleyip önbelleğe alır — `sceptr_knn_baseline.py`'nin
    zaten doğruladığı AYNI varyant (`sceptr.variant.default()`), süreklilik için."""
    global _sceptr_model, _tokeniser
    if _tokeniser is None:
        import sceptr.variant as sceptr_variant

        _sceptr_model = sceptr_variant.default()
        _tokeniser = _sceptr_model._tokeniser
        logger.info("SCEPTR tokeniser yüklendi (variant=default).")
    return _tokeniser


def _std_gene(raw) -> str | None:
    """tidytcells ile IMGT gen sembolüne normalize eder; başarısız/eksikse None döner
    (SCEPTR bunu CDR3-only moda düşerek tolere eder)."""
    from tidytcells import tr as tt_tr

    if raw is None or (isinstance(raw, float)):
        return None
    raw = str(raw)
    if raw in ("UNKNOWN", "nan", "None", ""):
        return None
    if raw in _gene_cache:
        return _gene_cache[raw]
    result = tt_tr.standardize(
        raw, species="homosapiens", precision="gene", enforce_functional=True, log_failures=False
    )
    _gene_cache[raw] = result
    return result


def _std_junction(raw: str) -> str:
    """tidytcells ile CDR3b dizisini IMGT junction kuralına göre normalize eder
    (C ile başlar, F/W/C ile biter). `on_fail="keep"`: CDR3b, SCEPTR'in tek
    zorunlu girdisi olduğu için gen'den farklı olarak None'a düşürülmüyor --
    başarısız olursa orijinal dizi aynen korunuyor."""
    from tidytcells import junction as tt_junction

    if raw in _junction_cache:
        return _junction_cache[raw]
    result = tt_junction.standardize(raw, species="homosapiens", on_fail="keep", log_failures=False)
    _junction_cache[raw] = result
    return result


def tokenise_sceptr_batch(cdr3b: list[str], v_gene: list, j_gene: list) -> torch.Tensor:
    """`(cdr3b, v_gene, j_gene)` üçlülerini `(N, MAX_SCEPTR_LEN, 4)` LongTensor'a çevirir.

    Padding değeri 0 (`libtcrlm`'in `DefaultTokenIndex.NULL`'ı) — Bert'in kendi
    `_get_padding_mask`'i bunu otomatik türetiyor, ayrı bir attention_mask
    tensörü GEREKMİYOR (esm_backbone'dan farklı bir sözleşme, bilinçli).
    """
    from libtcrlm import schema

    tokeniser = _get_tokeniser()

    df = pd.DataFrame({
        "TRAV": None, "CDR3A": None, "TRAJ": None,
        "TRBV": [_std_gene(v) for v in v_gene],
        "CDR3B": [_std_junction(str(c)) for c in cdr3b],
        "TRBJ": [_std_gene(j) for j in j_gene],
    })
    tcrs = schema.generate_tcr_series(df)

    tokens = [
        tokeniser.tokenise(tcr)
        for tcr in tqdm(tcrs, desc="SCEPTR tokenizasyonu", unit="satır", disable=len(tcrs) < 1000)
    ]
    padded = pad_sequence(tokens, batch_first=True, padding_value=0)

    n, length = padded.shape[0], padded.shape[1]
    if length > MAX_SCEPTR_LEN:
        logger.warning(
            "SCEPTR token uzunluğu MAX_SCEPTR_LEN=%d'i aştı (gerçek=%d) — kırpılıyor. "
            "Bu, ampirik olarak ölçülen p99=31/max=33'ün üzerinde bir kaynak karışımı "
            "anlamına gelir; MAX_SCEPTR_LEN'in artırılması değerlendirilmeli.",
            MAX_SCEPTR_LEN, length,
        )
        padded = padded[:, :MAX_SCEPTR_LEN, :]
    elif length < MAX_SCEPTR_LEN:
        pad_amount = MAX_SCEPTR_LEN - length
        padding = torch.zeros(n, pad_amount, SCEPTR_TOKEN_DIM, dtype=padded.dtype)
        padded = torch.cat([padded, padding], dim=1)

    return padded
