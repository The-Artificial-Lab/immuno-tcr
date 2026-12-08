"""
HLA.PY — HLA Özellik Mühendisliği Modülü
================================================================
AMAÇ:
HLA allel isimlerini standart 'HLA-X*YY:ZZ' formatına getirir,
NetMHCpan 4.1 34-mer pseudo-sequence'lerine eşler ve Türkiye popülasyon
frekanslarına göre ağırlıklandırma/encoding yapar.

TEMEL SORUMLULUKLAR:
- Regex ile allel formatlarını standart hale getirir (sub-subtype, combo, kısayol).
- Bilinmeyen (UNKNOWN) alleller için TR frekans ağırlıklı "soft one-hot" prior üretir.
- (34, 21) boyutlu one-hot veya (714,) düzleştirilmiş tensor döndürür.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Features
- Kullanır: torch, re, logging
- Kullanılır by: src.core.data.tokenizer
================================================================
"""
import logging
import re
import torch

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# SABİTLER: Türkiye HLA Frekansları
# Kaynak (2026-07-30 ilk doğrulama, 2026-08-01 Katman 3 Sprint güncellemesi,
# birincil kaynak PDF'leri okundu):
#   [1] Oguz FS, Oguz SR, Ogret Y, Karadeniz TS, Ciftci HS, Karatas S, Kivanc D,
#       Aydin F. "Distribution of HLA epitope frequencies in Turkish population."
#       Turk J Biochem 2022. doi:10.1515/tjb-2021-0083 (N=644, NGS, Tablo 1) — ana kaynak.
#   [2] Uyar FA, Dorak MT, Saruhan-Direskeneli G. "HLA-A,-B,-C alleles and
#       haplotypes in Turkey." Tissue Antigens 2004;64:180-187 (N=142, Tablo 1,
#       kısmen 2-hane/serotip seviyesinde) — Cw*04'ün en sık C-lokus aleli
#       olduğunu bağımsız doğruluyor, ayrıca aşağıdaki 5 değerin TEK kaynağı.
# ⚠️ 2026-08-01 GÜNCELLEMESİ (Katman 3, LIT_53 takibi):
#   - HLA-B*08:01 EKLENDİ (0.041) — [1]'de %4.11, [2]'de %4.2 (iki bağımsız
#     kaynak birbirini doğruluyor, güçlü). Önceden dizide HİÇ yoktu, kod
#     yanlışlıkla bu epitopları UNKNOWN'a düşürüyordu (17/127 GBM epitobu).
#   - HLA-A*32:01 EKLENDİ (0.0396, [1]) — önceden dizide yoktu. Klinik önemi:
#     Song et al. 2009 (PLoS One, doi:10.1371/journal.pone.0007157, N=149
#     Avrupa-kökenli GBM hastası) A*32:01'i GBM'e karşı KORUYUCU buldu
#     (OR=0.41, %95 GA 0.18-0.94, p=0.04) — bağımsız doğrulandı (WebFetch,
#     2026-08-01), birincil kaynaktan teyitli.
#   - A*31:01/B*27:05/B*15:01/B*57:01 DÜZELTİLDİ — önceki değerler kaynaksız
#     tahminmiş; artık [2]'nin gerçek (2-hane serotip seviyesi, ör. "B*27"
#     grubunun tamamı) sayılarını kullanıyor: A*31→0.018 (önceden 0.04,
#     ~2x fazlaydı), B*27→0.028, B*15→0.056, B*57→0.024. ⚠️ Bunlar hâlâ
#     TEK kaynaktan (N=142, küçük örneklem) ve serotip-seviyesi (alt-tip
#     kırılımı yok) — 19-allelin en az güvenilir 4'ü olmaya devam ediyor.
#   - ⚠️ DÜZELTME: Bir WebSearch özeti HLA-B*27'nin gliom riskiyle ilişkili
#     olduğunu iddia etmişti — Song et al. 2009'un TAM METNİ kontrol edildi,
#     bu iddia YANLIŞ çıktı (makalenin kendi verisi B*27/A*25/DRB1*15 için
#     "hiçbir anlamlı ilişki bulunamadı" diyor, sadece ÖNCEKİ çalışmaları
#     tartışırken bahsediyor). Gerçek GBM-ilişkili alleller bu makalede:
#     A*32:01 (koruyucu) ve Cw*05:01 (risk, OR=2.21, %95 GA 1.17-4.17,
#     p=0.014). Ayrıca Choi et al. 2021 (PLoS One,
#     doi:10.1371/journal.pone.0260618, N=80 Kore GBM hastası) HLA-C*04:01'i
#     GBM riskiyle ilişkili buldu (OR=2.29, p=0.034) — Türkiye'nin EN SIK
#     C-lokus aleli (%17.7) ile aynı allel, ama bu bir KORE kohortu, doğrudan
#     Türk popülasyonuna genellenemez (farklı LD yapısı) — sadece bağlamsal not.
#   - HLA-C*05:01 EKLENDİ (2026-08-01, 2. tur denetim) — ilk turda "Türkiye'de
#     bu dizide yok" diye not düşülmüş ama eklenmemişti (gözden kaçmıştı).
#     Uyar 2004 (N=142, Tablo 1, Cw*0501=%5.6) gerçek, sourced bir değer
#     veriyor. Song 2009'un (N=149 Avrupa-kökenli, Türkiye'ye Kore'den daha
#     yakın bir popülasyon) risk-ilişkili bulduğu 3. allel budur.
#   - ⚠️ 3. TUR DÜZELTME (2026-08-01, [3] eklendi): Yantır et al. 2023
#     (Balkan Med J 40:358-66, doi:10.4274/balkanmedj.galenos.2023.2023-4-55,
#     N=6.100 -- Türkiye'nin bugüne kadarki EN BÜYÜK örneklemi) okundu.
#     Uyar 2004'ün (N=142) B*15:01/B*57:01/C*05:01 için verdiğim değerleri
#     bu çok daha büyük örneklemle karşılaştırınca ÇELİŞKİ bulundu: bir
#     alt-tipin frekansı, kendi 2-haneli grubunun TOPLAMINI AŞAMAZ ama
#     benimkiler aşıyordu (ör. B*15:01=0.056 verdim, oysa [3]'te TÜM B*15
#     grubu sadece 0.0355 -- istatistiksel olarak imkansız, N=142'nin küçük
#     örneklem gürültüsü). [3]'ün 2-haneli grup toplamları muhafazakar/
#     güvenilir bir üst-sınır olarak kullanıldı: B*15:01 0.056→0.0355,
#     B*57:01 0.024→0.0175, C*05:01 0.056→0.0253. A*31:01/B*27:05 de [3]'ün
#     daha büyük örneklemiyle küçük düzeltmeler aldı (0.018→0.0156,
#     0.028→0.0327). [3] ayrıca gerçek, büyük-örneklemli bir haplotip
#     tablosu (Tablo 3-5) sağlıyor -- Sprint 7'nin haplotip kontrolü bu
#     kaynakla güçlendirildi.
# ─────────────────────────────────────────────────────────────
TURKEY_HLA_FREQ = {
    "HLA-A*02:01": 0.20, "HLA-A*24:02": 0.14, "HLA-A*01:01": 0.13, "HLA-A*03:01": 0.09,
    "HLA-B*51:01": 0.11, "HLA-B*35:01": 0.08, "HLA-B*07:02": 0.04, "HLA-C*07:02": 0.06,
    "HLA-A*11:01": 0.07, "HLA-A*26:01": 0.06, "HLA-A*31:01": 0.0156, "HLA-B*44:02": 0.05,
    "HLA-B*27:05": 0.0327, "HLA-B*18:01": 0.07, "HLA-B*15:01": 0.0355, "HLA-B*57:01": 0.0175,
    "HLA-C*05:01": 0.0253,
    "HLA-C*06:02": 0.10, "HLA-C*04:01": 0.18, "HLA-C*03:04": 0.03,
    "HLA-B*08:01": 0.041, "HLA-A*32:01": 0.0396, "UNKNOWN": 0.06,
}

# ─────────────────────────────────────────────────────────────
# NetMHCpan 4.1 34-mer Pseudo-Sequence'ler
# Kaynak: Reynisson et al. 2020, Nucleic Acids Research 48:W449-W454
# Peptid-bağlayıcı olukla temas eden 34 yapısal pozisyon.
# Sınıf II (DPA1, DPB1, DQA1, DQB1, DRB1, DRA) ve
# non-klasik alleller (E, F, G) UNKNOWN olarak kalır.
# ─────────────────────────────────────────────────────────────
HLA_PSEUDOSEQUENCES: dict[str, str] = {
    # ── A lokusu ──────────────────────────────────────────────
    "HLA-A*01:01": "YSIFYGEKVAHTHVESLYLRYDSYTWAVLAYAWY",
    "HLA-A*02:01": "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY",
    "HLA-A*02:06": "YFAMYGEKVAHTHVDTLYVRHHYYTWAVLAYTWY",
    "HLA-A*03:01": "YSVMYGEKVAHTHVEDTLYHRYSSYWAVLAYQWY",
    "HLA-A*11:01": "YSVMYGEKVAHTHVEDTLYHRYYYTWAVLAYQWY",
    "HLA-A*24:01": "YSAMYEEKVAHTDENIAYLMFHYYTWAVQAYTGY",
    "HLA-A*24:02": "YSAMYEEKVAHTDENIAYLMFHYYTWAVQAYTGY",
    "HLA-A*24:07": "YSAMYEEKVAHTDENIAYLMFHYYTWAVQAYTGY",
    "HLA-A*26:01": "YFAMYGEKVAHTHVDTLYVRYQYYTWAVLAYTWY",
    "HLA-A*26:02": "YFAMYGEKVAHTHVDTLYVRYQYYTWAVLAYTWY",
    "HLA-A*29:01": "YFAMYGEKVAHTHVDTLYVRYQYYTWAVLAYTWY",
    "HLA-A*29:02": "YFAMYGEKVAHTHVDTLYVRYQYYTWAVLAYTWY",
    "HLA-A*30:01": "YSVMYGEKVAHTHVEDTLYHRYSSYWAVLAYQWY",
    "HLA-A*30:02": "YSVMYGEKVAHTHVEDTLYHRYSSYWAVLAYQWY",
    "HLA-A*31:01": "YSVMYGEKVAHTHVEDTLYHRYHHYWAVLAYQWY",
    "HLA-A*32:01": "YFAMYGEKVAHTHVDTLYVRYQYYTWAVLAYTWY",
    "HLA-A*68:01": "YSVMYGEKVAHTHVEDTLYHRYYYTWAVLAYQWY",
    "HLA-A*68:02": "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY",
    "HLA-A*08:01": "YSVMYGEKVAHTHVEDTLYHRYSSYWAVLAYQWY",
    "HLA-A*25:01": "YFAMYGEKVAHTHVDTLYVRYQYYTWAVLAYTWY",

    # ── B lokusu ──────────────────────────────────────────────
    # B7 süpertip (Pro at P2, Leu/Ile at P9)
    "HLA-B*07:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*07:02": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*15:01": "YYAKYGEISNKTYESNLYLRFHSYTWAVLAYRWY",
    "HLA-B*15:17": "YYAKYGEISNKTYESNLYLRFHSYTWAVLAYRWY",
    "HLA-B*35:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*35:03": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*35:08": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*40:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*42:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*12:01": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",  # B12 = B44 serotipi
    "HLA-B*37:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*39:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*53:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*38:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*81:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    # B8 (Asp/Lys anchor P2)
    "HLA-B*08:01": "YFVKYREISYDTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*14:02": "YYVKYGEISYKTYESNLYLRFDSYTWAVLAYRWY",
    # B27 süpertip (Arg at P2)
    "HLA-B*27:01": "YYAMYREITNKTYESNLYLRYDSYTWAVLAYEWY",
    "HLA-B*27:05": "YYAMYREITNKTYESNLYLRYDSYTWAVLAYEWY",
    # B44/B57/B58 grubu
    "HLA-B*44:01": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*44:02": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*44:03": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*44:05": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*57:01": "YYIMYREISDKTYESNLYLRYDSYTWAVLAYRWY",
    "HLA-B*57:03": "YYIMYREISDKTYESNLYLRYDSYTWAVLAYRWY",
    "HLA-B*58:01": "YYIMYREISDKTYESNLYLRYDSYTWAVLAYRWY",
    # B51/B18 grubu
    "HLA-B*51:01": "YYAMYREISTNTYESNLYLRYDSYTWAVLAYEWY",
    "HLA-B*18:01": "YYAMYREISTNTYESNLYLRYDTYTWAVLAYEWY",

    # ── C lokusu ──────────────────────────────────────────────
    "HLA-C*02:01": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*02:02": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*01:02": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*03:03": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*03:04": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*04:01": "YYRSFAQVDYYTKEYARFLMYNYYEWAEDAYTWY",
    "HLA-C*05:01": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*06:02": "YYRSFAQIDYYSKEHTRFLNYNYYEWAEDAYTWY",
    "HLA-C*07:01": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*07:02": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*07:04": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*08:02": "YYRSFAQIDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*12:01": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*12:02": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*12:03": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*14:02": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*15:02": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",
    "HLA-C*16:01": "YYRSFAQVDYYTKEYARFLTYNYYEWAEDAYTWY",

    "UNKNOWN":     "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
}

# Serotipler → standart allel (klasik kısayol dönüşüm tablosu)
_SEROTYPE_MAP: dict[str, str] = {
    "HLA-A1":  "HLA-A*01:01", "HLA-A2":  "HLA-A*02:01", "HLA-A3":  "HLA-A*03:01",
    "HLA-A9":  "HLA-A*24:02", "HLA-A10": "HLA-A*26:01", "HLA-A11": "HLA-A*11:01",
    "HLA-A19": "HLA-A*29:01", "HLA-A23": "HLA-A*23:01", "HLA-A24": "HLA-A*24:02",
    "HLA-A25": "HLA-A*25:01", "HLA-A26": "HLA-A*26:01", "HLA-A28": "HLA-A*68:01",
    "HLA-A29": "HLA-A*29:01", "HLA-A30": "HLA-A*30:01", "HLA-A31": "HLA-A*31:01",
    "HLA-A32": "HLA-A*32:01", "HLA-A33": "HLA-A*33:01", "HLA-A34": "HLA-A*34:01",
    "HLA-A36": "HLA-A*36:01", "HLA-A43": "HLA-A*43:01", "HLA-A66": "HLA-A*66:01",
    "HLA-A68": "HLA-A*68:01", "HLA-A69": "HLA-A*69:01", "HLA-A74": "HLA-A*74:01",
    "HLA-B7":  "HLA-B*07:02", "HLA-B8":  "HLA-B*08:01", "HLA-B12": "HLA-B*44:02",
    "HLA-B13": "HLA-B*13:01", "HLA-B14": "HLA-B*14:02", "HLA-B15": "HLA-B*15:01",
    "HLA-B16": "HLA-B*38:01", "HLA-B17": "HLA-B*57:01", "HLA-B18": "HLA-B*18:01",
    "HLA-B21": "HLA-B*49:01", "HLA-B22": "HLA-B*55:01", "HLA-B27": "HLA-B*27:05",
    "HLA-B35": "HLA-B*35:01", "HLA-B37": "HLA-B*37:01", "HLA-B38": "HLA-B*38:01",
    "HLA-B39": "HLA-B*39:01", "HLA-B40": "HLA-B*40:01", "HLA-B41": "HLA-B*41:01",
    "HLA-B42": "HLA-B*42:01", "HLA-B44": "HLA-B*44:02", "HLA-B45": "HLA-B*45:01",
    "HLA-B46": "HLA-B*46:01", "HLA-B47": "HLA-B*47:01", "HLA-B48": "HLA-B*48:01",
    "HLA-B49": "HLA-B*49:01", "HLA-B50": "HLA-B*50:01", "HLA-B51": "HLA-B*51:01",
    "HLA-B52": "HLA-B*52:01", "HLA-B53": "HLA-B*53:01", "HLA-B54": "HLA-B*54:01",
    "HLA-B55": "HLA-B*55:01", "HLA-B56": "HLA-B*56:01", "HLA-B57": "HLA-B*57:01",
    "HLA-B58": "HLA-B*58:01", "HLA-B59": "HLA-B*59:01", "HLA-B60": "HLA-B*40:01",
    "HLA-B61": "HLA-B*40:02", "HLA-B62": "HLA-B*15:01", "HLA-B63": "HLA-B*15:03",
    "HLA-B70": "HLA-B*15:10", "HLA-B71": "HLA-B*15:01", "HLA-B72": "HLA-B*15:02",
    "HLA-B73": "HLA-B*73:01", "HLA-B75": "HLA-B*15:02", "HLA-B76": "HLA-B*15:03",
    "HLA-B77": "HLA-B*15:04", "HLA-B78": "HLA-B*15:18", "HLA-B81": "HLA-B*81:01",
    "HLA-C1":  "HLA-C*01:02", "HLA-C3":  "HLA-C*03:04", "HLA-C4":  "HLA-C*04:01",
    "HLA-C5":  "HLA-C*05:01", "HLA-C6":  "HLA-C*06:02", "HLA-C7":  "HLA-C*07:02",
    "HLA-C8":  "HLA-C*08:02", "HLA-C14": "HLA-C*14:02", "HLA-C15": "HLA-C*15:02",
    "HLA-C16": "HLA-C*16:01",
}

# Sınıf II ve non-klasik lokuslarda her zaman UNKNOWN döner
_CLASS_II_LOCI = re.compile(
    r"HLA-(?:DPA\d*|DPB\d*|DQA\d*|DQB\d*|DRB\d*|DRA\d*|DMA|DMB|DOA|DOB|DP|DQ|DR)"
    r"|(?:^|HLA-)(?:E|F|G)\*"
)
_NON_HLA = re.compile(r"H-?2[KB]|H2-|IGHV|IGH|TCR|KIR|MICA|MICB|HFE", re.IGNORECASE)

_AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
_AA_TO_IDX = {aa: i for i, aa in enumerate(_AA_ALPHABET)}
_VOCAB_SIZE = len(_AA_ALPHABET)  # 21

_WARNED_ALLELES: set[str] = set()
_UNKNOWN_SOFT_EMBEDDING: torch.Tensor | None = None


# ─────────────────────────────────────────────────────────────
# FONKSİYONLAR
# ─────────────────────────────────────────────────────────────

def normalize_allele(allele_name: str) -> str:
    """
    HLA allel adını standart 'HLA-X*YY:ZZ' formatına getirir.

    Desteklenen giriş formatları:
      HLA-A*02:01         → HLA-A*02:01          (standart, olduğu gibi)
      HLA-A*01:01:73      → HLA-A*01:01          (sub-subtype kırpma)
      HLA-A*02:01, HLA-C*07:02 → HLA-A*02:01    (combo: ilk allel alınır)
      HLA-A*02:01|A150P MUTANT → HLA-A*02:01    (mutant notasyonu)
      HLA-A2              → HLA-A*02:01          (serotip kısayolu)
      HLA-A2:01           → HLA-A*02:01          (eksik yıldız)
      HLA-A*02            → HLA-A*02:01          (eksik subtype)
      A*02:01             → HLA-A*02:01          (HLA- prefix yok)
      HLA-DRB1*04:01      → UNKNOWN              (sınıf II)
    """
    allele = str(allele_name).strip().upper()

    # Boş / açıkça UNKNOWN
    if not allele or allele in ("UNKNOWN", "NA", "N/A", "NONE", "NAN", "--", ""):
        return "UNKNOWN"

    # Sınıf II ve non-HLA → daima UNKNOWN
    if _CLASS_II_LOCI.search(allele):
        return "UNKNOWN"
    if _NON_HLA.search(allele):
        return "UNKNOWN"
    # Spesifik çöp girdiler
    if "CLASS I" in allele or "CLASS II" in allele:
        return "UNKNOWN"

    # ── Combo & mutant ayrıştırma ───────────────────────────
    # "HLA-A*25:01, HLA-C*12:03"  →  "HLA-A*25:01"
    # "HLA-A*02:01|A150P MUTANT"  →  "HLA-A*02:01"
    for sep in (",", "|"):
        if sep in allele:
            allele = allele.split(sep)[0].strip()
            break

    # Mutant/variant notasyonunu temizle
    allele = re.sub(r"\s+[A-Z]\d+[A-Z](\s+MUTANT)?\s*$", "", allele)
    allele = re.sub(r"\s+MUTANT\s*$", "", allele)

    # ── Prefix normalizasyonu ───────────────────────────────
    # CW → C  (örn: HLA-CW* 16:01 → HLA-C*16:01)
    allele = re.sub(r"^HLA-CW", "HLA-C", allele)
    allele = re.sub(r"^CW(\d)", r"HLA-C\1", allele)

    # HLA- prefix ekle
    if not allele.startswith("HLA-"):
        allele = "HLA-" + allele

    # İç boşluk temizle: "HLA-C* 16:01" → "HLA-C*16:01"
    allele = re.sub(r"\*\s+", "*", allele)
    allele = re.sub(r":\s+", ":", allele)

    # ── Serotip kısayolları ─────────────────────────────────
    # Örn: HLA-A2, HLA-B7, HLA-B12  (yıldızlı ve yıldızsız)
    if allele in _SEROTYPE_MAP:
        return _SEROTYPE_MAP[allele]
    # Yıldızlı serotip kısayolu: "HLA-B*12" → "HLA-B12" lookup
    allele_no_star = allele.replace("*", "")
    if allele_no_star in _SEROTYPE_MAP:
        return _SEROTYPE_MAP[allele_no_star]

    # ── ':' var ama '*' yok → eksik yıldız ─────────────────
    # HLA-A2:01 → HLA-A*02:01 ; HLA-B27:05 → HLA-B*27:05
    if ":" in allele and "*" not in allele:
        m = re.match(r"HLA-([ABC])(\d+):(\d+)$", allele)
        if m:
            gene, grp, prot = m.group(1), int(m.group(2)), int(m.group(3))
            return f"HLA-{gene}*{grp:02d}:{prot:02d}"

    # ── '*' ve ':' var → standart, sub-subtype kırp ─────────
    # HLA-A*01:01:73 → HLA-A*01:01 ; HLA-A*2:01 → HLA-A*02:01
    if "*" in allele and ":" in allele:
        parts = allele.split(":")
        # "HLA-X*YY:ZZ" → grup ve protein zero-pad
        head = parts[0]  # "HLA-A*2" or "HLA-A*02" etc.
        m = re.match(r"(HLA-[ABC])\*(\d+)$", head)
        if m:
            grp = int(m.group(2))
            prot = int(re.sub(r"\D.*", "", parts[1]))  # sadece sayısal kısmı al
            return f"{m.group(1)}*{grp:02d}:{prot:02d}"
        return f"{parts[0]}:{parts[1]}"

    # ── '*' var ama ':' yok → eksik subtype veya tek basamak grup ─
    # HLA-A*02 → aile fallback'te hallolur; HLA-B*8 → HLA-B*08 olarak döner
    if "*" in allele and ":" not in allele:
        m = re.match(r"HLA-([ABC])\*(\d+)$", allele)
        if m:
            grp = int(m.group(2))
            return f"HLA-{m.group(1)}*{grp:02d}"  # zero-pad; :01 fallback get_pseudosequence'te

    # ── 3 basamaklı eski format: HLA-A*011 → HLA-A*01:01 ───
    m = re.match(r"HLA-([ABC])\*(\d)(\d{2})$", allele)
    if m:
        gene, g1, g2 = m.group(1), m.group(2), m.group(3)
        return f"HLA-{gene}*0{g1}:{g2}"

    # ── 8 haneli eski format: HLA-A0201 ─────────────────────
    m = re.match(r"HLA-([ABC])(\d{2})(\d{2})$", allele)
    if m:
        return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}"

    return allele


def get_pseudosequence(allele_name: str) -> str:
    """HLA alleli için 34 aa NetMHCpan 4.1 pseudo-sequence döndürür."""
    allele = normalize_allele(allele_name)
    if allele in HLA_PSEUDOSEQUENCES:
        return HLA_PSEUDOSEQUENCES[allele]

    # Aile fallback: HLA-A*02:10 → HLA-A*02:01
    if "*" in allele and ":" in allele:
        family = allele.rsplit(":", 1)[0] + ":01"
        if family in HLA_PSEUDOSEQUENCES:
            return HLA_PSEUDOSEQUENCES[family]

    # Grup fallback: HLA-A*02 (subtype yok) → HLA-A*02:01
    if "*" in allele and ":" not in allele:
        candidate = allele + ":01"
        if candidate in HLA_PSEUDOSEQUENCES:
            return HLA_PSEUDOSEQUENCES[candidate]

    if allele not in _WARNED_ALLELES:
        logger.warning("Allel %s eşleşemedi -> UNKNOWN pseudo-seq kullanılıyor.", allele)
        _WARNED_ALLELES.add(allele)
    return HLA_PSEUDOSEQUENCES["UNKNOWN"]


def _get_unknown_soft_embedding() -> torch.Tensor:
    """UNKNOWN alleli için TR popülasyon ağırlıklı soft one-hot prior üretir."""
    global _UNKNOWN_SOFT_EMBEDDING
    if _UNKNOWN_SOFT_EMBEDDING is not None:
        return _UNKNOWN_SOFT_EMBEDDING

    # HLA_PSEUDOSEQUENCES içinde bulunan TR frekans allelleri
    candidates = [a for a in TURKEY_HLA_FREQ if a != "UNKNOWN" and a in HLA_PSEUDOSEQUENCES]
    total_freq = sum(TURKEY_HLA_FREQ[a] for a in candidates)
    weights = [TURKEY_HLA_FREQ[a] / total_freq for a in candidates]

    soft_emb = torch.zeros(34, _VOCAB_SIZE, dtype=torch.float32)
    for allele, w in zip(candidates, weights):
        seq = HLA_PSEUDOSEQUENCES[allele]
        for i, aa in enumerate(seq[:34]):
            idx = _AA_TO_IDX.get(aa, _AA_TO_IDX["X"])
            soft_emb[i, idx] += w

    _UNKNOWN_SOFT_EMBEDDING = soft_emb
    return _UNKNOWN_SOFT_EMBEDDING


def encode_hla_flat(allele_name: str) -> torch.Tensor:
    """
    HLA alleli → (714,) düzleştirilmiş one-hot vektör.
    MLPBlock(in_dim=714) katmanına doğrudan beslenir.
    """
    allele = normalize_allele(allele_name)
    if allele == "UNKNOWN":
        return _get_unknown_soft_embedding().clone().flatten()

    seq = get_pseudosequence(allele)
    encoded = torch.zeros(34, _VOCAB_SIZE, dtype=torch.float32)
    for i, aa in enumerate(seq[:34]):
        idx = _AA_TO_IDX.get(aa, _AA_TO_IDX["X"])
        encoded[i, idx] = 1.0
    return encoded.flatten()


def get_turkey_hla_weight(allele_name: str) -> float:
    """Eğitimde sample_weight olarak kullanılmak üzere TR frekans ağırlığını döndürür."""
    allele = normalize_allele(allele_name)
    if allele in TURKEY_HLA_FREQ:
        return TURKEY_HLA_FREQ[allele]
    if "*" in allele and ":" in allele:
        family = allele.rsplit(":", 1)[0] + ":01"
        if family in TURKEY_HLA_FREQ:
            return TURKEY_HLA_FREQ[family]
    return TURKEY_HLA_FREQ["UNKNOWN"]


def compute_sample_weight(hla_allele: str, is_gbm: bool, gbm_oversample_factor: float = 2.0) -> float:
    """
    V1->V2 migrasyonu: örnek ağırlığı = tr_hla_weight(hla) x (gbm_oversample_factor ise GBM).
    V1'in `score_weight` terimi bilinçli olarak yok — 8 kaynağın çoğunda (MIRA/CEDAR/
    ImmRep23 vb.) VDJdb'ye özgü 1-3 güven skoru kavramı hiç bulunmuyor, uydurma bir
    "güven" sinyali olurdu (bkz. CHANGELOG.md).
    """
    return get_turkey_hla_weight(hla_allele) * (gbm_oversample_factor if is_gbm else 1.0)
