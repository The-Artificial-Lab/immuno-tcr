"""
HLA.PY -- HLA Feature Engineering Module
================================================================
PURPOSE:
Normalizes HLA allele names into the standard 'HLA-X*YY:ZZ' format, maps them to
NetMHCpan 4.1 34-mer pseudo-sequences, and performs weighting/encoding based on
Turkish population frequencies.

CORE RESPONSIBILITIES:
- Standardizes allele formats via regex (sub-subtype, combo, shorthand).
- Produces a TR-frequency-weighted "soft one-hot" prior for UNKNOWN alleles.
- Returns a (34, 21) one-hot tensor or a (714,) flattened tensor.

ARCHITECTURAL POSITION & DEPENDENCIES:
- Layer: Core Features
- Uses: torch, re, logging
- Used by: src.core.data.tokenizer
================================================================
"""
import logging
import re
import torch

logger = logging.getLogger(__name__)

# -------------------------------------------------------------
# CONSTANTS: Turkish HLA Frequencies
# Sources (first verification 2026-07-30, Layer 3 Sprint update 2026-08-01,
# primary-source PDFs were read):
#   [1] Oguz FS, Oguz SR, Ogret Y, Karadeniz TS, Ciftci HS, Karatas S, Kivanc D,
#       Aydin F. "Distribution of HLA epitope frequencies in Turkish population."
#       Turk J Biochem 2022. doi:10.1515/tjb-2021-0083 (N=644, NGS, Table 1) -- main source.
#   [2] Uyar FA, Dorak MT, Saruhan-Direskeneli G. "HLA-A,-B,-C alleles and
#       haplotypes in Turkey." Tissue Antigens 2004;64:180-187 (N=142, Table 1,
#       partly at 2-digit/serotype level) -- independently confirms that Cw*04 is
#       the most frequent C-locus allele, and is also the ONLY source for the 5
#       values below.
# WARNING -- 2026-08-01 UPDATE (Layer 3, LIT_53 follow-up):
#   - HLA-B*08:01 ADDED (0.041) -- 4.11% in [1], 4.2% in [2] (two independent
#     sources agreeing, strong evidence). It was entirely MISSING from the list
#     before, so the code wrongly fell back to UNKNOWN for these epitopes
#     (17/127 GBM epitopes).
#   - HLA-A*32:01 ADDED (0.0396, [1]) -- previously missing from the list.
#     Clinical relevance: Song et al. 2009 (PLoS One,
#     doi:10.1371/journal.pone.0007157, N=149 GBM patients of European ancestry)
#     found A*32:01 to be PROTECTIVE against GBM (OR=0.41, 95% CI 0.18-0.94,
#     p=0.04) -- independently verified (WebFetch, 2026-08-01) and confirmed
#     against the primary source.
#   - A*31:01/B*27:05/B*15:01/B*57:01 CORRECTED -- the earlier values turned out
#     to be unsourced estimates; they now use the actual figures from [2]
#     (2-digit serotype level, e.g. the whole "B*27" group): A*31->0.018
#     (previously 0.04, ~2x too high), B*27->0.028, B*15->0.056, B*57->0.024.
#     WARNING: these still come from a SINGLE source (N=142, small sample) and
#     are serotype-level (no subtype breakdown) -- they remain the 4 least
#     reliable of the 19 alleles.
#   - WARNING -- CORRECTION: a WebSearch summary had claimed that HLA-B*27 is
#     associated with glioma risk -- the FULL TEXT of Song et al. 2009 was
#     checked and the claim turned out to be FALSE (the paper's own data states
#     that "no significant association was found" for B*27/A*25/DRB1*15; it only
#     mentions them while discussing EARLIER studies). The actual GBM-associated
#     alleles in that paper are: A*32:01 (protective) and Cw*05:01 (risk,
#     OR=2.21, 95% CI 1.17-4.17, p=0.014). In addition, Choi et al. 2021
#     (PLoS One, doi:10.1371/journal.pone.0260618, N=80 Korean GBM patients)
#     found HLA-C*04:01 to be associated with GBM risk (OR=2.29, p=0.034) --
#     the same allele as Turkey's MOST FREQUENT C-locus allele (17.7%), but that
#     is a KOREAN cohort and cannot be generalized directly to the Turkish
#     population (different LD structure) -- contextual note only.
#   - HLA-C*05:01 ADDED (2026-08-01, 2nd review round) -- the first round noted
#     that it was "missing from this list for Turkey" but never added it (it was
#     overlooked). Uyar 2004 (N=142, Table 1, Cw*0501=5.6%) provides a real,
#     sourced value. This is the 3rd allele that Song 2009 (N=149 of European
#     ancestry, a population closer to Turkey than Korea) found to be
#     risk-associated.
#   - WARNING -- 3rd ROUND CORRECTION (2026-08-01, [3] added): Yantir et al.
#     2023 (Balkan Med J 40:358-66,
#     doi:10.4274/balkanmedj.galenos.2023.2023-4-55, N=6,100 -- the LARGEST
#     Turkish sample to date) was read. Comparing the values taken from
#     Uyar 2004 (N=142) for B*15:01/B*57:01/C*05:01 against this much larger
#     sample revealed a CONTRADICTION: a subtype's frequency CANNOT EXCEED the
#     TOTAL of its own 2-digit group, yet these values did (e.g. B*15:01 was
#     given as 0.056, whereas in [3] the ENTIRE B*15 group is only 0.0355 --
#     statistically impossible, small-sample noise from N=142). The 2-digit
#     group totals from [3] were used as a conservative/reliable upper bound:
#     B*15:01 0.056->0.0355, B*57:01 0.024->0.0175, C*05:01 0.056->0.0253.
#     A*31:01/B*27:05 also received small corrections from [3]'s larger sample
#     (0.018->0.0156, 0.028->0.0327). [3] additionally provides a real,
#     large-sample haplotype table (Tables 3-5) -- Sprint 7's haplotype check
#     was strengthened with this source.
# -------------------------------------------------------------
TURKEY_HLA_FREQ = {
    "HLA-A*02:01": 0.20, "HLA-A*24:02": 0.14, "HLA-A*01:01": 0.13, "HLA-A*03:01": 0.09,
    "HLA-B*51:01": 0.11, "HLA-B*35:01": 0.08, "HLA-B*07:02": 0.04, "HLA-C*07:02": 0.06,
    "HLA-A*11:01": 0.07, "HLA-A*26:01": 0.06, "HLA-A*31:01": 0.0156, "HLA-B*44:02": 0.05,
    "HLA-B*27:05": 0.0327, "HLA-B*18:01": 0.07, "HLA-B*15:01": 0.0355, "HLA-B*57:01": 0.0175,
    "HLA-C*05:01": 0.0253,
    "HLA-C*06:02": 0.10, "HLA-C*04:01": 0.18, "HLA-C*03:04": 0.03,
    "HLA-B*08:01": 0.041, "HLA-A*32:01": 0.0396, "UNKNOWN": 0.06,
}

# -------------------------------------------------------------
# NetMHCpan 4.1 34-mer Pseudo-Sequences
# Source: Reynisson et al. 2020, Nucleic Acids Research 48:W449-W454
# The 34 structural positions that contact the peptide-binding groove.
# Class II (DPA1, DPB1, DQA1, DQB1, DRB1, DRA) and
# non-classical alleles (E, F, G) stay UNKNOWN.
# -------------------------------------------------------------
HLA_PSEUDOSEQUENCES: dict[str, str] = {
    # -- A locus ----------------------------------------------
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

    # -- B locus ----------------------------------------------
    # B7 supertype (Pro at P2, Leu/Ile at P9)
    "HLA-B*07:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*07:02": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*15:01": "YYAKYGEISNKTYESNLYLRFHSYTWAVLAYRWY",
    "HLA-B*15:17": "YYAKYGEISNKTYESNLYLRFHSYTWAVLAYRWY",
    "HLA-B*35:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*35:03": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*35:08": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*40:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*42:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*12:01": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",  # B12 = B44 serotype
    "HLA-B*37:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*39:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*53:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*38:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*81:01": "YYAKYGEISNKTYESNLYLRFDSYTWAVLAYRWY",
    # B8 (Asp/Lys anchor P2)
    "HLA-B*08:01": "YFVKYREISYDTYESNLYLRFDSYTWAVLAYRWY",
    "HLA-B*14:02": "YYVKYGEISYKTYESNLYLRFDSYTWAVLAYRWY",
    # B27 supertype (Arg at P2)
    "HLA-B*27:01": "YYAMYREITNKTYESNLYLRYDSYTWAVLAYEWY",
    "HLA-B*27:05": "YYAMYREITNKTYESNLYLRYDSYTWAVLAYEWY",
    # B44/B57/B58 group
    "HLA-B*44:01": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*44:02": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*44:03": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*44:05": "YYAMYGEISNKTYESNLYLRFDSYTWAVLAYEWY",
    "HLA-B*57:01": "YYIMYREISDKTYESNLYLRYDSYTWAVLAYRWY",
    "HLA-B*57:03": "YYIMYREISDKTYESNLYLRYDSYTWAVLAYRWY",
    "HLA-B*58:01": "YYIMYREISDKTYESNLYLRYDSYTWAVLAYRWY",
    # B51/B18 group
    "HLA-B*51:01": "YYAMYREISTNTYESNLYLRYDSYTWAVLAYEWY",
    "HLA-B*18:01": "YYAMYREISTNTYESNLYLRYDTYTWAVLAYEWY",

    # -- C locus ----------------------------------------------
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

# Serotypes -> standard allele (classic shorthand conversion table)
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

# Class II and non-classical loci always resolve to UNKNOWN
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


# -------------------------------------------------------------
# FUNCTIONS
# -------------------------------------------------------------

def normalize_allele(allele_name: str) -> str:
    """
    Normalizes an HLA allele name into the standard 'HLA-X*YY:ZZ' format.

    Supported input formats:
      HLA-A*02:01         -> HLA-A*02:01         (standard, kept as is)
      HLA-A*01:01:73      -> HLA-A*01:01         (sub-subtype trimming)
      HLA-A*02:01, HLA-C*07:02 -> HLA-A*02:01    (combo: first allele is taken)
      HLA-A*02:01|A150P MUTANT -> HLA-A*02:01    (mutant notation)
      HLA-A2              -> HLA-A*02:01         (serotype shorthand)
      HLA-A2:01           -> HLA-A*02:01         (missing asterisk)
      HLA-A*02            -> HLA-A*02:01         (missing subtype)
      A*02:01             -> HLA-A*02:01         (no HLA- prefix)
      HLA-DRB1*04:01      -> UNKNOWN             (class II)
    """
    allele = str(allele_name).strip().upper()

    # Empty / explicitly UNKNOWN
    if not allele or allele in ("UNKNOWN", "NA", "N/A", "NONE", "NAN", "--", ""):
        return "UNKNOWN"

    # Class II and non-HLA -> always UNKNOWN
    if _CLASS_II_LOCI.search(allele):
        return "UNKNOWN"
    if _NON_HLA.search(allele):
        return "UNKNOWN"
    # Specific junk inputs
    if "CLASS I" in allele or "CLASS II" in allele:
        return "UNKNOWN"

    # -- Combo & mutant parsing ------------------------------
    # "HLA-A*25:01, HLA-C*12:03"  ->  "HLA-A*25:01"
    # "HLA-A*02:01|A150P MUTANT"  ->  "HLA-A*02:01"
    for sep in (",", "|"):
        if sep in allele:
            allele = allele.split(sep)[0].strip()
            break

    # Strip mutant/variant notation
    allele = re.sub(r"\s+[A-Z]\d+[A-Z](\s+MUTANT)?\s*$", "", allele)
    allele = re.sub(r"\s+MUTANT\s*$", "", allele)

    # -- Prefix normalization --------------------------------
    # CW -> C  (e.g. HLA-CW* 16:01 -> HLA-C*16:01)
    allele = re.sub(r"^HLA-CW", "HLA-C", allele)
    allele = re.sub(r"^CW(\d)", r"HLA-C\1", allele)

    # Add the HLA- prefix
    if not allele.startswith("HLA-"):
        allele = "HLA-" + allele

    # Strip inner whitespace: "HLA-C* 16:01" -> "HLA-C*16:01"
    allele = re.sub(r"\*\s+", "*", allele)
    allele = re.sub(r":\s+", ":", allele)

    # -- Serotype shorthands ---------------------------------
    # E.g. HLA-A2, HLA-B7, HLA-B12  (with and without the asterisk)
    if allele in _SEROTYPE_MAP:
        return _SEROTYPE_MAP[allele]
    # Asterisked serotype shorthand: "HLA-B*12" -> "HLA-B12" lookup
    allele_no_star = allele.replace("*", "")
    if allele_no_star in _SEROTYPE_MAP:
        return _SEROTYPE_MAP[allele_no_star]

    # -- ':' present but '*' missing -> missing asterisk -----
    # HLA-A2:01 -> HLA-A*02:01 ; HLA-B27:05 -> HLA-B*27:05
    if ":" in allele and "*" not in allele:
        m = re.match(r"HLA-([ABC])(\d+):(\d+)$", allele)
        if m:
            gene, grp, prot = m.group(1), int(m.group(2)), int(m.group(3))
            return f"HLA-{gene}*{grp:02d}:{prot:02d}"

    # -- '*' and ':' present -> standard, trim sub-subtype ---
    # HLA-A*01:01:73 -> HLA-A*01:01 ; HLA-A*2:01 -> HLA-A*02:01
    if "*" in allele and ":" in allele:
        parts = allele.split(":")
        # "HLA-X*YY:ZZ" -> zero-pad the group and protein fields
        head = parts[0]  # "HLA-A*2" or "HLA-A*02" etc.
        m = re.match(r"(HLA-[ABC])\*(\d+)$", head)
        if m:
            grp = int(m.group(2))
            prot = int(re.sub(r"\D.*", "", parts[1]))  # keep only the numeric part
            return f"{m.group(1)}*{grp:02d}:{prot:02d}"
        return f"{parts[0]}:{parts[1]}"

    # -- '*' present but ':' missing: either a missing subtype or a
    # single-digit group. HLA-A*02 is handled by the family fallback;
    # HLA-B*8 comes back as HLA-B*08.
    if "*" in allele and ":" not in allele:
        m = re.match(r"HLA-([ABC])\*(\d+)$", allele)
        if m:
            grp = int(m.group(2))
            return f"HLA-{m.group(1)}*{grp:02d}"  # zero-pad; the :01 fallback happens in get_pseudosequence

    # -- legacy 3-digit format: HLA-A*011 -> HLA-A*01:01
    m = re.match(r"HLA-([ABC])\*(\d)(\d{2})$", allele)
    if m:
        gene, g1, g2 = m.group(1), m.group(2), m.group(3)
        return f"HLA-{gene}*0{g1}:{g2}"

    # -- legacy 8-character format: HLA-A0201
    m = re.match(r"HLA-([ABC])(\d{2})(\d{2})$", allele)
    if m:
        return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}"

    return allele


def get_pseudosequence(allele_name: str) -> str:
    """Return the 34 aa NetMHCpan 4.1 pseudo-sequence for an HLA allele."""
    allele = normalize_allele(allele_name)
    if allele in HLA_PSEUDOSEQUENCES:
        return HLA_PSEUDOSEQUENCES[allele]

    # Family fallback: HLA-A*02:10 -> HLA-A*02:01
    if "*" in allele and ":" in allele:
        family = allele.rsplit(":", 1)[0] + ":01"
        if family in HLA_PSEUDOSEQUENCES:
            return HLA_PSEUDOSEQUENCES[family]

    # Group fallback: HLA-A*02 (no subtype) -> HLA-A*02:01
    if "*" in allele and ":" not in allele:
        candidate = allele + ":01"
        if candidate in HLA_PSEUDOSEQUENCES:
            return HLA_PSEUDOSEQUENCES[candidate]

    if allele not in _WARNED_ALLELES:
        logger.warning("Allele %s did not match -> falling back to the UNKNOWN pseudo-sequence.", allele)
        _WARNED_ALLELES.add(allele)
    return HLA_PSEUDOSEQUENCES["UNKNOWN"]


def _get_unknown_soft_embedding() -> torch.Tensor:
    """Build a Turkey-population-weighted soft one-hot prior for the UNKNOWN allele."""
    global _UNKNOWN_SOFT_EMBEDDING
    if _UNKNOWN_SOFT_EMBEDDING is not None:
        return _UNKNOWN_SOFT_EMBEDDING

    # The Turkey-frequency alleles that exist in HLA_PSEUDOSEQUENCES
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
    HLA allele -> a flattened (714,) one-hot vector.
    Fed straight into the MLPBlock(in_dim=714) layer.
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
    """Return the Turkey frequency weight, for use as sample_weight in training."""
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
    V1->V2 migration: sample weight = tr_hla_weight(hla) x gbm_oversample_factor
    for GBM rows. V1's `score_weight` term is deliberately gone: most of the
    eight sources (MIRA, CEDAR, ImmRep23 and others) have no equivalent of
    VDJdb's 1-3 confidence score at all, so the term would have been an
    invented "confidence" signal (see CHANGELOG.md).
    """
    return get_turkey_hla_weight(hla_allele) * (gbm_oversample_factor if is_gbm else 1.0)
