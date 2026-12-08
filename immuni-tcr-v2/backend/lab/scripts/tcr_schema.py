#!/usr/bin/env python3
"""Farklı kaynaklardan gelen TCR-epitop tablolarını tek şemaya eşler.

Neden gerekli
-------------
Her yayınlanmış veri seti kendi kolon adlarını kullanıyor:

    bizde      NetTCR-2.0   Drost 2025    diğerleri
    cdr3b      CDR3b        CDR3_beta     cdr3, CDR3B, trb_cdr3...
    epitope    peptide      Epitope       antigen, antigen.epitope...
    label      binder       Label         y, binding...
    v_gene     (yok)        V_beta        TRBV, v_call...

Eşleyici olmadan çok-veri-setli sızıntı tablosu kurulamaz. `H1-08`.

Tasarım kuralı
--------------
Eşleme **sessiz olmaz** — `map_columns()` neyin neye eşlendiğini döndürür ve
çağıran bunu basar. Yanlış eşleme (örn. tek harfli `V` kolonunun V-geni
sanılması) ancak görünürse yakalanır.
"""
from __future__ import annotations

# Kanonik ad -> aday kolon adları, ÖNCELİK SIRASINDA.
# Tek harfli/belirsiz adaylar en sona: yanlış eşleme riski yüksek.
CANDIDATES: dict[str, tuple[str, ...]] = {
    "cdr3b": ("cdr3b", "CDR3b", "CDR3B", "cdr3_b", "CDR3_beta", "cdr3_beta",
              "CDR3b_aa", "trb_cdr3", "TRB_CDR3", "cdr3.beta", "CDR3", "cdr3",
              "B3"),   # NetTCR notasyonu: B1/B2/B3 = CDR1/2/3 beta — en son, belirsiz
    "epitope": ("epitope", "Epitope", "EPITOPE", "peptide", "Peptide",
                "antigen.epitope", "antigen", "Antigen", "epi", "pep"),
    "label": ("label", "Label", "LABEL", "binder", "Binder", "binding",
              "is_binder", "y", "Y", "class"),
    "v_gene": ("v_gene", "V_beta", "v_beta", "vgene", "V_gene", "TRBV", "trbv",
               "v_call", "V_CALL", "v.segm", "vb", "V"),
    "j_gene": ("j_gene", "J_beta", "j_beta", "jgene", "J_gene", "TRBJ", "trbj",
               "j_call", "J_CALL", "j.segm", "jb", "J"),
    "hla": ("hla", "HLA", "hla_std", "MHC", "mhc", "mhc.a", "MHC_A",
            "allele", "Allele", "hla_allele"),
    "source": ("source", "Source", "dataset", "Dataset", "origin", "db",
               "database"),
}

# Eksiklik işaretleri — boş string DAHİL. Boş stringi "anotasyonlu" saymak
# daha önce gerçek bir ölçüm hatasıydı (bkz. EVAL_GENE_CHANNEL_ARTIFACT.md).
MISSING_TOKENS = frozenset({
    "", "unknown", "na", "n/a", "nan", "none", "null", ".", "-", "?",
    "unresolved", "nonproductive", "not determined", "nd",
})

POSITIVE_TOKENS = frozenset({"1", "1.0", "true", "yes", "pos", "positive", "binder"})
NEGATIVE_TOKENS = frozenset({"0", "0.0", "false", "no", "neg", "negative",
                             "non-binder", "nonbinder"})


def map_columns(fieldnames) -> tuple[dict[str, str], list[str]]:
    """(kanonik_ad -> gerçek_kolon_adı, eşlenmeyen_kanonik_adlar).

    Eşleme tam-ad karşılaştırmasıyla, önce birebir sonra küçük-harf.
    Bulanık eşleme YOK: yanlış kolonu sessizce kapmaktansa eksik bırakmak yeğ.
    """
    present = list(fieldnames or [])
    lower = {c.lower(): c for c in present}
    mapping: dict[str, str] = {}
    for canon, cands in CANDIDATES.items():
        for c in cands:
            if c in present:
                mapping[canon] = c
                break
            if c.lower() in lower:
                mapping[canon] = lower[c.lower()]
                break
    missing = [c for c in CANDIDATES if c not in mapping]
    return mapping, missing


def is_real(value) -> bool:
    """Alan GERÇEKTEN dolu mu? Boş string ve belirsizlik işaretleri dolu DEĞİL."""
    s = str(value or "").strip()
    return s != "" and s.lower() not in MISSING_TOKENS


def annotation_class(value) -> str:
    """Üç yollu ayrım — ikili `is_real` yetmez, hata buradan çıkmıştı."""
    s = str(value or "").strip()
    if s == "":
        return "BOS"
    if s.lower() in MISSING_TOKENS:
        return "BELIRSIZ"
    return "GERCEK"


def parse_label(value) -> int | None:
    """1 / 0 / None (anlaşılmadı)."""
    s = str(value or "").strip().lower()
    if s in POSITIVE_TOKENS:
        return 1
    if s in NEGATIVE_TOKENS:
        return 0
    return None


def naming_format(gene_value) -> str | None:
    """Adlandırma biçimi izi: IMGT `TRBV` vs Adaptive `TCRBV`.

    Bu, kaynak kimliğinin gizli bir kopyasıdır — batch izi olarak sızar.
    """
    s = str(gene_value or "").strip().upper()
    if not is_real(s):
        return None
    if s.startswith("TCRB"):
        return "ADAPTIVE"
    if s.startswith("TRB"):
        return "IMGT"
    return "DIGER"


def describe_mapping(path: str, mapping: dict[str, str], missing: list[str]) -> str:
    got = ", ".join(f"{k}<-{v}" for k, v in sorted(mapping.items()))
    miss = ", ".join(sorted(missing)) or "yok"
    return f"{path}\n    eslenen : {got}\n    eksik   : {miss}"
