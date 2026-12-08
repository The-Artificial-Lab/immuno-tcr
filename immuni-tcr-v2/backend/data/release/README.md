# Yayınlanacak set niçin satır değil tarif olarak dağıtılıyor?

**Karar: 2026-12-05, `H1-31`.** Kaynak lisansları satır-düzeyi yeniden
dağıtıma izin vermiyor (`DATA_LICENSE.md`, depo kökü):

- **VDJdb — CC BY-NC-ND 4.0.** ND maddesi türev dağıtımını yasaklıyor;
  filtrelenmiş/birleştirilmiş bir set türev eserdir.
- **MIRA / ImmuneCODE — lisans beyan edilmemiş**, kayıt-kapılı.
- **McPAS-TCR — lisans beyan edilmemiş**, yalnız atıf isteniyor.

Bu yüzden satırlar değil **tarif** yayınlanıyor.

## Tarif ne içeriyor, ne içermiyor

| Var | Yok |
|---|---|
`row_id` — `sha256(kaynak\|cdr3b\|epitop)`'un ilk 16 hanesi | CDR3β dizisi |
`source` — kaynak adı | epitop dizisi |
`label` — bizim etiketimiz | HLA aleli |
`pair_origin` — negatifin nasıl üretildiği (bizim inşamız) | V/J gen adları |
`n` — o grubun kaç kopyası olduğu | |

Yani üçüncü taraf içeriği tarifte **yok**. `row_id` tek yönlü; onu satıra
çevirmek için kaynağın kendisine sahip olmanız gerekiyor — ki şartlarını
kabul edip indirdiğinizde zaten var.

## Nasıl geri kurulur

```bash
python lab/scripts/release/rebuild_from_recipe.py \
    --recipe data/release/annotation_balanced_v2_recipe.csv \
    --source VDJdb=/indirdiginiz/vdjdb.tsv \
    --source MIRA=/indirdiginiz/mira.csv \
    --source mcpas=/indirdiginiz/mcpas.csv \
    --out annotation_balanced_v2.csv
```

Kolon adları otomatik bulunur; bulunamazsa `--map` ile elle verilir.

## Beklenen sonuç ve doğrulama

| Set | Satır | Tarif grubu | Kaynak dağılımı |
|---|---:|---:|---|
`annotation_balanced_v2` | **7.826** | 7.816 | MIRA 3.236 · VDJdb 2.814 · McPAS 1.776 |
`held_out_v1` | **15.715** | 15.707 | MIRA 8.838 · Weber 2.000 · PanPep 1.729 · McPAS 1.594 · VDJdb 1.477 · NeoTCR 57 · CEDAR 20 |

Betik eşleşme oranını ekrana basıyor. **Tam yeniden-üretim 7.826/7.826
demektir.** Daha azı kaynak sürümünüzün bizimkinden farklı olduğunu
gösterir — bu bir kod hatası değil, raporlanacak bir olgudur; ölçümleri o
oranla birlikte verin.

**Gidiş-dönüş testi (2026-12-05):** tarif, orijinal setin kendisi kaynak
olarak verilerek geri kuruldu → 7.826/7.826 eşleşti ve sekiz kolon
üzerinden **çoklu-küme eşitliği** doğrulandı (`cdr3b`, `epitope`, `hla`,
`label`, `source`, `v_gene`, `j_gene`, `pair_origin`). Yani tarif
kayıpsız.

## ⚠️ Bilinen sınır — bu set "temiz" değil

`annotation_balanced_v2`, **epitop pozitif-oranı kanalında 0.9343**
sızdırıyor (null bandı 0.0193), diğer yedi kanalda tam 0.5000. Adı
yanıltıcı: anotasyon dengelemesi çalıştı, epitop-başına oran hiç
dengelenmedi. Eğitilmiş modelimiz bu sette 0.5457 alıyor, yani kendi
kabul kriterimizi geçemiyor. Ayrıntı: `EVAL_FIELD_LEAKAGE_TABLE.md` §1.1.
Bu sayı veri kartında da yazacak (`H1-10`/`H1-11`).

## Atıf

Her kaynağın istediği atıf ayrıca verilmelidir (`H1-32`, henüz tamamlanmadı).
