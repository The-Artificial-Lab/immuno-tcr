# Bu makalenin figürleri hangi kurala göre çizilir?

> | Alan | Değer |
> |---|---|
> | **Amaç** | Figür tasarımını zevke değil, yayımlanmış kanıta bağlamak |
> | **Tarih** | 2026-12-02 |
> | **Uygulayan** | `paper/arac/figstyle.py` + `make_figures_v3.py` |
> | **Not** | Bu standart **önce** yazılmalıydı. Üç tur figür, kural konmadan üretildi ve üçü de atıldı (§5) |

---

## 1. Kaynaklar

| Kaynak | Ne veriyor |
|---|---|
Rougier, Droettboom & Bourne, *Ten Simple Rules for Better Figures*, **PLOS Comput Biol** 10(9):e1003833 (2014) | On kural; niteliksel ama kesin do/don't |
Jambor, *From zero to figure hero: a checklist for designing scientific data visualizations*, **arXiv:2408.16007** | Uygulanabilir kontrol listesi; test yöntemleri |
Wong, *Points of View*, **Nature Methods** (2010–2013 sütun dizisi) | Renk, belirginlik, Gestalt, tipografi. ⚠️ PDF'i metin katmanı taşımıyor, **birinci elden okunamadı** — yalnızca Jambor üzerinden dolaylı |

---

## 2. Karar kuralları (bu makalede bağlayıcı)

**R1 — Mesaj önce.** Figür kurulmadan önce tek cümlelik mesaj yazılır; tasarım
onu izler. Mesaj "ilk bakışta" inmeli. *(Rougier 2)*

**R2 — Varsayılana güvenme.** *"Defaults are good enough for any plot but best
for none."* Boyut, yazı tipi, renk, tick, işaret her figürde ayrı ayarlanır.
*(Rougier 5)*

**R3 — Renk gerekçe ister.** *"Is there any reason this plot is blue and not
black? If not, keep it black."* Vurgulamak için **tek** öğe renklendirilir,
kalanı gri/siyah bırakılır. *(Rougier 6)*

**R4 — Renk sayısı.** Görsel öğe sınırı 7±2; **renk körlüğü erişilebilirliği
bunu 4–5'e indirir.** Jet/rainbow yasak (hem renk hem açıklık değişiyor,
sahte sınır üretiyor); sıralı veri **tek hue**, ıraksak veri iki hue + nötr
orta. *(Jambor; Rougier 6)*

**R5 — Alanla kodla, yarıçapla değil.** Daire yarıçapıyla kodlamak farkı
abartır. Nokta **alanı** değerle orantılı olmalı → `r ∝ √değer`. *(Rougier 7)*

**R6 — Metni döndürme.** *"Every degree of rotation is slowing down our reading
speed."* Tüm metin yatay. *(Jambor)*

**R7 — Doğrudan etiket > lejant.** Doğrudan veri etiketi *"a secret power to
effective charts that is underused."* Veri zaten etiketliyse lejant kaldırılır.
*(Jambor)*

**R8 — Kaldır ya da sustur.** Kutular, kalın eksenler, bol tick, ızgara
çizgileri, grafik arka planı: kaldır; kalması gerekiyorsa **sustur** (daha
küçük punto, siyah yerine gri, ince çizgi, bold değil). *(Jambor; Rougier 8)*

**R9 — Çok grafik > tek karmaşık grafik.** Mesaj ikiden fazlaysa small
multiples. Aynı ölçek ve eksenle çizilen seri, tek karmaşık grafikten daha az
zihinsel yük bindirir. *(Jambor; Tufte)*

**R10 — Hizalama.** Çok panelli figürde grafikler, başlıklar ve panel harfleri
ızgaraya hizalanır; tek grafikte başlık/eksen etiketi özenle konumlanır.
*(Jambor)*

**R11 — Yanıltma.** En basit grafik tipi; pasta ve 3B karşılaştırma için yok;
kırpılmış y ekseni işaretlenir. *(Rougier 7)*

**R12 — Altyazı opsiyonel değil.** Figür nasıl okunacağını anlatan altyazı
taşır. Bu makalede altyazı **LaTeX caption'ındadır**, figürün içinde değil;
figürün içinde yalnızca yönlendiren mikro-etiket bulunur. *(Rougier 4)*

---

## 3. Kabul testleri (her figür için koşulur)

| Test | Nasıl | Geçme ölçütü |
|---|---|---|
**1 saniye testi** | Figürü bilmeyen 2–3 kişiye "ilk nereye baktın?" diye sor | Göz **ana veriye** gitmeli; lejanta, en parlak renge veya kocaman bir başlığa değil |
**Ters geri bildirim** | Biri figürü yazara **anlatır**, yazar açıklama yapmaz, yalnız dinler | Okuyucu mesajı kendi başına çıkarabilmeli |
**Gri tonlama** | Figürü griye çevir | Hâlâ okunabilmeli — renk tek taşıyıcı kanal olmamalı |
**Renk körlüğü** | Deuteranopi/protanopi simülasyonu | Ayrımlar korunmalı |
**Kontrast** | WebAIM / hesap | Metin ≥ **4.5:1** |

> **1 saniye testi ve ters geri bildirim insan ister.** Bu depoda otomatik
> koşulamaz; gri tonlama, renk körlüğü ve kontrast koşulabilir ve koşuluyor
> (`check_figures.py`). İnsan testleri gönderimden önce ekip tarafından
> yapılmalı — `H1-37e`.

---

## 4. Bu makalenin somut seçimleri

| Karar | Değer | Gerekçe |
|---|---|---|
Genişlik | IEEE tek sütun 3.5 in · çift 7.16 in | dergi şablonu |
Punto | gövde 8 pt · alt etiket 6.6 pt · eyebrow 6.2 pt | gerçek basım boyutunda okunur |
Renk sayısı | **3** (ink, muted, accent) + nötr gri | R4 (4–5 sınırı) |
Vurgu | figür başına **1 odak** | R3 |
Çıktı | PDF (vektör, Type-42 gömülü) + PNG önizleme | dergi vektör ister |
Başlık | figürün **içinde yok** | R12 |

---

## 5. Atılan üç tur — ve niçin

| Tur | Neydi | Neden atıldı |
|---|---|---|
1 | matplotlib varsayılanı | R2. "Varsayılan hiçbir grafik için en iyi değil" |
2 | koyu zeminli, dev Fraunces rakamlı plakalar | Makale figürü değil **sunum görseli**. Dergi beyaza basar |
3 | tasarlanmış ama yazı dolu HTML plakalar | Figür okunacak değil **görülecek** şeydir; makale zaten yazıdır |

Ortak hata: **kural konmadan çizildi.** Bu belge o yüzden var.
