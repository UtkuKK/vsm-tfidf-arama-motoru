# VSM / TF-IDF Arama Motoru

**MTH3190 Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği - Proje 3.1**
Vektör Uzayı Modeli (VSM), TF-IDF ağırlıklandırma ve kosinüs benzerliği ile sıralı arama yapan ve SMART şemalarını Cranfield test koleksiyonunda karşılaştıran arama motoru.

## Hızlı başlangıç

Python 3.10+ ve Git kuruluysa terminalde sırayla aşağıdaki komutları çalıştırın. Kurulu değillerse aşağıdaki **Kurulum** bölümüne bakın.

**Windows (PowerShell):**

```powershell
git clone https://github.com/UtkuKK/vsm-tfidf-arama-motoru
cd vsm-tfidf-arama-motoru
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**macOS / Linux:**

```bash
git clone https://github.com/UtkuKK/vsm-tfidf-arama-motoru
cd vsm-tfidf-arama-motoru
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows'ta `Activate.ps1` "running scripts is disabled on this system" hatası verirse bir kez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` çalıştırıp komutu tekrarlayın.

Paket kurulumu birkaç dakika sürebilir; bu sırada terminalde yeni satır görünmeyebilir.

Arayüz tarayıcıda açılır (açılmazsa `http://localhost:8501`).

> **Not:** Arayüz `python app.py` ile açılmaz. Bu komut sadece "missing ScriptRunContext" uyarıları basıp kapanır. Streamlit uygulaması her zaman `python -m streamlit run app.py` ile başlatılır.

## 1 dakikada deneyin

1. **Şema karşılaştırma** sekmesinde **Örnek demo: Cranfield sorgu 67** butonuna basın. Aynı sorguda ltc.ntc ilk 10'da 6 ilgili doküman bulur (P@10 = 0,60), basit tf·idf (ntn.ntn) hiç bulamaz (0,00).
2. **Arama** sekmesine geçin, **SMART şeması** kutusundan `ltu.ntc` seçin. Altında **Slope** kaydırıcısı çıkar.
3. Slope'u 0 yapın: uzunluk düzeltmesi kalkar, uzun ve ilgisiz bir doküman ilk sıraya çıkar (P@10 = 0,10). 1 yapın: sonuç ltc.ntc ile aynı olur (P@10 = 0,60).
4. **Deney sonuçları** sekmesi, 225 test sorgusunun tamamı birlikte değerlendirilerek önceden hazırlanmış tablo ve grafikleri gösterir. Her sorgu için ayrı grafik yoktur; soldaki ayarlar bu sekmeyi değiştirmez.

**✅ ne demek?** Soldaki **Cranfield sorgusu** kutusundan hazır bir sorgu seçtiğinizde, uzmanların o sorgu için ilgili olarak işaretlediği dokümanların yanında ✅ görünür. P@10 da bu işaretlere göre hesaplanır.

**Kendi sorgunuzu denemek için** soldaki **Cranfield sorgusu** kutusundan **— serbest arama —** seçeneğini seçin, ardından sayfanın üstündeki **Sorgu** kutusuna yazın. Dokümanlar İngilizce olduğu için sorguyu da İngilizce yazın (ör. `heat transfer in boundary layer`). Serbest aramada ✅ ve P@10 gösterilmez, çünkü yazdığınız sorgunun doğru cevapları önceden etiketlenmemiştir.

![Şema karşılaştırma sekmesi](figures/arayuz_karsilastirma.png)

## Ekip ve modüller

| İş paketi | Dosyalar | Sorumlu |
|---|---|---|
| 1. Arama motoru | `vsm/data_loader.py`, `vsm/preprocessing.py`, `vsm/index.py`, `vsm/weighting.py`, `vsm/search.py`, `cli.py` | Utku Kutlu (ekip lideri) |
| 2. Değerlendirme ve deneyler | `vsm/evaluation.py`, `experiments/run_experiments.py`, `tests/test_vsm.py` | Alper Muhammed Karhan (deneylerin son sürümünün çalıştırılması, D5'teki lnc.ltc - nnc.atc testi, D7 anlamlılık testleri, D6 sorgu incelemesi, Recall ve R-Precision testleri, sonuçların doğrulanması ve yorumu), Utku Kutlu (deney ve test kodu), Utku Kutlu ve Kadir Burak (D7-D8 deneyleri) |
| 3. Web arayüzü | `app.py`, `.streamlit/config.toml` | Utku Kutlu (işlevler), Kadir Burak (tasarım) |
| 4. Rapor ve dokümantasyon | Proje raporu, `README.md` | Kadir Burak (ilk sürüm, biçim, kurulum testi, arayüz görüntüleri), Utku Kutlu ve Kadir Burak (D7-D8 bölümleri), Utku Kutlu (son düzenleme) |

## Veri seti neden İngilizce?

Projede bilgi erişim alanının standart test koleksiyonu olan **Cranfield** kullanıldı: 1400 aerodinamik makale özeti, 225 sorgu ve her sorgu için uzmanlarca işaretlenmiş ilgili dokümanlar. Arama sonuçlarında görünen doküman başlıkları ve özetleri, Cranfield sorguları ve ilgililik etiketleri bu koleksiyonun orijinal İngilizce içeriğidir.

Bu koleksiyonun seçilmesinin sebebi, ilgililik etiketlerinin hazır olmasıdır. ltc.ntc ile basit tf·idf'i P@10, nDCG@10 ve MAP gibi metriklerle nesnel olarak karşılaştırabilmek için her sorgunun doğru cevaplarının önceden bilinmesi gerekir; Cranfield bu etiketleri hazır sunan, küçük boyutlu ve serbestçe erişilebilen bir koleksiyondur. Ayrıca Cranfield sonuçları literatürdeki çalışmalarla karşılaştırılabilir. Metin İngilizce olduğu için ön işlemede İngilizce için tasarlanmış Porter Stemmer kullanıldı; arayüz, kod açıklamaları, README ve rapor Türkçedir.

Arama kutusuna da İngilizce sorgu yazılmalıdır (ör. `heat transfer in boundary layer`).

## Proje şartları ve karşılandığı yer

| Katalog şartı | Nerede |
|---|---|
| Doküman ve sorguları vektör uzayında temsil, TF-IDF + kosinüs ile sıralı sonuç | `vsm/search.py` → `VSMSearcher.search()` |
| Logaritmik tf: 1 + log10(tf) | `vsm/weighting.py` → `tf_weight(..., "l")` |
| idf = log10(N / df) | `vsm/weighting.py` → `df_weight(..., "t")` |
| L2 (Öklid) normalizasyonu | `vsm/weighting.py` → `l2_norm()`, `weigh_vector(..., norm="c")` |
| Kosinüs benzerliği | birim vektörlerin nokta çarpımı: `dot_product()`, `VSMSearcher.similarity()` |
| **Görev 1:** Seyrek matris biçiminde TF-IDF matrisi | `vsm/index.py` → `TfidfMatrix` (scipy CSR, 1400 × 4671, %98,7 sıfır) |
| **Görev 2:** Sorgu vektörü + doküman vektörleriyle nokta çarpım | `VSMSearcher.query_weights()`, `score_all()` (M · qᵀ = her doküman için bir nokta çarpım), `similarity()` (açık nokta çarpım) |
| **Görev 3:** SMART şemaları (ltc.ntc, nnc.atc) | `vsm/weighting.py` → `Scheme.parse("ltc.ntc")`; 9 şema hazır, her `ddd.qqq` kombinasyonu çalışır |
| **Deney:** ltc.ntc vs basit tf·idf, ilk 10 sonuç kalitesi | D0: `results/d0_ana_deney_ilk10.csv`, `d0_ana_deney_anlamlilik.csv`, `figures/d0_ana_deney_ilk10.png`; P@10 farkının en büyük olduğu sorgular D6: `results/d6_sorgu_incelemesi.csv` |
| **Deney:** L2 normalizasyonunun uzun belgelere sağladığı adalet | D2: `results/d2_uzunluk_adaleti.csv`, `d2_grup_recall.csv`, `d2_ilk10_ort_uzunluk.json`, `figures/d2_uzunluk_adaleti.png` |
| **Teslim:** Çalışır arama arayüzü / CLI | `app.py` (Streamlit, 3 sekme: arama, yan yana şema karşılaştırma, deney sonuçları), `cli.py` |
| **Teslim:** SMART şemalarının karşılaştırma raporu | Proje raporu + `results/` tabloları + `figures/` grafikleri |

Doğruluk testi: `tests/test_vsm.py` ltc.ntc, nnc.atc ve ntn.ntn sonuçlarını, `weighting.py`'yi hiç kullanmayan bağımsız bir ders kitabı hesabıyla 5 gerçek sorguda birebir karşılaştırır. Ayrıca matris çarpımının açık nokta çarpımıyla aynı sonucu verdiğini ve çalışma sorularındaki Problem 3'ün elle çözümünü doğrular.

## Ön Koşullar

- **Python:** `3.10` veya üzeri (3.12 ile test edildi)
- **Git:** Depoyu klonlamak için kurulu olmalıdır
- **Ek sistem bağımlılıkları:** Yok
- **Ortam değişkenleri:** Yok. API anahtarı kullanılmadığı için `.env` dosyası gerekmez.

İnternet bağlantısı sadece projeyi indirmek ve paketleri kurmak için gerekir.

## Kurulum

Adımları sırayla izleyin. Python ve Git kuruluysa 2. adımdan başlayabilirsiniz.

### 1. Python'u kur

Önce Python kurulu mu kontrol et:

```bash
python --version
```

`Python 3.10` veya üstü bir sürüm yazıyorsa 2. adıma geç. Yazmıyorsa:

- **Windows:** Terminalde (PowerShell)
  ```bash
  winget install Python.Python.3.12
  ```
  ya da [Python 3.12.10 sayfasındaki](https://www.python.org/downloads/release/python-31210/) "Windows installer (64-bit)" dosyasını indir ve kurulumun ilk ekranında **"Add python.exe to PATH"** kutusunu işaretle.
- **macOS:** `brew install python@3.12` ya da python.org'dan indir.
- **Linux:** Dağıtımın paket yöneticisiyle (`sudo apt install python3 python3-pip python3-venv`).

Kurulumdan sonra terminali (VS Code kullanıyorsan VS Code'u) **kapatıp yeniden aç** ve `python --version` ile tekrar kontrol et.

> Windows'ta kurulumdan sonra hâlâ "Python bulunamadı" yazıyorsa: Ayarlar → Uygulamalar → Gelişmiş uygulama ayarları → **Uygulama yürütme diğer adları** → `python.exe` ve `python3.exe` seçeneklerini kapat. macOS ve Linux'ta komut `python` yerine `python3` olabilir.

### 2. Projeyi indir

`git --version` bir sürüm yazmıyorsa önce Git'i kur: Windows'ta `winget install Git.Git`, macOS'ta `xcode-select --install`, Linux'ta `sudo apt install git`.

```bash
git clone https://github.com/UtkuKK/vsm-tfidf-arama-motoru
cd vsm-tfidf-arama-motoru
```

Git kullanmadan da indirebilirsin: GitHub sayfasında **Code → Download ZIP**, sonra ZIP'i aç ve terminalde açılan klasöre `cd` ile gir.

Sonraki bütün komutlar bu `vsm-tfidf-arama-motoru` klasöründe çalıştırılır.

### 3. Sanal ortam oluştur ve etkinleştir

Sanal ortam, paketleri sadece bu projeye kurar; bilgisayardaki diğer Python projelerini etkilemez. Ortam `.venv` klasöründe tutulur (`.gitignore` bu klasörü dışarıda bırakır).

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

PowerShell "running scripts is disabled on this system" hatası verirse bir kez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` çalıştırıp tekrar dene. Komut İstemi (cmd) kullanıyorsan etkinleştirme komutu `.venv\Scripts\activate.bat` olur.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Etkinleştirince satırın başında `(.venv)` görünür. Bundan sonra her işletim sisteminde komut `python`'dur. Terminali her kapatıp açtığında projeye dönmek için sadece etkinleştirme komutunu tekrar çalıştırman yeterli; ortamdan çıkmak için `deactivate`.

### 4. Paketleri kur

Sanal ortam etkinken:

```bash
python -m pip install -r requirements.txt
```

Bu komut `requirements.txt` içindeki paketleri (numpy, scipy, pandas, matplotlib, nltk, streamlit, pytest) tek seferde kurar. Bir kez yapılması yeterlidir.

### 5. Çalıştır

```bash
python -m streamlit run app.py
```

Arayüz tarayıcıda açılır (açılmazsa `http://localhost:8501`). Durdurmak için terminalde `Ctrl+C`.

> Arayüz `python app.py` ile **açılmaz**: bu komut sadece "missing ScriptRunContext" uyarıları basıp kapanır. Streamlit uygulamaları `python -m streamlit run app.py` ile başlatılır.

Komut satırı arayüzü, deneyler ve testler için aşağıdaki **Çalıştırma** tablosuna bakın.

## Veri ve Model Hazırlığı

Hazırlık adımı yoktur. Cranfield koleksiyonu `data/cranfield/` klasöründe repoyla birlikte gelir. Ayrı bir model dosyası kullanılmaz; indeks ve TF-IDF matrisi program her başladığında bu veriden otomatik kurulur.

## Çalıştırma

| Ne | Komut |
|---|---|
| Web arayüzü | `python -m streamlit run app.py` (tarayıcıda otomatik açılır) |
| Komut satırından arama | `python cli.py "flutter of wings at supersonic speed"` |
| Şema seçerek arama | `python cli.py "heat transfer" --scheme nnc.atc --k 5` |
| Skor dökümüyle arama | `python cli.py "boundary layer" --explain` |
| ltc.ntc ile basit tf·idf yan yana (Cranfield sorgusu 67) | `python cli.py --qid 67 --compare ntn.ntn` (arayüzde: Şema karşılaştırma → **Örnek demo**) |
| Pivoted normalizasyonla arama | `python cli.py "wing flutter" --scheme ltu.ntc --slope 0.7` |
| Tüm deneyler | `python experiments/run_experiments.py` (bilgisayara göre 10-30 sn) |
| Testler | `python -m pytest -q` (veya `python tests/test_vsm.py`) |

**Beklenen çıktı:**

- **Web arayüzü:** Tarayıcıda `http://localhost:8501` adresinde üç sekmeli arama ekranı açılır.
- **Komut satırı:** Önce `İndeks hazır: 1400 doküman, 4671 terim.` satırı, ardından sıralı sonuçlar yazılır.
- **Deneyler:** Tablolar `results/`, grafikler `figures/` klasörüne yazılır.
- **Testler:** `17 passed` görünür.

Geçersiz bir argümanda (`--qid` 1-225 dışında, tanınmayan `--scheme`/`--compare` kodu, 0-1 dışında `--slope`, 1'den küçük `--k`) `cli.py` kısa bir Türkçe hata mesajı basar ve 2 koduyla çıkar.

## Pivoted normalizasyon (SMART "u")

SMART kodunun 3. harfi `u` olduğunda doküman vektörü L2 uzunluğuna değil, Singhal, Buckley ve Mitra'nın (1996) pivoted uzunluk normalizasyonuna göre bölünür:

```
w(t, d) = ağırlık(t, d) / [ (1 - slope) · pivot + slope · |v(d)| ]
```

- `|v(d)|`: dokümanın normalize edilmemiş ağırlık vektörünün L2 (Öklid) uzunluğu (aynı tf ve idf harfleriyle; ör. `ltu` için `ltn` vektörü).
- `pivot`: tüm dokümanların `|v(d)|` değerlerinin ortalaması.
- `slope`: 0 ile 1 arasında, **varsayılan 0.6**. `slope = 1` iken bölen `|v(d)|` olur ve sonuç `c` (cosine) ile aynıdır; `slope = 0` iken her doküman aynı sabite (pivot) bölünür ve sıralama `n` (normalizasyonsuz) ile aynıdır.

> Not: Manning Şekil 6.15'te `u` *pivoted unique* (benzersiz terim sayısı) demektir; bu projede `u`, L2 uzunluğuna uygulanan pivoted normalizasyon için kullanılır.

`u` sadece doküman tarafında kullanılabilir; sorgu üçlüsünde (ör. `ltc.ntu`) Türkçe bir hata verilir. Arayüzde iki hazır şema vardır:

| Şema | Doküman | Sorgu |
|---|---|---|
| `ltu.ntc` | log tf · idf, pivoted norm | ham tf · idf, cosine |
| `lnu.ltc` | log tf (idf yok), pivoted norm | log tf · idf, cosine |

Komut satırında slope `--slope` ile verilir:

```bash
python cli.py "wing flutter" --scheme ltu.ntc --slope 0.7
python cli.py --qid 67 --scheme ltu.ntc --compare ltc.ntc --slope 0.6
```

Arayüzde `u` şeması seçildiğinde slope kaydırıcısı görünür. Bu şemaların Cranfield üzerindeki karşılaştırma deneyi D8'dir (aşağıda).

## Proje yapısı

```
vsm-tfidf-arama-motoru/
├── vsm/                      # Arama motoru kütüphanesi
│   ├── data_loader.py        # Cranfield dokümanları, sorguları, qrels
│   ├── preprocessing.py      # küçük harf, RegEx tokenization, stop-word, Porter stemming
│   ├── weighting.py          # SMART: tf (n,l,a,b) · df (n,t,p) · norm (n,c,u); nokta çarpım, L2 norm
│   ├── index.py              # Ters indeks + seyrek (CSR) TF-IDF matrisi
│   ├── search.py             # Sorgu vektörü, nokta çarpım / kosinüs skoru, top-K
│   └── evaluation.py         # P@k, R@k, MRR, S@k, AP/MAP, R-Prec, nDCG@k, 11 noktalı P-R
├── experiments/run_experiments.py   # D0-D8 deneyleri
├── results/                  # deney tabloları (CSV/JSON)
├── figures/                  # deney grafikleri ve arayüz görüntüleri (PNG)
├── tests/test_vsm.py         # birim + bağımsız doğrulama testleri
├── data/cranfield/           # 1400 doküman, 225 sorgu, ilgililik etiketleri
├── .streamlit/config.toml    # Streamlit ayarları (e-posta sorusu ve kullanım istatistiği kapalı)
├── app.py                    # Streamlit web arayüzü
├── cli.py                    # Komut satırı arayüzü
├── requirements.txt          # Python paketleri
├── Proje_Raporu.pdf          # Teknik proje raporu
├── .gitignore                # repoya eklenmeyen dosyalar
└── README.md
```

## Ana deney sonucu (225 sorgu, ilk 10 sonuç)

"Basit tf·idf" = **ntn.ntn**: ham tf × idf, log yok, normalizasyon yok.

| Metrik | basit tf·idf (ntn.ntn) | ltc.ntc | Fark | Anlamlı mı? (p < 0,05) |
|---|---|---|---|---|
| P@10 | 0,190 | 0,213 | +%12,1 | evet (t: 0,006 · Wilcoxon: 0,012) |
| nDCG@10 | 0,309 | 0,344 | +%11,1 | t-testinde evet (0,021), Wilcoxon'da sınırda (0,083) |
| MRR@10 | 0,454 | 0,467 | +%2,8 | – |
| S@10 | 0,796 | 0,818 | +2,2 puan | – |

L2 normalizasyonu olmadan uzun dokümanların ilgili olanları ilk 10'a 4,7 kat daha kolay giriyor (en uzun grupta Recall@10 0,43, en kısa grupta 0,09). ltc.ntc bu farkı 1,9 kata indiriyor ama yönünü çeviriyor; en adil dağılım ntc.ntc'de (1,2 kat). Dokuz temel şema arasında en yüksek MAP lnc.ltc'de (0,301), ama ikinci sıradaki nnc.atc (0,298) ve üçüncü sıradaki ntc.ntc (0,291) ile farkı anlamlı değil (D5). Pivoted lnu.ltc (D8) MAP'i 0,309'a çıkarıyor, ancak lnc.ltc'den farkı da anlamlı değil. Ayrıntılar proje raporunda.

## D7 - Log tf ve L2 normalizasyonunun ayrı etkisi (225 sorgu)

Dört şemada da sorgu tarafı `ntc`; doküman tarafında tf bileşeni (ham / log) ve L2 normalizasyonu (yok / var) değişir. Dosyalar: `results/d7_logtf_l2.csv`, `results/d7_anlamlilik.csv`, `figures/d7_logtf_l2.png`.

| Şema | tf | Doküman L2 | P@10 | nDCG@10 | MAP |
|---|---|---|---|---|---|
| `ntn.ntc` | ham | yok | 0,190 | 0,309 | 0,243 |
| `ltn.ntc` | log | yok | 0,201 | 0,335 | 0,268 |
| `ntc.ntc` | ham | L2 | 0,232 | 0,369 | 0,291 |
| `ltc.ntc` | log | L2 | 0,213 | 0,344 | 0,272 |

**Anlamlılık testi** (sorgu bazında AP üzerinden eşleştirilmiş t-testi ve Wilcoxon; Holm düzeltmesi bu tablodaki 4 karşılaştırma üzerinde, t-testi ve Wilcoxon için ayrı ayrı uygulandı; "Anlamlı" sütunu iki testin Holm düzeltmeli p'sinin de 0,05'in altında olmasını ifade eder):

| Etki | A | B | MAP A | MAP B | Fark | A iyi / B iyi / eşit | t p (ham) | t p (Holm) | Wilcoxon p (ham) | Wilcoxon p (Holm) | Anlamlı (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| log tf, L2 yokken | ltn.ntc | ntn.ntc | 0,268 | 0,243 | +0,0245 | 120 / 98 / 7 | 0,000626 | 0,00188 | 0,00206 | 0,00411 | evet |
| L2, ham tf varken | ntc.ntc | ntn.ntc | 0,291 | 0,243 | +0,0475 | 146 / 74 / 5 | 4,43e-06 | 1,77e-05 | 1,59e-07 | 6,36e-07 | evet |
| L2, log tf varken | ltc.ntc | ltn.ntc | 0,272 | 0,268 | +0,0042 | 118 / 103 / 4 | 0,655 | 0,655 | 0,712 | 0,712 | hayır |
| log tf, L2 varken | ltc.ntc | ntc.ntc | 0,272 | 0,291 | -0,0188 | 83 / 134 / 8 | 0,00315 | 0,00631 | 0,000663 | 0,00199 | evet |

Normalizasyon yokken log tf, ham tf varken de L2 MAP'i anlamlı olarak artırıyor. Ancak log tf varken L2 eklemenin getirdiği +0,004'lük fark anlamlı değil, L2 varken log tf eklemek ise MAP'i anlamlı olarak düşürüyor. Yani bu veri setinde iki bileşenin etkisi birbirine eklenmiyor.

## D8 - Pivoted normalizasyon (ltu.ntc, lnu.ltc)

Slope 0,0-1,0 arasında 0,1 adımla tarandı. Oran sütunu: D2'deki beş uzunluk grubunda ilgili dokümanların Recall@10 değerlerinin en yükseğinin en düşüğüne oranı. Dosyalar: `results/d8_pivoted_slope.csv`, `results/d8_cv_secilen_slope.csv`, `results/d8_cv_anlamlilik.csv`, `figures/d8_pivoted_slope.png`.

**Slope taraması (225 sorgunun tamamı):**

| slope | ltu.ntc P@10 | ltu.ntc nDCG@10 | ltu.ntc MAP | ltu.ntc oran | lnu.ltc P@10 | lnu.ltc nDCG@10 | lnu.ltc MAP | lnu.ltc oran |
|---|---|---|---|---|---|---|---|---|
| 0,0 | 0,201 | 0,335 | 0,268 | 2,41 | 0,206 | 0,345 | 0,273 | 2,87 |
| 0,1 | 0,207 | 0,342 | 0,272 | 1,99 | 0,213 | 0,356 | 0,283 | 2,31 |
| 0,2 | 0,212 | 0,349 | 0,278 | 1,61 | 0,221 | 0,365 | 0,290 | 1,95 |
| 0,3 | 0,219 | 0,355 | 0,280 | 1,37 | 0,224 | 0,371 | 0,297 | 1,69 |
| 0,4 | 0,222 | 0,359 | 0,282 | 1,24 | 0,228 | 0,376 | 0,299 | 1,38 |
| 0,5 | 0,222 | 0,359 | 0,284 | 1,16 | 0,230 | 0,382 | 0,305 | 1,24 |
| 0,6 | 0,219 | 0,359 | 0,287 | 1,19 | 0,229 | 0,383 | 0,307 | 1,15 |
| 0,7 | 0,219 | 0,360 | 0,287 | 1,29 | 0,234 | 0,387 | 0,309 | 1,22 |
| 0,8 | 0,222 | 0,359 | 0,282 | 1,41 | 0,231 | 0,382 | 0,307 | 1,43 |
| 0,9 | 0,219 | 0,355 | 0,279 | 1,65 | 0,232 | 0,384 | 0,307 | 1,60 |
| 1,0 | 0,213 | 0,344 | 0,272 | 1,88 | 0,233 | 0,380 | 0,301 | 1,71 |

**Çapraz doğrulama:** Sorgular sabit seed (42) ile karıştırılıp 5 kata bölündü. Her katta slope, kalan 4 katın (eğitim) MAP'ine göre seçildi (eşitlikte küçük slope) ve yalnızca o katın test sorgularına uygulandı. Aşağıdaki karşılaştırmada her sorgunun değeri, o sorguyu içermeyen katlarda seçilen slope ile elde edildi.

| Kat | Test sorgu | ltu.ntc seçilen slope | ltu.ntc eğitim MAP | ltu.ntc test MAP | lnu.ltc seçilen slope | lnu.ltc eğitim MAP | lnu.ltc test MAP |
|---|---|---|---|---|---|---|---|
| 1 | 45 | 0,6 | 0,278 | 0,323 | 0,7 | 0,302 | 0,337 |
| 2 | 45 | 0,6 | 0,289 | 0,281 | 0,7 | 0,309 | 0,310 |
| 3 | 45 | 0,6 | 0,287 | 0,289 | 0,7 | 0,307 | 0,318 |
| 4 | 45 | 0,7 | 0,294 | 0,260 | 0,7 | 0,315 | 0,286 |
| 5 | 45 | 0,7 | 0,290 | 0,275 | 0,7 | 0,313 | 0,294 |

**Çapraz doğrulanmış pivoted şemaların karşılaştırması** (sorgu bazında eşleştirilmiş t-testi ve Wilcoxon; Holm düzeltmesi bu tablodaki karşılaştırmalar üzerinde, t-testi ve Wilcoxon için ayrı ayrı uygulandı; "Anlamlı" sütunu iki testin Holm düzeltmeli p'sinin de 0,05'in altında olmasını ifade eder):

| A | B | Metrik | A ort. | B ort. | Fark | A iyi / B iyi / eşit | t p (ham) | t p (Holm) | Wilcoxon p (ham) | Wilcoxon p (Holm) | Anlamlı (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ltu.ntc (CV) | ltc.ntc | P@10 | 0,219 | 0,213 | +0,0058 | 37 / 23 / 165 | 0,118 | 0,589 | 0,431 | 1 | hayır |
| ltu.ntc (CV) | ltc.ntc | nDCG@10 | 0,359 | 0,344 | +0,0152 | 97 / 62 / 66 | 0,00861 | 0,0689 | 0,00789 | 0,0631 | hayır |
| ltu.ntc (CV) | ltc.ntc | AP | 0,286 | 0,272 | +0,0135 | 130 / 83 / 12 | 0,00262 | 0,0236 | 0,00101 | 0,0091 | evet |
| ltu.ntc (CV) | ntc.ntc | P@10 | 0,219 | 0,232 | -0,0133 | 40 / 57 / 128 | 0,0309 | 0,217 | 0,0135 | 0,0943 | hayır |
| ltu.ntc (CV) | ntc.ntc | nDCG@10 | 0,359 | 0,369 | -0,0099 | 80 / 97 / 48 | 0,245 | 0,959 | 0,179 | 0,715 | hayır |
| ltu.ntc (CV) | ntc.ntc | AP | 0,286 | 0,291 | -0,0053 | 101 / 112 / 12 | 0,379 | 0,959 | 0,363 | 1 | hayır |
| lnu.ltc (CV) | lnc.ltc | P@10 | 0,234 | 0,233 | +0,0009 | 26 / 24 / 175 | 0,79 | 0,959 | 0,603 | 1 | hayır |
| lnu.ltc (CV) | lnc.ltc | nDCG@10 | 0,387 | 0,380 | +0,0068 | 90 / 71 / 64 | 0,24 | 0,959 | 0,142 | 0,71 | hayır |
| lnu.ltc (CV) | lnc.ltc | AP | 0,309 | 0,301 | +0,0084 | 117 / 97 / 11 | 0,0889 | 0,533 | 0,0376 | 0,226 | hayır |

## Deney yorumu

- **En iyi şema hangisi?** En yüksek MAP lnc.ltc'de (0,301), ancak ikinci sıradaki nnc.atc (0,298) ile farkı α = 0,05 düzeyinde anlamlı değil (D5, Holm düzeltmeli t-testi p = 0,633, Wilcoxon p = 0,659). Bu yüzden lnc.ltc'ye kesin olarak en iyi şema denemez.
- **ltc.ntc basit tf·idf'i geçiyor mu?** P@10'da evet (D0). MAP'te de ortalaması daha yüksek, ancak D5'te Holm düzeltmesinden sonra t-testi anlamlı (p = 0,0366), Wilcoxon ise α = 0,05 sınırının hemen üstünde (p = 0,0518). MAP için kanıt bu yüzden kesin değil.
- **Kazanç nereden geliyor?** Daha çok L2 normalizasyonundan. Tek başına L2 MAP'i 0,243'ten 0,291'e, tek başına log tf 0,268'e çıkarıyor; beklenenin aksine ikisi birlikte 0,272'de kalarak tek başına L2'nin gerisinde kalıyor (D7). Yani bu veri setinde iki yöntemin etkisi birbirine eklenmiyor.
- **Slope ne yapıyor?** 0'a yakınken uzun dokümanlar, 1'e yakınken kısa dokümanlar öne çıkıyor. MAP 0,6-0,7 civarında en yüksek değerine ulaşıyor (D8).

## Test edilen ortam

Proje, Python'un kurulu olmadığı bir bilgisayarda bu README izlenerek sıfırdan kuruldu ve denendi: Windows 10 (22H2), Python 3.12.10. Arayüz çalıştı, testlerin tamamı geçti.
