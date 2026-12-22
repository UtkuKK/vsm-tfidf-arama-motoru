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

Arayüz tarayıcıda açılır (açılmazsa `http://localhost:8501`).

> **Not:** Arayüz `python app.py` ile açılmaz. Bu komut sadece "missing ScriptRunContext" uyarıları basıp kapanır. Streamlit uygulaması her zaman `python -m streamlit run app.py` ile başlatılır.

## Ekip ve modüller

| Modül | Dosyalar | Sorumlu |
|---|---|---|
| 1. Veri, ön işleme, indeks ve arayüz | `vsm/data_loader.py`, `vsm/preprocessing.py`, `vsm/index.py` (InvertedIndex), `app.py`, `cli.py` | Kadir Burak |
| 2. Ağırlıklandırma ve arama | `vsm/weighting.py`, `vsm/index.py` (TfidfMatrix), `vsm/search.py` | Utku Kutlu (ekip lideri) |
| 3. Değerlendirme ve deneyler | `vsm/evaluation.py`, `experiments/run_experiments.py`, `tests/test_vsm.py` | Alper Muhammed Karhan |

## Veri seti neden İngilizce?

Projede bilgi erişim alanının standart test koleksiyonu olan **Cranfield** kullanıldı: 1400 aerodinamik makale özeti, 225 sorgu ve her sorgu için uzmanlarca işaretlenmiş ilgili dokümanlar. Arama sonuçlarında görünen doküman başlıkları ve özetleri, Cranfield sorguları ve ilgililik etiketleri bu koleksiyonun orijinal İngilizce içeriğidir.

Bu koleksiyonun seçilmesinin sebebi, ilgililik etiketlerinin hazır olmasıdır. ltc.ntc ile basit tf·idf'i P@10, nDCG@10 ve MAP gibi metriklerle nesnel olarak karşılaştırabilmek için her sorgunun doğru cevaplarının önceden bilinmesi gerekir; bu tür etiketlere sahip standart bir Türkçe koleksiyon bulunmamaktadır. Ayrıca Cranfield sonuçları literatürdeki çalışmalarla karşılaştırılabilir. Metin İngilizce olduğu için ön işlemede İngilizce için tasarlanmış Porter Stemmer kullanıldı; arayüz, kod açıklamaları, README ve rapor Türkçedir.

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
| **Deney:** ltc.ntc vs basit tf·idf, ilk 10 sonuç kalitesi | D0: `results/d0_ana_deney_ilk10.csv`, `d0_ana_deney_anlamlilik.csv`, `figures/d0_ana_deney_ilk10.png` |
| **Deney:** L2 normalizasyonunun uzun belgelere sağladığı adalet | D2: `results/d2_uzunluk_adaleti.csv`, `d2_grup_recall.csv`, `d2_ilk10_ort_uzunluk.json`, `figures/d2_uzunluk_adaleti.png` |
| **Teslim:** Çalışır arama arayüzü / CLI | `app.py` (Streamlit, 3 sekme: arama, yan yana şema karşılaştırma, deney sonuçları), `cli.py` |
| **Teslim:** SMART şemalarının karşılaştırma raporu | Proje raporu + `results/` tabloları + `figures/` grafikleri |

Doğruluk testi: `tests/test_vsm.py` ltc.ntc, nnc.atc ve ntn.ntn sonuçlarını, `weighting.py`'yi hiç kullanmayan bağımsız bir ders kitabı hesabıyla 5 gerçek sorguda birebir karşılaştırır. Ayrıca matris çarpımının açık nokta çarpımıyla aynı sonucu verdiğini ve çalışma sorularındaki Problem 3'ün elle çözümünü doğrular.

## Kurulum

Proje **Python 3.10 veya üstü** gerektirir (Python 3.12 ile test edildi). İnternet bağlantısı sadece projeyi indirmek ve paketleri kurmak için gerekir; veri seti proje klasörünün içindedir. Adımları sırayla izleyin.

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
  ya da [python.org/downloads](https://www.python.org/downloads/) adresinden Python 3.12'yi indir ve kurulumun ilk ekranında **"Add python.exe to PATH"** kutusunu işaretle.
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

## Çalıştırma

| Ne | Komut |
|---|---|
| Web arayüzü | `python -m streamlit run app.py` (tarayıcıda otomatik açılır) |
| Komut satırından arama | `python cli.py "flutter of wings at supersonic speed"` |
| Şema seçerek arama | `python cli.py "heat transfer" --scheme nnc.atc --k 5` |
| Skor dökümüyle arama | `python cli.py "boundary layer" --explain` |
| ltc.ntc ile basit tf·idf yan yana (Cranfield sorgusu 67) | `python cli.py --qid 67 --compare ntn.ntn` (arayüzde: Şema karşılaştırma → **Örnek demo**) |
| Pivoted normalizasyonla arama | `python cli.py "wing flutter" --scheme ltu.ntc --slope 0.7` |
| Tüm deneyler | `python experiments/run_experiments.py` (~10 sn) |
| Testler | `python -m pytest -q` (veya `python tests/test_vsm.py`) |

Geçersiz bir argümanda (`--qid` 1-225 dışında, tanınmayan `--scheme`/`--compare` kodu, 0-1 dışında `--slope`, 1'den küçük `--k`) `cli.py` kısa bir Türkçe hata mesajı basar ve 2 koduyla çıkar.

## Pivoted normalizasyon (SMART "u")

SMART kodunun 3. harfi `u` olduğunda doküman vektörü L2 uzunluğuna değil, Singhal, Buckley ve Mitra'nın (1996) pivoted uzunluk normalizasyonuna göre bölünür:

```
w(t, d) = ağırlık(t, d) / [ (1 - slope) · pivot + slope · |v(d)| ]
```

- `|v(d)|`: dokümanın normalize edilmemiş ağırlık vektörünün L2 (Öklid) uzunluğu (aynı tf ve idf harfleriyle; ör. `ltu` için `ltn` vektörü).
- `pivot`: tüm dokümanların `|v(d)|` değerlerinin ortalaması.
- `slope`: 0 ile 1 arasında, **varsayılan 0.6**. `slope = 1` iken bölen `|v(d)|` olur ve sonuç `c` (cosine) ile aynıdır; `slope = 0` iken her doküman aynı sabite (pivot) bölünür ve sıralama `n` (normalizasyonsuz) ile aynıdır.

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

Arayüzde `u` şeması seçildiğinde slope kaydırıcısı görünür. Bu şemaların Cranfield üzerindeki karşılaştırma deneyi henüz yapılmadı; `results/` klasöründe sonuçları yoktur.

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
├── experiments/run_experiments.py   # D0-D6 deneyleri
├── results/                  # deney tabloları (CSV/JSON)
├── figures/                  # deney grafikleri (PNG)
├── tests/test_vsm.py         # birim + bağımsız doğrulama testleri
├── data/cranfield/           # 1400 doküman, 225 sorgu, ilgililik etiketleri
├── .streamlit/config.toml    # Streamlit ayarları (e-posta sorusu ve kullanım istatistiği kapalı)
├── app.py                    # Streamlit web arayüzü
├── cli.py                    # Komut satırı arayüzü
└── requirements.txt          # Python paketleri
```

## Ana deney sonucu (225 sorgu, ilk 10 sonuç)

"Basit tf·idf" = **ntn.ntn**: ham tf × idf, log yok, normalizasyon yok.

| Metrik | basit tf·idf (ntn.ntn) | ltc.ntc | Fark | Anlamlı mı? (p < 0,05) |
|---|---|---|---|---|
| P@10 | 0,190 | 0,213 | +%12,1 | evet (t: 0,006 · Wilcoxon: 0,012) |
| nDCG@10 | 0,309 | 0,344 | +%11,1 | t-testinde evet (0,021), Wilcoxon'da sınırda (0,083) |
| MRR@10 | 0,454 | 0,467 | +%2,8 | – |
| S@10 | 0,796 | 0,818 | +2,2 puan | – |

L2 normalizasyonu olmadan uzun dokümanların ilgili olanları ilk 10'a 4,7 kat daha kolay giriyor (en uzun grupta Recall@10 0,43, en kısa grupta 0,09). ltc.ntc bu farkı 1,9 kata indiriyor ama yönünü çeviriyor; en adil dağılım ntc.ntc'de (1,2 kat). Tüm şemalar arasında en yüksek MAP lnc.ltc'de (0,301). Ayrıntılar proje raporunda.
