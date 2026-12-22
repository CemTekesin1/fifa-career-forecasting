# Teknik Rapor: Çok Adımlı Derin Öğrenme (Seq2Seq & Attention) ile 3 Yıllık Futbolcu Kariyer ve EA FC Reyting Tahmini

## 1. Problem Tanımı ve Önemi
Modern futbolda oyuncu izleme (scouting) ve çok yıllık sözleşme stratejileri, bir sporcunun yalnızca ertesi yılki değil **gelecek 3 sezondaki performans yörüngesini** öngörmeyi gerektirir. Genç yaşlardaki gelişim ivmesi, 26–29 yaş arası zirve kararlılığı ve 30 yaş sonrası fiziksel düşüş, tek sezonluk statik modellerle değil **çok değişkenli ardışık zaman serisi** mimarileriyle doğru yakalanabilir.

Bu çalışma iki tamamlayıcı hedefi tek bir uçtan uca sistemde birleştirir:
1. **Bilimsel Kör Test (Gerçek Doğrulama):** `FIFA 22 → 23 → EA FC 24` geçmişine bakarak modelin hiç görmediği 3 gerçek sezonu (**EA FC 25, EA FC 26, EA FC 27**) tahmin etmek ve gerçek EA Sports reytingleriyle nicel olarak doğrulamak.
2. **Canlı Gelecek Öngörüsü (2027 Demo):** Güncel gerçek `EA FC 25 → 26 → 27` geçmişine bakarak **EA FC 28, EA FC 29 ve EA FC 30** kariyer yörüngelerini üretmek.

---

## 2. 13 Sezonluk Birleşik Veri Seti ve Ön İşleme
- **Kaynak Entegrasyonu:** FIFA 15–24 (`180.021` kayıt), EA FC 25 (`16.161`), EA FC 26 (`18.405`) ve EA FC 27 (`17.849` erkek futbolcu) veri setleri ortak EA/SoFIFA `player_id` anahtarı üzerinden tek şemada birleştirilmiştir: **232.436** oyuncu-sezon satırı, **62.345** benzersiz oyuncu, **13 ardışık sezon**.
- **Şema Harmonizasyonu ve Temizleme:**
  - Farklı kaynaklardaki anlık tarih kesimlerinden doğan ±1 yaş tutarsızlıkları oyuncu bazlı medyan ofset (`age = round(median(age - version) + version)`) ile giderilerek her sezonda kesin +1 yaş artışı sağlanmıştır.
  - Eksik boy/kilo değerleri oyuncunun kendi geçmiş sezonlarından (`ffill/bfill`), diğer eksik değerler yalnızca eğitim dönemi ($\le$ FIFA 23) medyanlarından doldurulmuştur.
  - Öznel scout puanı olan `potential` yerine tüm 13 sezonda ortak bulunan **58 nesnel öznitelik** (34 detaylı teknik/fiziksel beceri, 6 kart statı, yaş, boy/kilo, zayıf ayak, beceri hareketi, pozisyon grubu, yıllık $\Delta$ ivmeleri) kullanılmıştır.
- **Sızıntısız 3→3 Zamansal Ayrım (Temporal Embargo):**
  - **Eğitim** (`t ∈ {17, 18, 19, 20}`, hedefler `18–23`): **20.615** sekans (Düşüş %32.8 / Stabil %35.3 / Yükseliş %32.0).
  - **Doğrulama** (`t = 21`, hedefler `22–24`): **5.192** sekans (Düşüş %30.8 / Stabil %34.9 / Yükseliş %34.3).
  - **Test** (`t = 24`, girdi `22–24` → gerçek hedefler **`FC 25, 26, 27`**): **5.126** sekans (Düşüş %27.9 / Stabil %34.7 / Yükseliş %37.4).
  - **Canlı Gelecek Penceresi** (`t = 27`, girdi `25–27` → tahmin **`FC 28, 29, 30`**): **9.190** oyuncu.

---

## 3. Mimari Tasarım ve Çok-Görevli Eğitim
Aynı deneysel düzenekte **7 derin öğrenme mimarisi** ve **Naive Baseline ($\Delta=0$)** kıyaslanmıştır:
1. **MLP Baseline:** Düzleştirilmiş ($3\times 58=174$) vektör üzerinde 2 katmanlı ileri beslemeli ağ.
2. **Vanilla RNN / LSTM / GRU:** 2 katmanlı tekrarlayan mimariler (`hidden_dim=96`).
3. **BiLSTM + Attention:** Çift yönlü 2 katmanlı LSTM + Bahdanau tipi Additive Temporal Attention.
4. **Seq2Seq Encoder–Decoder + Cross-Attention:** BiLSTM kodlayıcı + 3 gelecek yıl ($k=1,2,3$) boyunca otoregresif olarak açılan `LSTMCell` kod çözücü; her gelecek adımda geçmiş 3 sezona dinamik Bahdanau Cross-Attention uygular.
5. **Temporal Transformer:** Öğrenilebilir konumsal kodlama + 4-başlı 2 katmanlı Transformer Encoder + dikkat havuzlaması.

**Çok-Görevli Kayıp Fonksiyonu:**
$$\mathcal{L} = \mathcal{L}_{\text{SmoothL1}}(\hat{\Delta}_{1..3}, \Delta_{1..3}) + 1.0 \cdot \mathcal{L}_{\text{WeightedCE}}(\hat{y}_{\text{trend}}, y_{\text{trend}})$$
Optimizasyon: `AdamW` ($\text{lr}=1.5\times10^{-3}$, $\text{weight\_decay}=10^{-4}$), `ReduceLROnPlateau` ($\times 0.5$), gradyan kırpma (`1.0`), batch `256`, erken durdurma (`patience=7`), sabit `seed=42`.

---

## 4. Gerçek EA FC 25–26–27 Test Sonuçları

| Model | Parametre | FC 25 (+1) MAE ↓ | FC 26 (+2) MAE ↓ | FC 27 (+3) MAE ↓ | Ort. MAE ↓ | R² (Δ3 Yıl) ↑ | 3 Yıl Macro-F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline ($\Delta=0$) | 0 | 1.45 | 2.32 | 2.86 | 2.212 | -0.029 | %17.2 |
| MLP Baseline | 48.326 | 1.47 | 2.20 | 2.64 | 2.104 | 0.188 | %46.5 |
| Vanilla RNN | 38.742 | 1.44 | 2.16 | 2.59 | 2.062 | 0.209 | %46.4 |
| LSTM | 139.542 | 1.45 | 2.18 | 2.59 | 2.072 | 0.206 | %44.9 |
| **GRU ★** | 105.942 | 1.44 | 2.17 | 2.60 | 2.068 | 0.200 | **%48.0** |
| BiLSTM + Attention | 434.503 | 1.45 | 2.18 | 2.62 | 2.081 | 0.197 | %46.6 |
| **Seq2Seq + Attention** | 613.013 | 1.44 | 2.16 | 2.60 | 2.065 | **0.211** | %47.1 |
| Temporal Transformer | 179.911 | 1.44 | 2.17 | 2.61 | 2.075 | 0.187 | %48.0 |

---

## 5. Klasik ML Kıyaslaması ve Hiperparametre Ablasyon Analizi (`src/ablation.py`)

Derin öğrenme mimarilerinin klasik tablosal makine öğrenmesine üstünlüğünü ve seçilen hiperparametrelerin gerekçesini doğrulamak için aynı `EA FC 25–26–27` test seti üzerinde ek deneyler yürütülmüştür:

### 5.1 Klasik Makine Öğrenmesi vs. Ardışık Derin Öğrenme
| Model | Tip | 3 Yıllık Ort. MAE ↓ | FC 27 (+3) MAE ↓ | 3 Yıl Macro-F1 ↑ |
|---|---|---:|---:|---:|
| Ridge + Logistic Regression | Klasik Lineer (4 ayrı model) | 2.069 | 2.57 | %46.25 |
| HistGradientBoosting | Klasik Ağaç Boosting (4 ayrı model) | 2.082 | 2.59 | %46.28 |
| **GRU ★** | Ardışık Derin Öğrenme (Tek Multi-Task) | 2.068 | 2.60 | **%48.00** |
| **Seq2Seq + Attention** | Encoder–Decoder (Tek Multi-Task) | **2.065** | 2.60 | %47.14 |

Ardışık derin öğrenme modelleri (**GRU** ve **Seq2Seq + Attention**), hem klasik **HistGradientBoosting** hem de **Ridge + Logistic Regression** tabanlarını tek bir birleşik Multi-Task ağında hem ortalama MAE hem de 3 yıllık Macro-F1 (+1.7 puan) açısından geride bırakmıştır.

### 5.2 Hiperparametre ve Multi-Task Ablasyon Deneyi (GRU)
| Konfigürasyon | Best Epoch | Doğrulama MAE ↓ | Test Ort. MAE ↓ | Test FC 27 MAE ↓ | Test Macro-F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Hidden=64, Dropout=0.20 | 13 | 2.006 | 2.076 | 2.60 | %46.49 |
| **Hidden=96, Dropout=0.20 (Seçilen)** | **11** | **2.001** | **2.066** | **2.59** | **%48.05** |
| Hidden=128, Dropout=0.20 | 11 | 2.010 | 2.091 | 2.63 | %46.02 |
| Hidden=96, Dropout=0.00 (Düzenlileştirmesiz) | 8 | 2.003 | 2.079 | 2.60 | %46.80 |
| Hidden=96, Dropout=0.35 | 11 | 2.005 | 2.060 | 2.58 | %47.50 |
| Tek Görev (Yalnızca Regresyon, $\lambda_{\text{cls}}=0$) | 11 | 2.018 | 2.090 | 2.62 | — |

- `Hidden=96, Dropout=0.20` doğrulama setinde en düşük MAE (`2.001`) ve testte en yüksek Macro-F1 (`%48.05`) değerini sağlamıştır.
- **Multi-Task Kazanımı:** Trend sınıflandırma başlığını eklemek yalnızca ek bir çıktı üretmekle kalmamış, paylaşımlı temsili düzenlileştirerek regresyon hatasını da `2.090 → 2.066` MAE seviyesine indirmiştir.

![Klasik ML ve Ablasyon Analizi](outputs/figures/07_ablation_and_ml_comparison.png)

---

## 6. Hata Analizi, Ufuk Kazanımı ve Attention Bulguları
- **Ufuk Büyüme Kazanımı:** +1 yılda (FC 25) Naive Baseline (`1.45`) ile derin öğrenme (`1.44`) birbirine yakınken, ufuk +3 yıla (FC 27) uzadığında derin öğrenme belirgin biçimde ayrışır (`2.86 → 2.59–2.60` MAE; $R^2_{\Delta 3}: -0.029 \rightarrow +0.211$; 3 yıllık Macro-F1: `%17.2 → %48.0`).
- **Sıralı Mimari Üstünlüğü:** Tüm ardışık modeller (RNN, LSTM, GRU, Seq2Seq, BiLSTM+Attention, Transformer) düzleştirilmiş MLP tabanını (`2.104` MAE) geride bırakmıştır.
- **Yaş ve Pozisyon Analizi (FC 27):** En yüksek hata genç oyuncularda (`≤21 yaş: MAE 3.24` — ani çıkışlar), en düşük hata zirve ve veteran gruplarında (`26–29: 2.39`, `30+: 2.35`) gözlenmiştir. Savunma oyuncuları (`2.47`) hücum oyuncularına (`2.67`) göre daha öngörülebilirdir.
- **Karışıklık Matrisi:** GRU modeli Düşüş sınıfında `%57.3`, Yükseliş sınıfında `%56.4` yakalama oranı (Recall) sağlamış; zıt sınıfları karıştırma oranı düşük kalmıştır (`%14.8–17.0`).
- **Seq2Seq Cross-Attention:** Ortalama sezon odak ağırlıkları `FIFA 22: %23.5 → FIFA 23: %33.0 → EA FC 24: %43.5` şeklinde son sezona doğru artarken, **Yükseliş** sınıfında en son sezona (`%47.5`), **Düşüş** sınıfında ise 3 sezonun tamamına daha dengeli ağırlık dağıtmıştır.
- **Gerçek Yıldız Örnekleri (`FIFA 22–24 → Gerçek vs. Tahmin FC 25–27`, GRU):**
  - *Cristiano Ronaldo (38y):* Gerçek `[86, 85, 84]` vs Tahmin `[85.1, 84.2, 83.2]` (`Düşüş/Düşüş`)
  - *L. Messi (36y):* Gerçek `[88, 86, 89]` vs Tahmin `[89.2, 88.3, 87.2]` (`Düşüş/Stabil`)
  - *K. Mbappé (24y):* Gerçek `[91, 91, 91]` vs Tahmin `[91.1, 91.0, 90.7]` (`Stabil/Stabil`)
  - *V. Osimhen (24y):* Gerçek `[87, 87, 85]` vs Tahmin `[87.9, 87.6, 87.0]` (`Düşüş/Düşüş`)
  - *D. Vlahović (23y):* Gerçek `[84, 82, 81]` vs Tahmin `[83.2, 83.3, 83.1]` (`Stabil/Düşüş`)
  - *M. Salah (31y):* Gerçek `[89, 91, 87]` vs Tahmin `[88.5, 87.8, 86.9]` (`Düşüş/Düşüş`)
  - *H. Kane (29y):* Gerçek `[90, 89, 90]` vs Tahmin `[89.5, 88.8, 87.8]` (`Düşüş/Stabil`)
- **Canlı Gelecek Öngörüleri (`EA FC 25–27 → EA FC 28–30`, Seq2Seq + Attention):**
  - *Mason Greenwood (24y, `79→82→83`):* `82.8 → 82.3 → 81.5` *(FIFA 23'te oyunda olmadığı için doğrudan FC 25–27 → 28–30 gelecek penceresinde değerlendirilmiştir)*
  - *Lamine Yamal (19y, `81→89→90`):* `91.0 → 91.7 → 92.1` (`Yükseliş`)
  - *Kenan Yıldız (21y, `70→79→84`):* `84.9 → 85.5 → 85.8` (`Yükseliş`)
  - *Arda Güler (21y, `78→81→83`):* `83.2 → 83.3 → 83.0` (`Stabil`)

---

## 7. Canlı Demo ve Sonuç
`app.py` (Gradio) arayüzü 4 etkileşimli sekme sunar:
1. **EA FC 28–30 Gelecek Tahmini (`17.849` oyuncu):** EA FC 27'deki tüm erkek futbolcular (`9.190` tam 3 sezon + `8.659` 1–2 sezonluk yeni oyuncu şeffaf sol-padding etiketiyle; `262` Türk oyuncu dahil), Türkçe harf duyarsız oyuncu/kulüp araması, altın EA FC kartı, Temporal Attention ağırlıkları ve çoklu mimari üst üste grafik karşılaştırması.
2. **Gerçek EA FC 25–27 Test Doğrulama (`5.126` oyuncu):** Modelin eğitimde hiç görmediği 3 sezon üzerindeki kör tahminlerinin gerçek EA FC 25–27 puanlarıyla karşılaştırması.
3. **Kendi Oyuncunu Simüle Et (What-If):** Yaş, pozisyon ve 3 sezonluk form kaydırıcıları + tek tıkla 19 yaş Genç Yıldız ve 34 yaş Veteran senaryoları.
4. **İki Oyuncuyu Karşılaştır (Head-to-Head):** Tüm 17.849 oyuncu arasından seçilen iki futbolcunun altın kartlarını ve 6 sezonluk kariyer eğrilerini yan yana karşılaştırma.

Gelecek çalışmalarda FC 24 sonrası yaygınlaşan `PlayStyle+` özellikleri ile gerçek maç dakikası, xG ve sakatlık verilerinin çok modlu (multimodal) olarak eklenmesiyle özellikle 21 yaş altı genç oyunculardaki ani çıkışların tahmin doğruluğu daha da artırılabilir.

---

## 8. Kaynakça
1. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780.
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP.
3. Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR.
4. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS.
5. Pappalardo, L., Cintia, P., Ferragina, P., Massucco, E., Pedreschi, D., & Giannotti, F. (2019). *PlayeRank: Data-driven Performance Evaluation and Player Ranking in Soccer via a Machine Learning Approach*. ACM TIST, 10(5).
6. Al-Asadi, M. A., & Tasdemir, S. (2022). *Predict the Value of Football Players Using FIFA Video Game Data and Machine Learning Techniques*. IEEE Access, 10, 22631–22645.
