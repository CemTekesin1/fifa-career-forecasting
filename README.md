# ⚽ Derin Öğrenme ile 3 Yıllık FIFA / EA FC Kariyer ve Reyting Tahmin Sistemi

**Derin Öğrenme Dersi Dönem Projesi**  
**13 ardışık sezon (FIFA 15 – EA Sports FC 27)** verisini birleştirerek **çok adımlı (3→3 Multi-Horizon)** derin öğrenme mimarileriyle bir futbolcunun gelecek **3 sezonluk Overall reyting yörüngesini ($\Delta\text{OVR}_{t+1, t+2, t+3}$)** ve **3 yıllık kariyer trendini (Düşüş / Stabil / Yükseliş)** tahmin eden uçtan uca **Multi-Task** sistem.

- **Bilimsel Test (Gerçek Doğrulama):** `FIFA 22–24` girdisiyle modelin hiç görmediği gerçek **EA FC 25, EA FC 26 ve EA FC 27** puanlarının tahmini ve karşılaştırması (*Ronaldo, Messi, Mbappé, Osimhen, Vlahović, Salah, Kane* dahil).
- **Canlı Demo (Gelecek Öngörüsü):** Gerçek `EA FC 25–27` girdisiyle **EA FC 28, EA FC 29 ve EA FC 30** kariyer eğrisi ve dinamik 3 yıllık altın EA FC kartı üretimi (*Mason Greenwood, Lamine Yamal, Kenan Yıldız, Arda Güler, Mbappé, Osimhen, Salah, Kane* dahil).

---

## 🎯 Veri Seti ve Sızıntısız 3→3 Zamansal Ayrım

- **Birleştirilen 4 Gerçek Kaynak (`FIFA 15 → EA FC 27`):**
  - FIFA 15–EA FC 24 (`stefanoleone992/ea-sports-fc-24-complete-player-dataset`)
  - EA FC 25 (`nyagami/ea-sports-fc-25-database-ratings-and-stats`)
  - EA FC 26 (`rovnez/fc-26-fifa-26-player-data`)
  - EA FC 27 (`LakshmiKanth11/EA_FC_ANALYSIS` — EA public ratings API snapshot)
- **Toplam Ölçek:** **232.436** oyuncu-sezon kaydı, **62.345** benzersiz futbolcu, tüm 13 sezonda ortak **58 nesnel özellik** (`player_id` üzerinden birebir eşleşmiş; 34 teknik beceri, yaş, boy/kilo, pozisyon grubu, yıllık değişim ivmeleri).
- **Ambargolu Zamansal Ayrım (Zero Leakage):**
  - **Eğitim** (Hedef: FIFA 18–23): `20.615` sekans (Düşüş %32.8 / Stabil %35.3 / Yükseliş %32.0)
  - **Doğrulama** (Hedef: FIFA 22–24): `5.192` sekans (Düşüş %30.8 / Stabil %34.9 / Yükseliş %34.3)
  - **Gerçek Test** (`FIFA 22–24 → Gerçek FC 25, 26, 27`): `5.126` sekans (Düşüş %27.9 / Stabil %34.7 / Yükseliş %37.4)
  - **Canlı Demo Gelecek Penceresi** (`FC 25–27 → FC 28, 29, 30`): `9.190` aktif oyuncu

---

## 📊 Gerçek EA FC 25–26–27 Test Seti Sonuçları

| Model | Parametre | FC 25 (+1) MAE ↓ | FC 26 (+2) MAE ↓ | FC 27 (+3) MAE ↓ | Ort. MAE ↓ | R² (Δ3 Yıl) ↑ | 3 Yıl Macro-F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline ($\Delta=0$) | 0 | 1.45 | 2.32 | 2.86 | 2.212 | -0.029 | %17.2 |
| MLP Baseline | 48.326 | 1.47 | 2.20 | 2.64 | 2.104 | 0.188 | %46.5 |
| Vanilla RNN | 38.742 | **1.44** | **2.16** | **2.59** | **2.062** | 0.209 | %46.4 |
| LSTM | 139.542 | 1.45 | 2.18 | **2.59** | 2.072 | 0.206 | %44.9 |
| **GRU ★** | 105.942 | **1.44** | 2.17 | 2.60 | 2.068 | 0.200 | **%48.0** |
| BiLSTM + Attention | 434.503 | 1.45 | 2.18 | 2.62 | 2.081 | 0.197 | %46.6 |
| **Seq2Seq + Attention** | 613.013 | **1.44** | **2.16** | 2.60 | 2.065 | **0.211** | %47.1 |
| Temporal Transformer | 179.911 | **1.44** | 2.17 | 2.61 | 2.075 | 0.187 | **%48.0** |

> Tüm ardışık derin öğrenme modelleri hem **Naive Baseline**'ı (+3 yılda MAE `2.86 → 2.59–2.60`, Macro-F1 `%17.2 → %48.0`, $R^2_{\Delta 3}: -0.029 \rightarrow +0.211$), hem **MLP Baseline**'ı (`2.104 → 2.062–2.068`), hem de klasik **HistGradientBoosting** (`2.082` MAE, `%46.3` F1) ve **Ridge+LogReg** (`2.069` MAE, `%46.3` F1) modellerini geride bırakmıştır (`src/ablation.py`).

![Model Karşılaştırması](outputs/figures/04_model_comparison.png)

---

## 🗂️ Klasör Yapısı

```text
fifa-career-forecasting/
├── app.py                              # Canlı Gradio Demo (FC 28–30 Tahmin + FC 25–27 Doğrulama + What-If)
├── requirements.txt                    # Python bağımlılıkları
├── README.md                           # Proje dokümantasyonu
├── REPORT.md                           # Detaylı teknik rapor
├── src/
│   ├── download_data.py                # FIFA 15–24 veri setini indirme
│   ├── download_fc25_27.py             # EA FC 25, 26, 27 veri setlerini indirme
│   ├── merge_datasets.py               # 13 sezonu ortak şemada birleştirme
│   ├── preprocess.py                   # EDA, temizleme ve 3→3 sekans oluşturma
│   ├── models.py                       # 7 PyTorch mimarisi (Seq2Seq Encoder–Decoder + Attention dahil)
│   ├── train.py                        # Çok adımlı Multi-Task eğitim & benchmark
│   ├── evaluate.py                     # Ufuk grafikleri, karışıklık matrisi & hata analizi
│   └── ablation.py                     # Klasik ML kıyaslaması & hiperparametre ablasyonu
├── outputs/
│   ├── benchmark_results.csv           # 8 modelin (Naive + 7 DL) test metrikleri
│   ├── ablation_results.json           # Klasik ML & hiperparametre ablasyon sonuçları
│   ├── error_analysis_report.json      # Yaş/pozisyon hata analizi & yıldız doğrulamaları
│   ├── figures/                        # Sunum ve rapor grafikleri (01–07)
│   └── models/                         # Eğitilmiş PyTorch ağırlıkları (.pt)
└── presentation/
    ├── build_slides.py                 # 10 slaytlık sunum üretici
    └── FIFA_Derin_Ogrenme_Sunum_10Slayt.pptx
```

---

## 🚀 Kurulum ve Tekrar Üretilebilir Çalıştırma

```bash
pip install -r requirements.txt
python src/download_data.py
python src/download_fc25_27.py
python src/merge_datasets.py
python src/preprocess.py
python src/train.py
python src/evaluate.py
python src/ablation.py
python presentation/build_slides.py
python app.py   # -> http://127.0.0.1:7860
```

---

## 👥 Grup Üyeleri ve Görev Dağılımı

| Ad – Soyad | Öğrenci No | Görev Dağılımı |
|---|---|---|
| **Cem Tekeşin** | `24120205048` | 13 sezonluk veri birleştirme, 3→3 sekans tasarımı, 7 PyTorch mimarisi (Seq2Seq/Attention), eğitim ve canlı Gradio demo |
| **Mehmet Emin Utkucu** | `24120205071` | Literatür taraması, EDA analizleri, ufuk bazlı hata analizi, teknik rapor, GitHub dokümantasyonu ve sunum |
