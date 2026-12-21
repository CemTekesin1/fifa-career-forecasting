"""Build a 10-slide Turkish Deep Learning presentation (.pptx) for 13-season 3-to-3 FIFA/EA FC forecasting.

Strictly adheres to the 10-slide syllabus structure:
  Slide 1-2: Problem Tanımı (+ Grup & Görev Dağılımı on Slide 1)
  Slide 3-4: Yapılan Çalışmalar & Bilimsel Gerekçelendirme
  Slide 5-6: Kendi Çözümünüz (Seq2Seq Encoder-Decoder + Attention, Eğitim)
  Slide 7-8: Elde Edilen Sonuçlar (Gerçek FC 25-26-27 Test Metrikleri & Hata Analizi)
  Slide 9-10: Demo / Uygulama (Gerçek Yıldız Doğrulaması + Canlı FC 28-30 Demo)
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs"
PROC_DIR = OUT_DIR / "processed"
FIG_DIR = OUT_DIR / "figures"
PRES_DIR = PROJECT_ROOT / "presentation"
PRES_DIR.mkdir(parents=True, exist_ok=True)

BLACK = RGBColor(0x11, 0x11, 0x11)
CHARCOAL = RGBColor(0x2B, 0x2B, 0x2B)
SILVER = RGBColor(0xD4, 0xD4, 0xD8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK_TEXT = RGBColor(0x18, 0x18, 0x1B)
ACCENT_GRAY = RGBColor(0x40, 0x40, 0x45)
SOFT_GRAY = RGBColor(0xF2, 0xF2, 0xF4)
HIGHLIGHT_BG = RGBColor(0xE4, 0xE4, 0xE7)

# Keep variable aliases mapped to pure monochrome Black & White palette
NAVY = BLACK
BLUE = CHARCOAL
GOLD = SILVER
GREEN = CHARCOAL
SOFT_BLUE = SOFT_GRAY


def add_slide_number(slide, slide_num: int, total: int = 10, dark_bg: bool = False):
    """Consistent bottom-right slide number on every slide."""
    tb_num = slide.shapes.add_textbox(Inches(11.95), Inches(7.08), Inches(1.1), Inches(0.32))
    p = tb_num.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    p.text = f"{slide_num} / {total}"
    p.font.size = Pt(11.5)
    p.font.bold = True
    p.font.color.rgb = SILVER if dark_bg else ACCENT_GRAY


def tr_upper(text: str) -> str:
    """Proper Turkish uppercase conversion (i -> İ, ı -> I)."""
    return text.replace("i", "İ").replace("ı", "I").upper()


def add_header(slide, section_tag: str, title: str, slide_num: int):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = GOLD
    strip.line.fill.background()

    tb_tag = slide.shapes.add_textbox(Inches(0.5), Inches(0.1), Inches(12.2), Inches(0.3))
    p = tb_tag.text_frame.paragraphs[0]
    p.text = tr_upper(section_tag)
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = GOLD

    tb_title = slide.shapes.add_textbox(Inches(0.5), Inches(0.36), Inches(12.3), Inches(0.6))
    p = tb_title.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = WHITE

    add_slide_number(slide, slide_num, total=10, dark_bg=False)


def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]], font_size=13.0):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (bold_prefix, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6.5)
        r1 = p.add_run()
        r1.text = f"▪  {bold_prefix}"
        r1.font.bold = True
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK_TEXT


def style_cell(cell, text, font_size=10.5, bold=False, color=DARK_TEXT, fill_rgb=None, align=PP_ALIGN.LEFT):
    cell.text = ""
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if fill_rgb is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_rgb
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = str(text)
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


def add_card_box(slide, left, top, width, height, title, body, fill_rgb=SOFT_BLUE, border_rgb=BLUE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = border_rgb
    box.line.width = Pt(1.2)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.15)
    tf.margin_right = Inches(0.15)
    tf.margin_top = Inches(0.10)

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(13.5)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(4)

    p1 = tf.add_paragraph()
    p1.text = body
    p1.font.size = Pt(11)
    p1.font.color.rgb = DARK_TEXT


def main():
    with open(PROC_DIR / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(OUT_DIR / "benchmark_results.json", "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(OUT_DIR / "error_analysis_report.json", "r", encoding="utf-8") as f:
        err_rep = json.load(f)

    summary = meta["summary"]
    results = bench["results"]
    best_key = bench["best_model_key"]
    best_row = next(r for r in results if r["model_key"] == best_key)
    best_name = best_row["model_name"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # SLIDE 1: Title + Group Members & Task Distribution
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(3.85), Inches(13.333), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = GOLD
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(0.55), Inches(11.7), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "DERİN ÖĞRENME DERSİ • DÖNEM PROJESİ SUNUMU"
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = GOLD
    p0.space_after = Pt(10)

    p1 = tf.add_paragraph()
    p1.text = "Çok Adımlı Derin Öğrenme (Seq2Seq & Attention) ile\n3 Yıllık Futbolcu Kariyer ve EA FC Reyting Tahmini"
    p1.font.size = Pt(32)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.space_after = Pt(12)

    p2 = tf.add_paragraph()
    p2.text = "FIFA 15 – EA FC 27 (13 Sezon) Gerçek Verileriyle: EA FC 25–27 Doğrulaması ve Canlı EA FC 28–30 Gelecek Öngörüsü"
    p2.font.size = Pt(15.5)
    p2.font.color.rgb = SILVER

    tb_lbl = s1.shapes.add_textbox(Inches(0.8), Inches(4.12), Inches(11.7), Inches(0.4))
    p = tb_lbl.text_frame.paragraphs[0]
    p.text = "GRUP ÜYELERİ VE GÖREV DAĞILIMI"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = WHITE

    tbl = s1.shapes.add_table(3, 3, Inches(0.8), Inches(4.58), Inches(11.7), Inches(2.0)).table
    tbl.columns[0].width = Inches(3.2)
    tbl.columns[1].width = Inches(2.2)
    tbl.columns[2].width = Inches(6.3)
    for c, h in enumerate(["Ad – Soyad", "Öğrenci No", "Proje İçi Görev Dağılımı"]):
        style_cell(tbl.cell(0, c), h, 12.5, True, BLACK, WHITE)

    members = [
        ("Cem Tekeşin", "24120205048", "13 sezonluk veri birleştirme, 3→3 sekans tasarımı, 7 PyTorch mimarisi (Seq2Seq/Attention), eğitim ve canlı Gradio demo"),
        ("Mehmet Emin Utkucu", "24120205071", "Literatür taraması, EDA analizleri, ufuk bazlı hata analizi, teknik rapor, GitHub dokümantasyonu ve sunum"),
    ]
    for r_i, row_vals in enumerate(members, start=1):
        for c_i, val in enumerate(row_vals):
            style_cell(tbl.cell(r_i, c_i), val, 11.8, color=WHITE, fill_rgb=CHARCOAL)

    tb_foot = s1.shapes.add_textbox(Inches(0.8), Inches(7.04), Inches(10.5), Inches(0.35))
    p = tb_foot.text_frame.paragraphs[0]
    p.text = "Derin Öğrenme Dönem Projesi  •  FIFA 15 – EA Sports FC 27  •  Canlı Demo Uygulaması"
    p.font.size = Pt(11.5)
    p.font.color.rgb = SILVER
    add_slide_number(s1, 1, total=10, dark_bg=True)

    # ==================================================================
    # SLIDE 2: Problem Definition & 13-Season Harmonized Dataset
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Problem Tanımı", "Problem Önemi, 13 Sezonluk Veri Seti ve Sızıntısız Ayrım", 2)

    add_bullets(
        s2, 0.5, 1.25, 12.3, 2.45,
        [
            ("Problem & Önemi: ", "Kulüplerin oyuncu izleme ve 3 yıllık sözleşme planlamalarında, bir futbolcunun yalnızca gelecek sezonu değil 3 yıllık kariyer yörüngesini (+1, +2, +3 yıl) öngörmesi kritiktir."),
            ("13 Sezonluk Birleşik Veri (FIFA 15 → EA FC 27): ", f"4 farklı kaynak ortak EA/SoFIFA player_id üzerinden birleştirildi: {summary['raw_rows']:,} kayıt, {summary['unique_players']:,} benzersiz futbolcu, 58 ortak öznitelik (34 beceri, yaş, boy/kilo, pozisyon, yıllık ivme)."),
            ("Veri Sızıntısız 3→3 Zamansal Ayrım: ", f"Eğitim (Hedef: 18–23): {summary['train_sequences']:,} | Doğrulama (Hedef: 22–24): {summary['val_sequences']:,} | Gerçek Test (22–24 → FC 25, 26, 27): {summary['test_sequences']:,} | Canlı Demo (FC 25–27 → FC 28–30): {summary['future28_30_sequences']:,} oyuncu."),
            ("Hedeflenen Çıktı (Multi-Horizon Multi-Task): ", "3 gelecek yılın kümülatif reyting değişimi (ΔOVR t+1, t+2, t+3) + 3 yıllık kariyer trendi (Düşüş / Stabil / Yükseliş)."),
        ],
        font_size=12.5,
    )
    s2.shapes.add_picture(str(FIG_DIR / "01_eda_dataset_overview.png"), Inches(0.9), Inches(3.82), height=Inches(3.2))

    # ==================================================================
    # SLIDE 3: Related Work (Literature Review)
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Yapılan Çalışmalar", "Literatürdeki Yöntemlerin Karşılaştırmalı Analizi", 3)

    tbl_s3 = s3.shapes.add_table(5, 4, Inches(0.5), Inches(1.38), Inches(12.3), Inches(4.5)).table
    tbl_s3.columns[0].width = Inches(2.5)
    tbl_s3.columns[1].width = Inches(3.0)
    tbl_s3.columns[2].width = Inches(3.4)
    tbl_s3.columns[3].width = Inches(3.4)

    for c, h in enumerate(["Yaklaşım", "Literatürdeki Uygulamalar", "Güçlü Yönleri", "Zayıf Yönleri"]):
        style_cell(tbl_s3.cell(0, c), h, 12, True, WHITE, NAVY)

    lit_rows = [
        ("Klasik ML Modelleri\n(Al-Asadi & Tasdemir, 2022;\nPappalardo et al., 2019)",
         "Tek yıllık FIFA/maç verisiyle piyasa değeri ve PlayeRank performans tahmini (RF, XGBoost, Ridge)",
         "Statik tablosal veride hızlı, yorumlanabilir taban performans",
         "Çok sezonlu kariyer ivmesini ve 3 yıllık çok adımlı geleceği doğal modelleyemez"),
        ("İleri Beslemeli Ağlar\n(MLP)",
         "Statik oyuncu beceri vektörlerinden pozisyon ve genel reyting tahmini",
         "Doğrusal olmayan özellik etkileşimlerini öğrenir",
         "Zaman adımları arası ağırlık paylaşımı yoktur; sıralama bilgisini düzleştirir"),
        ("Tekrarlayan Ağlar\n(Hochreiter & Schmidhuber, 1997;\nCho et al., 2014)",
         "LSTM ve GRU ile çok sezonlu sporcu performans ve form zaman serileri",
         "Geçmiş sezonların ivmesini gizli durum vektöründe taşır; uzun vadeli bellek sağlar",
         "Tek sabit vektör darboğazı; 3 yıllık ufukta eski sezon katkısını zayıflatabilir"),
        ("Seq2Seq + Attention & Transf.\n(Bahdanau et al., 2015;\nVaswani et al., 2017)",
         "Encoder–Decoder + Bahdanau Cross-Attention ve Self-Attention ile çok adımlı öngörü",
         "Her gelecek yıl (+1/+2/+3) için geçmiş sezonlara dinamik ve açıklanabilir ağırlık verir",
         "Kısa dizilerde (T=3) yüksek kapasiteli Transformer aşırı öğrenmeye duyarlıdır"),
    ]
    for r_i, vals in enumerate(lit_rows, start=1):
        bg_c = SOFT_BLUE if r_i % 2 == 0 else WHITE
        for c_i, val in enumerate(vals):
            style_cell(tbl_s3.cell(r_i, c_i), val, 11.3, bold=(c_i == 0), fill_rgb=bg_c)

    add_card_box(
        s3, 0.5, 5.95, 12.3, 1.05,
        "Literatürdeki Boşluk ve Projemizin Özgün Katkısı",
        "Mevcut FIFA çalışmalarının neredeyse tamamı tek yıllık statik veri veya 1 adım ileri tahmin yapar. Projemiz 13 sezonu (FIFA 15–FC 27) birleştirip 3 yıllık çok adımlı öngörüde 7 derin öğrenme mimarisini gerçek FC 25–26–27 verileri üzerinde kör testle kıyaslamaktadır.",
    )

    # ==================================================================
    # SLIDE 4: Scientific Justification & Balanced 3-Year Target
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "2. Yapılan Çalışmalar & Gerekçe", "3→3 Çok Adımlı Mimari Seçiminin Bilimsel Gerekçesi", 4)

    add_bullets(
        s4, 0.5, 1.35, 5.5, 5.6,
        [
            ("Neden 3 Yıllık Çok Adımlı Tahmin? ", "1 yıllık değişimlerde oyuncuların %63'ü stabil kalırken, 3 yıllık ufukta gerçek kariyer eğrisi ortaya çıkar: ~%33 Düşüş, ~%35 Stabil, ~%32 Yükseliş (doğal sınıf dengesi!)."),
            ("Neden Potansiyel (Potential) Kullanılmadı? ", "EA'nın öznel scout puanı yerine tamamen nesnel 58 teknik/fiziksel özellik ve yaş dinamikleri kullanılarak FC 15–27 arası tam şema tutarlılığı sağlandı."),
            ("Neden Seq2Seq Encoder–Decoder + Attention? ", "Encoder son 3 sezonu kodlarken, Decoder otoregresif olarak +1, +2 ve +3. yılları sırayla üretir ve her adımda geçmiş sezonlara Cross-Attention uygular."),
            ("Zamansal Ambargo (Zero Leakage): ", "Eğitim hedefleri ≤23, doğrulama ≤24'te kesilerek gerçek FC 25–26–27 test hedefleriyle sıfır zaman örtüşmesi garanti edilmiştir."),
        ],
        font_size=12.5,
    )
    s4.shapes.add_picture(str(FIG_DIR / "02_eda_class_and_delta.png"), Inches(6.15), Inches(1.75), width=Inches(6.75))

    # ==================================================================
    # SLIDE 5: Our Solution - Architecture Design
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "3. Kendi Çözümünüz", "Önerilen Seq2Seq Encoder–Decoder + Attention Mimarisi", 5)

    blocks = [
        ("Girdi Dizisi\n(3 × 58)", "Son 3 Sezon [t-2..t]\nStandardScaler\n58 Nesnel Özellik", NAVY),
        ("BiLSTM\nEncoder", "Linear(58→96)+GELU\n2 Katman Çift Yönlü\nGizli Durumlar h₁..h₃", BLUE),
        ("Bahdanau\nCross-Attention", "Her gelecek adım k için\nα(k, t) ağırlıkları\nBağlam Vektörü cₖ", GOLD),
        ("Otoregresif\nLSTM Decoder", "3 Adım (k=1,2,3)\n[cₖ, Δ̂ₖ₋₁, eₖ]\n+1, +2, +3 Yıl ΔOVR", BLUE),
        ("Multi-Task\nÇıktılar", "1) ΔOVR [t+1,t+2,t+3]\n2) 3 Yıllık Trend\n(Düşüş/Stabil/Yüks.)", GREEN),
    ]
    x_pos = 0.45
    for idx_b, (b_title, b_desc, b_col) in enumerate(blocks):
        box = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x_pos), Inches(1.5), Inches(2.2), Inches(1.95))
        box.fill.solid()
        box.fill.fore_color.rgb = b_col
        box.line.fill.background()
        tf = box.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.text = b_title
        p0.font.size = Pt(13)
        p0.font.bold = True
        p0.font.color.rgb = NAVY if b_col == GOLD else WHITE
        p0.space_after = Pt(6)
        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        p1.text = b_desc
        p1.font.size = Pt(10.5)
        p1.font.color.rgb = DARK_TEXT if b_col == GOLD else WHITE

        if idx_b < len(blocks) - 1:
            arr = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x_pos + 2.26), Inches(2.32), Inches(0.26), Inches(0.3))
            arr.fill.solid()
            arr.fill.fore_color.rgb = NAVY
            arr.line.fill.background()
        x_pos += 2.57

    add_card_box(
        s5, 0.5, 3.82, 6.0, 3.15,
        "Kıyaslanan 7 Derin Öğrenme Mimarisi",
        "• MLP Baseline: Düzleştirilmiş (174→128→128) taban model\n"
        "• Vanilla RNN / LSTM / GRU: 2 katmanlı tekrarlayan mimariler\n"
        "• BiLSTM + Attention: Çift yönlü LSTM + Additive Temporal Attention\n"
        "• Seq2Seq + Attention: Otoregresif Encoder–Decoder + Bahdanau Cross-Attention\n"
        "• Temporal Transformer: Konumsal kodlama + 4-başlı Self-Attention",
    )
    add_card_box(
        s5, 6.8, 3.82, 6.0, 3.15,
        "Çok-Görevli Kayıp Fonksiyonu ve Tasarım Tercihleri",
        "• Toplam Kayıp:  L = SmoothL1(Δ̂₁..₃, Δ₁..₃) + 1.0 · WeightedCE(Trend)\n"
        "• SmoothL1 (β=1.5): 3 yıllık sıçrama yapan genç yıldızlara karşı uç değer dayanıklılığı sağlar.\n"
        "• Residual ΔOVR Tahmini: Ham reyting yerine değişimi öğrenerek gradyan akışını ve genellemeyi iyileştirir.\n"
        "• Açıklanabilirlik: Cross-Attention ağırlıkları her oyuncu için hangi sezonun belirleyici olduğunu gösterir.",
    )

    # ==================================================================
    # SLIDE 6: Training Process & Learning Curves
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "3. Kendi Çözümünüz", "Eğitim Süreci, Hiperparametreler ve Kayıp Eğrileri", 6)

    tbl_hp = s6.shapes.add_table(7, 2, Inches(0.5), Inches(1.38), Inches(4.25), Inches(5.35)).table
    tbl_hp.columns[0].width = Inches(2.0)
    tbl_hp.columns[1].width = Inches(2.25)
    style_cell(tbl_hp.cell(0, 0), "Hiperparametre", 11.8, True, WHITE, NAVY)
    style_cell(tbl_hp.cell(0, 1), "Değer", 11.8, True, WHITE, NAVY)
    hps = [
        ("Optimizasyon", "AdamW (lr=1.5e-3, wd=1e-4)"),
        ("LR Planlayıcı", "ReduceLROnPlateau (×0.5)"),
        ("Batch / Max Epoch", "256 / 35 (Early Stop=7)"),
        ("Gradyan Kırpma", "Clip Norm = 1.0"),
        ("Düzenlileştirme", "LayerNorm + Dropout (0.2–0.25)"),
        ("Tekrar Üretilebilirlik", "Seed = 42, Ambargolu Ayrım"),
    ]
    for i, (k, v) in enumerate(hps, start=1):
        bg_c = SOFT_BLUE if i % 2 == 0 else WHITE
        style_cell(tbl_hp.cell(i, 0), k, 11.2, True, NAVY, bg_c)
        style_cell(tbl_hp.cell(i, 1), v, 11.2, False, DARK_TEXT, bg_c)

    s6.shapes.add_picture(str(FIG_DIR / "03_training_curves.png"), Inches(4.95), Inches(1.42), width=Inches(7.95))

    add_card_box(
        s6, 4.95, 5.50, 7.95, 1.42,
        "Eğitim Gözlemi & Hiperparametre Ablasyonu (src/ablation.py)",
        f"Sistematik GRU ablasyonunda Hidden=96 + Dropout=0.20 + Multi-Task en iyi doğrulama MAE (2.001) ve en yüksek Test Macro-F1 (%48.05) skorunu vermiştir. Dropout=0.00 (2.079 MAE) ve Tek-Görev regresyon (2.090 MAE) geride kalmış; Multi-Task öğrenme regresyonu da iyileştirmiştir.",
    )

    # ==================================================================
    # SLIDE 7: Quantitative Results on REAL EA FC 25-26-27 Test Set
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "4. Elde Edilen Sonuçlar", "Gerçek EA FC 25–26–27 Test Seti Karşılaştırmalı Sonuçları", 7)

    tbl_r = s7.shapes.add_table(len(results) + 1, 7, Inches(0.42), Inches(1.22), Inches(12.5), Inches(3.05)).table
    col_w = [2.75, 1.35, 1.35, 1.35, 1.5, 1.9, 2.3]
    for c, w in enumerate(col_w):
        tbl_r.columns[c].width = Inches(w)

    r_headers = ["Model", "FC 25 (+1) ↓", "FC 26 (+2) ↓", "FC 27 (+3) ↓", "Ort. MAE ↓", "R² (Δ3 Yıl) ↑", "3 Yıl Macro-F1 ↑"]
    for c, h in enumerate(r_headers):
        style_cell(tbl_r.cell(0, c), h, 10.5, True, WHITE, NAVY, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT)

    for r_i, r in enumerate(results, start=1):
        is_best = (r["model_key"] == best_key)
        bg_c = HIGHLIGHT_BG if is_best else (SOFT_GRAY if r_i % 2 == 0 else WHITE)
        vals = [
            r["model_name"] + (" ★" if is_best else ""),
            f"{r['test_mae_y1']:.2f}",
            f"{r['test_mae_y2']:.2f}",
            f"{r['test_mae_y3']:.2f}",
            f"{r['test_mae_avg']:.3f}",
            f"{r['test_r2_delta_y3']:.3f}",
            f"%{r['test_macro_f1']:.1f}",
        ]
        for c_i, v in enumerate(vals):
            style_cell(
                tbl_r.cell(r_i, c_i),
                v,
                10.5,
                bold=(is_best or c_i == 0),
                color=BLACK if is_best else DARK_TEXT,
                fill_rgb=bg_c,
                align=PP_ALIGN.CENTER if c_i > 0 else PP_ALIGN.LEFT,
            )

    s7.shapes.add_picture(str(FIG_DIR / "04_model_comparison.png"), Inches(2.9), Inches(4.32), height=Inches(2.72))

    # ==================================================================
    # SLIDE 8: Error Analysis, Horizon Gain & Attention
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "4. Elde Edilen Sonuçlar", "3 Yıllık Hata Analizi, Ufuk Kazanımı ve Attention Yorumlaması", 8)

    s8.shapes.add_picture(str(FIG_DIR / "05_confusion_and_scatter.png"), Inches(0.45), Inches(1.2), height=Inches(3.15))
    s8.shapes.add_picture(str(FIG_DIR / "06_error_and_attention_analysis.png"), Inches(2.0), Inches(4.48), height=Inches(2.58))

    w_pct = err_rep["mean_attention_weights_pct"]
    naive_r = next(r for r in results if r["model_key"] == "naive")
    gain_y3 = naive_r["test_mae_y3"] - best_row["test_mae_y3"]
    add_card_box(
        s8, 8.38, 1.28, 4.48, 3.18,
        "Temel Hata ve Attention Bulguları",
        f"• Ufuk Kazanımı: +1 yılda yakın olan Naive vs DL farkı, +3 yılda (FC 27) belirgin şekilde açılır ({naive_r['test_mae_y3']:.2f} → {best_row['test_mae_y3']:.2f} MAE, {gain_y3:.2f} puan iyileşme!).\n"
        f"• 3 Yıllık Macro-F1: Naive %{naive_r['test_macro_f1']:.1f} → {best_name} %{best_row['test_macro_f1']:.1f}!\n"
        f"• En yüksek hata genç oyuncularda (≤21 yaş: beklenmedik breakout), en düşük hata zirve çağında (26–29 yaş).\n"
        f"• Seq2Seq Attention (t-2→t): %{w_pct[0]:.1f}, %{w_pct[1]:.1f}, %{w_pct[2]:.1f}.",
    )

    # ==================================================================
    # SLIDE 9: Real Star Forecasts on Unseen FC 25-26-27 Test Set + FC 28-30 Highlights
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "5. Demo / Uygulama", "Gerçek Test Verisi: FIFA 22–24 → Gerçek vs. Tahmin FC 25–26–27", 9)

    stars = err_rep["notable_stars"][:7]
    tbl_st = s9.shapes.add_table(len(stars) + 1, 6, Inches(0.45), Inches(1.3), Inches(12.4), Inches(3.85)).table
    st_w = [2.25, 0.85, 2.2, 2.55, 2.75, 1.8]
    for c, w in enumerate(st_w):
        tbl_st.columns[c].width = Inches(w)

    st_headers = ["Futbolcu", "Yaş (24)", "Girdi (FIFA 22→24)", "Gerçek (FC 25→27)", "Tahmin (FC 25→27)", "3 Yıl Trendi"]
    for c, h in enumerate(st_headers):
        style_cell(tbl_st.cell(0, c), h, 11.2, True, WHITE, NAVY, align=PP_ALIGN.CENTER if c >= 1 else PP_ALIGN.LEFT)

    for r_i, sc in enumerate(stars, start=1):
        bg_c = SOFT_BLUE if r_i % 2 == 0 else WHITE
        h_str = " → ".join(str(x) for x in sc["history_22_24"])
        a_str = " → ".join(str(x) for x in sc["actual_25_27"])
        p_str = " → ".join(f"{x:.1f}" for x in sc["pred_25_27"])
        t_str = f"{sc['pred_trend']} (Gerçek: {sc['true_trend']})"
        row_v = [sc["short_name"], str(sc["age_24"]), h_str, a_str, p_str, t_str]
        for c_i, v in enumerate(row_v):
            style_cell(tbl_st.cell(r_i, c_i), v, 10.8, bold=(c_i in (0, 3, 4)), fill_rgb=bg_c,
                       align=PP_ALIGN.CENTER if c_i >= 1 else PP_ALIGN.LEFT)

    fut_hl = err_rep.get("future_28_30_highlights", [])
    hl_lines = "   |   ".join(
        f"{fh['short_name']} ({fh['age_27']}y, FC 25–27: {'→'.join(map(str, fh['history_25_27']))}): "
        f"FC 28–30 → {' → '.join(f'{x:.1f}' for x in fh['pred_28_30'])}"
        for fh in fut_hl
    )
    add_card_box(
        s9, 0.45, 5.38, 12.4, 1.62,
        "Canlı EA FC 28–29–30 Gelecek Öngörüleri (Gerçek FC 25–27 Girdisiyle — Mason Greenwood Dahil)",
        f"{hl_lines}\n"
        "(Not: Mason Greenwood FIFA 23'te oyunda yer almadığı için 22–24 test penceresi yerine doğrudan güncel FC 25–27 → FC 28–30 gelecek tahminine alınmıştır.)",
    )

    # ==================================================================
    # SLIDE 10: Live Demo Architecture (FC 28-30 & FC 25-27) + Q&A
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "5. Demo / Uygulama", "Canlı Demo Arayüzü (EA FC 28–30 Tahmini) ve Sonuç", 10)

    add_card_box(
        s10, 0.5, 1.42, 3.9, 3.25,
        "1. EA FC 28–29–30 Gelecek Tahmini",
        "• Gerçek FC 25–26–27 verilerinden 3 yıllık gelecek öngörüsü (9.190 aktif oyuncu)\n"
        "• Ronaldo, Messi, Mbappé, Osimhen, Vlahović, Greenwood, Salah, Kane anlık arama\n"
        "• Dinamik 3 yıllık altın EA FC kartı + belirsizlik bandı + Attention ağırlıkları",
    )
    add_card_box(
        s10, 4.7, 1.42, 3.9, 3.25,
        "2. Gerçek FC 25–27 Test Doğrulama",
        "• Modelin hiç görmediği 5.126 test oyuncusu\n"
        "• FIFA 22–24 girdisinden üretilen 3 yıllık kör tahmin vs. gerçek FC 25, 26, 27\n"
        "• 7 mimari (MLP → Seq2Seq → Transformer) arasında anlık geçiş",
    )
    add_card_box(
        s10, 8.9, 1.42, 3.9, 3.25,
        "3. Kendi Oyuncunu Simüle Et",
        "• Yaş, pozisyon ve FC 25–27 form kaydırıcıları (What-If)\n"
        "• 19 yaş yükseliş vs. 34 yaş düşüş senaryolarını canlı gözlemleme\n"
        "• Gerçek zamanlı PyTorch çıkarımı (<10 ms)",
    )

    qa = s10.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(4.95), Inches(12.3), Inches(1.9))
    qa.fill.solid()
    qa.fill.fore_color.rgb = NAVY
    qa.line.color.rgb = GOLD
    qa.line.width = Pt(2)
    tf = qa.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.text = "▶  CANLI DEMO GÖSTERİMİ  (python app.py  →  http://127.0.0.1:7860)"
    p0.font.size = Pt(18)
    p0.font.bold = True
    p0.font.color.rgb = GOLD
    p0.space_before = Pt(12)
    p0.space_after = Pt(10)

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.text = "Dinlediğiniz için teşekkürler!  •  Sorularınız?"
    p1.font.size = Pt(20)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    out_path = PRES_DIR / "FIFA_Derin_Ogrenme_Sunum_10Slayt.pptx"
    prs.save(out_path)
    print(f"Saved 10-slide presentation to: {out_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
