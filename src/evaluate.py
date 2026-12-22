"""Generate 3-year multi-horizon evaluation figures and error analysis (Real EA FC 25-26-27 Test)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "outputs" / "processed"
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Düşüş\n(≤ -2)", "Stabil\n(-1..+1)", "Yükseliş\n(≥ +2)"]
CLASS_SHORT = ["Düşüş", "Stabil", "Yükseliş"]


def main():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    with open(OUT_DIR / "benchmark_results.json", "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(OUT_DIR / "training_histories.json", "r", encoding="utf-8") as f:
        histories = json.load(f)
    with open(PROC_DIR / "test_meta.json", "r", encoding="utf-8") as f:
        test_meta = json.load(f)

    npz_data = np.load(PROC_DIR / "dataset_splits.npz")
    npz_pred = np.load(OUT_DIR / "best_test_predictions.npz")

    best_key = str(npz_pred["best_model_key"].item())
    best_row = next(r for r in bench["results"] if r["model_key"] == best_key)
    best_name = best_row["model_name"]

    last_ovr = npz_data["last_ovr_test"]              # (N,) FC 24 OVR
    true_deltas = npz_data["y_deltas_test"]           # (N, 3) FC 25, 26, 27 deltas
    true_ovrs = last_ovr[:, None] + true_deltas       # (N, 3)
    true_trend = npz_data["y_trend_test"]

    pred_deltas = npz_pred["pred_deltas"]             # (N, 3)
    pred_ovrs = last_ovr[:, None] + pred_deltas       # (N, 3)
    pred_trend = npz_pred["pred_trend"]
    attn_weights = npz_pred["seq2seq_attn_weights"]   # (N, 3) from Seq2Seq+Attention

    # ------------------------------------------------------------------
    # Figure 3: Training & Validation Loss + Validation Avg MAE Curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    palette = {
        "mlp": "#7f8c8d",
        "rnn": "#e67e22",
        "lstm": "#2980b9",
        "gru": "#8e44ad",
        "lstm_attention": "#27ae60",
        "seq2seq_attention": "#d4a017",
        "transformer": "#c0392b",
    }
    for key, hist in histories.items():
        epochs = np.arange(1, len(hist["val_loss"]) + 1)
        c = palette.get(key, "#333333")
        lw = 2.6 if key == best_key else 1.5
        axes[0].plot(epochs, hist["val_loss"], label=hist["display_name"], color=c, linewidth=lw)
        axes[1].plot(epochs, hist["val_mae_avg"], label=hist["display_name"], color=c, linewidth=lw)

    best_hist = histories[best_key]
    ep_b = np.arange(1, len(best_hist["train_loss"]) + 1)
    axes[0].plot(ep_b, best_hist["train_loss"], linestyle="--", color="black", alpha=0.65,
                 linewidth=1.5, label=f"{best_name} (Train Loss)")

    axes[0].set_title("Doğrulama Kayıp (Loss) Eğrileri (Hedef: FIFA 22–24)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Toplam Multi-Task Kayıp")
    axes[0].legend(fontsize=8.2)

    axes[1].set_title("Doğrulama 3 Yıllık Ortalama MAE Eğrileri")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Ortalama MAE (+1/+2/+3 Yıl)")
    axes[1].legend(fontsize=8.2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_training_curves.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Multi-Horizon Benchmark Comparison (Horizon +1/+2/+3 MAE & Macro-F1)
    # ------------------------------------------------------------------
    rows = bench["results"]
    names = [r["model_name"] for r in rows]
    y_pos = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=180)

    # Left: Grouped horizontal bars for FC 25 (+1), FC 26 (+2), FC 27 (+3) MAE
    h_w = 0.25
    m1 = [r["test_mae_y1"] for r in rows]
    m2 = [r["test_mae_y2"] for r in rows]
    m3 = [r["test_mae_y3"] for r in rows]
    axes[0].barh(y_pos - h_w, m1, h_w, label="FC 25 (+1 Yıl)", color="#2980b9")
    axes[0].barh(y_pos, m2, h_w, label="FC 26 (+2 Yıl)", color="#e67e22")
    axes[0].barh(y_pos + h_w, m3, h_w, label="FC 27 (+3 Yıl)", color="#c0392b")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Test MAE (Overall Puanı) — Düşük Daha İyi")
    axes[0].set_title("Ufuk Bazlı Test Hatası: Gerçek FC 25, FC 26 ve FC 27")
    axes[0].set_xlim(0, max(m3) * 1.38)
    for i, (v1, v3) in enumerate(zip(m1, m3)):
        axes[0].text(v3 + 0.05, y_pos[i] + h_w, f"{v3:.2f}", va="center", fontsize=8, fontweight="bold", color="#922b21")
    axes[0].legend(loc="lower right", fontsize=8.2, framealpha=0.95)

    # Right: 3-Year Career Trajectory Macro-F1 (%)
    f1s = [r["test_macro_f1"] for r in rows]
    bar_colors = [
        "#27ae60" if r["model_key"] == best_key else ("#95a5a6" if r["model_key"] == "naive" else "#2c5f8a")
        for r in rows
    ]
    bars1 = axes[1].barh(y_pos, f1s, color=bar_colors, edgecolor="white")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("3 Yıllık Kariyer Trendi Macro-F1 (%) — Yüksek Daha İyi")
    axes[1].set_title("Gerçek FC 27 (3 Yıllık) Kariyer Trendi Sınıflandırması")
    axes[1].set_xlim(0, max(f1s) * 1.2)
    for b, v in zip(bars1, f1s):
        axes[1].text(v + 0.8, b.get_y() + b.get_height() / 2, f"%{v:.1f}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Confusion Matrix (3-yr Trend) + Predicted vs Actual EA FC 27 (+3 yr)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=180)

    cm = confusion_matrix(true_trend, pred_trend)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=80)
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    axes[0].set_xticklabels(CLASS_NAMES)
    axes[0].set_yticklabels(CLASS_NAMES)
    axes[0].set_xlabel("Tahmin Edilen 3 Yıllık Trend")
    axes[0].set_ylabel("Gerçek 3 Yıllık Trend (FC 24 → FC 27)")
    axes[0].set_title(f"Karışıklık Matrisi — {best_name} (Macro-F1: %{best_row['test_macro_f1']:.1f})")
    axes[0].grid(False)
    for i in range(3):
        for j in range(3):
            color = "white" if cm_norm[i, j] > 42 else "black"
            axes[0].text(j, i, f"{cm_norm[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center", color=color, fontsize=9.5)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Satır Yüzdesi (%)")

    # Scatter plot for +3 year forecast (FC 27!)
    axes[1].scatter(true_ovrs[:, 2], pred_ovrs[:, 2], alpha=0.25, s=15, color="#1f618d", edgecolors="none")
    lims = [48, 95]
    axes[1].plot(lims, lims, "r--", linewidth=1.8, label="Mükemmel Tahmin (y = x)")
    axes[1].plot(lims, [l + 3 for l in lims], "g:", linewidth=1.3, alpha=0.85, label="±3 Puan Bandı")
    axes[1].plot(lims, [l - 3 for l in lims], "g:", linewidth=1.3, alpha=0.85)
    axes[1].set_xlim(lims)
    axes[1].set_ylim(lims)
    axes[1].set_xlabel("Gerçek EA FC 27 Overall (+3 Yıl)")
    axes[1].set_ylabel("Tahmin Edilen EA FC 27 Overall")
    axes[1].set_title(
        f"3 Yıl İleri Tahmin: Gerçek vs. Tahmin EA FC 27\n"
        f"(MAE={best_row['test_mae_y3']:.2f}, R²={best_row['test_r2_ovr_y3']:.3f}, ±3 Puan: %{best_row['test_within_3_y3']:.1f})"
    )
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_confusion_and_scatter.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: Age Group Error + Horizon Uncertainty Curve + Seq2Seq Attention Weights
    # ------------------------------------------------------------------
    abs_err_3yr = np.abs(true_ovrs[:, 2] - pred_ovrs[:, 2])
    abs_err_avg = np.mean(np.abs(true_ovrs - pred_ovrs), axis=1)
    ages = np.array([m["age_last"] for m in test_meta])
    pos_groups = np.array([m["pos_group"] for m in test_meta])

    age_bins = [
        ("Genç\n(≤21)", ages <= 21),
        ("Gelişim\n(22–25)", (ages >= 22) & (ages <= 25)),
        ("Zirve\n(26–29)", (ages >= 26) & (ages <= 29)),
        ("Veteran\n(30+)", ages >= 30),
    ]
    pos_order = ["GK", "DEF", "MID", "FWD"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=180)

    a_labels = [lbl for lbl, _ in age_bins]
    a_maes = [float(np.mean(abs_err_3yr[mask])) for _, mask in age_bins]
    a_counts = [int(np.sum(mask)) for _, mask in age_bins]
    bars_a = axes[0].bar(a_labels, a_maes, color=["#e74c3c", "#f39c12", "#27ae60", "#2980b9"], edgecolor="white")
    axes[0].set_title("Yaş Grubuna Göre 3 Yıllık Hata (FC 27 MAE)")
    axes[0].set_ylabel("MAE (Overall Puanı)")
    axes[0].set_ylim(0, max(a_maes) * 1.25)
    for b, v, cnt in zip(bars_a, a_maes, a_counts):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}\n(n={cnt})", ha="center", va="bottom", fontsize=8.5)

    # Panel 2: Horizon Growth (Naive vs Best DL across +1, +2, +3 years!)
    naive_row = next(r for r in rows if r["model_key"] == "naive")
    horizons = ["FC 25\n(+1 Yıl)", "FC 26\n(+2 Yıl)", "FC 27\n(+3 Yıl)"]
    x_h = np.arange(3)
    axes[1].plot(x_h, [naive_row["test_mae_y1"], naive_row["test_mae_y2"], naive_row["test_mae_y3"]],
                 marker="s", linestyle="--", linewidth=2.2, color="#7f8c8d", label="Naive Baseline (Δ=0)")
    axes[1].plot(x_h, [best_row["test_mae_y1"], best_row["test_mae_y2"], best_row["test_mae_y3"]],
                 marker="o", linewidth=2.6, color="#27ae60", label=best_name)
    for i, (vn, vb) in enumerate(zip(
        [naive_row["test_mae_y1"], naive_row["test_mae_y2"], naive_row["test_mae_y3"]],
        [best_row["test_mae_y1"], best_row["test_mae_y2"], best_row["test_mae_y3"]],
    )):
        axes[1].annotate(f"{vn:.2f}", (i, vn), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#555")
        axes[1].annotate(f"{vb:.2f}", (i, vb), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9, fontweight="bold", color="#1e8449")
    axes[1].set_xticks(x_h)
    axes[1].set_xticklabels(horizons)
    axes[1].set_ylim(1.0, max(naive_row["test_mae_y3"] + 0.6, 3.6))
    axes[1].set_ylabel("Test MAE (Overall Puanı)")
    axes[1].set_title("Ufuk Uzadıkça Derin Öğrenme Kazanımı (+1→+3 Yıl)")
    axes[1].legend(loc="upper left", fontsize=8.5)

    # Panel 3: Seq2Seq Cross-Attention Weights across FIFA 22, 23, FC 24
    season_labels = ["FIFA 22\n(t-2)", "FIFA 23\n(t-1)", "EA FC 24\n(t)"]
    cls_colors = ["#e74c3c", "#3498db", "#27ae60"]
    x_s = np.arange(3)
    for c_idx in range(3):
        mean_w = attn_weights[true_trend == c_idx].mean(axis=0) * 100.0
        axes[2].plot(x_s, mean_w, marker="o", linewidth=2.3, color=cls_colors[c_idx], label=CLASS_SHORT[c_idx])
    axes[2].set_xticks(x_s)
    axes[2].set_xticklabels(season_labels)
    axes[2].set_ylabel("Ortalama Attention Ağırlığı (%)")
    axes[2].set_title("Seq2Seq + Attention: Sezon Odak Ağırlıkları")
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_error_and_attention_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Save detailed Error Analysis JSON (Real FC 25-26-27 Star Comparisons!)
    # ------------------------------------------------------------------
    cls_rep = classification_report(true_trend, pred_trend, target_names=CLASS_SHORT, output_dict=True)
    p_maes = {p: round(float(np.mean(abs_err_3yr[pos_groups == p])), 3) for p in pos_order}

    order_worst = np.argsort(-abs_err_3yr)[:10]
    worst_cases = []
    for idx in order_worst:
        m = test_meta[int(idx)]
        worst_cases.append({
            "short_name": m["short_name"],
            "club_name": m["club_name"],
            "age_last": m["age_last"],
            "position": m["position"],
            "history_22_24": m["input_overalls"],
            "actual_25_27": m["future_overalls"],
            "pred_25_27": [round(float(x), 1) for x in pred_ovrs[idx]],
            "err_fc27": round(float(abs_err_3yr[idx]), 2),
        })

    star_order = [
        (20801, "Cristiano Ronaldo"),
        (158023, "L. Messi"),
        (231747, "K. Mbappé"),
        (232293, "V. Osimhen"),
        (246430, "D. Vlahović"),
        (209331, "M. Salah"),
        (202126, "H. Kane"),
        (252371, "J. Bellingham"),
        (239085, "E. Haaland"),
        (235152, "F. Kadıoğlu"),
    ]
    pid_to_idx = {m["player_id"]: i for i, m in enumerate(test_meta)}
    star_cases = []
    for pid, display_name in star_order:
        if pid in pid_to_idx:
            i = pid_to_idx[pid]
            m = test_meta[i]
            star_cases.append({
                "player_id": pid,
                "short_name": display_name,
                "club_name": m["club_name"],
                "age_24": m["age_last"],
                "position": m["position"],
                "history_22_24": m["input_overalls"],
                "actual_25_27": m["future_overalls"],
                "pred_25_27": [round(float(x), 1) for x in pred_ovrs[i]],
                "pred_trend": CLASS_SHORT[int(pred_trend[i])],
                "true_trend": CLASS_SHORT[int(true_trend[i])],
                "avg_err": round(float(abs_err_avg[i]), 2),
            })

    # Also compute live FC 28-30 highlight forecasts using Seq2Seq + Attention (best 3-yr MAE & R2 + interpretable)
    import torch
    from models import build_model
    with open(PROC_DIR / "future28_30_meta.json", "r", encoding="utf-8") as f:
        fut_meta = json.load(f)
    X_fut = npz_data["X_future28_30"]
    fut_model_key = "seq2seq_attention"
    ckpt = torch.load(OUT_DIR / "models" / f"{fut_model_key}.pt", map_location="cpu", weights_only=True)
    fut_model = build_model(fut_model_key, input_dim=ckpt["input_dim"], seq_len=ckpt["seq_len"], horizon=ckpt.get("horizon", 3))
    fut_model.load_state_dict(ckpt["state_dict"])
    fut_model.eval()
    fut_pid_to_idx = {m["player_id"]: i for i, m in enumerate(fut_meta)}
    future_highlights = []
    for pid, label in [(246147, "Mason Greenwood"), (277643, "Lamine Yamal"), (277954, "Kenan Yıldız"), (264309, "Arda Güler")]:
        if pid in fut_pid_to_idx:
            idx_f = fut_pid_to_idx[pid]
            fm = fut_meta[idx_f]
            with torch.no_grad():
                p_d, logits_f, _ = fut_model(torch.from_numpy(X_fut[idx_f : idx_f + 1]))
            p_o = [round(float(np.clip(fm["last_ovr"] + d, 40.0, 99.0)), 1) for d in p_d.squeeze(0).numpy()]
            tr = CLASS_SHORT[int(torch.argmax(logits_f, dim=-1).item())]
            future_highlights.append({
                "short_name": label,
                "age_27": fm["age_last"],
                "history_25_27": fm["input_overalls"],
                "pred_28_30": p_o,
                "pred_trend": tr,
            })

    report = {
        "best_model_key": best_key,
        "best_model_name": best_name,
        "classification_report": cls_rep,
        "age_group_mae_fc27": {lbl.replace("\n", " "): round(v, 3) for lbl, v in zip(a_labels, a_maes)},
        "pos_group_mae_fc27": p_maes,
        "mean_attention_weights_pct": [round(float(w), 2) for w in (attn_weights.mean(axis=0) * 100.0)],
        "worst_10_errors": worst_cases,
        "notable_stars": star_cases,
        "future_28_30_highlights": future_highlights,
    }
    with open(OUT_DIR / "error_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Evaluation completed for best model: {best_name}")
    print("Age Group FC27 MAE:", report["age_group_mae_fc27"])
    print("Position Group FC27 MAE:", report["pos_group_mae_fc27"])
    print("Seq2Seq Mean Attention (%):", report["mean_attention_weights_pct"])
    print("\nNotable Star 3-Year Forecasts (Input 22-24 -> Real vs Pred FC 25-26-27):")
    for sc in star_cases:
        print(
            f"  {sc['short_name']:17s} ({sc['age_24']}y): hist={sc['history_22_24']} | "
            f"REAL 25-27={sc['actual_25_27']} vs PRED={sc['pred_25_27']} "
            f"[{sc['pred_trend']}/{sc['true_trend']}]"
        )


if __name__ == "__main__":
    main()
