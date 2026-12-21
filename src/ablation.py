"""Classical ML baselines (Ridge, HistGradientBoosting) and Hyperparameter/Multi-Task Ablation Study.

Provides rigorous scientific evidence for:
  1. Classical ML vs. Sequential Deep Learning on the exact same real EA FC 25-26-27 test split.
  2. Systematic hyperparameter tuning (hidden_dim, dropout) and Multi-Task vs. Single-Task ablation.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from torch.utils.data import DataLoader, TensorDataset

from models import GRUModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "outputs" / "processed"
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

SEED = 42


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def eval_preds(last_ovr, true_deltas, true_trend, pred_deltas, pred_trend):
    true_ovrs = last_ovr[:, None] + true_deltas
    pred_ovrs = last_ovr[:, None] + pred_deltas
    mae_h = [float(mean_absolute_error(true_ovrs[:, h], pred_ovrs[:, h])) for h in range(3)]
    return {
        "mae_y1": round(mae_h[0], 3),
        "mae_y2": round(mae_h[1], 3),
        "mae_y3": round(mae_h[2], 3),
        "mae_avg": round(float(np.mean(mae_h)), 3),
        "r2_delta_y3": round(float(r2_score(true_deltas[:, 2], pred_deltas[:, 2])), 3),
        "macro_f1": round(float(100.0 * f1_score(true_trend, pred_trend, average="macro", zero_division=0)), 2)
        if pred_trend is not None else None,
        "accuracy": round(float(100.0 * accuracy_score(true_trend, pred_trend)), 2)
        if pred_trend is not None else None,
    }


def run_classical_ml(data: dict) -> list[dict]:
    print("\n--- Running Classical ML Baselines (Flattened 3x58 = 174 features) ---")
    X_tr = data["X_train"].reshape(len(data["X_train"]), -1)
    X_te = data["X_test"].reshape(len(data["X_test"]), -1)
    y_d_tr, y_t_tr = data["y_deltas_train"], data["y_trend_train"]
    y_d_te, y_t_te = data["y_deltas_test"], data["y_trend_test"]
    last_te = data["last_ovr_test"]

    results = []

    # 1. Linear Classical ML: Ridge + Balanced Logistic Regression
    t0 = time.time()
    ridge = Ridge(alpha=100.0, random_state=SEED)
    ridge.fit(X_tr, y_d_tr)
    pred_d = ridge.predict(X_te)

    logreg = LogisticRegression(max_iter=500, class_weight="balanced", C=0.5, random_state=SEED)
    logreg.fit(X_tr, y_t_tr)
    pred_t = logreg.predict(X_te)
    m_lin = eval_preds(last_te, y_d_te, y_t_te, pred_d, pred_t)
    m_lin["model_name"] = "Ridge + LogisticReg (Klasik Lineer)"
    m_lin["time_s"] = round(time.time() - t0, 1)
    results.append(m_lin)
    print(f"  [Ridge + LogReg ] MAE_avg={m_lin['mae_avg']:.3f} (FC27={m_lin['mae_y3']:.2f}) | R2_Δ3={m_lin['r2_delta_y3']:.3f} | Macro-F1={m_lin['macro_f1']:.2f}%")

    # 2. Gradient Boosted Trees: HistGradientBoosting (LightGBM-style)
    t0 = time.time()
    hgb_reg = MultiOutputRegressor(
        HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.05, random_state=SEED)
    )
    hgb_reg.fit(X_tr, y_d_tr)
    pred_d_gb = hgb_reg.predict(X_te)

    hgb_cls = HistGradientBoostingClassifier(
        max_iter=150, max_depth=6, learning_rate=0.05, class_weight="balanced", random_state=SEED
    )
    hgb_cls.fit(X_tr, y_t_tr)
    pred_t_gb = hgb_cls.predict(X_te)
    m_gb = eval_preds(last_te, y_d_te, y_t_te, pred_d_gb, pred_t_gb)
    m_gb["model_name"] = "HistGradientBoosting (Klasik Ağaç)"
    m_gb["time_s"] = round(time.time() - t0, 1)
    results.append(m_gb)
    print(f"  [HistGradBoost  ] MAE_avg={m_gb['mae_avg']:.3f} (FC27={m_gb['mae_y3']:.2f}) | R2_Δ3={m_gb['r2_delta_y3']:.3f} | Macro-F1={m_gb['macro_f1']:.2f}%")

    return results


def train_gru_variant(data: dict, hidden_dim: int, dropout: float, cls_weight: float, label: str) -> dict:
    seed_everything(SEED)
    device = torch.device("cpu")
    input_dim = data["X_train"].shape[2]
    model = GRUModel(input_dim=input_dim, horizon=3, hidden_dim=hidden_dim, num_layers=2, dropout=dropout).to(device)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(data["X_train"]),
            torch.from_numpy(data["y_deltas_train"]),
            torch.from_numpy(data["y_trend_train"]),
        ),
        batch_size=256,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(data["X_val"]),
            torch.from_numpy(data["y_deltas_val"]),
            torch.from_numpy(data["y_trend_val"]),
        ),
        batch_size=512,
        shuffle=False,
    )

    counts = np.bincount(data["y_trend_train"], minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32)
    reg_crit = nn.SmoothL1Loss(beta=1.5)
    cls_crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    best_loss = float("inf")
    best_state = None
    best_ep = 0
    wait = 0
    t0 = time.time()

    for ep in range(1, 26):
        model.train()
        for xb, yb_d, yb_t in train_loader:
            opt.zero_grad()
            pd_out, logits, _ = model(xb)
            loss = reg_crit(pd_out, yb_d)
            if cls_weight > 0:
                loss = loss + cls_weight * cls_crit(logits, yb_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_loss, n_v = 0.0, 0
        with torch.no_grad():
            for xb, yb_d, yb_t in val_loader:
                pd_out, logits, _ = model(xb)
                l = reg_crit(pd_out, yb_d)
                if cls_weight > 0:
                    l = l + cls_weight * cls_crit(logits, yb_t)
                v_loss += l.item() * xb.size(0)
                n_v += xb.size(0)
        v_loss /= n_v
        sched.step(v_loss)
        if v_loss < best_loss - 1e-4:
            best_loss = v_loss
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        xb_val = torch.from_numpy(data["X_val"])
        vp_d, v_log, _ = model(xb_val)
        vp_t = torch.argmax(v_log, dim=-1).numpy() if cls_weight > 0 else None

        xb_te = torch.from_numpy(data["X_test"])
        tp_d, t_log, _ = model(xb_te)
        tp_t = torch.argmax(t_log, dim=-1).numpy() if cls_weight > 0 else None

    val_m = eval_preds(data["last_ovr_val"], data["y_deltas_val"], data["y_trend_val"], vp_d.numpy(), vp_t)
    test_m = eval_preds(data["last_ovr_test"], data["y_deltas_test"], data["y_trend_test"], tp_d.numpy(), tp_t)
    elapsed = round(time.time() - t0, 1)

    print(
        f"  [{label:26s}] ep={best_ep:2d} | {elapsed:4.1f}s | "
        f"VAL MAE={val_m['mae_avg']:.3f} | TEST MAE={test_m['mae_avg']:.3f} (FC27={test_m['mae_y3']:.2f}) | "
        f"Macro-F1={test_m['macro_f1']}"
    )
    return {
        "config": label,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "cls_weight": cls_weight,
        "best_epoch": best_ep,
        "time_s": elapsed,
        "val_mae_avg": val_m["mae_avg"],
        "val_macro_f1": val_m["macro_f1"],
        "test_mae_avg": test_m["mae_avg"],
        "test_mae_y3": test_m["mae_y3"],
        "test_r2_delta_y3": test_m["r2_delta_y3"],
        "test_macro_f1": test_m["macro_f1"],
    }


def plot_ablation(classical: list[dict], ablations: list[dict], dl_best: dict):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=180)

    # Left: Classical ML vs Deep Learning (3-yr Avg MAE & Macro-F1)
    comp_labels = [
        "Ridge + LogReg\n(Klasik Lineer)",
        "HistGradBoost\n(Klasik Ağaç)",
        "GRU\n(Derin Öğrenme)",
        "Seq2Seq + Attn\n(Derin Öğrenme)",
    ]
    comp_mae = [classical[0]["mae_avg"], classical[1]["mae_avg"], dl_best["gru"]["test_mae_avg"], dl_best["seq2seq_attention"]["test_mae_avg"]]
    comp_f1 = [classical[0]["macro_f1"], classical[1]["macro_f1"], dl_best["gru"]["test_macro_f1"], dl_best["seq2seq_attention"]["test_macro_f1"]]

    x = np.arange(len(comp_labels))
    w = 0.36
    ax_l = axes[0]
    bars1 = ax_l.bar(x - w / 2, comp_mae, w, color="#2b2b2b", label="3 Yıllık Ort. MAE ↓")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(comp_labels, fontsize=8.8)
    ax_l.set_ylabel("3 Yıllık Ort. MAE (Düşük İyi)")
    ax_l.set_ylim(1.85, 2.35)
    for b, v in zip(bars1, comp_mae):
        ax_l.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_r = ax_l.twinx()
    bars2 = ax_r.bar(x + w / 2, comp_f1, w, color="#71717a", label="3 Yıl Macro-F1 (%) ↑")
    ax_r.set_ylabel("Macro-F1 (%) (Yüksek İyi)")
    ax_r.set_ylim(38, 54)
    ax_r.grid(False)
    for b, v in zip(bars2, comp_f1):
        ax_r.text(b.get_x() + b.get_width() / 2, v + 0.35, f"%{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#3f3f46")
    ax_l.set_title("Klasik ML vs. Ardışık Derin Öğrenme (Gerçek FC 25–27)")

    # Right: Hyperparameter & Multi-Task Ablation on GRU
    ab_labels = [a["config"] for a in ablations]
    ab_maes = [a["test_mae_avg"] for a in ablations]
    cols = ["#18181b" if "Seçilen" in lbl else "#71717a" for lbl in ab_labels]
    y_p = np.arange(len(ab_labels))
    bars_ab = axes[1].barh(y_p, ab_maes, color=cols, edgecolor="white")
    axes[1].set_yticks(y_p)
    axes[1].set_yticklabels(ab_labels, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlim(1.98, max(ab_maes) + 0.04)
    axes[1].set_xlabel("Test 3 Yıllık Ort. MAE (Düşük Daha İyi)")
    axes[1].set_title("GRU Hiperparametre & Multi-Task Ablasyon Analizi")
    for b, v in zip(bars_ab, ab_maes):
        axes[1].text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_ablation_and_ml_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    npz = np.load(PROC_DIR / "dataset_splits.npz")
    data = {k: npz[k] for k in npz.files}

    classical = run_classical_ml(data)

    print("\n--- Running Hyperparameter & Multi-Task Ablation (GRU) ---")
    configs = [
        (64, 0.20, 1.0, "Hidden=64, Drop=0.20"),
        (96, 0.20, 1.0, "Hidden=96, Drop=0.20 (Seçilen)"),
        (128, 0.20, 1.0, "Hidden=128, Drop=0.20"),
        (96, 0.00, 1.0, "Hidden=96, Drop=0.00 (No Reg)"),
        (96, 0.35, 1.0, "Hidden=96, Drop=0.35"),
        (96, 0.20, 0.0, "Tek Görev (Sadece Regresyon)"),
    ]
    ablations = [train_gru_variant(data, h, d, cw, lbl) for h, d, cw, lbl in configs]

    with open(OUT_DIR / "benchmark_results.json", "r", encoding="utf-8") as f:
        bench = json.load(f)
    dl_lookup = {r["model_key"]: r for r in bench["results"]}

    plot_ablation(classical, ablations, dl_lookup)

    out = {"classical_ml": classical, "ablations": ablations}
    with open(OUT_DIR / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved outputs/ablation_results.json and outputs/figures/07_ablation_and_ml_comparison.png")


if __name__ == "__main__":
    main()
