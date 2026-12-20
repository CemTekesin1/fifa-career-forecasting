"""Train and benchmark 7 Multi-Horizon Deep Learning architectures + Naive Baseline.

Trains on FIFA 15-23, validates on FIFA 22-24, and tests on REAL unseen EA FC 25, FC 26, FC 27!
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from models import build_model, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "outputs" / "processed"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
OUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 35
PATIENCE = 7
LR = 1.5e-3
WEIGHT_DECAY = 1e-4
CLS_LOSS_WEIGHT = 1.0

MODEL_LIST = [
    ("mlp", "MLP Baseline"),
    ("rnn", "Vanilla RNN"),
    ("lstm", "LSTM"),
    ("gru", "GRU"),
    ("lstm_attention", "BiLSTM + Attention"),
    ("seq2seq_attention", "Seq2Seq + Attention"),
    ("transformer", "Temporal Transformer"),
]


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_multi_horizon_metrics(
    last_ovr: np.ndarray,
    true_deltas: np.ndarray,
    true_trend: np.ndarray,
    pred_deltas: np.ndarray,
    pred_trend: np.ndarray,
) -> dict:
    # true_deltas, pred_deltas: (N, 3)
    true_ovrs = last_ovr[:, None] + true_deltas
    pred_ovrs = last_ovr[:, None] + pred_deltas

    mae_h = [float(mean_absolute_error(true_ovrs[:, h], pred_ovrs[:, h])) for h in range(3)]
    rmse_h = [float(np.sqrt(mean_squared_error(true_ovrs[:, h], pred_ovrs[:, h]))) for h in range(3)]
    r2_ovr_h = [float(r2_score(true_ovrs[:, h], pred_ovrs[:, h])) for h in range(3)]
    r2_delta_h = [float(r2_score(true_deltas[:, h], pred_deltas[:, h])) for h in range(3)]

    return {
        "mae_avg": float(np.mean(mae_h)),
        "mae_y1": mae_h[0],
        "mae_y2": mae_h[1],
        "mae_y3": mae_h[2],
        "rmse_avg": float(np.mean(rmse_h)),
        "rmse_y1": rmse_h[0],
        "rmse_y2": rmse_h[1],
        "rmse_y3": rmse_h[2],
        "r2_ovr_avg": float(np.mean(r2_ovr_h)),
        "r2_ovr_y3": r2_ovr_h[2],
        "r2_delta_avg": float(np.mean(r2_delta_h)),
        "r2_delta_y3": r2_delta_h[2],
        "within_2_y1": float(100.0 * np.mean(np.abs(true_ovrs[:, 0] - np.round(pred_ovrs[:, 0])) <= 2.0)),
        "within_3_y3": float(100.0 * np.mean(np.abs(true_ovrs[:, 2] - np.round(pred_ovrs[:, 2])) <= 3.0)),
        "accuracy": float(100.0 * accuracy_score(true_trend, pred_trend)),
        "macro_f1": float(100.0 * f1_score(true_trend, pred_trend, average="macro", zero_division=0)),
        "weighted_f1": float(100.0 * f1_score(true_trend, pred_trend, average="weighted", zero_division=0)),
    }


@torch.no_grad()
def predict_model(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    preds_deltas, preds_probs, attn_list = [], [], []
    for (xb,) in loader:
        xb = xb.to(device)
        p_deltas, logits, attn = model(xb)
        probs = torch.softmax(logits, dim=-1)
        preds_deltas.append(p_deltas.cpu().numpy())
        preds_probs.append(probs.cpu().numpy())
        if attn is not None:
            attn_list.append(attn.cpu().numpy())

    pred_deltas = np.concatenate(preds_deltas, axis=0)
    pred_probs = np.concatenate(preds_probs, axis=0)
    pred_trend = np.argmax(pred_probs, axis=-1)
    attn_arr = np.concatenate(attn_list, axis=0) if attn_list else None
    return pred_deltas, pred_trend, pred_probs, attn_arr


def train_single_model(
    model_key: str,
    display_name: str,
    data: dict,
    class_weights: torch.Tensor,
    device: torch.device,
):
    seed_everything(SEED)
    seq_len = data["X_train"].shape[1]
    input_dim = data["X_train"].shape[2]
    horizon = data["y_deltas_train"].shape[1]

    model = build_model(model_key, input_dim=input_dim, seq_len=seq_len, horizon=horizon).to(device)
    n_params = count_parameters(model)

    train_ds = TensorDataset(
        torch.from_numpy(data["X_train"]),
        torch.from_numpy(data["y_deltas_train"]),
        torch.from_numpy(data["y_trend_train"]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(data["X_val"]),
        torch.from_numpy(data["y_deltas_val"]),
        torch.from_numpy(data["y_trend_val"]),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    val_eval_loader = DataLoader(TensorDataset(torch.from_numpy(data["X_val"])), batch_size=512, shuffle=False)
    test_eval_loader = DataLoader(TensorDataset(torch.from_numpy(data["X_test"])), batch_size=512, shuffle=False)

    reg_criterion = nn.SmoothL1Loss(beta=1.5)
    cls_criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": [], "val_mae_avg": [], "val_macro_f1": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0
        for xb, yb_deltas, yb_trend in train_loader:
            xb = xb.to(device)
            yb_deltas = yb_deltas.to(device)
            yb_trend = yb_trend.to(device)

            optimizer.zero_grad()
            p_deltas, logits, _ = model(xb)
            loss_reg = reg_criterion(p_deltas, yb_deltas)
            loss_cls = cls_criterion(logits, yb_trend)
            loss = loss_reg + CLS_LOSS_WEIGHT * loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = xb.size(0)
            total_loss += loss.item() * bs
            n_samples += bs

        train_loss = total_loss / n_samples

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb_deltas, yb_trend in val_loader:
                xb = xb.to(device)
                yb_deltas = yb_deltas.to(device)
                yb_trend = yb_trend.to(device)
                p_deltas, logits, _ = model(xb)
                loss = reg_criterion(p_deltas, yb_deltas) + CLS_LOSS_WEIGHT * cls_criterion(logits, yb_trend)
                val_loss_sum += loss.item() * xb.size(0)
                val_n += xb.size(0)
        val_loss = val_loss_sum / val_n

        val_p_deltas, val_p_trend, _, _ = predict_model(model, val_eval_loader, device)
        val_m = compute_multi_horizon_metrics(
            data["last_ovr_val"], data["y_deltas_val"], data["y_trend_val"], val_p_deltas, val_p_trend
        )

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_mae_avg"].append(val_m["mae_avg"])
        history["val_macro_f1"].append(val_m["macro_f1"])

        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    torch.save(
        {
            "model_key": model_key,
            "display_name": display_name,
            "input_dim": input_dim,
            "seq_len": seq_len,
            "horizon": horizon,
            "state_dict": best_state,
            "best_epoch": best_epoch,
        },
        MODEL_DIR / f"{model_key}.pt",
    )

    val_p_deltas, val_p_trend, _, _ = predict_model(model, val_eval_loader, device)
    test_p_deltas, test_p_trend, test_probs, test_attn = predict_model(model, test_eval_loader, device)

    val_metrics = compute_multi_horizon_metrics(
        data["last_ovr_val"], data["y_deltas_val"], data["y_trend_val"], val_p_deltas, val_p_trend
    )
    test_metrics = compute_multi_horizon_metrics(
        data["last_ovr_test"], data["y_deltas_test"], data["y_trend_test"], test_p_deltas, test_p_trend
    )

    print(
        f"[{display_name:20s}] params={n_params:7,d} | ep={best_epoch:2d}/{epoch:2d} | {elapsed:5.1f}s | "
        f"FC25-27 TEST MAE(+1/+2/+3)=({test_metrics['mae_y1']:.2f}/{test_metrics['mae_y2']:.2f}/{test_metrics['mae_y3']:.2f}) "
        f"avg={test_metrics['mae_avg']:.3f} | R2_Δ3={test_metrics['r2_delta_y3']:.3f} | Macro-F1={test_metrics['macro_f1']:.2f}%"
    )

    row = {
        "model_key": model_key,
        "model_name": display_name,
        "params": n_params,
        "best_epoch": best_epoch,
        "train_time_s": round(elapsed, 1),
        **{f"val_{k}": v for k, v in val_metrics.items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }
    return row, history, (test_p_deltas, test_p_trend, test_probs, test_attn)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 3-to-3 Multi-Horizon Models on device: {device}")

    npz = np.load(PROC_DIR / "dataset_splits.npz")
    data = {k: npz[k] for k in npz.files}

    counts = np.bincount(data["y_trend_train"], minlength=3).astype(np.float32)
    weights = counts.sum() / (3.0 * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32)
    print(f"Train 3-yr class counts: {counts.astype(int).tolist()} -> weights={np.round(weights, 3).tolist()}")

    results = []
    histories = {}
    all_test_preds = {}

    # 0. Naive Baseline (Δ = 0 across all 3 future years, Trend = Stable)
    naive_val = compute_multi_horizon_metrics(
        data["last_ovr_val"],
        data["y_deltas_val"],
        data["y_trend_val"],
        np.zeros_like(data["y_deltas_val"]),
        np.ones_like(data["y_trend_val"]),
    )
    naive_test = compute_multi_horizon_metrics(
        data["last_ovr_test"],
        data["y_deltas_test"],
        data["y_trend_test"],
        np.zeros_like(data["y_deltas_test"]),
        np.ones_like(data["y_trend_test"]),
    )
    print(
        f"[{'Naive Baseline':20s}] params=      0 | ep= -/ - |  0.0s | "
        f"FC25-27 TEST MAE(+1/+2/+3)=({naive_test['mae_y1']:.2f}/{naive_test['mae_y2']:.2f}/{naive_test['mae_y3']:.2f}) "
        f"avg={naive_test['mae_avg']:.3f} | R2_Δ3={naive_test['r2_delta_y3']:.3f} | Macro-F1={naive_test['macro_f1']:.2f}%"
    )
    results.append({
        "model_key": "naive",
        "model_name": "Naive Baseline (Δ=0)",
        "params": 0,
        "best_epoch": 0,
        "train_time_s": 0.0,
        **{f"val_{k}": v for k, v in naive_val.items()},
        **{f"test_{k}": v for k, v in naive_test.items()},
    })

    for model_key, display_name in MODEL_LIST:
        row, hist, preds = train_single_model(model_key, display_name, data, class_weights, device)
        results.append(row)
        histories[model_key] = {"display_name": display_name, **hist}
        all_test_preds[model_key] = preds

    # Select best DL model on validation set (combined MAE & Macro-F1)
    dl_rows = [r for r in results if r["model_key"] != "naive"]
    best_row = min(dl_rows, key=lambda r: (r["val_mae_avg"] - 0.01 * r["val_macro_f1"]))
    best_key = best_row["model_key"]
    print(f"\n>>> Best multi-horizon model on validation: {best_row['model_name']} ({best_key})")

    best_p_deltas, best_p_trend, best_probs, best_attn = all_test_preds[best_key]
    seq2seq_p_deltas, seq2seq_p_trend, seq2seq_probs, seq2seq_attn = all_test_preds["seq2seq_attention"]

    save_dict = {
        "best_model_key": np.array(best_key),
        "pred_deltas": best_p_deltas,
        "pred_trend": best_p_trend,
        "pred_probs": best_probs,
        "attn_weights": best_attn if best_attn is not None else seq2seq_attn,
        "seq2seq_attn_weights": seq2seq_attn,
    }
    np.savez_compressed(OUT_DIR / "best_test_predictions.npz", **save_dict)

    pd.DataFrame(results).to_csv(OUT_DIR / "benchmark_results.csv", index=False)
    with open(OUT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump({"best_model_key": best_key, "results": results}, f, indent=2, ensure_ascii=False)
    with open(OUT_DIR / "training_histories.json", "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2, ensure_ascii=False)
    print("Saved 3-year multi-horizon benchmark results and checkpoints.")


if __name__ == "__main__":
    main()
