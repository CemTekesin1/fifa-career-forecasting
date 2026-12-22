"""Interactive Gradio Live Demo for 3-Year Multi-Horizon FIFA / EA FC Career Forecasting.

Tabs:
  1. EA FC 28-29-30 Future Forecast (ALL 17,849 male EA FC 27 players + accent-insensitive search)
  2. Real EA FC 25-26-27 Test Verification (ALL 5,126 unseen test players)
  3. Custom Player What-If Simulator (Interactive age/position/form sliders + quick scenarios)
  4. Head-to-Head Player Comparison (Compare any 2 of 17,849 players across FC 25-30)
"""
from __future__ import annotations

import json
import os
import sys
import unicodedata
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models import build_model  # noqa: E402

PROC_DIR = PROJECT_ROOT / "outputs" / "processed"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
OUT_DIR = PROJECT_ROOT / "outputs"

TREND_LABELS = ["Düşüş (≤ -2)", "Stabil (-1..+1)", "Yükseliş (≥ +2)"]
TREND_COLORS = ["#e74c3c", "#3498db", "#27ae60"]

MODEL_OPTIONS = {
    "Seq2Seq + Attention": "seq2seq_attention",
    "BiLSTM + Attention": "lstm_attention",
    "Temporal Transformer": "transformer",
    "GRU": "gru",
    "LSTM": "lstm",
    "Vanilla RNN": "rnn",
    "MLP Baseline": "mlp",
}

MAX_DROPDOWN_ITEMS = 200


def normalize_search(text: str) -> str:
    """Normalize Turkish and European accents for forgiving search (e.g. calhanoglu -> Çalhanoğlu)."""
    if not text:
        return ""
    s = text.replace("İ", "i").replace("I", "i").replace("ı", "i")
    s = s.replace("Ş", "s").replace("ş", "s").replace("Ğ", "g").replace("ğ", "g")
    s = s.replace("Ü", "u").replace("ü", "u").replace("Ö", "o").replace("ö", "o")
    s = s.replace("Ç", "c").replace("ç", "c")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()


class DemoBackend:
    def __init__(self):
        with open(PROC_DIR / "metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        with open(PROC_DIR / "test_meta.json", "r", encoding="utf-8") as f:
            self.test_meta = json.load(f)

        # Load full 17,849-player FC 27 catalog if available, fallback to 9,190 3-yr subset
        full_meta_path = PROC_DIR / "all_fc27_meta.json"
        full_npz_path = PROC_DIR / "all_fc27_catalog.npz"
        npz_splits = np.load(PROC_DIR / "dataset_splits.npz")
        if full_meta_path.exists() and full_npz_path.exists():
            with open(full_meta_path, "r", encoding="utf-8") as f:
                self.future_meta = json.load(f)
            self.X_future = np.load(full_npz_path)["X_all_fc27"].astype(np.float32)
        else:
            with open(PROC_DIR / "future28_30_meta.json", "r", encoding="utf-8") as f:
                self.future_meta = json.load(f)
            self.X_future = npz_splits["X_future28_30"].astype(np.float32)

        self.X_test = npz_splits["X_test"].astype(np.float32)
        self.scaler = joblib.load(PROC_DIR / "scaler.joblib")
        self.feature_cols = self.metadata["feature_cols"]
        self.seq_len = self.metadata["seq_len"]
        self.horizon = self.metadata["horizon"]
        self.num_features = self.metadata["num_features"]
        self.mean_template = self.scaler.mean_.astype(np.float32)

        # Load all 7 trained PyTorch models
        self.models: dict[str, torch.nn.Module] = {}
        for display_name, key in MODEL_OPTIONS.items():
            ckpt_path = MODEL_DIR / f"{key}.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                m = build_model(
                    key,
                    input_dim=ckpt["input_dim"],
                    seq_len=ckpt["seq_len"],
                    horizon=ckpt.get("horizon", 3),
                )
                m.load_state_dict(ckpt["state_dict"])
                m.eval()
                self.models[display_name] = m

        # Index ALL 17,849 FC 27 players sorted by OVR descending
        self.future_order = sorted(
            range(len(self.future_meta)),
            key=lambda i: (-self.future_meta[i]["last_ovr"], self.future_meta[i]["short_name"]),
        )
        self.future_label_to_idx: dict[str, int] = {}
        self.future_all_labels: list[str] = []
        self.future_search_keys: list[str] = []
        for idx in self.future_order:
            m = self.future_meta[idx]
            h_len = m.get("history_len", 3)
            tag = "" if h_len == 3 else f" [{h_len}s]"
            lbl = f"{m['short_name']} ({m['position']}, {m['age_last']}y, FC27:{int(m['last_ovr'])}{tag}) — {m['club_name']}"
            if lbl in self.future_label_to_idx:
                lbl = f"{lbl} #{m['player_id']}"
            self.future_label_to_idx[lbl] = idx
            self.future_all_labels.append(lbl)
            self.future_search_keys.append(
                normalize_search(f"{m['short_name']} {m['club_name']} {m['nationality']} {m['position']}")
            )

        # Index ALL 5,126 unseen test players sorted by real FC 27 OVR descending
        self.test_order = sorted(
            range(len(self.test_meta)),
            key=lambda i: (-self.test_meta[i]["future_overalls"][-1], self.test_meta[i]["short_name"]),
        )
        self.test_label_to_idx: dict[str, int] = {}
        self.test_all_labels: list[str] = []
        self.test_search_keys: list[str] = []
        for idx in self.test_order:
            m = self.test_meta[idx]
            lbl = f"{m['short_name']} ({m['position']}, FC24:{int(m['last_ovr'])} → FC27:{m['future_overalls'][-1]}) — {m['club_name']}"
            if lbl in self.test_label_to_idx:
                lbl = f"{lbl} #{m['player_id']}"
            self.test_label_to_idx[lbl] = idx
            self.test_all_labels.append(lbl)
            self.test_search_keys.append(
                normalize_search(f"{m['short_name']} {m['club_name']} {m['nationality']} {m['position']}")
            )

        self.default_model = (
            "Seq2Seq + Attention"
            if "Seq2Seq + Attention" in self.models
            else list(self.models.keys())[0]
        )

    def search_future(self, query: str, limit: int = MAX_DROPDOWN_ITEMS) -> list[str]:
        q = normalize_search(query)
        if not q:
            return self.future_all_labels[:limit]
        tokens = q.split()
        out = []
        for lbl, sk in zip(self.future_all_labels, self.future_search_keys):
            if all(t in sk for t in tokens):
                out.append(lbl)
                if len(out) >= limit:
                    break
        return out or self.future_all_labels[:25]

    def search_test(self, query: str, limit: int = MAX_DROPDOWN_ITEMS) -> list[str]:
        q = normalize_search(query)
        if not q:
            return self.test_all_labels[:limit]
        tokens = q.split()
        out = []
        for lbl, sk in zip(self.test_all_labels, self.test_search_keys):
            if all(t in sk for t in tokens):
                out.append(lbl)
                if len(out) >= limit:
                    break
        return out or self.test_all_labels[:25]

    @torch.no_grad()
    def infer(self, x_scaled_single: np.ndarray, model_display: str):
        model = self.models[model_display]
        xb = torch.from_numpy(x_scaled_single[None, :, :].astype(np.float32))
        pred_deltas, logits, attn = model(xb)
        probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
        deltas = pred_deltas.squeeze(0).numpy()
        attn_np = attn.squeeze(0).numpy() if attn is not None else None
        return deltas, probs, attn_np


BACKEND = DemoBackend()


def find_exact_label(labels: list[str], search_keys: list[str], keyword: str) -> str:
    q = normalize_search(keyword)
    for lbl, sk in zip(labels, search_keys):
        if q in sk:
            return lbl
    return labels[0]


def render_fifa_card_3yr(
    name: str,
    club: str,
    nation: str,
    pos: str,
    age: int,
    last_ovr: float,
    pred_ovrs: list[float],
    target_seasons: list[int],
    trend_idx: int,
    card_stats: list[float],
    is_gk: bool = False,
    actual_ovrs: list[int] | None = None,
    banner_text: str = "EA FC 28–30 3 YILLIK TAHMİN",
    history_note: str = "",
) -> str:
    final_ovr = int(round(pred_ovrs[-1]))
    delta_3yr = pred_ovrs[-1] - last_ovr
    if final_ovr >= 85:
        bg = "linear-gradient(145deg, #b88a1e 0%, #e4be48 48%, #fbe98e 100%)"
        fg = "#1a1203"
        border = "#fff1a8"
        stat_bg = "#1c1506"
        stat_border = "rgba(255,241,168,0.55)"
        stat_val_col = "#ffffff"
        stat_lbl_col = "#f9e784"
        hr_col = "rgba(26,18,3,0.28)"
        hbox_bg = "#1c1506"
    elif final_ovr >= 75:
        bg = "linear-gradient(145deg, #c79c28 0%, #ecd065 52%, #fbf0a8 100%)"
        fg = "#1a1203"
        border = "#fae898"
        stat_bg = "#221a08"
        stat_border = "rgba(250,232,152,0.55)"
        stat_val_col = "#ffffff"
        stat_lbl_col = "#f9e784"
        hr_col = "rgba(26,18,3,0.25)"
        hbox_bg = "#221a08"
    else:
        bg = "linear-gradient(145deg, #8b919c 0%, #cfd4dc 55%, #f3f4f6 100%)"
        fg = "#111111"
        border = "#e4e4e7"
        stat_bg = "#18181b"
        stat_border = "rgba(228,228,231,0.5)"
        stat_val_col = "#ffffff"
        stat_lbl_col = "#e4e4e7"
        hr_col = "rgba(0,0,0,0.22)"
        hbox_bg = "#18181b"

    sign = "+" if delta_3yr >= 0 else ""
    badge_color = TREND_COLORS[trend_idx]
    trend_text = TREND_LABELS[trend_idx]

    horizon_boxes = []
    for idx_h, (yr, po) in enumerate(zip(target_seasons, pred_ovrs)):
        act_line = ""
        if actual_ovrs is not None:
            act_line = f'<div style="font-size:10.5px; color:#a7f3d0 !important; margin-top:2px;">Gerçek: <b style="color:#ffffff !important;">{actual_ovrs[idx_h]}</b></div>'
        horizon_boxes.append(
            f'<div style="flex:1; text-align:center; background:{hbox_bg}; border:1px solid {stat_border}; '
            f'border-radius:10px; padding:6px 4px;">'
            f'<div style="font-size:10.5px; font-weight:700; color:{stat_lbl_col} !important;">FC {yr}</div>'
            f'<div style="font-size:21px; font-weight:900; line-height:1.15; color:{stat_val_col} !important;">{po:.1f}</div>'
            f'{act_line}</div>'
        )
    horizon_html = "".join(horizon_boxes)

    if is_gk:
        stat_pairs = [
            ("DIV", int(round(card_stats[6]))),
            ("HAN", int(round(card_stats[7]))),
            ("KIC", int(round(card_stats[8]))),
            ("REF", int(round(card_stats[9]))),
            ("POS", int(round(card_stats[10]))),
            ("SPD", int(round(card_stats[11]))),
        ]
    else:
        stat_pairs = [
            ("PAC", int(round(card_stats[0]))),
            ("SHO", int(round(card_stats[1]))),
            ("PAS", int(round(card_stats[2]))),
            ("DRI", int(round(card_stats[3]))),
            ("DEF", int(round(card_stats[4]))),
            ("PHY", int(round(card_stats[5]))),
        ]

    stats_html = "".join(
        f'<div style="display:flex; justify-content:space-between; align-items:center; padding:2px 8px; font-size:14px;">'
        f'<span style="font-weight:900; color:{stat_val_col} !important;">{val}</span>'
        f'<span style="font-weight:700; color:{stat_lbl_col} !important; letter-spacing:0.5px;">{lbl}</span></div>'
        for lbl, val in stat_pairs
    )

    note_html = (
        f'<div style="text-align:center; margin-top:7px; font-size:10.5px; font-weight:700; color:{fg} !important; opacity:0.85;">{history_note}</div>'
        if history_note
        else ""
    )

    return f"""
    <div style="display:flex; justify-content:center; padding:6px;">
      <div style="width:325px; border-radius:20px; border:3px solid {border}; background:{bg}; color:{fg} !important;
                  box-shadow:0 14px 32px rgba(0,0,0,0.35); padding:16px 18px; font-family:'Segoe UI', sans-serif;">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div style="font-size:46px; font-weight:900; line-height:1; color:{fg} !important;">{final_ovr}</div>
            <div style="font-size:17px; font-weight:800; letter-spacing:1px; color:{fg} !important;">{pos} <span style="font-size:11px; color:{fg} !important;">(FC {target_seasons[-1]})</span></div>
            <div style="font-size:12px; font-weight:700; color:{fg} !important;">Başlangıç: {int(last_ovr)} ({sign}{delta_3yr:.1f} / 3 yıl)</div>
          </div>
          <div style="text-align:right;">
            <span style="display:inline-block; padding:4px 10px; border-radius:999px; background:{badge_color};
                         color:#ffffff !important; font-size:11px; font-weight:800;">{trend_text}</span>
            <div style="margin-top:6px; font-size:10.5px; font-weight:800; color:{fg} !important;">{banner_text}</div>
            <div style="font-size:12px; font-weight:700; color:{fg} !important;">Yaş: {age} → {age + 3}</div>
          </div>
        </div>
        <hr style="border:none; border-top:1.5px solid {hr_col}; margin:10px 0 8px 0;">
        <div style="text-align:center; font-size:19px; font-weight:900; text-transform:uppercase; color:{fg} !important;">
          {name}
        </div>
        <div style="text-align:center; font-size:12px; font-weight:700; color:{fg} !important; margin-bottom:10px;">
          {club} • {nation}
        </div>
        <div style="display:flex; gap:6px; margin-bottom:10px;">
          {horizon_html}
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px 14px; background:{stat_bg};
                    border:1px solid {stat_border}; border-radius:12px; padding:8px 10px;">
          {stats_html}
        </div>
        {note_html}
      </div>
    </div>
    """


def render_3yr_plot(
    input_seasons: list[int],
    input_overalls: list[int],
    target_seasons: list[int],
    pred_ovrs: list[float],
    probs: np.ndarray,
    attn: np.ndarray | None,
    player_name: str,
    model_name: str,
    actual_ovrs: list[int] | None = None,
    compare_curves: dict[str, list[float]] | None = None,
    history_len: int = 3,
):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=130)
    fig.patch.set_facecolor("#ffffff")

    in_labels = [f"FIFA {s}" if s < 24 else f"FC {s}" for s in input_seasons]
    tg_labels = [f"FC {s}" for s in target_seasons]
    x_in = np.arange(len(input_seasons))
    x_tg = np.arange(len(input_seasons), len(input_seasons) + len(target_seasons))

    axes[0].plot(x_in, input_overalls, marker="o", linewidth=2.6, markersize=8, color="#111111", label="Gerçek Geçmiş")
    x_conn = np.concatenate([[x_in[-1]], x_tg])
    y_conn = np.concatenate([[input_overalls[-1]], pred_ovrs])
    axes[0].plot(x_conn, y_conn, linestyle="--", marker="*", markersize=11, linewidth=2.6, color="#d97706", label=f"Seçili: {model_name}")

    if compare_curves:
        cmp_styles = [
            ("#2563eb", ":", "o"),
            ("#7c3aed", "-.", "^"),
            ("#dc2626", ":", "d"),
        ]
        for (c_name, c_vals), (col, ls, mk) in zip(compare_curves.items(), cmp_styles):
            y_c = np.concatenate([[input_overalls[-1]], c_vals])
            axes[0].plot(x_conn, y_c, linestyle=ls, marker=mk, markersize=5.5, linewidth=1.7, color=col, alpha=0.88, label=c_name)

    unc = np.array([0.0, 1.4, 2.0, 2.5])
    axes[0].fill_between(x_conn, y_conn - unc, y_conn + unc, color="#d97706", alpha=0.12, label="Belirsizlik Bandı")

    if actual_ovrs is not None:
        y_act_conn = np.concatenate([[input_overalls[-1]], actual_ovrs])
        axes[0].plot(x_conn, y_act_conn, marker="s", markersize=7.5, linewidth=2.4, color="#16a34a", label="Gerçek FC 25–27")
        for x_i, val in zip(x_tg, actual_ovrs):
            axes[0].annotate(f"{val}", (x_i, val), textcoords="offset points", xytext=(0, -15),
                             ha="center", fontweight="bold", fontsize=8.5, color="#15803d")

    for x_i, val in zip(x_in, input_overalls):
        axes[0].annotate(str(val), (x_i, val), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    for x_i, val in zip(x_tg, pred_ovrs):
        axes[0].annotate(f"{val:.1f}", (x_i, val), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontweight="bold", color="#b45309")

    all_vals = list(input_overalls) + list(pred_ovrs) + (list(actual_ovrs) if actual_ovrs is not None else [])
    if compare_curves:
        for c_vals in compare_curves.values():
            all_vals.extend(c_vals)
    axes[0].set_ylim(max(40, min(all_vals) - 7), min(99, max(all_vals) + 7))
    axes[0].set_xticks(list(x_in) + list(x_tg))
    axes[0].set_xticklabels(in_labels + tg_labels)
    axes[0].set_ylabel("Overall Puanı")
    h_note = f" ({history_len} Sezon Geçmiş)" if history_len < 3 else ""
    axes[0].set_title(f"{player_name} — Kariyer Eğrisi{h_note} ({model_name})", fontweight="bold")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best", fontsize=8)

    if attn is not None:
        attn_labels = ["FC 25 (t-2)", "FC 26 (t-1)", "FC 27 (t)"] if target_seasons[0] == 28 else ["FIFA 22 (t-2)", "FIFA 23 (t-1)", "FC 24 (t)"]
        axes[1].bar(attn_labels, attn * 100.0, color="#18181b", alpha=0.9, edgecolor="white")
        for idx_a, w in enumerate(attn * 100.0):
            axes[1].text(idx_a, w + 1.5, f"%{w:.1f}", ha="center", fontweight="bold", fontsize=9.5)
        axes[1].set_ylim(0, max(60, float(np.max(attn) * 100.0) + 14))
        axes[1].set_ylabel("Attention Ağırlığı (%)")
        axes[1].set_title(
            f"Temporal Attention Odak Dağılımı\n"
            f"3 Yıllık Trend → Düşüş: %{probs[0]*100:.0f} | Stabil: %{probs[1]*100:.0f} | Yükseliş: %{probs[2]*100:.0f}",
            fontweight="bold",
            fontsize=9.8,
        )
        axes[1].grid(True, alpha=0.25, axis="y")
    else:
        bars = axes[1].bar(TREND_LABELS, probs * 100.0, color=TREND_COLORS, edgecolor="white")
        for b, p in zip(bars, probs * 100.0):
            axes[1].text(b.get_x() + b.get_width() / 2, p + 1.5, f"%{p:.1f}", ha="center", fontweight="bold")
        axes[1].set_ylim(0, 108)
        axes[1].set_ylabel("3 Yıllık Trend Olasılığı (%)")
        axes[1].set_title(f"3 Yıllık Kariyer Trendi Olasılıkları ({model_name})", fontweight="bold")
        axes[1].grid(True, alpha=0.25, axis="y")

    plt.tight_layout()
    return fig


def get_compare_curves(x_scaled_single: np.ndarray, last_ovr: float, selected_model: str) -> dict[str, list[float]]:
    candidates = ["Seq2Seq + Attention", "GRU", "Temporal Transformer", "MLP Baseline"]
    out = {}
    for name in candidates:
        if name != selected_model and name in BACKEND.models:
            d, _, _ = BACKEND.infer(x_scaled_single, name)
            out[name] = [float(np.clip(last_ovr + x, 40.0, 99.0)) for x in d]
    return out


def predict_future_28_30(player_label: str, model_display: str, compare_all: bool = False):
    if player_label not in BACKEND.future_label_to_idx:
        player_label = BACKEND.future_all_labels[0]
    idx = BACKEND.future_label_to_idx[player_label]
    m = BACKEND.future_meta[idx]
    deltas, probs, attn = BACKEND.infer(BACKEND.X_future[idx], model_display)
    pred_ovrs = [float(np.clip(m["last_ovr"] + d, 40.0, 99.0)) for d in deltas]
    trend_idx = int(np.argmax(probs))
    cmp = get_compare_curves(BACKEND.X_future[idx], m["last_ovr"], model_display) if compare_all else None
    h_len = m.get("history_len", 3)
    h_note = "" if h_len == 3 else f"Not: Bu oyuncu EA FC 25–27 arasında {h_len} sezon veriye sahip (padding uygulandı)."

    card_html = render_fifa_card_3yr(
        name=m["short_name"],
        club=m["club_name"],
        nation=m["nationality"],
        pos=m["position"],
        age=m["age_last"],
        last_ovr=m["last_ovr"],
        pred_ovrs=pred_ovrs,
        target_seasons=[28, 29, 30],
        trend_idx=trend_idx,
        card_stats=m["card_stats"],
        is_gk=(m["pos_group"] == "GK"),
        banner_text="EA FC 28–30 3 YILLIK TAHMİN",
        history_note=h_note,
    )
    fig = render_3yr_plot(
        input_seasons=m["input_seasons"],
        input_overalls=m["input_overalls"],
        target_seasons=[28, 29, 30],
        pred_ovrs=pred_ovrs,
        probs=probs,
        attn=attn,
        player_name=m["short_name"],
        model_name=model_display,
        compare_curves=cmp,
        history_len=h_len,
    )
    return card_html, fig


def predict_test_25_27(player_label: str, model_display: str, compare_all: bool = False):
    if player_label not in BACKEND.test_label_to_idx:
        player_label = BACKEND.test_all_labels[0]
    idx = BACKEND.test_label_to_idx[player_label]
    m = BACKEND.test_meta[idx]
    deltas, probs, attn = BACKEND.infer(BACKEND.X_test[idx], model_display)
    pred_ovrs = [float(np.clip(m["last_ovr"] + d, 40.0, 99.0)) for d in deltas]
    trend_idx = int(np.argmax(probs))
    cmp = get_compare_curves(BACKEND.X_test[idx], m["last_ovr"], model_display) if compare_all else None

    card_html = render_fifa_card_3yr(
        name=m["short_name"],
        club=m["club_name"],
        nation=m["nationality"],
        pos=m["position"],
        age=m["age_last"],
        last_ovr=m["last_ovr"],
        pred_ovrs=pred_ovrs,
        target_seasons=[25, 26, 27],
        trend_idx=trend_idx,
        card_stats=m["card_stats"],
        is_gk=(m["pos_group"] == "GK"),
        actual_ovrs=m["future_overalls"],
        banner_text="FC 25–27 GERÇEK DOĞRULAMA",
    )
    fig = render_3yr_plot(
        input_seasons=m["input_seasons"],
        input_overalls=m["input_overalls"],
        target_seasons=[25, 26, 27],
        pred_ovrs=pred_ovrs,
        probs=probs,
        attn=attn,
        player_name=m["short_name"],
        model_name=model_display,
        actual_ovrs=m["future_overalls"],
        compare_curves=cmp,
    )
    return card_html, fig


def compare_two_players(label_a: str, label_b: str, model_display: str):
    if label_a not in BACKEND.future_label_to_idx:
        label_a = BACKEND.future_all_labels[0]
    if label_b not in BACKEND.future_label_to_idx:
        label_b = BACKEND.future_all_labels[1]

    idx_a = BACKEND.future_label_to_idx[label_a]
    idx_b = BACKEND.future_label_to_idx[label_b]
    ma, mb = BACKEND.future_meta[idx_a], BACKEND.future_meta[idx_b]

    da, pa, _ = BACKEND.infer(BACKEND.X_future[idx_a], model_display)
    db, pb, _ = BACKEND.infer(BACKEND.X_future[idx_b], model_display)
    ova = [float(np.clip(ma["last_ovr"] + d, 40.0, 99.0)) for d in da]
    ovb = [float(np.clip(mb["last_ovr"] + d, 40.0, 99.0)) for d in db]

    card_a = render_fifa_card_3yr(
        ma["short_name"], ma["club_name"], ma["nationality"], ma["position"], ma["age_last"],
        ma["last_ovr"], ova, [28, 29, 30], int(np.argmax(pa)), ma["card_stats"],
        is_gk=(ma["pos_group"] == "GK"), banner_text="OYUNCU A • FC 28–30",
    )
    card_b = render_fifa_card_3yr(
        mb["short_name"], mb["club_name"], mb["nationality"], mb["position"], mb["age_last"],
        mb["last_ovr"], ovb, [28, 29, 30], int(np.argmax(pb)), mb["card_stats"],
        is_gk=(mb["pos_group"] == "GK"), banner_text="OYUNCU B • FC 28–30",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=130)
    fig.patch.set_facecolor("#ffffff")
    season_map = {25: 0, 26: 1, 27: 2, 28: 3, 29: 4, 30: 5}
    x_ticks = [0, 1, 2, 3, 4, 5]
    x_labels = ["FC 25", "FC 26", "FC 27", "FC 28", "FC 29", "FC 30"]

    for m, pred_o, col, mk in [(ma, ova, "#111111", "o"), (mb, ovb, "#d97706", "s")]:
        x_hist = [season_map[s] for s in m["input_seasons"]]
        axes[0].plot(x_hist, m["input_overalls"], marker=mk, linewidth=2.5, markersize=7.5, color=col, label=f"{m['short_name']} ({m['age_last']}y)")
        axes[0].plot([2, 3, 4, 5], [m["last_ovr"]] + pred_o, linestyle="--", marker="*", markersize=9, linewidth=2.3, color=col)
        axes[0].annotate(f"{pred_o[-1]:.1f}", (5, pred_o[-1]), textcoords="offset points", xytext=(6, 0),
                         va="center", fontweight="bold", fontsize=9, color=col)

    axes[0].axvline(2.0, color="#9ca3af", linestyle=":", linewidth=1.2)
    axes[0].set_xticks(x_ticks)
    axes[0].set_xticklabels(x_labels)
    all_v = ma["input_overalls"] + ova + mb["input_overalls"] + ovb
    axes[0].set_ylim(max(40, min(all_v) - 6), min(99, max(all_v) + 6))
    axes[0].set_xlim(-0.2, 5.55)
    axes[0].set_ylabel("Overall Puanı")
    axes[0].set_title(f"Kafa Kafaya 6 Sezonluk Kariyer Kıyaslaması ({model_display})", fontweight="bold")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best", fontsize=9)

    # Right panel: 3-year trend probability side-by-side
    x_c = np.arange(3)
    w = 0.34
    axes[1].bar(x_c - w / 2, pa * 100.0, w, color="#18181b", label=ma["short_name"])
    axes[1].bar(x_c + w / 2, pb * 100.0, w, color="#d97706", label=mb["short_name"])
    for i in range(3):
        axes[1].text(x_c[i] - w / 2, pa[i] * 100 + 1.2, f"%{pa[i]*100:.0f}", ha="center", fontsize=8.5, fontweight="bold")
        axes[1].text(x_c[i] + w / 2, pb[i] * 100 + 1.2, f"%{pb[i]*100:.0f}", ha="center", fontsize=8.5, fontweight="bold", color="#b45309")
    axes[1].set_xticks(x_c)
    axes[1].set_xticklabels(TREND_LABELS)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Olasılık (%)")
    axes[1].set_title("3 Yıllık Kariyer Trendi Olasılıkları", fontweight="bold")
    axes[1].grid(True, alpha=0.25, axis="y")
    axes[1].legend()

    plt.tight_layout()
    return card_a, card_b, fig


def simulate_custom_player(
    name: str,
    pos_group: str,
    age_now: int,
    ovr1: int,
    ovr2: int,
    ovr3: int,
    pace: int,
    shooting: int,
    passing: int,
    dribbling: int,
    defending: int,
    physic: int,
    model_display: str,
):
    ovrs = [ovr1, ovr2, ovr3]
    col_idx = {c: i for i, c in enumerate(BACKEND.feature_cols)}
    seq = np.tile(BACKEND.mean_template, (BACKEND.seq_len, 1)).astype(np.float32)

    for step in range(BACKEND.seq_len):
        age_step = age_now - (BACKEND.seq_len - 1 - step)
        o_step = float(ovrs[step])
        seq[step, col_idx["overall"]] = o_step
        seq[step, col_idx["age"]] = float(age_step)
        seq[step, col_idx["pace"]] = 0.0 if pos_group == "GK" else float(pace)
        seq[step, col_idx["shooting"]] = 0.0 if pos_group == "GK" else float(shooting)
        seq[step, col_idx["passing"]] = 0.0 if pos_group == "GK" else float(passing)
        seq[step, col_idx["dribbling"]] = 0.0 if pos_group == "GK" else float(dribbling)
        seq[step, col_idx["defending"]] = 0.0 if pos_group == "GK" else float(defending)
        seq[step, col_idx["physic"]] = 0.0 if pos_group == "GK" else float(physic)
        for g in ["GK", "DEF", "MID", "FWD"]:
            seq[step, col_idx[f"pos_{g}"]] = 1.0 if g == pos_group else 0.0
        seq[step, col_idx["ovr_yoy"]] = 0.0 if step == 0 else float(ovrs[step] - ovrs[step - 1])

    seq_scaled = BACKEND.scaler.transform(seq).astype(np.float32)
    deltas, probs, attn = BACKEND.infer(seq_scaled, model_display)
    pred_ovrs = [float(np.clip(ovr3 + d, 40.0, 99.0)) for d in deltas]
    trend_idx = int(np.argmax(probs))

    pos_label_map = {"GK": "GK", "DEF": "CB", "MID": "CM", "FWD": "ST"}
    card_stats = [pace, shooting, passing, dribbling, defending, physic, ovr3, ovr3 - 1, ovr3 - 2, ovr3 + 1, ovr3, pace]
    card_html = render_fifa_card_3yr(
        name=name.strip() or "Özel Oyuncu",
        club="Simülasyon FC",
        nation="Türkiye",
        pos=pos_label_map[pos_group],
        age=int(age_now),
        last_ovr=float(ovr3),
        pred_ovrs=pred_ovrs,
        target_seasons=[28, 29, 30],
        trend_idx=trend_idx,
        card_stats=card_stats,
        is_gk=(pos_group == "GK"),
        banner_text="3 YILLIK WHAT-IF SİMÜLASYONU",
    )
    fig = render_3yr_plot(
        input_seasons=[25, 26, 27],
        input_overalls=[int(v) for v in ovrs],
        target_seasons=[28, 29, 30],
        pred_ovrs=pred_ovrs,
        probs=probs,
        attn=attn,
        player_name=name.strip() or "Özel Oyuncu",
        model_name=model_display,
    )
    return card_html, fig


def build_demo() -> gr.Blocks:
    default_future = find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "lamine yamal")
    default_test = find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "cristiano ronaldo")
    default_model = BACKEND.default_model

    future_presets = [
        ("Lamine Yamal (19y • Yükseliş)", find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "lamine yamal")),
        ("Kenan Yıldız (21y • Yükseliş)", find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "kenan yildiz")),
        ("Arda Güler (21y • Stabil)", find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "arda guler")),
        ("Mason Greenwood (24y)", find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "mason greenwood")),
    ]
    test_presets = [
        ("Cristiano Ronaldo", find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "cristiano ronaldo")),
        ("L. Messi", find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "l. messi")),
        ("K. Mbappé", find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "k. mbappe")),
        ("V. Osimhen", find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "v. osimhen")),
        ("D. Vlahović", find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "d. vlahovic")),
        ("M. Salah", find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "m. salah")),
        ("H. Kane", find_exact_label(BACKEND.test_all_labels, BACKEND.test_search_keys, "h. kane")),
    ]
    h2h_presets = [
        (
            "Lamine Yamal vs. Kenan Yıldız",
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "lamine yamal"),
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "kenan yildiz"),
        ),
        (
            "Arda Güler vs. Mason Greenwood",
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "arda guler"),
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "mason greenwood"),
        ),
        (
            "Vlahović vs. Osimhen",
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "dusan vlahovic"),
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "victor osimhen"),
        ),
        (
            "Mbappé vs. Haaland",
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "kylian mbappe"),
            find_exact_label(BACKEND.future_all_labels, BACKEND.future_search_keys, "erling haaland"),
        ),
    ]

    init_future_choices = BACKEND.search_future("")
    if default_future not in init_future_choices:
        init_future_choices = [default_future] + init_future_choices
    init_test_choices = BACKEND.search_test("")
    if default_test not in init_test_choices:
        init_test_choices = [default_test] + init_test_choices

    n_fc27 = len(BACKEND.future_all_labels)
    n_test = len(BACKEND.test_all_labels)

    with gr.Blocks(title="FIFA 15–EA FC 27 | 3 Yıllık Kariyer Tahmin Sistemi") as demo:
        gr.Markdown(
            f"""
            # Derin Öğrenme ile 3 Yıllık FIFA / EA FC Kariyer ve Reyting Tahmin Sistemi
            **13 Sezon Gerçek Veri (FIFA 15 – EA FC 27)** | *Seq2Seq Encoder–Decoder + Attention, BiLSTM, GRU, Transformer*  
            **Kör Test:** {n_test:,} oyuncu (FIFA 22–24 → Gerçek **FC 25–27**) &nbsp;|&nbsp; **Canlı Katalog:** **{n_fc27:,}** EA FC 27 oyuncusu (→ **FC 28–30**)
            """
        )

        with gr.Tabs():
            # TAB 1: Live EA FC 28-29-30 Forecast (ALL 17,849 FC 27 players)
            with gr.Tab(f"EA FC 28–30 Gelecek Tahmini ({n_fc27:,} Oyuncu)"):
                gr.Markdown(
                    f"EA FC 27'deki **tüm {n_fc27:,} erkek futbolcu** (262 Türk oyuncu ve tüm Süper Lig kadroları dahil) arasında oyuncu adı, kulüp veya ülke yazarak anında ara:"
                )
                with gr.Row():
                    f_preset_btns = [gr.Button(lbl, size="sm") for lbl, _ in future_presets]
                with gr.Row():
                    f_search = gr.Textbox(
                        placeholder="Ara: oyuncu, kulüp veya ülke (örn. besiktas, galatasaray, calhanoglu, yusuf, turkey)...",
                        label="Anlık Arama (Türkçe harf zorunlu değil)",
                        scale=2,
                    )
                    f_player = gr.Dropdown(
                        choices=init_future_choices,
                        value=default_future,
                        label="Eşleşen Futbolcular",
                        scale=3,
                    )
                    f_model = gr.Dropdown(
                        choices=list(BACKEND.models.keys()),
                        value=default_model,
                        label="Mimari",
                        scale=2,
                    )
                    f_cmp = gr.Checkbox(value=False, label="Diğer Mimarileri Karşılaştır", scale=1)
                with gr.Row():
                    f_card = gr.HTML()
                    f_plot = gr.Plot()

                def on_f_search(query, m_disp, cmp):
                    matches = BACKEND.search_future(query)
                    top = matches[0]
                    card, fig = predict_future_28_30(top, m_disp, cmp)
                    return gr.update(choices=matches, value=top), card, fig

                f_search.change(on_f_search, [f_search, f_model, f_cmp], [f_player, f_card, f_plot])
                f_player.input(predict_future_28_30, [f_player, f_model, f_cmp], [f_card, f_plot])
                f_model.change(predict_future_28_30, [f_player, f_model, f_cmp], [f_card, f_plot])
                f_cmp.change(predict_future_28_30, [f_player, f_model, f_cmp], [f_card, f_plot])
                for btn, (_, target_lbl) in zip(f_preset_btns, future_presets):
                    def make_f_cb(t=target_lbl):
                        def _cb(m_disp, cmp):
                            choices = [t] + [c for c in BACKEND.search_future("") if c != t]
                            card, fig = predict_future_28_30(t, m_disp, cmp)
                            return "", gr.update(choices=choices, value=t), card, fig
                        return _cb
                    btn.click(make_f_cb(), [f_model, f_cmp], [f_search, f_player, f_card, f_plot])

            # TAB 2: Unseen Real EA FC 25-26-27 Test Verification (ALL 5,126 test players)
            with gr.Tab(f"Gerçek FC 25–27 Test Doğrulama ({n_test:,} Oyuncu)"):
                gr.Markdown(
                    f"Modelin eğitimde **hiç görmediği** {n_test:,} test oyuncusunun tamamında 3 yıllık kör tahmin vs. gerçek EA FC 25–26–27 puanları:"
                )
                with gr.Row():
                    t_preset_btns = [gr.Button(lbl, size="sm") for lbl, _ in test_presets]
                with gr.Row():
                    t_search = gr.Textbox(
                        placeholder="Test oyuncusu veya kulüp ara (örn. ronaldo, osimhen, kadioglu, liverpool)...",
                        label="Test Setinde Ara",
                        scale=2,
                    )
                    t_player = gr.Dropdown(
                        choices=init_test_choices,
                        value=default_test,
                        label="Eşleşen Test Oyuncuları (FIFA 22–24 → FC 25–27)",
                        scale=3,
                    )
                    t_model = gr.Dropdown(
                        choices=list(BACKEND.models.keys()),
                        value=default_model,
                        label="Mimari",
                        scale=2,
                    )
                    t_cmp = gr.Checkbox(value=False, label="Diğer Mimarileri Karşılaştır", scale=1)
                with gr.Row():
                    t_card = gr.HTML()
                    t_plot = gr.Plot()

                def on_t_search(query, m_disp, cmp):
                    matches = BACKEND.search_test(query)
                    top = matches[0]
                    card, fig = predict_test_25_27(top, m_disp, cmp)
                    return gr.update(choices=matches, value=top), card, fig

                t_search.change(on_t_search, [t_search, t_model, t_cmp], [t_player, t_card, t_plot])
                t_player.input(predict_test_25_27, [t_player, t_model, t_cmp], [t_card, t_plot])
                t_model.change(predict_test_25_27, [t_player, t_model, t_cmp], [t_card, t_plot])
                t_cmp.change(predict_test_25_27, [t_player, t_model, t_cmp], [t_card, t_plot])
                for btn, (_, target_lbl) in zip(t_preset_btns, test_presets):
                    def make_t_cb(t=target_lbl):
                        def _cb(m_disp, cmp):
                            choices = [t] + [c for c in BACKEND.search_test("") if c != t]
                            card, fig = predict_test_25_27(t, m_disp, cmp)
                            return "", gr.update(choices=choices, value=t), card, fig
                        return _cb
                    btn.click(make_t_cb(), [t_model, t_cmp], [t_search, t_player, t_card, t_plot])

            # TAB 3: Custom Player What-If Simulator
            with gr.Tab("Kendi Oyuncunu Simüle Et (What-If)"):
                with gr.Row():
                    c_btn_young = gr.Button("Genç Yıldız Senaryosu (19y • 72→77→82)", size="sm")
                    c_btn_vet = gr.Button("Veteran Senaryosu (34y • 86→85→84)", size="sm")
                with gr.Row():
                    with gr.Column(scale=1):
                        c_name = gr.Textbox(value="Genç Yıldız", label="Oyuncu Adı")
                        c_pos = gr.Radio(["FWD", "MID", "DEF", "GK"], value="MID", label="Pozisyon Grubu")
                        c_age = gr.Slider(17, 39, value=19, step=1, label="EA FC 27 Yaşı")
                        c_model = gr.Dropdown(choices=list(BACKEND.models.keys()), value=default_model, label="Model")
                    with gr.Column(scale=1):
                        c_o1 = gr.Slider(50, 95, value=72, step=1, label="EA FC 25 Overall (t-2)")
                        c_o2 = gr.Slider(50, 95, value=77, step=1, label="EA FC 26 Overall (t-1)")
                        c_o3 = gr.Slider(50, 95, value=82, step=1, label="EA FC 27 Overall (t)")
                    with gr.Column(scale=1):
                        c_pac = gr.Slider(30, 99, value=84, step=1, label="Pace (Hız)")
                        c_sho = gr.Slider(30, 99, value=78, step=1, label="Shooting (Şut)")
                        c_pas = gr.Slider(30, 99, value=82, step=1, label="Passing (Pas)")
                        c_dri = gr.Slider(30, 99, value=86, step=1, label="Dribbling")
                        c_def = gr.Slider(20, 99, value=58, step=1, label="Defending")
                        c_phy = gr.Slider(30, 99, value=70, step=1, label="Physic")
                c_btn = gr.Button("28–29–30 Simüle Et", variant="primary")
                with gr.Row():
                    c_card = gr.HTML()
                    c_plot = gr.Plot()

                c_inputs = [
                    c_name, c_pos, c_age, c_o1, c_o2, c_o3,
                    c_pac, c_sho, c_pas, c_dri, c_def, c_phy, c_model,
                ]
                c_btn.click(simulate_custom_player, c_inputs, [c_card, c_plot])

                def apply_young(m_disp):
                    vals = ("Genç Yıldız", "MID", 19, 72, 77, 82, 84, 78, 82, 86, 58, 70)
                    card, fig = simulate_custom_player(*vals, m_disp)
                    return (*vals, card, fig)

                def apply_vet(m_disp):
                    vals = ("Tecrübeli Kaptan", "FWD", 34, 86, 85, 84, 74, 86, 80, 81, 42, 76)
                    card, fig = simulate_custom_player(*vals, m_disp)
                    return (*vals, card, fig)

                c_preset_outs = [
                    c_name, c_pos, c_age, c_o1, c_o2, c_o3,
                    c_pac, c_sho, c_pas, c_dri, c_def, c_phy, c_card, c_plot,
                ]
                c_btn_young.click(apply_young, [c_model], c_preset_outs)
                c_btn_vet.click(apply_vet, [c_model], c_preset_outs)

            # TAB 4: Head-to-Head Player Comparison (Any 2 of 17,849 FC 27 players!)
            with gr.Tab("İki Oyuncuyu Karşılaştır (Head-to-Head)"):
                gr.Markdown(
                    f"Tüm **{n_fc27:,}** EA FC 27 futbolcusu arasından herhangi iki oyuncuyu seçip 6 sezonluk kariyer eğrilerini ve altın kartlarını yan yana kıyasla:"
                )
                with gr.Row():
                    h_preset_btns = [gr.Button(lbl, size="sm") for lbl, _, _ in h2h_presets]
                with gr.Row():
                    ha_search = gr.Textbox(placeholder="Oyuncu A ara...", label="Oyuncu A Ara", scale=1)
                    ha_player = gr.Dropdown(
                        choices=init_future_choices,
                        value=h2h_presets[0][1],
                        label="Oyuncu A",
                        scale=2,
                    )
                    hb_search = gr.Textbox(placeholder="Oyuncu B ara...", label="Oyuncu B Ara", scale=1)
                    hb_player = gr.Dropdown(
                        choices=init_future_choices,
                        value=h2h_presets[0][2],
                        label="Oyuncu B",
                        scale=2,
                    )
                    h_model = gr.Dropdown(
                        choices=list(BACKEND.models.keys()),
                        value=default_model,
                        label="Mimari",
                        scale=1,
                    )
                with gr.Row():
                    h_card_a = gr.HTML()
                    h_card_b = gr.HTML()
                h_plot = gr.Plot()

                def on_ha_search(q, other_lbl, m_disp):
                    matches = BACKEND.search_future(q)
                    top = matches[0]
                    ca, cb, fig = compare_two_players(top, other_lbl, m_disp)
                    return gr.update(choices=matches, value=top), ca, cb, fig

                def on_hb_search(q, other_lbl, m_disp):
                    matches = BACKEND.search_future(q)
                    top = matches[0]
                    ca, cb, fig = compare_two_players(other_lbl, top, m_disp)
                    return gr.update(choices=matches, value=top), ca, cb, fig

                ha_search.change(on_ha_search, [ha_search, hb_player, h_model], [ha_player, h_card_a, h_card_b, h_plot])
                hb_search.change(on_hb_search, [hb_search, ha_player, h_model], [hb_player, h_card_a, h_card_b, h_plot])
                ha_player.input(compare_two_players, [ha_player, hb_player, h_model], [h_card_a, h_card_b, h_plot])
                hb_player.input(compare_two_players, [ha_player, hb_player, h_model], [h_card_a, h_card_b, h_plot])
                h_model.change(compare_two_players, [ha_player, hb_player, h_model], [h_card_a, h_card_b, h_plot])
                for btn, (_, la, lb) in zip(h_preset_btns, h2h_presets):
                    def make_h_cb(a=la, b=lb):
                        def _cb(m_disp):
                            ch_a = [a] + [c for c in BACKEND.search_future("") if c != a]
                            ch_b = [b] + [c for c in BACKEND.search_future("") if c != b]
                            ca, cb, fig = compare_two_players(a, b, m_disp)
                            return "", gr.update(choices=ch_a, value=a), "", gr.update(choices=ch_b, value=b), ca, cb, fig
                        return _cb
                    btn.click(make_h_cb(), [h_model], [ha_search, ha_player, hb_search, hb_player, h_card_a, h_card_b, h_plot])

        demo.load(predict_future_28_30, [f_player, f_model, f_cmp], [f_card, f_plot])
        demo.load(predict_test_25_27, [t_player, t_model, t_cmp], [t_card, t_plot])
        demo.load(simulate_custom_player, c_inputs, [c_card, c_plot])
        demo.load(compare_two_players, [ha_player, hb_player, h_model], [h_card_a, h_card_b, h_plot])

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=False,
        footer_links=[],
        css="footer {display: none !important;}",
    )
