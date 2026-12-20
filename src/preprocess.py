"""EDA, cleaning, feature engineering, and leak-free 3-to-3 multi-horizon sequences (FIFA 15 - EA FC 27).

Input window:  SEQ_LEN = 3 consecutive seasons [t-2, t-1, t]
Target horizon: HORIZON = 3 consecutive future seasons [t+1, t+2, t+3]

Strict zero-leakage temporal split:
  - Train split:   anchor t in {17, 18, 19, 20} (targets in 18..23; never sees 24..27)
  - Val split:     anchor t = 21                (targets 22, 23, 24; never sees 25..27)
  - Test split:    anchor t = 24                (inputs 22, 23, 24 -> REAL targets FC 25, FC 26, FC 27!)
  - Future FC28-30: anchor t = 27               (inputs 25, 26, 27 -> live forecast FC 28, FC 29, FC 30!)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
PROC_DIR = PROJECT_ROOT / "outputs" / "processed"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 3
HORIZON = 3

BASE_NUMERIC_COLS = [
    "overall",
    "age",
    "height_cm",
    "weight_kg",
    "weak_foot",
    "skill_moves",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
    "attacking_crossing",
    "attacking_finishing",
    "attacking_heading_accuracy",
    "attacking_short_passing",
    "attacking_volleys",
    "skill_dribbling",
    "skill_curve",
    "skill_fk_accuracy",
    "skill_long_passing",
    "skill_ball_control",
    "movement_acceleration",
    "movement_sprint_speed",
    "movement_agility",
    "movement_reactions",
    "movement_balance",
    "power_shot_power",
    "power_jumping",
    "power_stamina",
    "power_strength",
    "power_long_shots",
    "mentality_aggression",
    "mentality_interceptions",
    "mentality_positioning",
    "mentality_vision",
    "mentality_penalties",
    "mentality_composure",
    "defending_marking_awareness",
    "defending_standing_tackle",
    "defending_sliding_tackle",
    "goalkeeping_diving",
    "goalkeeping_handling",
    "goalkeeping_kicking",
    "goalkeeping_positioning",
    "goalkeeping_reflexes",
]

DEF_POS = {"CB", "LB", "RB", "LWB", "RWB"}
MID_POS = {"CDM", "CM", "CAM", "LM", "RM"}
FWD_POS = {"ST", "CF", "LW", "RW", "LF", "RF"}


def primary_position_group(pos_str: str) -> str:
    if not isinstance(pos_str, str) or not pos_str.strip():
        return "MID"
    p = pos_str.split(",")[0].strip().upper()
    if p == "GK":
        return "GK"
    if p in DEF_POS:
        return "DEF"
    if p in MID_POS:
        return "MID"
    if p in FWD_POS:
        return "FWD"
    return "MID"


def delta_to_trend(delta_3yr: float) -> int:
    if delta_3yr <= -2.0:
        return 0  # Decline
    if delta_3yr >= 2.0:
        return 2  # Rise
    return 1      # Stable


def load_and_engineer(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    print(f"Loading unified 13-season dataset: {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    df["fifa_version"] = df["fifa_version"].astype(int)
    df = df.sort_values(["player_id", "fifa_version"]).drop_duplicates(
        subset=["player_id", "fifa_version"], keep="last"
    ).reset_index(drop=True)

    # Harmonize age across different scraper cutoff dates so every player ages +1/year cleanly
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    age_offset = (df["age"] - df["fifa_version"]).groupby(df["player_id"]).transform("median")
    df["age"] = np.round(age_offset + df["fifa_version"]).clip(lower=15, upper=48)

    df["preferred_foot_right"] = (df["preferred_foot"].astype(str).str.lower().str.startswith("r")).astype(float)
    df["pos_group"] = df["primary_pos"].apply(primary_position_group)
    for g in ["GK", "DEF", "MID", "FWD"]:
        df[f"pos_{g}"] = (df["pos_group"] == g).astype(float)

    feature_cols = BASE_NUMERIC_COLS + ["preferred_foot_right", "pos_GK", "pos_DEF", "pos_MID", "pos_FWD"]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Impute missing values using training-era (<=23) medians only
    train_era = df[df["fifa_version"] <= 23]
    medians = train_era[feature_cols].median()
    outfield_card_cols = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
    is_gk = df["pos_group"] == "GK"
    for col in outfield_card_cols:
        df.loc[is_gk & df[col].isna(), col] = 0.0
    df[feature_cols] = df[feature_cols].fillna(medians).fillna(0.0)

    # Consecutive year-over-year momentum features
    df = df.sort_values(["player_id", "fifa_version"]).reset_index(drop=True)
    prev_ver = df.groupby("player_id")["fifa_version"].shift(1)
    is_consec = (df["fifa_version"] - prev_ver) == 1
    yoy_specs = [
        ("overall", "ovr_yoy"),
        ("pace", "pace_yoy"),
        ("shooting", "shooting_yoy"),
        ("passing", "passing_yoy"),
        ("dribbling", "dribbling_yoy"),
        ("defending", "defending_yoy"),
        ("physic", "physic_yoy"),
    ]
    for src, dst in yoy_specs:
        diff = df.groupby("player_id")[src].diff()
        df[dst] = np.where(is_consec, diff, 0.0)
        df[dst] = df[dst].fillna(0.0)

    feature_cols = feature_cols + [dst for _, dst in yoy_specs]
    return df, feature_cols


def build_sequences(df: pd.DataFrame, feature_cols: list[str], seq_len: int = SEQ_LEN, horizon: int = HORIZON):
    print(f"Building consecutive {seq_len}-to-{horizon} multi-horizon sequences...")
    vals = df[feature_cols].to_numpy(dtype=np.float32)
    versions = df["fifa_version"].to_numpy(dtype=np.int32)
    overalls = df["overall"].to_numpy(dtype=np.float32)
    ages = df["age"].to_numpy(dtype=np.float32)
    pids = df["player_id"].to_numpy(dtype=np.int64)
    names = df["short_name"].fillna("Unknown").astype(str).to_numpy()
    clubs = df["club_name"].fillna("Free Agent").astype(str).to_numpy()
    nations = df["nationality_name"].fillna("Unknown").astype(str).to_numpy()
    positions = df["primary_pos"].fillna("CM").astype(str).to_numpy()
    pos_groups = df["pos_group"].astype(str).to_numpy()
    card_stats = df[
        [
            "pace", "shooting", "passing", "dribbling", "defending", "physic",
            "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
            "goalkeeping_reflexes", "goalkeeping_positioning", "movement_sprint_speed",
        ]
    ].to_numpy(dtype=np.float32)

    change_idx = np.flatnonzero(np.diff(pids) != 0) + 1
    starts = np.concatenate([[0], change_idx])
    ends = np.concatenate([change_idx, [len(pids)]])

    splits = {
        "train": {"X": [], "y_deltas": [], "y_trend": [], "last_ovr": [], "future_ovrs": [], "meta": []},
        "val": {"X": [], "y_deltas": [], "y_trend": [], "last_ovr": [], "future_ovrs": [], "meta": []},
        "test": {"X": [], "y_deltas": [], "y_trend": [], "last_ovr": [], "future_ovrs": [], "meta": []},
        "future28_30": {"X": [], "last_ovr": [], "meta": []},
    }

    total_span = seq_len + horizon

    for s, e in zip(starts, ends):
        length = e - s
        if length < seq_len:
            continue
        p_vers = versions[s:e]

        # Supervised 3-to-3 windows: [i .. i+seq_len-1] -> [i+seq_len .. i+seq_len+horizon-1]
        for i in range(length - total_span + 1):
            if p_vers[i + total_span - 1] - p_vers[i] != total_span - 1:
                continue
            anchor_ver = int(p_vers[i + seq_len - 1])
            if anchor_ver in (17, 18, 19, 20):
                sp = "train"
            elif anchor_ver == 21:
                sp = "val"
            elif anchor_ver == 24:
                sp = "test"
            else:
                # Temporal embargo (anchors 22, 23 skipped so Train/Val targets <=24 never touch Test 25..27!)
                continue

            idx_last = s + i + seq_len - 1
            idx_fut_start = s + i + seq_len
            idx_fut_end = idx_fut_start + horizon

            last_o = float(overalls[idx_last])
            fut_o = overalls[idx_fut_start:idx_fut_end].astype(np.float32)
            deltas = fut_o - last_o  # shape (3,) -> [+1yr, +2yr, +3yr]

            splits[sp]["X"].append(vals[s + i : s + i + seq_len])
            splits[sp]["y_deltas"].append(deltas)
            splits[sp]["y_trend"].append(delta_to_trend(float(deltas[-1])))
            splits[sp]["last_ovr"].append(last_o)
            splits[sp]["future_ovrs"].append(fut_o)
            splits[sp]["meta"].append({
                "player_id": int(pids[idx_last]),
                "short_name": names[idx_last],
                "club_name": clubs[idx_last],
                "nationality": nations[idx_last],
                "position": positions[idx_last],
                "pos_group": pos_groups[idx_last],
                "age_last": int(ages[idx_last]),
                "input_seasons": [int(v) for v in p_vers[i : i + seq_len]],
                "input_overalls": [int(o) for o in overalls[s + i : s + i + seq_len]],
                "target_seasons": [int(v) for v in p_vers[i + seq_len : i + total_span]],
                "future_overalls": [int(o) for o in fut_o],
                "last_ovr": last_o,
                "true_deltas": [float(d) for d in deltas],
                "card_stats": [float(c) for c in card_stats[idx_last]],
            })

        # Future EA FC 28-29-30 live demo window: inputs [25, 26, 27]
        if length >= seq_len and p_vers[-1] == 27 and p_vers[-1] - p_vers[-seq_len] == seq_len - 1:
            idx_start = e - seq_len
            idx_last = e - 1
            splits["future28_30"]["X"].append(vals[idx_start:e])
            splits["future28_30"]["last_ovr"].append(float(overalls[idx_last]))
            splits["future28_30"]["meta"].append({
                "player_id": int(pids[idx_last]),
                "short_name": names[idx_last],
                "club_name": clubs[idx_last],
                "nationality": nations[idx_last],
                "position": positions[idx_last],
                "pos_group": pos_groups[idx_last],
                "age_last": int(ages[idx_last]),
                "input_seasons": [int(v) for v in p_vers[-seq_len:]],
                "input_overalls": [int(o) for o in overalls[idx_start:e]],
                "target_seasons": [28, 29, 30],
                "last_ovr": float(overalls[idx_last]),
                "card_stats": [float(c) for c in card_stats[idx_last]],
            })

    for sp in ["train", "val", "test"]:
        splits[sp]["X"] = np.asarray(splits[sp]["X"], dtype=np.float32)
        splits[sp]["y_deltas"] = np.asarray(splits[sp]["y_deltas"], dtype=np.float32)
        splits[sp]["y_trend"] = np.asarray(splits[sp]["y_trend"], dtype=np.int64)
        splits[sp]["last_ovr"] = np.asarray(splits[sp]["last_ovr"], dtype=np.float32)
        splits[sp]["future_ovrs"] = np.asarray(splits[sp]["future_ovrs"], dtype=np.float32)

    splits["future28_30"]["X"] = np.asarray(splits["future28_30"]["X"], dtype=np.float32)
    splits["future28_30"]["last_ovr"] = np.asarray(splits["future28_30"]["last_ovr"], dtype=np.float32)
    return splits


def plot_eda(df: pd.DataFrame, splits: dict):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Figure 1: 13-season overview + OVR distribution + Age vs 1yr/2yr/3yr career trajectory!
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=180)

    ver_counts = df.groupby("fifa_version")["player_id"].count()
    bar_cols = ["#1f4e79" if v <= 24 else "#d4a017" for v in ver_counts.index]
    axes[0].bar(ver_counts.index.astype(str), ver_counts.values, color=bar_cols, edgecolor="white")
    axes[0].set_title("13 Sezonluk Oyuncu Sayısı (FIFA 15–FC 27)")
    axes[0].set_xlabel("Sürüm (Altın: Yeni FC 25–27)")
    axes[0].set_ylabel("Kayıt Sayısı")
    axes[0].set_ylim(0, ver_counts.max() * 1.15)

    axes[1].hist(df["overall"], bins=35, color="#2e8b57", alpha=0.85, edgecolor="white")
    axes[1].axvline(df["overall"].mean(), color="#c0392b", linestyle="--", linewidth=1.8,
                    label=f"Ort: {df['overall'].mean():.1f}")
    axes[1].set_title("Overall Reyting Dağılımı (232K Kayıt)")
    axes[1].set_xlabel("Overall Puanı")
    axes[1].set_ylabel("Frekans")
    axes[1].legend()

    all_ages = np.concatenate([[m["age_last"] for m in splits[s]["meta"]] for s in ["train", "val", "test"]])
    all_d = np.concatenate([splits[s]["y_deltas"] for s in ["train", "val", "test"]], axis=0)
    age_df = pd.DataFrame({"age": all_ages, "d1": all_d[:, 0], "d2": all_d[:, 1], "d3": all_d[:, 2]})
    age_grp = age_df[(age_df["age"] >= 18) & (age_df["age"] <= 36)].groupby("age")[["d1", "d2", "d3"]].mean()
    axes[2].plot(age_grp.index, age_grp["d1"], marker="o", markersize=4, linewidth=2.0, color="#2980b9", label="+1 Yıl ΔOVR")
    axes[2].plot(age_grp.index, age_grp["d2"], marker="s", markersize=4, linewidth=2.0, color="#e67e22", label="+2 Yıl ΔOVR")
    axes[2].plot(age_grp.index, age_grp["d3"], marker="^", markersize=5, linewidth=2.4, color="#c0392b", label="+3 Yıl ΔOVR")
    axes[2].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[2].set_title("Yaşa Göre 1, 2 ve 3 Yıllık Kariyer Eğrisi")
    axes[2].set_xlabel("Mevcut Yaş (t)")
    axes[2].set_ylabel("Ortalama Kümülatif ΔOVR")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_eda_dataset_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: 3-year delta distribution + Class balance across temporal splits
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=180)

    train_d3 = splits["train"]["y_deltas"][:, 2]
    bins = np.arange(-15.5, 16.5, 1.0)
    axes[0].hist(np.clip(train_d3, -15, 15), bins=bins, color="#2c3e50", alpha=0.85, edgecolor="white")
    axes[0].axvline(-1.5, color="#e74c3c", linestyle="--", linewidth=1.6, label="Düşüş Eşiği (≤ -2)")
    axes[0].axvline(1.5, color="#27ae60", linestyle="--", linewidth=1.6, label="Yükseliş Eşiği (≥ +2)")
    axes[0].set_title("3 Yıllık Reyting Değişimi (ΔOVR t+3) Dağılımı")
    axes[0].set_xlabel("3 Yıl Sonraki Kümülatif Değişim (OVR[t+3] - OVR[t])")
    axes[0].set_ylabel("Sekans Sayısı")
    axes[0].legend()

    class_names = ["Düşüş (≤ -2)", "Stabil (-1..+1)", "Yükseliş (≥ +2)"]
    split_labels = ["Eğitim\n(Hedef: 18–23)", "Doğrulama\n(Hedef: 22–24)", "Test\n(Gerçek: 25–27)"]
    colors = ["#e74c3c", "#3498db", "#27ae60"]
    x = np.arange(len(split_labels))
    width = 0.25
    for cls_idx in range(3):
        pcts = [100.0 * np.mean(splits[sp]["y_trend"] == cls_idx) for sp in ["train", "val", "test"]]
        bars = axes[1].bar(x + (cls_idx - 1) * width, pcts, width, label=class_names[cls_idx], color=colors[cls_idx])
        for b, p in zip(bars, pcts):
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{p:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(split_labels)
    axes[1].set_ylim(0, 56)
    axes[1].set_ylabel("Sınıf Oranı (%)")
    axes[1].set_title("3 Yıllık Kariyer Trendi — Dengeli Sınıf Dağılımı")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_eda_class_and_delta.png", bbox_inches="tight")
    plt.close(fig)


def main():
    csv_path = DATA_DIR / "unified_fifa15_fc27.csv"
    df, feature_cols = load_and_engineer(csv_path)
    splits = build_sequences(df, feature_cols, seq_len=SEQ_LEN, horizon=HORIZON)

    n_train, t_len, n_feat = splits["train"]["X"].shape
    scaler = StandardScaler()
    scaler.fit(splits["train"]["X"].reshape(-1, n_feat))

    for sp in ["train", "val", "test", "future28_30"]:
        X = splits[sp]["X"]
        splits[sp]["X_scaled"] = scaler.transform(X.reshape(-1, n_feat)).reshape(X.shape).astype(np.float32)

    plot_eda(df, splits)

    np.savez_compressed(
        PROC_DIR / "dataset_splits.npz",
        X_train=splits["train"]["X_scaled"],
        y_deltas_train=splits["train"]["y_deltas"],
        y_trend_train=splits["train"]["y_trend"],
        last_ovr_train=splits["train"]["last_ovr"],
        future_ovrs_train=splits["train"]["future_ovrs"],
        X_val=splits["val"]["X_scaled"],
        y_deltas_val=splits["val"]["y_deltas"],
        y_trend_val=splits["val"]["y_trend"],
        last_ovr_val=splits["val"]["last_ovr"],
        future_ovrs_val=splits["val"]["future_ovrs"],
        X_test=splits["test"]["X_scaled"],
        y_deltas_test=splits["test"]["y_deltas"],
        y_trend_test=splits["test"]["y_trend"],
        last_ovr_test=splits["test"]["last_ovr"],
        future_ovrs_test=splits["test"]["future_ovrs"],
        X_future28_30=splits["future28_30"]["X_scaled"],
        last_ovr_future28_30=splits["future28_30"]["last_ovr"],
    )
    joblib.dump(scaler, PROC_DIR / "scaler.joblib")

    with open(PROC_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seq_len": SEQ_LEN,
                "horizon": HORIZON,
                "num_features": n_feat,
                "feature_cols": feature_cols,
                "summary": {
                    "raw_rows": int(len(df)),
                    "unique_players": int(df["player_id"].nunique()),
                    "num_seasons": int(df["fifa_version"].nunique()),
                    "min_season": int(df["fifa_version"].min()),
                    "max_season": int(df["fifa_version"].max()),
                    "train_sequences": int(len(splits["train"]["y_trend"])),
                    "val_sequences": int(len(splits["val"]["y_trend"])),
                    "test_sequences": int(len(splits["test"]["y_trend"])),
                    "future28_30_sequences": int(len(splits["future28_30"]["last_ovr"])),
                    "train_class_counts": [int(np.sum(splits["train"]["y_trend"] == c)) for c in range(3)],
                    "val_class_counts": [int(np.sum(splits["val"]["y_trend"] == c)) for c in range(3)],
                    "test_class_counts": [int(np.sum(splits["test"]["y_trend"] == c)) for c in range(3)],
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(PROC_DIR / "test_meta.json", "w", encoding="utf-8") as f:
        json.dump(splits["test"]["meta"], f, ensure_ascii=False)
    with open(PROC_DIR / "future28_30_meta.json", "w", encoding="utf-8") as f:
        json.dump(splits["future28_30"]["meta"], f, ensure_ascii=False)

    print("\n3-to-3 Multi-Horizon Preprocessing Complete!")
    print(f"  Features per timestep: {n_feat} (seq_len={SEQ_LEN} -> horizon={HORIZON})")
    for sp in ["train", "val", "test"]:
        y_t = splits[sp]["y_trend"]
        counts = [int(np.sum(y_t == c)) for c in range(3)]
        pcts = [round(100.0 * c / len(y_t), 1) for c in counts]
        print(f"  {sp:5s}: {len(y_t):6,d} sequences | Decline/Stable/Rise = {counts} ({pcts}%)")
    print(f"  future28_30 (live demo FC 25-27 -> FC 28-30): {len(splits['future28_30']['last_ovr']):6,d} players")


if __name__ == "__main__":
    main()
