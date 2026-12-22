"""Build full EA FC 27 inference catalog (~17,849 male players) for the live demo.

Uses the exact same 58 features and training-fitted StandardScaler from preprocess.py
without touching Train/Val/Test splits or retraining any models.
Players with 1 or 2 available seasons (e.g. new wonderkids or newly promoted clubs)
are transparently left-padded from their earliest available season and tagged with
`history_len` (1, 2, or 3) so the UI displays exact season availability honestly.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocess import SEQ_LEN, load_and_engineer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROC_DIR = PROJECT_ROOT / "outputs" / "processed"


def main():
    with open(PROC_DIR / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    scaler = joblib.load(PROC_DIR / "scaler.joblib")

    df, feature_cols = load_and_engineer(DATA_DIR / "unified_fifa15_fc27.csv")
    assert feature_cols == meta["feature_cols"], "Feature column mismatch!"

    # Keep only seasons 25, 26, 27 for FC 27 active players
    fc27_pids = set(df.loc[df["fifa_version"] == 27, "player_id"].unique())
    sub = df[(df["player_id"].isin(fc27_pids)) & (df["fifa_version"].isin([25, 26, 27]))].copy()
    sub = sub.sort_values(["player_id", "fifa_version"]).reset_index(drop=True)

    vals = sub[feature_cols].to_numpy(dtype=np.float32)
    versions = sub["fifa_version"].to_numpy(dtype=np.int32)
    overalls = sub["overall"].to_numpy(dtype=np.float32)
    ages = sub["age"].to_numpy(dtype=np.float32)
    pids = sub["player_id"].to_numpy(dtype=np.int64)
    names = sub["short_name"].fillna("Unknown").astype(str).to_numpy()
    clubs = sub["club_name"].fillna("Free Agent").astype(str).to_numpy()
    nations = sub["nationality_name"].fillna("Unknown").astype(str).to_numpy()
    positions = sub["primary_pos"].fillna("CM").astype(str).to_numpy()
    pos_groups = sub["pos_group"].astype(str).to_numpy()
    card_stats = sub[
        [
            "pace", "shooting", "passing", "dribbling", "defending", "physic",
            "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
            "goalkeeping_reflexes", "goalkeeping_positioning", "movement_sprint_speed",
        ]
    ].to_numpy(dtype=np.float32)

    change_idx = np.flatnonzero(np.diff(pids) != 0) + 1
    starts = np.concatenate([[0], change_idx])
    ends = np.concatenate([change_idx, [len(pids)]])

    X_list = []
    meta_list = []
    hist_counts = {1: 0, 2: 0, 3: 0}

    for s, e in zip(starts, ends):
        p_vers = versions[s:e]
        if p_vers[-1] != 27:
            continue
        p_vals = vals[s:e]
        p_ovrs = overalls[s:e]
        idx_last = e - 1

        # Determine true consecutive history ending at 27 (length 1, 2, or 3)
        if len(p_vers) == 3 and p_vers[0] == 25 and p_vers[1] == 26 and p_vers[2] == 27:
            seq = p_vals
            hist_len = 3
            in_seasons = [25, 26, 27]
            in_ovrs = [int(x) for x in p_ovrs]
        elif len(p_vers) >= 2 and p_vers[-2] == 26 and p_vers[-1] == 27:
            # 2 consecutive seasons (26, 27): left-pad step 0 with season 26 (age - 1, yoy = 0)
            row26 = p_vals[-2].copy()
            row25 = row26.copy()
            row25[feature_cols.index("age")] = max(15.0, row25[feature_cols.index("age")] - 1.0)
            for c_yoy in ["ovr_yoy", "pace_yoy", "shooting_yoy", "passing_yoy", "dribbling_yoy", "defending_yoy", "physic_yoy"]:
                row25[feature_cols.index(c_yoy)] = 0.0
            seq = np.stack([row25, row26, p_vals[-1]], axis=0)
            hist_len = 2
            in_seasons = [26, 27]
            in_ovrs = [int(p_ovrs[-2]), int(p_ovrs[-1])]
        else:
            # 1 season (FC 27 only): left-pad steps 0 & 1 with season 27 (age -2/-1, yoy = 0)
            row27 = p_vals[-1].copy()
            row26 = row27.copy()
            row25 = row27.copy()
            age_i = feature_cols.index("age")
            row26[age_i] = max(15.0, row27[age_i] - 1.0)
            row25[age_i] = max(15.0, row27[age_i] - 2.0)
            for c_yoy in ["ovr_yoy", "pace_yoy", "shooting_yoy", "passing_yoy", "dribbling_yoy", "defending_yoy", "physic_yoy"]:
                ci = feature_cols.index(c_yoy)
                row26[ci] = 0.0
                row25[ci] = 0.0
            seq = np.stack([row25, row26, row27], axis=0)
            hist_len = 1
            in_seasons = [27]
            in_ovrs = [int(p_ovrs[-1])]

        hist_counts[hist_len] += 1
        X_list.append(seq)
        meta_list.append({
            "player_id": int(pids[idx_last]),
            "short_name": names[idx_last],
            "club_name": clubs[idx_last],
            "nationality": nations[idx_last],
            "position": positions[idx_last],
            "pos_group": pos_groups[idx_last],
            "age_last": int(ages[idx_last]),
            "history_len": hist_len,
            "input_seasons": in_seasons,
            "input_overalls": in_ovrs,
            "target_seasons": [28, 29, 30],
            "last_ovr": float(overalls[idx_last]),
            "card_stats": [float(c) for c in card_stats[idx_last]],
        })

    X_arr = np.asarray(X_list, dtype=np.float32)
    n_players, t_len, n_feat = X_arr.shape
    X_scaled = scaler.transform(X_arr.reshape(-1, n_feat)).reshape(n_players, t_len, n_feat).astype(np.float16)

    np.savez_compressed(PROC_DIR / "all_fc27_catalog.npz", X_all_fc27=X_scaled)
    with open(PROC_DIR / "all_fc27_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_list, f, ensure_ascii=False)

    npz_mb = (PROC_DIR / "all_fc27_catalog.npz").stat().st_size / (1024 * 1024)
    json_mb = (PROC_DIR / "all_fc27_meta.json").stat().st_size / (1024 * 1024)
    print(f"Built full FC 27 catalog: {n_players:,} players | hist_len counts={hist_counts}")
    print(f"Sizes: all_fc27_catalog.npz={npz_mb:.2f} MB, all_fc27_meta.json={json_mb:.2f} MB")

    # Sanity check Turkish & Süper Lig players
    tr_cnt = sum(1 for m in meta_list if "turk" in m["nationality"].lower())
    bjk = [m["short_name"] for m in meta_list if "beşiktaş" in m["club_name"].lower()][:8]
    print(f"Total Turkish players now in demo: {tr_cnt} | Sample Beşiktaş players: {bjk}")


if __name__ == "__main__":
    main()
