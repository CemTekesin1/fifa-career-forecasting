"""Harmonize and merge FIFA 15-24, EA FC 25, EA FC 26, and EA FC 27 into one unified 13-season table.

All four sources share exact EA/SoFIFA numeric player_id and all 34 granular skill attributes.
Output: data/unified_fifa15_fc27.csv
"""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

ATTR_COLS = [
    "pace", "shooting", "passing", "dribbling", "defending", "physic",
    "attacking_crossing", "attacking_finishing", "attacking_heading_accuracy",
    "attacking_short_passing", "attacking_volleys",
    "skill_dribbling", "skill_curve", "skill_fk_accuracy",
    "skill_long_passing", "skill_ball_control",
    "movement_acceleration", "movement_sprint_speed", "movement_agility",
    "movement_reactions", "movement_balance",
    "power_shot_power", "power_jumping", "power_stamina",
    "power_strength", "power_long_shots",
    "mentality_aggression", "mentality_interceptions", "mentality_positioning",
    "mentality_vision", "mentality_penalties", "mentality_composure",
    "defending_marking_awareness", "defending_standing_tackle", "defending_sliding_tackle",
    "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
    "goalkeeping_positioning", "goalkeeping_reflexes",
]

UNIFIED_COLS = [
    "player_id", "fifa_version", "short_name", "club_name", "nationality_name",
    "primary_pos", "overall", "age", "height_cm", "weight_kg",
    "weak_foot", "skill_moves", "preferred_foot",
] + ATTR_COLS


def extract_cm(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"(\d+)\s*cm", str(val))
    if m:
        return float(m.group(1))
    try:
        return float(val)
    except ValueError:
        return np.nan


def extract_kg(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"(\d+)\s*kg", str(val))
    if m:
        return float(m.group(1))
    try:
        return float(val)
    except ValueError:
        return np.nan


def extract_id_from_url(url) -> float:
    if pd.isna(url):
        return np.nan
    m = re.search(r"/(\d+)/?$", str(url).strip())
    return float(m.group(1)) if m else np.nan


def compute_age_from_birthdate(bdate_series: pd.Series, ref_date: str = "2026-09-12") -> pd.Series:
    ref = pd.Timestamp(ref_date)
    dt = pd.to_datetime(bdate_series, dayfirst=True, errors="coerce")
    age = (ref - dt).dt.days / 365.25
    return np.floor(age)


def load_fifa15_24() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "male_players.csv", low_memory=False)
    df["fifa_version"] = df["fifa_version"].astype(int)
    df["primary_pos"] = df["player_positions"].fillna("CM").apply(lambda s: str(s).split(",")[0].strip().upper())
    out = df[UNIFIED_COLS].copy()
    print(f"[FIFA 15-24] Loaded {len(out):,} rows ({out['fifa_version'].min()}..{out['fifa_version'].max()})")
    return out


def load_fc25() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "fc25" / "male_players.csv", low_memory=False)
    rename_map = {
        "Name": "short_name",
        "Team": "club_name",
        "Nation": "nationality_name",
        "Position": "primary_pos",
        "OVR": "overall",
        "Age": "age",
        "Weak foot": "weak_foot",
        "Skill moves": "skill_moves",
        "Preferred foot": "preferred_foot",
        "PAC": "pace",
        "SHO": "shooting",
        "PAS": "passing",
        "DRI": "dribbling",
        "DEF": "defending",
        "PHY": "physic",
        "Crossing": "attacking_crossing",
        "Finishing": "attacking_finishing",
        "Heading Accuracy": "attacking_heading_accuracy",
        "Short Passing": "attacking_short_passing",
        "Volleys": "attacking_volleys",
        "Dribbling": "skill_dribbling",
        "Curve": "skill_curve",
        "Free Kick Accuracy": "skill_fk_accuracy",
        "Long Passing": "skill_long_passing",
        "Ball Control": "skill_ball_control",
        "Acceleration": "movement_acceleration",
        "Sprint Speed": "movement_sprint_speed",
        "Agility": "movement_agility",
        "Reactions": "movement_reactions",
        "Balance": "movement_balance",
        "Shot Power": "power_shot_power",
        "Jumping": "power_jumping",
        "Stamina": "power_stamina",
        "Strength": "power_strength",
        "Long Shots": "power_long_shots",
        "Aggression": "mentality_aggression",
        "Interceptions": "mentality_interceptions",
        "Positioning": "mentality_positioning",
        "Vision": "mentality_vision",
        "Penalties": "mentality_penalties",
        "Composure": "mentality_composure",
        "Def Awareness": "defending_marking_awareness",
        "Standing Tackle": "defending_standing_tackle",
        "Sliding Tackle": "defending_sliding_tackle",
        "GK Diving": "goalkeeping_diving",
        "GK Handling": "goalkeeping_handling",
        "GK Kicking": "goalkeeping_kicking",
        "GK Positioning": "goalkeeping_positioning",
        "GK Reflexes": "goalkeeping_reflexes",
    }
    df = df.rename(columns=rename_map)
    df["player_id"] = df["url"].apply(extract_id_from_url)
    df = df.dropna(subset=["player_id"]).copy()
    df["player_id"] = df["player_id"].astype(np.int64)
    df["fifa_version"] = 25
    df["height_cm"] = df["Height"].apply(extract_cm)
    df["weight_kg"] = df["Weight"].apply(extract_kg)
    df["primary_pos"] = df["primary_pos"].fillna("CM").astype(str).str.strip().str.upper()
    out = df[UNIFIED_COLS].copy()
    print(f"[EA FC 25 ] Loaded {len(out):,} rows | unique player_ids={out['player_id'].nunique():,}")
    return out


def load_fc26() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "fc26" / "FC26_20250921.csv", low_memory=False)
    df["fifa_version"] = 26
    df["primary_pos"] = df["player_positions"].fillna("CM").apply(lambda s: str(s).split(",")[0].strip().upper())
    out = df[UNIFIED_COLS].copy()
    print(f"[EA FC 26 ] Loaded {len(out):,} rows | unique player_ids={out['player_id'].nunique():,}")
    return out


def load_fc27() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "fc27" / "players.csv", low_memory=False)
    # Keep Men's Football to align cleanly with male FIFA 15-26 timeline
    if "gender" in df.columns:
        df = df[df["gender"].astype(str).str.lower().str.contains("men") & ~df["gender"].astype(str).str.lower().str.contains("women")].copy()
    df["short_name"] = df["common_name"].fillna(
        df["first_name"].fillna("") + " " + df["last_name"].fillna("")
    ).str.strip()
    rename_map = {
        "overall_rating": "overall",
        "position": "primary_pos",
        "club": "club_name",
        "nationality": "nationality_name",
        "physicality": "physic",
        "defending_awareness": "defending_marking_awareness",
    }
    df = df.rename(columns=rename_map)
    df["fifa_version"] = 27
    df["age"] = compute_age_from_birthdate(df["birthdate"], ref_date="2026-09-12")
    df["primary_pos"] = df["primary_pos"].fillna("CM").astype(str).str.strip().str.upper()
    out = df[UNIFIED_COLS].copy()
    print(f"[EA FC 27 ] Loaded {len(out):,} rows | unique player_ids={out['player_id'].nunique():,}")
    return out


def main():
    parts = [load_fifa15_24(), load_fc25(), load_fc26(), load_fc27()]
    df = pd.concat(parts, ignore_index=True)

    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")
    df = df.dropna(subset=["player_id", "overall"]).copy()
    df["player_id"] = df["player_id"].astype(np.int64)
    df["fifa_version"] = df["fifa_version"].astype(int)

    # Deduplicate safety
    df = df.sort_values(["player_id", "fifa_version"]).drop_duplicates(
        subset=["player_id", "fifa_version"], keep="last"
    ).reset_index(drop=True)

    # Forward/backward fill static physical height/weight per player (FC27 has NaN height/weight)
    df["height_cm"] = pd.to_numeric(df["height_cm"], errors="coerce")
    df["weight_kg"] = pd.to_numeric(df["weight_kg"], errors="coerce")
    df["height_cm"] = df.groupby("player_id")["height_cm"].ffill().bfill()
    df["weight_kg"] = df.groupby("player_id")["weight_kg"].ffill().bfill()

    # Check year-to-year ID overlap (critical sanity check!)
    print("\nYear-over-year player_id overlap check:")
    vers = sorted(df["fifa_version"].unique())
    by_ver = {v: set(df.loc[df["fifa_version"] == v, "player_id"]) for v in vers}
    for v1, v2 in zip(vers[:-1], vers[1:]):
        inter = len(by_ver[v1] & by_ver[v2])
        pct = 100.0 * inter / max(1, len(by_ver[v2]))
        print(f"  {v1} -> {v2}: {inter:6,d} shared players ({pct:.1f}% of v{v2})")

    # Verify famous stars across 24..27
    print("\nStar player career verification (FIFA 22 -> EA FC 27):")
    star_ids = {
        231747: "Kylian Mbappé",
        239085: "Erling Haaland",
        252371: "Jude Bellingham",
        238794: "Vinícius Jr.",
        268438: "Arda Güler",
        277643: "Lamine Yamal",
        208128: "Hakan Çalhanoğlu",
        270673: "Kenan Yıldız",
    }
    for pid, label in star_ids.items():
        sub = df[(df["player_id"] == pid) & (df["fifa_version"] >= 22)]
        if len(sub) > 0:
            traj = ", ".join(f"v{int(r.fifa_version)}:{int(r.overall)}({int(r.age) if pd.notna(r.age) else '?'}y)" for r in sub.itertuples())
            print(f"  {label:18s} [id={pid}]: {traj}")
        else:
            # Fallback search by name in FC 27
            m = df[(df["fifa_version"] == 27) & (df["short_name"].str.contains(label.split()[-1], case=False, na=False))]
            if len(m) > 0:
                p0 = int(m.iloc[0]["player_id"])
                sub2 = df[(df["player_id"] == p0) & (df["fifa_version"] >= 22)]
                traj = ", ".join(f"v{int(r.fifa_version)}:{int(r.overall)}({int(r.age) if pd.notna(r.age) else '?'}y)" for r in sub2.itertuples())
                print(f"  {label:18s} [id={p0}]: {traj}")

    out_path = DATA_DIR / "unified_fifa15_fc27.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved unified 13-season dataset to {out_path}: {len(df):,} rows, {df['player_id'].nunique():,} unique players.")


if __name__ == "__main__":
    main()
