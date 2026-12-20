"""Download and inspect the EA Sports FC 24 (FIFA 15-24) complete player dataset."""
import os
import shutil
from pathlib import Path
import kagglehub
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Downloading stefanoleone992/ea-sports-fc-24-complete-player-dataset via kagglehub...")
    path = Path(kagglehub.dataset_download("stefanoleone992/ea-sports-fc-24-complete-player-dataset"))
    print(f"Downloaded to: {path}")

    print("\nFiles in dataset:")
    for f in sorted(path.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  - {f.name}: {size_mb:.1f} MB")

    src_csv = path / "male_players.csv"
    if not src_csv.exists():
        raise FileNotFoundError(f"male_players.csv not found in {path}")

    dst_csv = DATA_DIR / "male_players.csv"
    if not dst_csv.exists():
        print(f"\nCopying {src_csv.name} to {dst_csv}...")
        shutil.copy2(src_csv, dst_csv)
    else:
        print(f"\n{dst_csv} already exists, skipping copy.")

    # Quick inspection
    print("\nInspecting columns and fifa_version distribution...")
    df = pd.read_csv(dst_csv, usecols=["player_id", "fifa_version", "fifa_update", "short_name", "overall", "age"], low_memory=False)
    print(f"Total rows: {len(df):,}")
    print(f"Unique players: {df['player_id'].nunique():,}")
    print("\nRows per fifa_version:")
    print(df.groupby("fifa_version")["player_id"].agg(["count", "nunique"]))
    print("\nUnique fifa_update values per version:")
    print(df.groupby("fifa_version")["fifa_update"].nunique())

    # Show all column names
    cols = pd.read_csv(dst_csv, nrows=0).columns.tolist()
    print(f"\nTotal columns ({len(cols)}):")
    print(cols)


if __name__ == "__main__":
    main()
