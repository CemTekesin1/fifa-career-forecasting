"""Download and inspect EA FC 25, EA FC 26, and EA FC 27 player datasets."""
from __future__ import annotations

import shutil
from pathlib import Path
import kagglehub
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def inspect_csv(csv_path: Path):
    size_mb = csv_path.stat().st_size / (1024 * 1024)
    df = pd.read_csv(csv_path, nrows=3, low_memory=False)
    with open(csv_path, "rb") as fb:
        nrows = sum(1 for _ in fb) - 1
    print(f"  - {csv_path.name} ({size_mb:.2f} MB) | rows≈{nrows:,}, cols={len(df.columns)}")
    print(f"    columns: {list(df.columns)}")
    print(f"    sample0: {df.iloc[0].to_dict()}")


def download_kaggle(tag: str, slugs: list[str]):
    out_dir = DATA_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.csv"))
    if existing:
        print(f"\n[{tag.upper()}] Already present locally ({len(existing)} CSVs):")
        for c in sorted(existing):
            inspect_csv(c)
        return True

    for slug in slugs:
        try:
            print(f"\n[{tag.upper()}] Downloading {slug}...")
            dl_path = Path(kagglehub.dataset_download(slug))
            csvs = list(dl_path.rglob("*.csv"))
            for c in sorted(csvs):
                dst = out_dir / c.name
                shutil.copy2(c, dst)
                inspect_csv(dst)
            return True
        except Exception as exc:
            print(f"  Failed {slug}: {exc}")
    return False


def download_fc27():
    out_dir = DATA_DIR / "fc27"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "players.csv"
    if dst.exists() and dst.stat().st_size > 100_000:
        print("\n[FC27] Already present locally:")
        inspect_csv(dst)
        return True

    # Query GitHub API for exact default branch and CSV paths in LakshmiKanth11/EA_FC_ANALYSIS
    try:
        repo_info = requests.get("https://api.github.com/repos/LakshmiKanth11/EA_FC_ANALYSIS", timeout=30).json()
        branch = repo_info.get("default_branch", "main")
        print(f"\n[FC27] Checking LakshmiKanth11/EA_FC_ANALYSIS (branch={branch})...")
        tree = requests.get(
            f"https://api.github.com/repos/LakshmiKanth11/EA_FC_ANALYSIS/git/trees/{branch}?recursive=1",
            timeout=30,
        ).json()
        csv_paths = [t["path"] for t in tree.get("tree", []) if t.get("path", "").lower().endswith(".csv")]
        print(f"  Found CSVs in repo: {csv_paths}")
        for p in csv_paths:
            if "player" in p.lower():
                raw_url = f"https://raw.githubusercontent.com/LakshmiKanth11/EA_FC_ANALYSIS/{branch}/{p}"
                print(f"  Downloading {raw_url}...")
                resp = requests.get(raw_url, timeout=60)
                if resp.status_code == 200 and len(resp.content) > 100_000:
                    dst.write_bytes(resp.content)
                    inspect_csv(dst)
                    return True
                print(f"  HTTP {resp.status_code} ({len(resp.content)} bytes)")
    except Exception as exc:
        print(f"  GitHub API check failed: {exc}")
    return False


def main():
    download_kaggle("fc25", ["nyagami/ea-sports-fc-25-database-ratings-and-stats"])
    download_kaggle("fc26", ["ismailoksuz/eafc26-player-database", "rovnez/fc-26-fifa-26-player-data"])
    download_fc27()


if __name__ == "__main__":
    main()
