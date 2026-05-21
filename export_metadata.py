"""
export_metadata.py
──────────────────
Run this ONCE to generate nexar_data/metadata.jsonl from the downloaded dataset.
After this file exists, main.py loads it instantly at startup (Strategy 1)
and never needs torchcodec or FFmpeg again.

Usage:
    python export_metadata.py --data_dir ./nexar_data

Requirements:
    pip install pandas pyarrow
    (no torch, no torchcodec, no FFmpeg needed)
"""

import argparse
import json
from pathlib import Path

import pandas as pd


META_COLS = [
    "label",
    "time_of_event",
    "time_of_alert",
    "light_conditions",
    "weather",
    "scene",
    "time_to_accident",
]


def safe_float(val):
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def export_from_parquet(data_dir: Path) -> list[dict]:
    """Read all .parquet files in the dataset directory."""
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No .parquet files found in {data_dir}.\n"
            "Make sure you downloaded the dataset with:\n"
            "  huggingface-cli download nexar-ai/nexar_collision_prediction "
            "--repo-type dataset --local-dir ./nexar_data"
        )

    print(f"Found {len(parquet_files)} parquet file(s):")
    for pf in parquet_files:
        print(f"  {pf}")

    dfs = []
    for pf in parquet_files:
        df = pd.read_parquet(pf)
        keep = [c for c in META_COLS if c in df.columns]
        missing = [c for c in META_COLS if c not in df.columns]
        if missing:
            print(f"  WARNING: {pf.name} missing columns: {missing}")
        dfs.append(df[keep])

    return pd.concat(dfs, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        default="C:\\Users\\Star.com\\Desktop\\DriveInsight\\nexar_data",
        help="Path to your local Nexar dataset folder",
    )
    args = parser.parse_args()

    data_dir  = Path(args.data_dir)
    out_path  = data_dir / "metadata.jsonl"

    if not data_dir.exists():
        print(f"ERROR: {data_dir} does not exist.")
        print("Download the dataset first:")
        print("  huggingface-cli download nexar-ai/nexar_collision_prediction "
              "--repo-type dataset --local-dir ./nexar_data")
        return

    if out_path.exists():
        print(f"metadata.jsonl already exists at {out_path}")
        resp = input("Overwrite? [y/N]: ").strip().lower()
        if resp != "y":
            print("Aborted.")
            return

    print(f"\nReading metadata from {data_dir} ...")
    df = export_from_parquet(data_dir)

    records = []
    for i, row in df.iterrows():
        records.append({
            "index":            int(i),
            "filename":         f"{int(i):05d}.mp4",
            "label":            int(row.get("label", 0)),
            "time_of_event":    safe_float(row.get("time_of_event")),
            "time_of_alert":    safe_float(row.get("time_of_alert")),
            "light_conditions": str(row.get("light_conditions", "Normal")),
            "weather":          str(row.get("weather", "Clear")),
            "scene":            str(row.get("scene", "Urban")),
            "time_to_accident": safe_float(row.get("time_to_accident")),
        })

    with open(out_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Summary stats
    total     = len(records)
    collision = sum(1 for r in records if r["label"] == 1)
    normal    = total - collision
    scenes    = {}
    weathers  = {}
    for r in records:
        scenes[r["scene"]]     = scenes.get(r["scene"], 0) + 1
        weathers[r["weather"]] = weathers.get(r["weather"], 0) + 1

    print(f"\n✓ Exported {total} records to {out_path}")
    print(f"\n  Collision cases : {collision}")
    print(f"  Normal cases    : {normal}")
    print(f"\n  Scenes   : {scenes}")
    print(f"  Weathers : {weathers}")
    print(f"\n  Time-of-event available: "
          f"{sum(1 for r in records if r['time_of_event'] is not None)}")
    print(f"  Time-of-alert available: "
          f"{sum(1 for r in records if r['time_of_alert'] is not None)}")
    print("\nDone. Restart the backend — it will load metadata.jsonl instantly.")


if __name__ == "__main__":
    main()