"""Step 1: find the dataset, write data.yaml and check every split before training.

    python check_data.py --download --out outputs
    python check_data.py --data-root /path/to/data --out outputs
"""

import argparse
from pathlib import Path

import pandas as pd

from wildfire.data import check_splits, download_dfire, write_data_yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-root", help="folder holding train/, val/ and test/")
    src.add_argument("--download", action="store_true", help="download D-Fire from Kaggle")
    ap.add_argument("--out", default="outputs", help="where to write data.yaml and dataset_stats.csv")
    args = ap.parse_args()

    root = download_dfire() if args.download else args.data_root
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stats = pd.DataFrame(check_splits(root))
    stats.to_csv(out / "dataset_stats.csv", index=False)
    print(stats.to_string(index=False))

    yaml_path = write_data_yaml(root, out / "data.yaml")
    print(f"\nData root: {root}\nWrote {yaml_path}")


if __name__ == "__main__":
    main()
