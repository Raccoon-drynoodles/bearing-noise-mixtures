"""Build the training arrays locally from the 56 CWRU drive-end files."""

from pathlib import Path
import argparse
import numpy as np
from data import read_records, write_rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    x, ids, rows = read_records(args.folder.resolve())
    if x.shape != (6582, 1024):
        raise ValueError("Check sampling rates and record IDs")
    np.savez(base / "raw56.npz", x=x, ids=ids)
    write_rows(base / "records.csv", rows)
    print("Prepared", len(rows), "records and", len(ids), "windows")
