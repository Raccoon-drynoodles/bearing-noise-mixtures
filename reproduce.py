"""Run the new trials into a separate directory, or check a completed run."""

import argparse
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parent


def run(name, *args):
    subprocess.run(
        [sys.executable, "-u", str(base / name), *map(str, args)], check=True, cwd=base
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "train"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    opts = ap.parse_args()
    if opts.mode == "check":
        root = opts.out.resolve() if opts.out else base / "rerun"
        run("analyze.py", "--out", root)
        run("class_metrics.py", root)
    else:
        root = opts.out.resolve() if opts.out else base / "rerun"

        if not 1 <= opts.workers <= 64:
            ap.error("Invalid worker count")
        run("batch.py", "--task", "all", "--out", root, "--workers", opts.workers)
        run("spectrum.py", "--out", root)
        run("foldmix.py", "--out", root, "--workers", opts.workers)
        run("analyze.py", "--out", root)
        run("class_metrics.py", root)
