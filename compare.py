"""Verify pairing, reproduce the new contrasts and calculate descriptive gaps."""
from pathlib import Path
import argparse
import csv
from itertools import product
import numpy as np

BASE = Path(__file__).resolve().parent
METHODS = ("white", "ar06", "mixed", "selected")
SETTINGS = list(product("XY", (12000, 25600), ("window", "record")))


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def gap_analysis():
    pairs = read(BASE / "paired.csv")
    classes = read(BASE / "classes.csv")
    assert len(pairs) == 12 and len(classes) == 144
    result = {}
    for metric in ("acc", "balanced"):
        for fold in ("all", "0", "1", "2", "3"):
            group = [r for r in pairs if fold in ("all", r["fold"])]
            assert len(group) == (12 if fold == "all" else 3)
            def value(r, arm, test):
                if metric == "acc":
                    return float(r[f"spec_{arm}_ref" if test == "ref" else f"{arm}_{test}"])
                row, = [t for t in classes if (t["hp"], t["seed"], t["arm"], t["test"]) ==
                        (r["fold"], r["seed"], arm, test)]
                return float(row["balanced"])
            scores = np.array([[[value(r, arm, test) for test in ("w", "ar", "ref")]
                                for arm in METHODS] for r in group]).mean(0)
            gaps = scores.max(0) - scores
            result[metric, fold] = gaps
    return result


def select(rows, arms, ids, metric):
    data = []
    for key in ids:
        row = []
        for arm in arms:
            cell, = [r for r in rows if r["arm"] == arm and all(int(r[k]) == v for k, v in key.items())]
            row.append(float(cell[metric]))
        data.append(row)
    a = np.array(data)
    assert a.shape == (len(ids), len(arms)) and np.isfinite(a).all()
    assert a.min() >= 0 and a.max() <= 100
    return a


def gate_data(folder):
    table = read(folder / "full_gate.csv")
    assert len(table) == 72
    ids = [dict(hp=f, seed=s) for f, s in product(range(4), (2026, 2027, 2028))]
    result = {}
    for metric, test in product(("acc", "balanced"), ("w", "ar")):
        rows = [r for r in table if r["test"] == test]
        a = select(rows, ("window", "mean", "shuffle"), ids, metric)
        result[metric, test] = np.column_stack((a, a[:, 0]-a[:, 1], a[:, 0]-a[:, 2]))
    return result


def grid_data(folder):
    table = read(folder / "hust_grid.csv")
    assert len(table) == 288
    ids = [dict(speed=h, seed=s) for h, s in product((60, 70, 80), (2026, 2027, 2028))]
    result = {}
    for metric, test in product(("acc", "balanced"), ("w", "ar")):
        out = []
        for axis, rate, norm in SETTINGS:
            rows = [r for r in table if (r["axis"], int(r["rate"]), r["norm"], r["test"]) ==
                    (axis, rate, norm, test)]
            a = select(rows, ("white", "mixed"), ids, metric)
            out.append(np.column_stack((a, a[:, 1] - a[:, 0])))
        result[metric, test] = np.array(out)
    return result


def show(folder):
    print("CWRU maximum gap (pp), arms:", METHODS)
    for key, gap in gap_analysis().items():
        print(*key, gap.max(1).round(4))
    print("Full fold results: window, mean, shuffled, window-minus-mean, window-minus-shuffled")
    for key, a in gate_data(folder).items():
        print(*key, "averages", a.mean(0).round(4), "descriptive SE", (a.std(0, ddof=1)/np.sqrt(12)).round(4))
        print("Positive contrasts", (a[:, 3:] > 0).sum(0))
        print("By load", a[:, 3:].reshape(4, 3, 2).mean(1).round(4))
    print("HUST: white, mixed, gain. Average over three speeds and three seeds.")
    for key, grid in grid_data(folder).items():
        for cfg, a in zip(SETTINGS, grid):
            print(*key, *cfg, a.mean(0).round(4), "gain by speed", a[:, 2].reshape(3, 3).mean(1).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", type=Path, default=BASE)
    show(parser.parse_args().new)
