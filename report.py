"""Recompute paired summaries and the fixed-classifier KL comparison."""

import csv
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent


def read(name):
    with (BASE / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def report(label, values):
    a = np.asarray(values, dtype=float)
    assert len(a) in (9, 12) and np.isfinite(a).all()
    print(
        f"{label:34s} {a.mean():8.4f}  {a.std(ddof=1) / np.sqrt(len(a)):7.4f}  {(a > 0).sum()}/{len(a)}"
    )
    return a.mean()


def worst_case(loss, gate):
    prior = np.array([0.5, 0.25, 0.25])
    gate = gate / gate.sum()
    budget = gate @ np.log(gate / prior)
    peak = loss == loss.max()
    if budget >= -np.log(prior[peak].sum()):
        return prior * peak / prior[peak].sum()
    if budget <= 0:
        return prior

    def tilt(beta):
        q = prior * np.exp((loss - loss.max()) * beta)
        return q / q.sum()

    def divergence(q):
        i = q > 0
        return q[i] @ np.log(q[i] / prior[i])

    lo, hi = 0.0, 1.0
    while divergence(tilt(hi)) < budget:
        hi *= 2
    for _ in range(90):
        mid = (lo + hi) / 2
        if divergence(tilt(mid)) > budget:
            hi = mid
        else:
            lo = mid
    return tilt(lo)


if __name__ == "__main__":
    print("Comparison                            mean       SE   positive")
    comparisons = read("comparisons.csv")
    for key in sorted({(r["series"], r["test"]) for r in comparisons}):
        rows = [r for r in comparisons if (r["series"], r["test"]) == key]
        assert len({(r["fold"], r["seed"]) for r in rows}) == len(rows)
        report(" ".join(key), [float(r["mixed"]) - float(r["baseline"]) for r in rows])
    pairs = read("paired.csv")
    for name in pairs[0]:
        if "_vs_" in name:
            report(name, [r[name] for r in pairs])
    matched = read("matched.csv")
    for test in ("w", "ar"):
        for name in ("window_minus_mean", "window_minus_shuffle", "mean_minus_nominal"):
            report(
                name + " " + test, [r[name] for r in matched if r["protocol"] == test]
            )
    gaps, weights = [], []
    for row in read("risk.csv"):
        loss, q = np.array(list(row.values())[2:], float).reshape(2, 3)
        w = worst_case(loss, q)
        weights.append(w)
        gaps.append((w - q / q.sum()) @ loss)
    report("Worst minus gate risk", gaps)
    print("Worst mixture", np.mean(weights, axis=0))
    for name, keys, metrics in [
        ("gate.csv", ["epoch"], ["white", "ar03", "ar06", "between_pp", "within_pp"]),
        (
            "classes.csv",
            ["arm", "test"],
            ["balanced", "normal", "inner", "outer", "ball"],
        ),
    ]:
        data = read(name)
        print(name, *metrics)
        for key in sorted({tuple(r[k] for k in keys) for r in data}):
            group = [r for r in data if tuple(r[k] for k in keys) == key]
            assert len(group) == 12
            print(
                *key,
                np.array([[r[k] for k in metrics] for r in group], float)
                .mean(0)
                .round(5),
            )
