"""Verify fresh experimental outputs and export matched run summaries."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np


def save(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


def metrics(matrix):
    recall = matrix.diagonal() / matrix.sum(1) * 100
    return dict(acc=100 * matrix.trace() / matrix.sum(), balanced=recall.mean(),
                **dict(zip(["normal", "inner", "outer", "ball"], recall)))


def full(root, output):
    import experiment as e
    rows = []
    total = 0
    for f, seed in product(range(4), (2026, 2027, 2028)):
        p = root / f"f{f}_s{seed}"
        tr, te = e.indices(f, False)
        probe = np.load(p / "full_probe.npz", allow_pickle=False)
        assert np.array_equal(probe["idx"], tr.numpy())
        signature = None
        for arm in ("window", "mean", "shuffle"):
            data = json.loads((p / (arm + ".json")).read_text())
            assert (data["fold"], data["seed"], data["arm"], data["epoch"]) == (f, seed, arm, 8)
            assert data["tr"] == e.sha(tr) and data["te"] == e.sha(te)
            assert data["ntrain"] == len(tr) and data["ntest"] == len(te)
            assert len(data["last_batch_losses"]) == 16
            assert np.isfinite(data["last_batch_losses"]).all()
            sig = data["initial"], data["test_noise"], data["q"]
            if signature is None:
                signature = sig
            assert signature == sig
            alpha = np.load(p / (arm + ".npy"), allow_pickle=False)
            assert alpha.shape == (16 * len(tr), 3)
            assert np.allclose(alpha.sum(1), 1, atol=1e-6) and (alpha >= 0).all()
            if arm == "window":
                original = alpha
            if arm == "mean":
                assert np.allclose(alpha, probe["q"])
            if arm == "shuffle":
                for step in range(16):
                    for j in range(0, len(tr), 128):
                        k = slice(step * len(tr) + j, step * len(tr) + min(j+128, len(tr)))
                        assert np.array_equal(np.sort(original[k], axis=0), np.sort(alpha[k], axis=0))
            with np.load(p / (arm + ".npz"), allow_pickle=False) as z:
                truth, pred = z["truth"], z["pred"]
                assert np.array_equal(z["idx"], te.numpy())
                assert np.array_equal(z["rid"], e.ids[te.numpy()])
                assert np.array_equal(truth, e.y[te].numpy())
            assert pred.shape == (24, len(te)) and pred.max() < 4
            total += pred.size
            seen = set()
            cm = {key: np.zeros((4, 4), dtype=int) for key in ("w", "ar")}
            for m, pr in zip(data["metrics"], pred, strict=True):
                seen.add((m["protocol"], m["snr"], m["rep"]))
                assert int((pr == truth).sum()) == m["correct"] and m["n"] == len(te)
                cm[m["protocol"]] += np.bincount(truth * 4 + pr, minlength=16).reshape(4, 4)
            assert seen == set(product(("w", "ar"), (-10, -6, -2, 6), range(3)))
            for test, mat in cm.items():
                rows.append(dict(hp=f, seed=seed, arm=arm, test=test, train=len(tr),
                                 held_out=len(te), q_ar06=float(probe["q"][2]), **metrics(mat)))
    assert total == 6582 * 3 * 3 * 24
    print("Verified CWRU predictions:", total)
    save(output, "full_gate.csv", rows)


def grid(root, output):
    rows, total = [], 0
    initial = {}
    for axis, rate, norm, seed in product("XY", (12000, 25600), ("record", "window"), (2026, 2027, 2028)):
        key = f"{axis}_{rate}_{norm}"
        data = json.loads((root / f"{key}_{seed}.json").read_text())
        assert data["config"] == [axis, rate, norm] and data["seed"] == seed
        assert initial.setdefault(seed, data["initial"]) == data["initial"]
        assert len(data["rows"]) == 144
        for arm, speed, test in product(("white", "mixed"), (60, 70, 80), ("w", "ar")):
            cells = [v for v in data["rows"] if (v["arm"], v["hz"], v["test"]) == (arm, speed, test)]
            assert {(r["snr"], r["rep"]) for r in cells} == set(product((-10, -6, -2, 6), range(3)))
            cm = np.array([r["cm"] for r in cells])
            assert cm.shape == (12, 4, 4) and (cm.sum(2) == [120, 240, 240, 240]).all()
            total += int(cm.sum())
            rows.append(dict(axis=axis, rate=rate, norm=norm, seed=seed, speed=speed, arm=arm,
                             test=test, **metrics(cm.sum(0))))
    assert total == 48 * 3 * 24 * 840
    print("Verified HUST counts:", total)
    save(output, "hust_grid.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=Path)
    ap.add_argument("--grid", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.full:
        full(args.full, args.out)
    if args.grid:
        grid(args.grid, args.out)
