"""Recompute all new tables directly from window predictions (NumPy only)."""

import numpy as np
from pathlib import Path
import csv
import json
import hashlib
import argparse
import itertools
import math

base = Path(__file__).resolve().parent


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def read(j):
    return json.loads(j.read_text(encoding="utf-8"))


def stats(x):
    x = np.asarray(x, dtype=float)
    assert x.shape == (12,) and np.isfinite(x).all()
    by = x.reshape(4, 3).mean(1)
    return dict(
        mean=float(x.mean()),
        se=float(x.std(ddof=1) / math.sqrt(len(x))),
        pos=int((x > 1e-10).sum()),
        zero=int((np.abs(x) <= 1e-10).sum()),
        folds=by.tolist(),
        n=len(x),
        values=x.tolist(),
    )


def savecsv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def analyze(root):
    assert __debug__, "Assertions are essential. Do not use -O."
    with np.load(base / "raw56.npz") as z:
        ids = z["ids"]
    with (base / "records.csv").open(encoding="utf-8-sig") as fh:
        records = {int(r["record"]): r for r in csv.DictReader(fh)}
    labels = np.array([int(records[i]["fault"]) for i in ids])
    hp = np.array([int(records[i]["hp"]) for i in ids])
    order = np.lexsort((np.arange(len(ids)), ids, hp))

    def pick(mask, n):
        return np.concatenate(
            [
                ix[np.linspace(0, len(ix) - 1, n, dtype=int)]
                for r in np.unique(ids[mask])
                for ix in [np.flatnonzero(ids == r)]
            ]
        )

    pairs = []
    probes = []
    cells = []
    summary = {}
    noise = {}
    predictions = 0
    for f, s in itertools.product(range(4), (2026, 2027, 2028)):
        b = root / f"f{f}_s{s}"
        row = dict(fold=f, seed=s)
        teacher = read(b / "teacher.json")
        assert (teacher["fold"], teacher["seed"]) == (f, s) and len(
            teacher["trace"]
        ) == 16
        full = order[hp[order] == f]
        sub = pick(hp == f, 16)
        tr = pick(hp != f, 8)
        assert len(sub) == 224 and len(tr) == 336 and not set(ids[tr]) & set(ids[sub])
        assert teacher["tr"] == digest(
            order[hp[order] != f].astype("int64")
        ) and teacher["te"] == digest(full.astype("int64"))

        def score(name, scope):
            nonlocal predictions
            meta = read(b / (name + ".json"))
            assert (meta["fold"], meta["seed"]) == (f, s)
            ref = scope == "spec"
            if ref:
                assert meta["final"] == read(b / (meta["arm"] + ".json"))["final"]
                assert set(meta["records"]) == set(ids[(labels == 0) & (hp != f)])
            else:
                assert (
                    meta["initial"] == teacher["initial"]
                    and len(meta["last_batch_losses"]) == 16
                )
                assert meta["tr"] == (
                    digest(tr.astype("int64")) if scope == "gate" else teacher["tr"]
                )
                assert meta["te"] == (
                    digest(sub.astype("int64")) if scope == "gate" else teacher["te"]
                )
            key = (scope, f)
            assert noise.setdefault(key, meta["test_noise"]) == meta["test_noise"]
            dat = np.load(b / (name + ".npz"))
            idx = dat["idx"]
            pred = dat["pred"]
            t = dat["truth"]
            assert np.array_equal(idx, sub if scope == "gate" else full)
            assert np.array_equal(t, labels[idx]) and np.array_equal(
                dat["rid"], ids[idx]
            )
            assert (hp[idx] == f).all() and (pred <= 3).all()
            assert pred.shape == (12 if ref else 24, len(t)) and len(
                meta["metrics"]
            ) == len(pred)
            predictions += pred.size
            raw = (pred == t).sum(axis=1)
            by = {}
            for v, m in zip(raw, meta["metrics"]):
                assert int(v) == m["correct"] and m["n"] == len(t)
                k = (m["protocol"], m["snr"], m["rep"])
                assert k not in by
                by[k] = 100 * int(v) / len(t)
                cells.append(dict(fold=f, seed=s, model=name, **m, accuracy=by[k]))
            for p in ["ref"] if ref else ["w", "ar"]:
                row[name + "_" + p] = float(
                    np.mean(
                        [
                            by[p, level, j]
                            for level in (-10, -6, -2, 6)
                            for j in range(3)
                        ]
                    )
                )
            return meta

        snrs = []
        for arm in ["white", "ar06", "mixed", "selected"]:
            m = score(arm, "static")
            assert m["arm"] == arm and len(m["snrs"]) == 16 * math.ceil(
                m["ntrain"] / 128
            )
            snrs.append(m["snrs"])
            score("spec_" + arm, "spec")
        assert snrs[0] == snrs[1] == snrs[2] == snrs[3]
        raw = [
            r["mean"]
            for rep in (2026, 2027, 2028)
            for r in read(root / f"f{f}_s{rep}" / "teacher.json")["trace"]
        ]
        q = np.mean(raw, axis=0)
        assert (
            np.allclose(q / q.sum(), m["q"], atol=1e-7)
            and sum(m["counts"]) == 16 * teacher["ntrain"]
        )
        for j, wgt in enumerate(m["q"]):
            row[f"selected_q{j}"] = wgt
        for ep in (1, 8, 16):
            with np.load(b / f"probe{ep}.npz") as probe:
                z = probe["z"].astype(float)
                q = probe["q"]
                assert (
                    np.array_equal(probe["idx"], tr)
                    and z.shape == (3, 8, 336, 3)
                    and np.allclose(z.mean((0, 1, 2)), q, atol=1e-6)
                )
            assert (z >= 0).all() and np.allclose(z.sum(-1), 1, atol=1e-6)
            w = z[:, :, :, 2] * 100
            bt = np.sqrt(w.mean(1).var(1, ddof=1).mean())
            wi = np.sqrt(w.var(1, ddof=1).mean())
            for label, val in [("q", q[2] * 100), ("between", bt), ("within", wi)]:
                row[f"e{ep}_{label}"] = float(val)
            probes.append(
                dict(
                    fold=f,
                    seed=s,
                    epoch=ep,
                    white=q[0],
                    ar03=q[1],
                    ar06=q[2],
                    between_pp=bt,
                    within_pp=wi,
                )
            )
            al = {}
            for arm in ("window", "mean", "shuffle"):
                name = f"e{ep}_{arm}"
                mm = score(name, "gate")
                assert (mm["arm"], mm["epoch"]) == (arm, ep) and np.allclose(mm["q"], q)
                al[arm] = np.load(b / (name + ".npy"))
                assert al[arm].shape == (16 * 336, 3)
            assert np.allclose(al["mean"], q)
            for r in range(16):
                for i, j in [(0, 128), (128, 256), (256, 336)]:
                    sl = slice(336 * r + i, 336 * r + j)
                    assert np.array_equal(
                        np.sort(al["shuffle"][sl], axis=0),
                        np.sort(al["window"][sl], axis=0),
                    )
        pairs.append(row)

    def col(k):
        return np.array([p[k] for p in pairs])

    for k in list(pairs[0])[2:]:
        summary[k] = stats(col(k))

    def diff(label, u, v):
        x = col(u) - col(v)
        summary[label] = stats(x)
        for row, num in zip(pairs, x):
            row[label] = float(num)

    for p in ("w", "ar", "ref"):
        pref = "spec_" if p == "ref" else ""
        for u, v in [
            ("mixed", "white"),
            ("ar06", "white"),
            ("mixed", "ar06"),
            ("selected", "mixed"),
            ("selected", "ar06"),
        ]:
            diff(f"{u}_vs_{v}_{p}", pref + u + "_" + p, pref + v + "_" + p)
    for ep in (1, 8, 16):
        for p in ("w", "ar"):
            for v in ("mean", "shuffle"):
                diff(f"e{ep}_vs_{v}_{p}", f"e{ep}_window_{p}", f"e{ep}_{v}_{p}")
    assert len(cells) == 12 * (4 * 36 + 9 * 24)
    out = root / "summary"
    out.mkdir(exist_ok=True)
    savecsv(out / "paired.csv", pairs)
    savecsv(out / "cells.csv", cells)
    savecsv(out / "gate.csv", probes)
    savecsv(
        out / "statistics.csv",
        [
            dict(
                metric=k,
                mean=v["mean"],
                se=v["se"],
                positive=v["pos"],
                ties=v["zero"],
                **{f"hp{i}": val for i, val in enumerate(v["folds"])},
            )
            for k, v in summary.items()
        ],
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, allow_nan=False), encoding="utf8"
    )
    print(
        "Validated",
        len(pairs),
        "pairs,",
        len(cells),
        "condition rows and",
        predictions,
        "predictions",
    )
    for k, v in summary.items():
        if "_vs_" in k or k.endswith("_q"):
            print(
                k,
                round(v["mean"], 4),
                round(v["se"], 4),
                v["pos"],
                np.round(v["folds"], 2),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=base / "rerun")
    analyze(ap.parse_args().out)
