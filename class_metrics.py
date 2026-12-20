"""CWRU static models: fold-balanced accuracy and per-class recall from stored predictions."""

import sys
import json
import numpy as np
from pathlib import Path
from analyze import stats, savecsv


def analyze(root):
    rows = []
    values = {}
    base = []
    for f in range(4):
        for s in (2026, 2027, 2028):
            b = root / f"f{f}_s{s}"
            for arm in ("white", "ar06", "mixed", "selected"):
                for p in ("w", "ar", "ref"):
                    name = ("spec_" if p == "ref" else "") + arm
                    m = json.loads((b / (name + ".json")).read_text())["metrics"]
                    with np.load(b / (name + ".npz")) as z:
                        y = z["truth"]
                        pr = z["pred"][
                            [i for i, r in enumerate(m) if r["protocol"] == p]
                        ]
                    assert pr.shape == (12, len(y))
                    freq = np.bincount(y, minlength=4)
                    assert freq.min() > 0 and freq.argmax() == 2
                    if s == 2026 and arm == "white" and p == "w":
                        base.append(100 * freq[2] / len(y))
                    recalls = [100 * (pr[:, y == c] == c).mean() for c in range(4)]
                    v = float(np.mean(recalls))
                    values.setdefault(arm + "_" + p, []).append(v)
                    rows.append(
                        dict(
                            hp=f,
                            seed=s,
                            arm=arm,
                            test=p,
                            balanced=v,
                            normal=recalls[0],
                            inner=recalls[1],
                            outer=recalls[2],
                            ball=recalls[3],
                            always_outer=100 * freq[2] / len(y),
                        )
                    )
    out = root / "summary"
    out.mkdir(exist_ok=True)
    savecsv(out / "classes.csv", rows)
    for a in ["white", "ar06", "selected"]:
        for p in ["w", "ar", "ref"]:
            values["mixed_minus_" + a + "_" + p] = (
                np.array(values["mixed_" + p]) - values[a + "_" + p]
            )
    ans = {k: stats(v) for k, v in values.items()}
    ans["outer_by_fold"] = base
    (out / "classes.json").write_text(
        json.dumps(ans, indent=1, allow_nan=False), encoding="utf8"
    )
    print("Constant outer", np.mean(base))
    for k, v in ans.items():
        if k != "outer_by_fold":
            print(k, round(v["mean"], 3), round(v["se"], 3), v["pos"])


if __name__ == "__main__":
    analyze(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "rerun"
    )
