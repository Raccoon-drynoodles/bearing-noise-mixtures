"""Full-window comparison at the most variable of the three archived gate stages."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json


def run(args):
    src, base, f, s, arm = args
    import experiment as e
    import trials as t
    import torch
    import numpy as np

    p = src / f"f{f}_s{s}"
    out = base / f"f{f}_s{s}"
    out.mkdir(exist_ok=True, parents=True)
    target = out / (arm + ".json")
    if target.is_file():
        return str(target)
    tr, te = e.indices(f, False)
    teacher = json.loads((p / "teacher.json").read_text())
    assert teacher["tr"] == e.sha(tr) and teacher["te"] == e.sha(te)
    assert teacher["fold"] == f and teacher["seed"] == s
    gate = e.ANMHead()
    gate.load_state_dict(torch.load(p / "gate8.pt", weights_only=True))
    gate.eval().requires_grad_(False)
    z, q = t.probe(gate, tr, f)
    if arm == "mean":
        np.savez_compressed(out / "full_probe.npz", idx=tr.numpy(), q=q.numpy(),
                            mean=z.mean((0, 1)).numpy())
    t.train(target, f, s, tr, te, arm, 8, gate, q)
    return str(target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("teachers", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    jobs = [(args.teachers, args.output, f, s, arm)
            for s in (2026, 2027, 2028) for f in range(4)
            for arm in ("window", "mean", "shuffle")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run, jobs):
            print("Completed", result, flush=True)
