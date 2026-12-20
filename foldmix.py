"""Independent reconstruction of training-side fixed weights, one mixture per held-out load."""

from pathlib import Path
import argparse
import json
import time
import experiment as e
from trials import assess
import torch
import numpy as np


class Selected:
    def __init__(self, q, s):
        self.q = q
        self.g = e.gen(s + 31000)
        self.offset = e.gen(s + 41000)
        self.snrs = []
        self.counts = [0, 0, 0]

    def __call__(self, b, s, unused):
        self.snrs.append(s)
        z = torch.randint(4, (len(b), 1), generator=self.g)
        w = e.noisy(b, s, self.g)
        a3 = e.ar_noisy(b, s, self.g, 0.3)
        a6 = e.ar_noisy(b, s, self.g, 0.6)
        u = (z + torch.rand(z.shape, dtype=torch.float64, generator=self.offset)) / 4
        k = (u >= self.q[0]).long() + (u >= self.q[0] + self.q[1]).long()
        self.counts = [
            j + i
            for i, j in zip(
                torch.bincount(k.flatten(), minlength=3).tolist(), self.counts
            )
        ]
        return torch.where(k == 0, w, torch.where(k == 1, a3, a6))


def run(pair):
    root, f, s = pair
    out = root / f"f{f}_s{s}"
    path = out / "selected.json"
    if not path.exists():
        tr, te = e.indices(f, False)
        raw = []
        for seed in e.SEEDS:
            r = json.loads((root / f"f{f}_s{seed}" / "teacher.json").read_text())
            assert r["fold"] == f and r["tr"] == e.sha(tr) and len(r["trace"]) == 16
            raw.extend([i["mean"] for i in r["trace"]])
        q = np.mean(raw, axis=0)
        q = q / q.sum()
        torch.manual_seed(s)
        net = e.build_model("A", s)
        fn = Selected(q, s)
        info = e.make_meta(f, s, tr, te, net)
        trace = []
        start = time.time()

        def cb(ep, model, gate, loss):
            trace.append(loss)
            if ep in (1, 8, 16):
                print(f, s, "selected", ep, round(time.time() - start, 1), flush=True)

        e.fit(net, tr, s, fn, None, cb)
        assert sum(fn.counts) == len(tr) * 16
        torch.save(net.state_dict(), out / "selected.pt")
        metrics, digest = assess(net, te, f, path)
        e.dump(
            path,
            dict(
                **info,
                arm="selected",
                epoch=None,
                snrs=fn.snrs,
                metrics=metrics,
                test_noise=digest,
                final=e.modelhash(net),
                last_batch_losses=trace,
                q=q.tolist(),
                counts=fn.counts,
                seconds=time.time() - start,
            ),
        )
    from spectrum import run as eval_reference

    eval_reference(out, f, s, "selected")
    return f, s


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=e.BASE / "rerun")
    ap.add_argument("--workers", type=int, default=3)
    opt = ap.parse_args()
    jobs = [(opt.out.resolve(), f, s) for s in e.SEEDS for f in range(4)]
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for res in as_completed([pool.submit(run, j) for j in jobs]):
            print("completed", res.result(), flush=True)
