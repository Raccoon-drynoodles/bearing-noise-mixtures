"""Out-of-family validation, no parameter updates. Random phases, training-side healthy power only."""

import experiment as e
from pathlib import Path
import argparse
import hashlib
import json
import time
import torch
import numpy as np


def reference(f, tr):
    records = np.unique(e.ids[tr.numpy()][e.y[tr].numpy() == 0])
    assert len(records) == 3
    ps = []
    for rid in records:
        i = tr[e.ids[tr.numpy()] == rid]
        assert (e.hp[i] != f).all() and (e.y[i] == 0).all()
        v = torch.fft.rfft(e.x[i].double()).abs().square().mean(0)
        v[0] = 0
        ps.append(v)
    return torch.stack(ps).mean(0), records


def synthetic(p, x, s, k):
    g = e.gen(k)
    phase = torch.rand((len(x), len(p)), dtype=torch.float64, generator=g) * 2 * np.pi
    phase[:, -1] = (phase[:, -1] > np.pi).double() * np.pi
    z = torch.fft.irfft(torch.polar(p.sqrt().expand_as(phase), phase), n=1024).float()
    z = z / z.square().mean(-1, keepdim=True).sqrt()
    z *= x.square().mean(-1, keepdim=True).sqrt() * (10 ** (-s / 20))
    snr = 10 * torch.log10(x.square().mean(-1) / z.square().mean(-1))
    assert (snr - s).abs().max() < 0.0001
    return x + z


@torch.inference_mode()
def run(out, f, s, arm):
    pth = out / f"spec_{arm}.json"
    if pth.exists():
        return
    tr, te = e.indices(f, False)
    p, records = reference(f, tr)
    m = e.build_model("A", s).eval()
    m.load_state_dict(torch.load(out / f"{arm}.pt", weights_only=True))
    model = e.modelhash(m)
    assert model == json.loads((out / f"{arm}.json").read_text())["final"]
    metrics = []
    pred = []
    digest = hashlib.sha256()
    for snr in (-10, -6, -2, 6):
        for rep in range(3):
            k = 191000 + 1000 * f + 100 * rep + snr
            xx = synthetic(p, e.x[te], snr, k)
            digest.update(xx.numpy().tobytes())
            scores = torch.cat([m(b)[1] for b in xx.split(128)])
            assert torch.isfinite(scores).all()
            yh = scores.argmax(1)
            pred.append(yh.numpy().astype("uint8"))
            metrics.append(
                dict(
                    protocol="ref",
                    snr=snr,
                    rep=rep,
                    n=len(te),
                    correct=int((yh == e.y[te]).sum()),
                )
            )
    np.savez_compressed(
        pth.with_suffix(".npz"),
        pred=np.stack(pred),
        idx=te.numpy(),
        truth=e.y[te].numpy(),
        rid=e.ids[te.numpy()],
        power=p.numpy(),
    )
    e.dump(
        pth,
        dict(
            fold=f,
            seed=s,
            arm=arm,
            records=records.tolist(),
            metrics=metrics,
            test_noise=digest.hexdigest(),
            final=model,
        ),
    )
    print(f, s, arm, "reference saved", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=e.BASE / "rerun")
    ap.add_argument(
        "--wait",
        action="store_true",
        help="poll a concurrently running static experiment, up to 3 hours",
    )
    opts = ap.parse_args()
    jobs = [
        (opts.out / f"f{f}_s{s}", f, s, a)
        for f in range(4)
        for s in e.SEEDS
        for a in e.FAMILIES
    ]
    deadline = time.time() + 10800
    while jobs:
        left = []
        for out, f, s, a in jobs:
            if (out / f"{a}.json").exists():
                run(out, f, s, a)
            else:
                left.append((out, f, s, a))
        if left:
            if not opts.wait or time.time() > deadline:
                raise RuntimeError(f"Missing static fits: {left}")
            time.sleep(4)
        jobs = left
