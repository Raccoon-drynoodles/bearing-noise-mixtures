"""Paired static and frozen-gate runs. Each .json commits a completed run."""

import experiment as e
import torch
import numpy as np
import math
import time
import hashlib
from torch import nn
from experiment import x, y, gen, build_model, noisy, ar_noisy, STAGES, ANMHead


class Sampler:
    # One RNG for the SNR stream (owned by fit_v2), another for selections
    # and innovations. All arms draw every candidate, one forward per sample.
    def __init__(self, arm, seed):
        self.arm, self.g, self.snrs = arm, gen(seed + 31000), []

    def __call__(self, b, s, unused):
        self.snrs.append(s)
        z = torch.randint(4, (len(b), 1), generator=self.g)
        w = noisy(b, s, self.g)
        a3 = ar_noisy(b, s, self.g, 0.3)
        a6 = ar_noisy(b, s, self.g, 0.6)
        if self.arm == "white":
            return w
        if self.arm == "ar06":
            return a6
        assert self.arm == "mixed"
        return torch.where(z < 2, w, torch.where(z == 2, a3, a6))


class Frozen(nn.Module):
    def __init__(self, h, q, arm):
        super().__init__()
        self.h, self.q, self.arm = h, q, arm
        self.g = gen(501)

    def forward(self, probe):
        with torch.no_grad():
            a = self.h(probe)
            if self.arm == "mean":
                return self.q.expand_as(a)
            if self.arm == "shuffle":
                return a[torch.randperm(len(a), generator=self.g)]
            assert self.arm == "window"
            return a


@torch.inference_mode()
def assess(net, te, f, path):
    net.eval()
    vals = []
    preds = []
    digest = hashlib.sha256()
    for snr in (-10, -6, -2, 6):
        for rep in range(3):
            seed = 91000 + 1000 * f + 100 * rep + snr
            for protocol, xx in [
                ("w", noisy(x[te], snr, gen(seed))),
                ("ar", ar_noisy(x[te], snr, gen(seed), 0.8)),
            ]:
                digest.update(xx.numpy().tobytes())
                scores = torch.cat([net(b)[1] for b in xx.split(128)])
                assert torch.isfinite(scores).all()
                pred = scores.argmax(1)
                preds.append(pred.numpy().astype("uint8"))
                vals.append(
                    dict(
                        protocol=protocol,
                        snr=snr,
                        rep=rep,
                        correct=int((pred == y[te]).sum()),
                        n=len(te),
                    )
                )
    np.savez_compressed(
        path.with_suffix(".npz"),
        pred=np.stack(preds),
        idx=te.numpy(),
        truth=y[te].numpy(),
        rid=e.ids[te.numpy()],
    )
    return vals, digest.hexdigest()


def train(path, f, s, tr, te, arm, ep=None, h=None, q=None):
    if path.is_file():
        return
    start = time.time()
    torch.manual_seed(s)
    net = build_model("A", s)
    info = e.make_meta(f, s, tr, te, net)
    if ep is None:
        fn = Sampler(arm, s)
        gate = None
    else:
        fn = noisy
        gate = Frozen(h, q, arm)
    trace = []

    def cb(n, m, g, loss):
        assert math.isfinite(loss)
        trace.append(loss)
        if n in (1, 8, 16):
            print(f, s, arm, ep, "epoch", n, round(time.time() - start, 2), flush=True)

    e.fit(net, tr, s, fn, gate, cb)
    torch.save(net.state_dict(), path.with_suffix(".pt"))
    metrics, digest = assess(net, te, f, path)
    if ep is None:
        info["snrs"] = fn.snrs
    else:
        info["q"] = q.tolist()
        np.save(path.with_suffix(".npy"), gate._alpha_samples.numpy())
    e.dump(
        path,
        dict(
            **info,
            arm=arm,
            epoch=ep,
            metrics=metrics,
            test_noise=digest,
            final=e.modelhash(net),
            last_batch_losses=trace,
            seconds=time.time() - start,
        ),
    )
    print(f, s, arm, ep, "saved", round(time.time() - start, 2), flush=True)


def static(out, f, s):
    tr, te = e.indices(f, False)
    for arm in e.FAMILIES:
        train(out / (arm + ".json"), f, s, tr, te, arm)


@torch.no_grad()
def probe(h, tr, f):
    # 3 SNR x 8 independent repetitions x training windows x 3 weights.
    z = torch.stack(
        [
            torch.stack(
                [
                    h(noisy(x[tr], snr, gen(52000 + 100 * f + snr + 1000 * i)))
                    for i in range(8)
                ]
            )
            for snr in (-10, -6, 6)
        ]
    )
    assert torch.isfinite(z).all() and torch.allclose(
        z.sum(-1), torch.ones_like(z[..., 0]), atol=1e-6
    )
    return z, z.mean((0, 1, 2))


def stage(out, f, s):
    tr, te = e.indices(f, True)
    assert (out / "teacher.json").exists()
    for ep in STAGES:
        h = ANMHead()
        h.load_state_dict(torch.load(out / f"gate{ep}.pt", weights_only=True))
        h.eval().requires_grad_(False)
        z, q = probe(h, tr, f)
        np.savez_compressed(
            out / f"probe{ep}.npz", z=z.numpy(), q=q.numpy(), idx=tr.numpy()
        )
        for arm in ("window", "mean", "shuffle"):
            train(out / f"e{ep}_{arm}.json", f, s, tr, te, arm, ep, h, q)
