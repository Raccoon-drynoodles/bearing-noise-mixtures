"""Replay classification-only comparisons from prepared window arrays."""

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
import argparse
import csv
import numpy as np
from scipy.signal import lfilter
import torch
from models import build_model
from training import ar_noisy, noisy, fit_v2


class MixedSpectrum:
    def __init__(self, seed):
        self.family = torch.Generator().manual_seed(seed + 3011)

    def __call__(self, x, snr, innovations_generator):
        noise = torch.randn(x.shape, generator=innovations_generator)
        family = torch.randint(4, (len(x),), generator=self.family).numpy()
        noise_np = noise.numpy()
        for code, rho in [(2, 0.3), (3, 0.6)]:
            ix = family == code
            if np.any(ix):
                z = noise_np[ix, 0, :]
                feed = np.array([np.sqrt(1 - rho * rho)], dtype="float32")
                feedback = np.array([1.0, -rho], dtype="float32")
                # z[0] is already drawn from the stationary N(0,1) distribution.
                tail, _ = lfilter(feed, feedback, z[:, 1:], axis=1, zi=rho * z[:, :1])
                noise_np[ix, 0, 1:] = tail
        return (
            x + noise * (x.square().mean(-1, keepdim=True) * 10 ** (-snr / 10.0)).sqrt()
        )


def mixed_noisy(x, snr, gen, white_fn=noisy):
    code = torch.randint(4, (x.shape[0],), generator=gen)
    out = torch.empty_like(x)
    m_w, m3, m6 = (code <= 1), (code == 2), (code == 3)
    if m_w.any():
        out[m_w] = white_fn(x[m_w], snr, gen)
    if m3.any():
        out[m3] = ar_noisy(x[m3], snr, gen, 0.3)
    if m6.any():
        out[m6] = ar_noisy(x[m6], snr, gen, 0.6)
    return out


def clean(x, snr, gen):
    return x


@torch.no_grad()
def score(net, x, y, fold, noise):
    net.eval()
    values = []
    for snr in (-10, -6, -2, 6):
        for rep in range(3):
            g = torch.Generator().manual_seed(91000 + 1000 * fold + 100 * rep + snr)
            z = noise(x, snr, g)
            pred = torch.cat([net(t)[1].argmax(-1) for t in z.split(128)])
            values.append(100 * (pred == y).float().mean().item())
    return np.mean(values)


def run(rig, path, output):
    with np.load(path, allow_pickle=False) as z:
        x, y, group = (
            torch.tensor(z["x"]).float(),
            torch.tensor(z["y"]).long(),
            z["group"],
        )
        assert (
            x.shape == (len(y), 1024)
            and group.shape == y.shape
            and torch.isfinite(x).all()
        )
        assert set(y.tolist()) <= ({1, 2} if rig == "xjtu" else {0, 1, 2, 3})
        if rig == "xjtu":
            assert len(np.unique(z["bearing"])) == 11
            for name in np.unique(z["bearing"]):
                assert len(set(group[z["bearing"] == name])) == 1
    groups = {"hust": [60, 70, 80], "ides": [0, 1, 2, 3], "xjtu": [0, 1, 2]}[rig]
    assert set(group) == set(groups + ([20, 30, 40] if rig == "hust" else []))
    with open(output, "x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "seed", "arm", "white_pct", "ar08_pct"])
        for f, key in enumerate(groups):
            te = group == key
            tr = np.isin(group, [20, 30, 40]) if rig == "hust" else ~te
            n = int(tr.sum())
            for seed in (2026, 2027, 2028):
                sampler = MixedSpectrum(seed)

                def stationary(t, s, g):
                    return sampler(t.unsqueeze(1), s, g).squeeze(1)

                arms = [noisy, mixed_noisy] if rig == "hust" else [clean, stationary]
                for fn in arms:
                    net = build_model("A", seed)
                    fit_v2(
                        net,
                        x[tr],
                        y[tr],
                        torch.zeros(n),
                        torch.zeros(n, dtype=torch.long),
                        torch.zeros(n, 1),
                        seed,
                        tasks=("cls",),
                        noise_fn=fn,
                    )
                    white = score(net, x[te], y[te], f, noisy)
                    ar = score(net, x[te], y[te], f, ar_noisy) if rig == "hust" else ""
                    writer.writerow([key, seed, fn.__name__, white, ar])
                    stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rig", choices=["hust", "ides", "xjtu"])
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.rig, args.input, args.output)
