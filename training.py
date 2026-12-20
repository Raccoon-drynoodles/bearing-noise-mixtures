"""Matched CWRU objectives and noise generators."""

import torch
from torch.nn import functional as F


def noisy(x, snr, generator):
    variance = x.square().mean(-1, keepdim=True) * (10.0 ** (-snr / 10.0))
    return x + torch.randn(x.shape, generator=generator) * variance.sqrt()


def ar_noisy(x, snr, gen, rho=0.8):
    from scipy.signal import lfilter
    import math as _m

    var = x.square().mean(-1, keepdim=True) * (10.0 ** (-snr / 10.0))
    eps = torch.randn(x.shape[0], x.shape[1] + 64, generator=gen).numpy()
    z = lfilter([_m.sqrt(1 - rho * rho)], [1.0, -rho], eps, axis=-1)[:, 64:]
    z = torch.from_numpy(z).to(x.dtype)
    z = z / z.square().mean(-1, keepdim=True).sqrt().clamp(min=1e-8)
    return x + z * var.sqrt()


def fit_v2(
    net,
    x,
    y,
    d,
    a,
    c,
    seed,
    epochs=16,
    snr_choices=(-10, -6, 6),
    noise_fn=None,
    anm=None,
    epoch_callback=None,
    tasks=("cls", "size", "pos"),
):
    fr_hz = None
    assert noise_fn is not None
    gen = torch.Generator().manual_seed(seed + 1000)
    order = torch.Generator().manual_seed(seed + 50)
    trainable = [p for p in net.parameters() if p.requires_grad]
    if anm is not None:
        trainable = trainable + [p for p in anm.parameters()]

    opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-4)
    n = x.shape[0]
    if "pos" in tasks and net.base.with_position:
        cnt = torch.bincount(a[a > 0], minlength=4).float()[1:]
        pw = 1.0 / (cnt + 1e-6)
        pw = pw / pw.mean()

    for epoch_idx in range(epochs):
        perm = torch.randperm(n, generator=order)
        for i in range(0, n, 128):
            sel = perm[i : i + 128]
            snr = snr_choices[
                torch.randint(len(snr_choices), (1,), generator=gen).item()
            ]
            if anm is not None:
                probe = noise_fn(x[sel], snr, gen)
                alpha = anm(probe)
                ls = []
                for eta_fn in (
                    noise_fn,
                    lambda xb, s, g: ar_noisy(xb, s, g, 0.3),
                    lambda xb, s, g: ar_noisy(xb, s, g, 0.6),
                ):
                    xb = eta_fn(x[sel], snr, gen)
                    kw2 = dict(fr_hz=fr_hz[sel]) if fr_hz is not None else {}
                    binary, scores, d_hat, size_logits, angle = net(
                        xb, condition=c[sel], **kw2
                    )
                    lw_ = F.cross_entropy(scores, y[sel], reduction="none")
                    ls.append(lw_)
                loss = (alpha * torch.stack(ls, 1)).sum(1).mean()
                anm._alpha_samples = torch.cat(
                    [getattr(anm, "_alpha_samples", alpha[:0]), alpha.detach()]
                )
                if "size" in tasks and net.base.with_size:
                    e = (d_hat - d[sel]) / 0.021
                    loss = loss + 2 * F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.2)
                if "pos" in tasks and net.base.with_position:
                    mask = a[sel] > 0
                    if mask.any():
                        w_ = pw[(a[sel][mask] - 1).clamp(min=0)]
                        aidx = (a[sel][mask] - 1).clamp(min=0)
                        loss = (
                            loss
                            + 2
                            * (
                                F.cross_entropy(angle[mask], aidx, reduction="none")
                                * w_
                            ).sum()
                            / w_.sum()
                        )
            else:
                xb = noise_fn(x[sel], snr, gen)
            if anm is None:
                kw = dict(fr_hz=fr_hz[sel]) if fr_hz is not None else {}
                binary, scores, d_hat, size_logits, angle = net(
                    xb, condition=c[sel], **kw
                )

                ce = F.cross_entropy
                loss = sum(ce(b, (y[sel] == k).long()) for k, b in enumerate(binary))
                loss = loss + ce(scores, y[sel])
                if "size" in tasks and net.base.with_size:
                    e = (d_hat - d[sel]) / 0.021
                    loss = loss + 2 * F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.2)
                    mask = y[sel] > 0
                    if mask.any():
                        loss = loss + F.cross_entropy(
                            size_logits[mask], (d[sel][mask] / 0.007).round().long() - 1
                        )
                if "pos" in tasks and net.base.with_position:
                    mask = a[sel] > 0
                    if mask.any():
                        w = pw[(a[sel][mask] - 1).clamp(min=0)]

                        aidx = (a[sel][mask] - 1).clamp(min=0)
                        loss = (
                            loss
                            + 2
                            * (
                                F.cross_entropy(angle[mask], aidx, reduction="none") * w
                            ).sum()
                            / w.sum()
                        )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        if epoch_callback is not None:
            epoch_callback(epoch_idx + 1, net, anm, float(loss.detach()))

    return net
