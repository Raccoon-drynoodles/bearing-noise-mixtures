"""Additional CWRU matched trials. Shared data, seed and gate training routines."""

# Set thread limits before loading the numerical libraries.
# ruff: noqa: E402
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
import math
import hashlib
import csv
import time
import json
import platform
from pathlib import Path
import numpy as np
import scipy
import torch
from models import build_model, ANMHead
from training import fit_v2, ar_noisy as ar_noisy
from training import noisy

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
BASE = Path(__file__).resolve().parent
STAGES = (1, 8, 16)
FAMILIES = ("white", "ar06", "mixed")
SEEDS = (2026, 2027, 2028)


def gen(s):
    return torch.Generator().manual_seed(int(s))


def sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def modelhash(m):
    return hashlib.sha256(
        b"".join(
            t.detach().contiguous().numpy().tobytes() for t in m.state_dict().values()
        )
    ).hexdigest()


def dump(p, r):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(r, indent=1, allow_nan=False), encoding="utf8")
    temp.replace(p)


def load():
    with np.load(BASE / "raw56.npz") as z:
        x = torch.from_numpy(z["x"])
        ids = z["ids"]
    with (BASE / "records.csv").open(encoding="utf-8-sig") as fh:
        rows = {int(r["record"]): r for r in csv.DictReader(fh)}

    def column(k):
        return torch.tensor([int(rows[r][k]) for r in ids])

    y, hp, d, clock = map(column, ("fault", "hp", "mil", "clock"))
    a = torch.zeros_like(clock)
    for i, v in enumerate((3, 6, 12), 1):
        a[clock == v] = i
    assert (
        len(rows) == 56
        and x.shape == (6582, 1024)
        and torch.bincount(hp).tolist() == [1600, 1660, 1659, 1663]
    )
    assert torch.isfinite(x).all() and np.unique(ids).size == 56
    return x, y, hp, d.float() / 1000, a, ids


x, y, hp, d, a, ids = load()


def indices(f, small):
    def pick(b, n):
        return np.concatenate(
            [
                ix[np.linspace(0, len(ix) - 1, n, dtype=int)]
                for r in np.unique(ids[b])
                for ix in [np.flatnonzero(ids == r)]
            ]
        )

    if small:
        tr, te = pick(hp != f, 8), pick(hp == f, 16)
    else:
        order = np.lexsort((np.arange(len(ids)), ids, hp.numpy()))
        tr, te = [order[b[order].numpy()] for b in (hp != f, hp == f)]
    assert not (set(ids[tr]) & set(ids[te])) and len(set(ids[te])) == 14
    assert (len(tr), len(te)) == (
        (336, 224) if small else (len(ids) - int((hp == f).sum()), int((hp == f).sum()))
    )
    return torch.from_numpy(tr), torch.from_numpy(te)


def make_meta(f, s, tr, te, net):
    return dict(
        fold=f,
        seed=s,
        ntrain=len(tr),
        ntest=len(te),
        initial=modelhash(net),
        tr=sha(tr),
        te=sha(te),
        torch=torch.__version__,
        python=platform.python_version(),
        scipy=scipy.__version__,
        numpy=np.__version__,
        threads=torch.get_num_threads(),
    )


def fit(net, tr, s, noise, gate, cb):
    fit_v2(
        net,
        x[tr],
        y[tr],
        d[tr],
        a[tr],
        torch.zeros(len(tr), 1),
        s,
        epochs=16,
        noise_fn=noise,
        anm=gate,
        epoch_callback=cb,
    )


def teacher(out, f, s):
    out.mkdir(exist_ok=True, parents=True)
    if (out / "teacher.json").exists():
        return
    tr, te = indices(f, False)
    torch.manual_seed(s)
    net = build_model("A", s)
    gate = ANMHead()
    info = make_meta(f, s, tr, te, net)
    trace = []
    start = time.time()

    def cb(epoch, model, h, loss):
        al = h._alpha_samples[-len(tr) :]
        assert math.isfinite(loss) and torch.isfinite(al).all()
        trace.append(
            dict(
                epoch=epoch,
                last_batch_loss=loss,
                mean=al.mean(0).tolist(),
                sd=al.std(0).tolist(),
            )
        )
        if epoch in STAGES:
            torch.save(h.state_dict(), out / f"gate{epoch}.pt")
        print(f, s, "gate", epoch, round(time.time() - start, 2), flush=True)

    fit(net, tr, s, noisy, gate, cb)
    torch.save(net.state_dict(), out / "teacher.pt")
    dump(out / "teacher.json", dict(**info, trace=trace, seconds=time.time() - start))
