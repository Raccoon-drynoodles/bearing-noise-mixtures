"""Rebuild the 2 x 2 x 2 HUST preprocessing comparison from raw records."""
import argparse
import os
import json
import re
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
import numpy as np
from scipy.signal import resample_poly

CONFIGS = list(product("XY", (12000, 25600), ("window", "record")))


def key_of(config):
    return "_".join(map(str, config))


def prepare(archive, folder):
    folder.mkdir(exist_ok=True, parents=True)
    signals = {cfg: [] for cfg in CONFIGS}
    names, groups, classes = [], [], []
    with ZipFile(archive) as store:
        for entry in sorted(store.infolist(), key=lambda item: item.filename):
            path = PurePosixPath(entry.filename)
            match = re.fullmatch(r"(0\.5X_)?([HIOB])_(20|30|40|60|70|80)Hz\.xls", path.name, re.I)
            if not match or "Raw_data" not in path.parts:
                continue
            half, tag, speed = match.groups()
            if half and tag == "H":
                continue
            with store.open(entry) as f:
                for line in f:
                    if line.strip() == b"Data":
                        break
                xy = np.loadtxt(f, usecols=(1, 2))
            assert xy.shape == (262144, 2) and np.isfinite(xy).all()
            names.append(path.name)
            groups.extend([int(speed)] * 120)
            classes.extend(["HIOB".index(tag)] * 120)
            for j, axis in enumerate("XY"):
                for hz in (12000, 25600):
                    v = xy[:, j]
                    if hz == 12000:
                        v = resample_poly(v, 15, 32)
                    blocks = v.reshape(-1, 1024)
                    ix = np.linspace(0, len(blocks)-1, 120, dtype=int)
                    for norm in ("record", "window"):
                        dim = None if norm == "record" else 1
                        z = (blocks - blocks.mean(axis=dim, keepdims=True)) / np.maximum(
                            blocks.std(axis=dim, keepdims=True), 1e-6)
                        signals[(axis, hz, norm)].append(z[ix].astype("float32"))
    assert len(set(names)) == len(names) == 42
    for speed in (20, 30, 40, 60, 70, 80):
        assert np.bincount(np.array(classes)[np.array(groups) == speed]).tolist() == [120, 240, 240, 240]
    for cfg in CONFIGS:
        x = np.concatenate(signals[cfg])
        assert x.shape == (5040, 1024)
        np.savez(folder / (key_of(cfg) + ".npz"), x=x, y=classes, group=groups, files=names)
    print("Prepared 42 records in each of eight configurations.", flush=True)


def train(job):
    root, config, seed = job
    dest = root / (key_of(config) + f"_{seed}.json")
    if dest.exists():
        return dest.name
    import torch
    from models import build_model
    from training import fit_v2, noisy, ar_noisy
    torch.set_num_threads(1)
    with np.load(root / (key_of(config) + ".npz"), allow_pickle=False) as z:
        x, y, speed = torch.from_numpy(z["x"]), torch.from_numpy(z["y"]).long(), z["group"]
    tr = np.isin(speed, [20, 30, 40])
    n = int(tr.sum())
    assert n == 2520
    rows = []
    for arm in ("white", "mixed"):
        torch.manual_seed(seed)
        net = build_model("A", seed)
        init = hashlib.sha256(b"".join(t.detach().numpy().tobytes()
                              for t in net.state_dict().values())).hexdigest()
        rng = torch.Generator().manual_seed(seed + 31000)
        snrs = []

        def perturb(b, s, unused):
            snrs.append(s)
            code = torch.randint(4, (len(b), 1), generator=rng)
            w = noisy(b, s, rng)
            a = ar_noisy(b, s, rng, 0.3)
            b6 = ar_noisy(b, s, rng, 0.6)
            return w if arm == "white" else torch.where(code < 2, w, torch.where(code == 2, a, b6))

        fit_v2(net, x[tr], y[tr], torch.zeros(n), torch.zeros(n, dtype=torch.long),
               torch.zeros(n, 1), seed, tasks=("cls",), noise_fn=perturb)
        assert len(snrs) == 320
        if arm == "white":
            match = (init, snrs)
        else:
            assert match == (init, snrs)
        net.eval()
        with torch.inference_mode():
            for idx, hz in enumerate((60, 70, 80)):
                sel = speed == hz
                xx, yy = x[sel], y[sel]
                assert len(yy) == 840 and not (tr & sel).any()
                for test, fn in (("w", noisy), ("ar", ar_noisy)):
                    for snr, rep in product((-10, -6, -2, 6), range(3)):
                        g = torch.Generator().manual_seed(91000 + 1000 * idx + 100 * rep + snr)
                        u = fn(xx, snr, g)
                        scores = torch.cat([net(b)[1] for b in u.split(128)])
                        assert torch.isfinite(scores).all()
                        cm = torch.bincount(4 * yy + scores.argmax(1), minlength=16).reshape(4, 4)
                        rows.append(dict(arm=arm, hz=hz, test=test, snr=snr, rep=rep, cm=cm.tolist()))
        print(config, seed, arm, flush=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(config=config, seed=seed, initial=init, rows=rows)), encoding="utf8")
    tmp.replace(dest)
    return dest.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    if not args.prepared:
        prepare(args.archive, args.out)
    jobs = [(args.out, cfg, seed) for seed in (2026, 2027, 2028) for cfg in CONFIGS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(train, jobs):
            print("Completed", name, flush=True)
