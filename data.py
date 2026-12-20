"""CWRU subset indexed by official recording ID. Windows never cross records."""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly


def recording_index():
    # Columns: fault (normal/inner/outer/ball), diameter in mil, official
    # clock position, four file IDs in motor-load order (0, 1, 2, 3 HP).
    groups = [
        (0, 0, 0, [97, 98, 99, 100]),
        (1, 7, 0, [105, 106, 107, 108]),
        (1, 14, 0, [169, 170, 171, 172]),
        (1, 21, 0, [209, 210, 211, 212]),
        (3, 7, 0, [118, 119, 120, 121]),
        (3, 14, 0, [185, 186, 187, 188]),
        (3, 21, 0, [222, 223, 224, 225]),
        (2, 7, 3, [144, 145, 146, 147]),
        (2, 7, 6, [130, 131, 132, 133]),
        (2, 7, 12, [156, 158, 159, 160]),
        (2, 14, 6, [197, 198, 199, 200]),
        (2, 21, 3, [246, 247, 248, 249]),
        (2, 21, 6, [234, 235, 236, 237]),
        (2, 21, 12, [258, 259, 260, 261]),
    ]
    return {
        rid: (fault, mil, clock, hp)
        for fault, mil, clock, ids in groups
        for hp, rid in enumerate(ids)
    }


def read_records(root):
    index = recording_index()
    files = {}
    for path in Path(root).rglob("*"):
        match = re.fullmatch(r"(\d+)\.mat(?:\s+\d{2}\.\d{2}\.\d{2})*", path.name, re.I)
        if match is None or not path.is_file():
            continue
        rid = int(match[1])
        if rid in index:
            if rid in files:
                raise ValueError(f"Duplicate record {rid}: {files[rid]} and {path}")
            files[rid] = path
    if files.keys() != index.keys():
        raise ValueError(
            f"Missing CWRU record IDs: {sorted(index.keys() - files.keys())}"
        )
    records, windows, record_ids = [], [], []
    for rid, path in sorted(files.items()):
        fault, mil, clock, hp = index[rid]
        key = f"X{rid:03d}_DE_time"
        wave = loadmat(path, appendmat=False, variable_names=[key])[key].squeeze()
        if wave.ndim != 1 or len(wave) < 1024 or not np.isfinite(wave).all():
            raise ValueError(f"Invalid signal for {rid}")
        source_points = len(wave)
        if fault == 0:
            wave = resample_poly(wave, 1, 4, window=("kaiser", 5.0), padtype="constant")
        n = len(wave) // 1024
        blocks = wave[: n * 1024].reshape(n, 1024)
        # Local normalization also works on an isolated test window.
        blocks = (blocks - blocks.mean(axis=1, keepdims=True)) / blocks.std(
            axis=1, keepdims=True
        ).clip(min=1e-6)
        windows.append(blocks.astype("float32"))
        record_ids.extend([rid] * n)
        records.append(
            dict(
                record=rid,
                path=path.relative_to(root).as_posix(),
                variable=key,
                hp=hp,
                fault=fault,
                mil=mil,
                clock=clock,
                source_hz=48000 if fault == 0 else 12000,
                source_points=source_points,
                points_12khz=len(wave),
                windows=n,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    return np.concatenate(windows), np.array(record_ids), records


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
