"""Run one task per fold and seed. On resume, skip only completed runs."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse


def job(args):
    f, s, base, what = args
    import experiment as e

    p = base / f"f{f}_s{s}"
    p.mkdir(exist_ok=True, parents=True)
    if what in ("all", "teacher"):
        e.teacher(p, f, s)
    if what != "teacher":
        import trials as t

        if what in ("all", "static"):
            t.static(p, f, s)
        if what in ("all", "stage"):
            t.stage(p, f, s)
    return (f, s, what)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=4)
    a.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "rerun"
    )
    a.add_argument(
        "--task", choices=["all", "teacher", "static", "stage"], default="all"
    )
    a.add_argument("--skip-first", action="store_true")
    a.add_argument("--pairs", nargs="*", type=int, default=list(range(12)))
    opts = a.parse_args()
    jobs = [
        (i % 4, 2026 + i // 4, opts.out.resolve(), opts.task)
        for i in opts.pairs
        if not (opts.skip_first and i == 0)
    ]
    assert all(0 <= i < 12 for i in opts.pairs)
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        futures = [pool.submit(job, j) for j in jobs]
        for r in as_completed(futures):
            print("completed", r.result(), flush=True)
