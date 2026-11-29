import argparse
import csv
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

WORKLOAD_SERIAL = "montecarlo_pi_serial"
WORKLOAD_PARALLEL = "montecarlo_pi_parallel"

CHUNK = 1 << 16          
BASE_SEED = 20251128     

def count_inside(n_samples, seed_seq):
    rng = np.random.default_rng(seed_seq)
    x = np.empty(CHUNK)
    y = np.empty(CHUNK)
    inside, left = 0, n_samples
    while left > 0:
        c = min(CHUNK, left)
        xs, ys = x[:c], y[:c]
        rng.random(out=xs)
        rng.random(out=ys)
        np.multiply(xs, xs, out=xs)
        np.multiply(ys, ys, out=ys)
        np.add(xs, ys, out=xs)
        inside += int(np.count_nonzero(xs <= 1.0))
        left -= c
    return inside


def _worker(args):
    n_samples, seed_seq = args
    return count_inside(n_samples, seed_seq)


def pi_serial(n):
    seed = np.random.SeedSequence(BASE_SEED)
    return 4.0 * count_inside(n, seed) / n


def make_pool(p):
    t0 = time.perf_counter()
    pool = mp.get_context("spawn").Pool(processes=p)
    seeds = np.random.SeedSequence(0).spawn(p)
    pool.map(_worker, [(1000, s) for s in seeds], chunksize=1)   
    return pool, time.perf_counter() - t0


def pi_parallel(pool, n, p):
    base, extra = divmod(n, p)
    sizes = [base + (1 if i < extra else 0) for i in range(p)]
    seeds = np.random.SeedSequence(BASE_SEED).spawn(p)
    counts = pool.map(_worker, list(zip(sizes, seeds)), chunksize=1)   
    return 4.0 * sum(counts) / n                                       


def timed(fn, *args):
    t0 = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - t0, result


def run_benchmarks(sizes, procs, repeats, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    total = len(sizes) * repeats * (1 + len(procs))
    done = 0
    pi_serial(100_000)                       

    print("  Starting worker pools (one-time cost, not included in the timings):")
    pools = {}
    for p in procs:
        pools[p], startup = make_pool(p)
        print(f"    p = {p}: pool start-up took {startup:.2f} s")

    try:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["workload", "n", "p", "run", "time_sec"])
            for n in sizes:
                for run in range(1, repeats + 1):
                    t, est = timed(pi_serial, n)
                    w.writerow([WORKLOAD_SERIAL, n, 1, run, f"{t:.6f}"])
                    done += 1
                    for p in procs:
                        t, est = timed(pi_parallel, pools[p], n, p)
                        w.writerow([WORKLOAD_PARALLEL, n, p, run, f"{t:.6f}"])
                        done += 1
                    f.flush()
                print(f"  n = {n:>11,d} done ({done}/{total} runs)   last pi estimate = {est:.6f}")
    finally:
        for pool in pools.values():          
            pool.close()
            pool.join()


def machine_info():
    cores = mp.cpu_count()
    return f"{platform.platform()} | {platform.processor() or platform.machine()} | {cores} logical CPUs | Python {sys.version.split()[0]}"


def main():
    ap = argparse.ArgumentParser(description="Parallel Performance Analyzer (Monte-Carlo pi)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    sizes = [10**4, 10**5] if args.quick else [10**6, 10**7, 10**8]
    procs = [1, 2, 4, 8]
    repeats = 2 if args.quick else args.repeats

    print("Machine:", machine_info())
    print(f"Workload: Monte-Carlo pi | sizes={sizes} | p={procs} | repeats={repeats}")
    print("[1/3] Benchmarking ...")
    run_benchmarks(sizes, procs, repeats, RESULTS / "raw_timings.csv")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import metrics
    import plot

    print("\n[2/3] Computing metrics ...")
    metrics.main()
    print("\n[3/3] Generating figures ...")
    plot.main()
    print("\nDone. See results/ and figures/.")


if __name__ == "__main__":
    main()
