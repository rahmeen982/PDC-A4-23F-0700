import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_timings.csv"
OUT = ROOT / "results" / "metrics.csv"

SERIAL = "montecarlo_pi_serial"
PARALLEL = "montecarlo_pi_parallel"
TARGET_E = 0.6


def speedup(t_s, t_p):
    return t_s / t_p


def efficiency(s, p):
    return s / p


def cost(p, t_p):
    return p * t_p


def total_overhead(p, t_p, t_s):
    return p * t_p - t_s


def serial_fraction(s, p):
    if p == 1:
        return float("nan")
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


def load_medians(path=RAW):
    groups = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            groups[(row["workload"], int(row["n"]), int(row["p"]))].append(float(row["time_sec"]))
    return {k: statistics.median(v) for k, v in groups.items()}


def compute_metrics(medians):
    rows = []
    sizes = sorted({n for (wl, n, p) in medians if wl == PARALLEL})
    for n in sizes:
        t_s = medians[(SERIAL, n, 1)]
        for p in sorted(p for (wl, nn, p) in medians if wl == PARALLEL and nn == n):
            t_p = medians[(PARALLEL, n, p)]
            s = speedup(t_s, t_p)
            rows.append({
                "n": n, "p": p, "T_S": t_s, "T_P": t_p,
                "speedup": s,
                "efficiency": efficiency(s, p),
                "cost": cost(p, t_p),
                "overhead": total_overhead(p, t_p, t_s),
                "serial_fraction": serial_fraction(s, p),
            })
    return rows


def write_csv(rows, path=OUT):
    cols = ["n", "p", "T_S", "T_P", "speedup", "efficiency", "cost", "overhead", "serial_fraction"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r[c] != r[c] else r[c]) for c in cols})  


def print_table(rows):
    hdr = f"{'n':>12} {'p':>2} {'T_S(s)':>9} {'T_P(s)':>9} {'Speedup':>8} {'Effic.':>7} {'Cost(s)':>9} {'T_o(s)':>9} {'f':>7}"
    print(hdr)
    print("-" * len(hdr))
    last_n = None
    for r in rows:
        if last_n is not None and r["n"] != last_n:
            print()
        last_n = r["n"]
        f = "   n/a" if r["serial_fraction"] != r["serial_fraction"] else f"{r['serial_fraction']:7.3f}"
        print(f"{r['n']:>12,d} {r['p']:>2d} {r['T_S']:9.4f} {r['T_P']:9.4f} {r['speedup']:8.2f} "
              f"{r['efficiency']:7.2f} {r['cost']:9.4f} {r['overhead']:9.4f} {f:>7}")


def _linfit(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def isoefficiency(rows, target=TARGET_E):
    ns = sorted({r["n"] for r in rows})
    c = sum(r["T_S"] * r["n"] for r in rows if r["p"] == rows[0]["p"]) / sum(
        r["n"] ** 2 for r in rows if r["p"] == rows[0]["p"])          
    out = []
    for p in sorted({r["p"] for r in rows}):
        pts = [(r["n"], r["overhead"]) for r in rows if r["p"] == p]
        a, b = _linfit([x for x, _ in pts], [y for _, y in pts])
        a = max(a, 0.0)
        denom = (1.0 / target - 1.0) * c - b
        n_req = (a / denom) if denom > 0 else float("inf")
        out.append((p, a, b, n_req))
    return c, out


def print_isoefficiency(rows):
    c, est = isoefficiency(rows)
    print(f"\nBonus - problem size needed to keep E >= {TARGET_E} (model: T_S = {c:.3e}*n, T_o = a + b*n)")
    print(f"{'p':>3} {'a (s)':>10} {'b (s/sample)':>14}   n needed for E >= {TARGET_E}")
    for p, a, b, n_req in est:
        need = "not reachable (overhead grows as fast as work)" if n_req == float("inf") else f"~{n_req:,.0f} samples"
        print(f"{p:>3} {a:10.4f} {b:14.3e}   {need}")
    finite = [(p, n) for p, _, _, n in est if n != float("inf") and p > 1]
    if len(finite) >= 2:
        print("As p doubles, required n grows: " + ", ".join(f"p={p}: {n:,.0f}" for p, n in finite))


def main():
    rows = compute_metrics(load_medians())
    write_csv(rows)
    print_table(rows)
    print_isoefficiency(rows)
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
