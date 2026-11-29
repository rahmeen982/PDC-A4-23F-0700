import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "results" / "metrics.csv"
FIG_DIR = ROOT / "figures"

SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ee7fac"]
INK = "#191919"
INK_MUTED = "#666666"
GRID = "#e4e4e4"
IDEAL = "#8a8a8a"
MARKERS = ["o", "s", "^", "D", "v", "P"]


def load(path=METRICS):
    data = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            data[int(r["n"])].append({k: (float(v) if v != "" else float("nan")) for k, v in r.items()})
    for n in data:
        data[n].sort(key=lambda r: r["p"])
    return dict(sorted(data.items()))


def sci(n):
    from math import log10
    k = log10(n)
    return f"$10^{{{int(round(k))}}}$" if abs(k - round(k)) < 1e-9 else f"{n:,}"


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9, color=INK_MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK_MUTED, labelsize=8)


def p_axis(ax, procs):
    ax.xaxis.set_major_locator(FixedLocator(procs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlim(min(procs) - 0.4, max(procs) * 1.15)      


def draw_lines(ax, data, key, ylabel_fmt=None):
    for i, (n, rows) in enumerate(data.items()):
        xs = [r["p"] for r in rows]
        ys = [r[key] for r in rows]
        c = SERIES_COLOURS[i % len(SERIES_COLOURS)]
        ax.plot(xs, ys, color=c, linewidth=2, marker=MARKERS[i % len(MARKERS)], markersize=7,
                markeredgecolor="white", markeredgewidth=1.2, label=f"n = {sci(n)}")
        ax.annotate(sci(n), (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)          


def plot_time(ax, data, procs):
    draw_lines(ax, data, "T_P")
    ax.set_yscale("log")
    top = max(r["T_P"] for rows in data.values() for r in rows)
    ax.set_ylim(top=top * 6)                               
    p_axis(ax, procs)
    style_axes(ax, "Execution time vs. number of processes", "Processes p (count)", "Parallel time T_P (seconds, log scale)")
    ax.legend(title="Problem size", fontsize=8, title_fontsize=8, frameon=False, ncol=3, loc="upper center")


def plot_speedup(ax, data, procs):
    ax.plot(procs, procs, linestyle="--", color=IDEAL, linewidth=1.5, label="Ideal linear speedup (S = p)")
    draw_lines(ax, data, "speedup")
    p_axis(ax, procs)
    ax.set_ylim(0, max(procs) * 1.05)
    style_axes(ax, "Speedup vs. number of processes", "Processes p (count)", "Speedup S = T_S / T_P (dimensionless)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")


def plot_efficiency(ax, data, procs):
    ax.axhline(0.6, linestyle=":", color=IDEAL, linewidth=1.2, label="E = 0.6 target")
    draw_lines(ax, data, "efficiency")
    p_axis(ax, procs)
    ax.set_ylim(0, 1.15)
    style_axes(ax, "Efficiency vs. number of processes", "Processes p (count)", "Efficiency E = S / p (dimensionless)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")


def plot_overhead(ax, data, procs):
    ax.axhline(0, color="#bdbdbd", linewidth=1)
    draw_lines(ax, data, "overhead")
    p_axis(ax, procs)
    style_axes(ax, "Total overhead vs. number of processes", "Processes p (count)", "Total overhead T_o = p·T_P − T_S (seconds)")
    ax.legend(title="Problem size", fontsize=8, title_fontsize=8, frameon=False)


PLOTS = [
    ("execution_time_vs_p.png", plot_time),
    ("speedup_vs_p.png", plot_speedup),
    ("efficiency_vs_p.png", plot_efficiency),
    ("overhead_vs_p.png", plot_overhead),
]


def main():
    data = load()
    procs = sorted({int(r["p"]) for rows in data.values() for r in rows})
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    for fname, fn in PLOTS:                                   
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        fn(ax, data, procs)
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=150)
        plt.close(fig)
        print(f"  saved figures/{fname}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))         
    for ax, (_, fn) in zip(axes.flat, PLOTS):
        fn(ax, data, procs)
    fig.suptitle("Monte-Carlo π: parallel performance dashboard", fontsize=14, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG_DIR / "dashboard.png", dpi=150)
    plt.close(fig)
    print("  saved figures/dashboard.png")


if __name__ == "__main__":
    main()
