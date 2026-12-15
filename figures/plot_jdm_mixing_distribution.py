"""Rebuild the manuscript figure(s) using the included CSV files and Matplotlib."""

import argparse
import csv
import io
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


MEASUREMENTS = "enumeration_measurements.csv"
OUTPUT = Path(__file__).with_name("jdm_mixing_distribution.pdf")

# Independent checks (total, unique mode, count at the mode).
REFERENCE = {
    7: (1011729992502, 9, 281748828734),
    8: (288079549695808, 10, 75840470747987),
    9: (94493489571320520, 11, 23285790581002887),
    10: (35080613826268925704, 12, 8042243671760761903),
}


def read_csv(filename, results):
    directory = results if results is not None else Path(__file__).resolve().parents[1] / "results"
    return (directory / filename).read_text(encoding="utf-8")


def load_counts(results):
    counts = {}
    rows = csv.DictReader(io.StringIO(read_csv(MEASUREMENTS, results)))
    for row in rows:
        if row["family"] != "jdm_equal_populations" or int(row["k"]) not in REFERENCE:
            continue
        k, t = key = int(row["k"]), int(row["t"])
        count = int(row["count"])
        if int(row["n"]) != 4*k or not 0 <= t <= 2*k:
            raise ValueError(f"Invalid JDM parameters: {key}")
        if row["status"] == "analytic_zero":
            if t != 0 or count != 0:
                raise ValueError(f"Unexpected analytic zero: {key}")
        elif row["status"] != "completed" or count < 0:
            raise ValueError(f"Invalid result: {key}")
        if int(row["burnside_numerator"]) != count * math.factorial(2*k)**2:
            raise ValueError(f"Inconsistent connected count: {key}")
        if key in counts:
            raise ValueError(f"Duplicate measurement: {key}")
        counts[key] = count
    expected = {(k, t) for k in REFERENCE for t in range(2*k + 1)}
    if counts.keys() != expected:
        raise ValueError(f"Missing: {expected - counts.keys()}, extra: {counts.keys() - expected}")
    return counts


def distributions(counts):
    series = {}
    for k, reference in REFERENCE.items():
        ts = range(2*k + 1)
        values = [counts[k, t] for t in ts]
        total, peak = sum(values), max(values)
        modes = [t for t in ts if values[t] == peak]
        if (total, modes, peak) != (reference[0], [reference[1]], reference[2]):
            raise ValueError(f"k={k}: observed {(total, modes, peak)}, expected {reference}")
        if values[0] != 0:
            raise ValueError(f"k={k}: nonzero count without cross edges")

        x = [t / (2*k) for t in ts]
        y = [value / total for value in values]
        mass = math.fsum(y)
        if abs(mass - 1) > 1e-15:
            raise ValueError(f"k={k}: normalized sum {mass}")
        print(f"k={k}: {len(ts)} points, total={total}, mode={modes[0]}, "
              f"peak={peak}, normalized sum={mass}")
        series[k] = x, y
    return series


def plot(series):
    # 85% of the manuscript's 6.5-inch text width.
    fig = Figure(figsize=(5.525, 3.35), facecolor="white")
    ax = fig.add_axes([0.125, 0.165, 0.852, 0.793])
    ax.set(xlim=(0, 1), ylim=(-0.011, 0.30))
    ax.set_xlabel(r"$t/(2k)$", fontsize=12, labelpad=4)
    ax.set_ylabel(r"$N(\mathbf{J}(k,t))/N_k$", fontsize=12, labelpad=6)
    ax.set_xticks([i/10 for i in range(11)],
                  ["$0$"] + [f"$0.{i}$" for i in range(1, 10)] + ["$1$"])
    ax.set_yticks([i/20 for i in range(7)],
                  ["$0$"] + ["$%.2f$" % (i/20) for i in range(1, 7)])
    ax.tick_params(length=3, width=0.65, labelsize=10, pad=3)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.65)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.86", linewidth=0.45)

    # Color, dash pattern, marker, diameter (pt), fill.
    styles = {
        7: ("#15345A", "-", "o", 3.1, "#15345A"),
        8: ("#C75209", (0, (5, 2.3)), "s", 3.5, "white"),
        9: ("#006D63", (0, (4, 1.8, 1, 1.8)), "^", 4.2, "white"),
        10: ("#80468E", (0, (1, 1.65)), "x", 3.9, "none"),
    }
    for k, (x, y) in series.items():
        color, linestyle, marker, size, fill = styles[k]
        # Keep the complete markers at both ends of the closed interval.
        ax.plot(x, y, label=rf"$k={k}$", color=color, linestyle=linestyle,
                linewidth=1.15, marker=marker, markersize=size, markerfacecolor=fill,
                markeredgewidth=0.95, clip_on=False, zorder=3)
    ax.legend(loc="upper left", bbox_to_anchor=(0.03, 0.98),
              facecolor="white", edgecolor="none", framealpha=1,
              fontsize=11, handlelength=2.8, handletextpad=0.8, labelspacing=0.5)
    fig.savefig(OUTPUT, format="pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Local directory containing enumeration_measurements.csv")
    data = distributions(load_counts(parser.parse_args().results))
    with mpl.rc_context({"font.family": "serif", "mathtext.fontset": "cm",
                         "text.usetex": False, "pdf.fonttype": 42, "path.simplify": False}):
        plot(data)
