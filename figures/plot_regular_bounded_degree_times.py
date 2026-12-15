"""Rebuild the manuscript figure(s) using the included CSV files and Matplotlib."""

import argparse
import csv
import io
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullLocator


MEASUREMENTS = "enumeration_measurements.csv"

# Expected orders and rounded endpoint times for validation only.
CHECKS = {
    "regular3": (range(12, 83, 2), "3159.405"),
    "regular4": (range(12, 51), "2119.403"),
    "regular5": (range(12, 41, 2), "2055.519"),
    "regular6": (range(12, 36), "2848.264"),
    "regular7": (range(12, 31, 2), "1473.685"),
    "batched4": (range(51, 52), "16651.651"),
    "bounded3": (range(12, 70), "5272.554"),
    "bounded4": (range(12, 45), "6196.497"),
    "bounded5": (range(12, 36), "8743.900"),
    "bounded6": (range(12, 31), "12005.440"),
}


def read_csv(filename, results):
    directory = results if results is not None else Path(__file__).resolve().parents[1] / "results"
    return (directory / filename).read_text(encoding="utf-8")


def load_times(results):
    records = {key: {} for key in CHECKS}
    rows = csv.DictReader(io.StringIO(read_csv(MEASUREMENTS, results)))
    for row in rows:
        graph_family = row["family"]
        if graph_family not in ("regular", "bounded_degree") or row["status"] != "completed":
            continue
        n = int(row["n"])
        if n < 12:
            continue
        if row["implementation"] != "compact" or row["evaluation"] != "forward":
            raise ValueError(f"Unexpected evaluation method: {graph_family}, n={n}")
        if row["coefficient_mode"] != "False":
            raise ValueError(f"Expected a scalar count: {graph_family}, n={n}")
        if graph_family == "regular":
            family = "regular" + row["degree"]
            if row["batch_size"] == "256" and family == "regular4" and n == 51:
                family = "batched4"
            elif row["batch_size"] != "all":
                raise ValueError(f"Unexpected batch size: {family}, n={n}")
            if row["cycle_type_filter"] != "strong":
                raise ValueError(f"Unexpected filter: {family}, n={n}")
        else:
            family = "bounded" + row["max_degree"]
            if row["batch_size"] != "all" or row["cycle_type_filter"] != "refined":
                raise ValueError(f"Unexpected configuration: {family}, n={n}")
        if family not in records:
            raise ValueError(f"Unexpected graph family: {family}")
        count = int(row["count"])
        seconds = float(row["query_wall_s"])
        if count < 0 or not math.isfinite(seconds) or seconds <= 0 or n in records[family]:
            raise ValueError(f"Invalid or duplicate measurement: {family}, n={n}")
        records[family][n] = count, seconds

    series = {}
    for key, (orders, endpoint) in CHECKS.items():
        runs = records[key]
        ns = sorted(runs)
        if ns != list(orders):
            raise ValueError(f"{key}: observed n={ns}, expected {orders}")
        times = [runs[n][1] for n in ns]
        if f"{times[-1]:.3f}" != endpoint:
            raise ValueError(f"{key}: observed {times[-1]} s, expected {endpoint} s")
        print(f"{key}: {len(ns)} points, n={ns[0]}..{ns[-1]}, last={times[-1]:.3f} s")
        series[key] = ns, times
    sizes = tuple(sum(len(x) for k, (x, _) in series.items() if k.startswith(prefix))
                  for prefix in ("regular", "batched", "bounded"))
    if sizes != (124, 1, 134):
        raise ValueError(f"Unexpected series totals: {sizes}")
    return series


# Match the first four styles in the companion Section 8.2 figure.
STYLES = {
    3: ("#15345A", "-", "o", 3.1, "#15345A"),
    4: ("#C75209", (0, (5, 2.3)), "s", 3.5, "white"),
    5: ("#006D63", (0, (4, 1.8, 1, 1.8)), "^", 4.2, "white"),
    6: ("#80468E", (0, (1, 1.65)), "x", 3.9, "none"),
    7: ("#71501B", (0, (7, 2, 2, 2, 2, 2)), "D", 3.8, "none"),
}


def plot(series):
    font = Path(mpl.get_data_path()) / "fonts/ttf/cmr10.ttf"
    roman = FontProperties(fname=font, size=11)
    figures = (
        ("regular_graph_times.pdf", "regular", "d", range(3, 8), 85),
        ("bounded_degree_graph_times.pdf", "bounded", r"\Delta", range(3, 7), 72),
    )
    for filename, prefix, symbol, degrees, xmax in figures:
        # Same physical size as Section 8.2 at 85% of the 6.5-inch text width.
        fig = Figure(figsize=(5.525, 3.35), facecolor="white")
        ax = fig.add_axes([0.138, 0.165, 0.839, 0.79])
        ax.set_yscale("log", base=10)
        ax.set(xlim=(10, xmax), ylim=(1e-3, 1e5))
        ax.set_xlabel(r"Number of vertices, $n$", fontproperties=roman, fontsize=12, labelpad=3)
        ax.set_ylabel("Time (s)", fontproperties=roman, fontsize=12, labelpad=5)
        ticks = range(10, xmax + 1, 10)
        ax.set_xticks(ticks, ["$%d$" % n for n in ticks])
        ax.set_yticks([10**p for p in range(-3, 6)], ["$10^{%d}$" % p for p in range(-3, 6)])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=3, width=0.65, labelsize=10, pad=3)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.65)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.86", linewidth=0.45)

        for degree in degrees:
            color, linestyle, marker, size, fill = STYLES[degree]
            ax.plot(*series[f"{prefix}{degree}"], label=f"${symbol}={degree}$",
                    color=color, linestyle=linestyle, linewidth=1.15, marker=marker,
                    markersize=size, markerfacecolor=fill, markeredgewidth=0.95)
        if prefix == "regular":
            ax.plot(*series["batched4"], label=r"Batched ($d=4$)", linestyle="none",
                    marker="*", markersize=10, markerfacecolor=STYLES[4][0],
                    markeredgecolor="#302216", markeredgewidth=0.75)
        ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.035), ncols=2,
                  facecolor="white", edgecolor="none", framealpha=1, prop=roman,
                  handlelength=2.5, handletextpad=0.65, labelspacing=0.4, columnspacing=1.3)
        fig.savefig(Path(__file__).with_name(filename), format="pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Local directory containing enumeration_measurements.csv")
    data = load_times(parser.parse_args().results)
    with mpl.rc_context({"font.family": "serif", "mathtext.fontset": "cm",
                         "text.usetex": False, "pdf.fonttype": 42, "path.simplify": False}):
        plot(data)
