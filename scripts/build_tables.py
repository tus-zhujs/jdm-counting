#!/usr/bin/env python3
"""Export and verify Appendix D counts from the published measurements.

No enumeration or network access is performed. Integer Burnside averages,
complete table domains, partition sums, and reference matches are checked.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = {
    "regular": ("degree", "n"),
    "bounded_degree": ("max_degree", "n"),
    "jdm_equal_populations": ("k", "t"),
    "jdm_independent_degree_two": ("degree", "k"),
    "typed_cubic": ("m", "j"),
    "typed_cubic_totals": ("m",),
    "proper_edge_colored": ("q", "n", "full"),
}


def record_key(row):
    family = row["family"]
    return (family, *(int(row[k]) for k in KEYS[family]))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def records(results):
    index = {}
    checked = 0
    for row in read_csv(results / "enumeration_measurements.csv"):
        key = record_key(row)
        if key in index:
            raise ValueError(f"Duplicate measurement: {key}")
        count = int(row["count"])
        if count < 0 or row["status"] not in ("completed", "analytic_zero"):
            raise ValueError(f"Invalid count or status: {key}")
        if row["status"] == "analytic_zero" and (count != 0 or not row["proof"]):
            raise ValueError(f"Invalid analytic zero: {key}")
        numerator, order = row["burnside_numerator"], row["group_order"]
        if numerator and order:
            if int(numerator) != count * int(order):
                raise ValueError(f"Nonintegral Burnside average: {key}")
            checked += 1
        index[key] = count
    print(f"Checked {checked} stored integer Burnside identities.")
    reference_rows = read_csv(results / "reference_comparisons.csv")
    for row in reference_rows:
        key = record_key(row)
        if index.get(key) != int(row["reference_count"]) or index.get(key) != int(row["computed_count"]):
            raise ValueError(f"Reference count mismatch: {key}, {row['reference']}")
    print(f"Checked {len(reference_rows)} archived reference comparisons.")
    return index


def tables(index):
    domains = {
        "regular": [(d, n) for d, end in ((3, 82), (4, 51), (5, 40), (6, 35), (7, 30))
                    for n in range(d + 1, end + 1) if d*n % 2 == 0],
        "bounded_degree": [(d, n) for d, end in ((3, 69), (4, 44), (5, 35), (6, 30))
                           for n in range(1, end + 1)],
        "jdm_equal_populations": [(k, t) for k in range(1, 11) for t in range(2*k + 1)],
        "jdm_independent_degree_two": [(d, k) for d, end in ((3, 17), (4, 9)) for k in range(1, end + 1)],
        "typed_cubic": [(m, j) for m in (4, 6, 8, 10) for j in range(0, 3*m + 1, 2)],
        "typed_cubic_totals": [(m,) for m in (4, 6, 8, 10)],
        "proper_edge_colored": [(3, n, full) for full, orders in ((0, range(1, 64)), (1, range(2, 87, 2))) for n in orders],
    }
    expected = {(family, *p) for family, domain in domains.items() for p in domain}
    if index.keys() != expected:
        raise ValueError(f"Missing={expected - index.keys()}, extra={index.keys() - expected}")
    output = {family + ".csv": (KEYS[family] + ("count",),
                                [(*p, index[family, *p]) for p in domain])
              for family, domain in domains.items()}
    for m in (4, 6, 8, 10):
        if sum(index["typed_cubic", m, j] for j in range(0, 3*m + 1, 2)) != index["typed_cubic_totals", m]:
            raise ValueError(f"Typed partition sum differs at m={m}")
    totals = [(k, sum(index["jdm_equal_populations", k, t] for t in range(2*k + 1))) for k in range(1, 11)]
    output["jdm_equal_population_totals.csv"] = (("k", "count"), totals)
    print(f"Verified {len(expected)} count cells and all four typed partition sums.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--check", action="store_true", help="compare against existing exports without writing")
    args = parser.parse_args()
    output = tables(records(args.results))
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=True)
    for filename, (header, rows) in output.items():
        path = args.output / filename
        if args.check:
            with path.open(newline="", encoding="utf-8") as handle:
                observed = list(csv.reader(handle))
            if observed != [list(header)] + [[str(x) for x in row] for row in rows]:
                raise ValueError(f"Export differs: {path}")
        else:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(header)
                writer.writerows(rows)
    print("Tables verified." if args.check else "Tables written.")


if __name__ == "__main__":
    main()
