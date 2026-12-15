#!/usr/bin/env python3
"""Run one exact counting query with the kernels used in the paper."""
import argparse
import json
from math import factorial, prod
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ugcount.common import JDM
from ugcount.incidence import FiniteModel, capacity_model, proper_model
from ugcount.positive_incidence import evaluate_incidence
from ugcount.positive_jdm import evaluate_jdm
from ugcount.positive_memory import evaluate as evaluate_regular
from jdm_families import mixed


def batch_size(value):
    if value == "all":
        return value
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("batch size must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", default="all", type=batch_size)
    sub = parser.add_subparsers(dest="family", required=True)
    regular = sub.add_parser("regular", help="connected d-regular graphs")
    regular.add_argument("d", type=int)
    regular.add_argument("n", type=int)
    regular.add_argument("--method", choices=("original-memoization", "compact-memoization", "original-forward", "compact-forward"), default="compact-forward")
    capacity = sub.add_parser("bounded", help="connected graphs of maximum degree at most delta")
    capacity.add_argument("delta", type=int)
    capacity.add_argument("n", type=int)
    capacity.add_argument("--coefficients", action="store_true", help="also count by number of edges")
    jdm = sub.add_parser("jdm", help="upper-triangular JDM as a JSON object")
    jdm.add_argument("entries", help='e.g. \'{"1,3":6,"3,3":3}\'')
    jdm.add_argument("--delta", type=int)
    jdm.add_argument("--singleton", action="store_true")
    equal = sub.add_parser("jdm-equal", help="J(k,t) of Section 8.2")
    equal.add_argument("k", type=int)
    equal.add_argument("t", type=int)
    other = sub.add_parser("jdm-independent", help="J_d(k), d=3 or 4, of Section 8.2")
    other.add_argument("d", type=int, choices=(3, 4))
    other.add_argument("k", type=int)
    typed = sub.add_parser("typed-cubic", help="m vertices of each of two intrinsic types")
    typed.add_argument("m", type=int)
    typed.add_argument("--cross-edges", type=int, help="omit for the unrestricted total T_m")
    proper = sub.add_parser("proper", help="proper edge colorings with q distinguished colors")
    proper.add_argument("q", type=int)
    proper.add_argument("n", type=int)
    proper.add_argument("--full", action="store_true", help="every color occurs at every vertex")
    args = parser.parse_args()
    batch = args.batch_size
    start = perf_counter()
    try:
        if args.family == "regular":
            encoding = "packed" if args.method in ("compact-forward", "compact-memoization") else "tuple"
            result = evaluate_regular(args.d, args.n, args.method, batch, encoding, "count")
        elif args.family == "bounded":
            if args.n < 1:
                raise ValueError("n must be positive")
            result = evaluate_incidence(capacity_model(args.n, args.delta), coefficients=args.coefficients, batch_size=batch)
        elif args.family == "jdm":
            entries = {tuple(map(int, key.split(","))): value for key, value in json.loads(args.entries).items()}
            delta = args.delta if args.delta is not None else max((max(key) for key in entries), default=1)
            result = evaluate_jdm(JDM(entries, delta, singleton=args.singleton), batch_size=batch)
        elif args.family in ("jdm-equal", "jdm-independent"):
            d = 3 if args.family == "jdm-equal" else args.d
            entries, sizes, reason = mixed("equal_populations" if args.family == "jdm-equal" else "independent_degree_two", args.k, d, getattr(args, "t", None))
            if reason:
                result = dict(count=0, burnside_numerator=0, group_order=prod(factorial(v) for v in sizes.values()), proof=reason)
            else:
                result = evaluate_jdm(JDM(entries, d), batch_size=batch)
        elif args.family == "typed-cubic":
            m, j = args.m, args.cross_edges
            if m < 1 or (j is not None and not 0 <= j <= 3*m):
                raise ValueError("require m >= 1 and, if supplied, 0 <= j <= 3m")
            stars = tuple((a, 3-a) for a in range(4))
            budgets = {(0, 1, 0): j} if j is not None else None
            model = FiniteModel({0: m, 1: m}, 1, {0: stars, 1: stars}, edge_budgets=budgets)
            result = evaluate_incidence(model, batch_size=batch)
        else:
            if args.n < 1 or args.q < 1:
                raise ValueError("n and q must be positive")
            result = evaluate_incidence(proper_model(args.n, args.q, regular=args.full), batch_size=batch)
    except (ValueError, AttributeError, TypeError) as exc:
        parser.error(str(exc))
    result["query_wall_s"] = perf_counter() - start
    if "burnside_numerator" in result and "group_order" in result:
        assert result["burnside_numerator"] == result["count"] * result["group_order"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
