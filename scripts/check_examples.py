#!/usr/bin/env python3
"""Small exact checks for the public single-query interface (no frontier runs)."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(args, expected):
    output = subprocess.check_output([sys.executable, str(ROOT / "scripts/count_graphs.py"), *args], text=True)
    value = json.loads(output)
    assert value["count"] == expected, (args, value)
    assert value["burnside_numerator"] == expected * value["group_order"], args


def main():
    for method in ("original-memoization", "original-forward", "compact-memoization", "compact-forward"):
        check(["regular", "3", "6", "--method", method], 2)
    check(["--batch-size", "2", "regular", "3", "6", "--method", "original-memoization"], 2)
    check(["--batch-size", "2", "regular", "3", "6"], 2)
    check(["bounded", "3", "4", "--coefficients"], 6)
    check(["jdm", '{}', "--singleton"], 1)
    check(["jdm-equal", "2", "2"], 8)
    check(["jdm-equal", "2", "0"], 0)
    check(["jdm-independent", "4", "1"], 0)
    check(["jdm-independent", "3", "2"], 5)
    check(["typed-cubic", "4", "--cross-edges", "6"], 25)
    check(["typed-cubic", "4"], 63)
    check(["proper", "3", "4", "--full"], 1)
    print("15 public-interface examples passed.")


if __name__ == "__main__":
    main()
