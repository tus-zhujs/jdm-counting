# jdm-counting

Implementation and enumeration data accompanying Jianshen Zhu, **Quasipolynomial-Time Counting of Connected Unlabeled Graphs: Joint-Degree Matrices and Beyond** (2026; [arXiv:2612.23890](https://arxiv.org/abs/2612.23890)).

This repository provides algorithms for exact counting of connected unlabeled graphs with prescribed joint-degree matrices (JDMs). It also includes implementations for regular graphs, graphs of bounded maximum degree, and graphs with vertex types or more general local incidence constraints, including proper edge colorings. Exact uniform sampling of connected unlabeled graphs with a prescribed JDM is also supported.

## Enumeration tables

The complete Appendix D counts are available as ordinary CSV files in [`data/`](data/README.md), including:

| Graph family | Largest completed order |
| --- | --- |
| Connected 3-, 4-, 5-, 6-, 7-regular graphs | 82, 51, 40, 35, 30 respectively |
| Connected graphs with maximum degree at most 3, 4, 5, 6 | 69, 44, 35, 30 respectively |
| Prescribed JDM $J(k,t)$ | $4k=40$ (complete grid through $k=10$) |
| Cubic graphs with two distinguished vertex types | 20 (equal populations) |
| Properly edge-colored graphs with three distinguished colors | 63 |
| Properly edge-colored cubic graphs with three distinguished colors | 86 |

For the corresponding enumeration measurements, implementation comparison, resource limits and validation data, see [`results/`](results/README.md). The order-51 quartic count is a separate batched run. Exact counts are decimal integers, not floating-point approximations.

## Installation

Python 3.12 or newer is required (the main experimental environment used CPython 3.13.13 and NetworkX 3.7). From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For the plotting scripts, install the optional dependencies with `python -m pip install -e '.[figures]'`.

## Counting examples

`scripts/count_graphs.py` calls the compact forward-evaluation kernels used in the paper. It accepts one query and prints JSON with the exact count and available dynamic-programming metrics.

```sh
# Connected cubic graphs on six vertices
python scripts/count_graphs.py regular 3 6

# Connected graphs on four vertices of maximum degree at most three
python scripts/count_graphs.py bounded 3 4

# JDM with prescribed nonzero upper-triangular entries
python scripts/count_graphs.py jdm '{"1,3":6,"3,3":3}'

# J(k,t) from Section 8.2, and the second JDM family J_d(k)
python scripts/count_graphs.py jdm-equal 2 2
python scripts/count_graphs.py jdm-independent 3 2

# Cubic graphs with four vertices of each of two distinguished types
python scripts/count_graphs.py typed-cubic 4 --cross-edges 6
python scripts/count_graphs.py typed-cubic 4

# Proper edge colorings from three distinguished colors
python scripts/count_graphs.py proper 3 4
python scripts/count_graphs.py proper 3 4 --full
```

The regular specialization requires $d\ge3$, $n>d$ and an even degree sum. Use the reference JDM interface for degrees 1 and 2. The `jdm` subcommand interprets all omitted entries as zero; $J_{dd}$ counts edges within the degree class once, and vertex populations are inferred from the entries. An empty JDM refers to the singleton only when specified explicitly (`jdm '{}' --singleton`). For `jdm-equal` and `jdm-independent`, elementary infeasibility certificates return zero without a DP computation.

By default the forward evaluator aggregates all candidate cycle types. Passing `--batch-size` before the subcommand bounds the number of initial cycle types per batch, while preserving the exact final Burnside sum. For example:

```sh
python scripts/count_graphs.py --batch-size 2 regular 4 8
```

The four-way evaluation comparison in Section 8.1 uses `regular 4 28` with `--method original-memoization`, `original-forward`, `compact-memoization`, and `compact-forward` (separate cold processes, all sources). The separate batched quartic order-51 query uses `--batch-size 256 regular 4 51`. These are substantially larger than the quick examples above.

Large queries can require many hours or substantial memory. The scripts do not start a frontier search, launch background jobs, or enforce the original experimental memory guards. Select orders appropriate to the available resources.

### Python interface

```python
from ugcount.common import JDM
from ugcount.incidence import capacity_model, proper_model
from ugcount.positive_jdm import evaluate_jdm
from ugcount.positive_incidence import evaluate_incidence
from ugcount.positive_memory import evaluate

regular = evaluate(3, 6, "compact-forward", batch_size="all",
                   encoding="packed", transitions_mode="count")
assert regular["count"] == 2

jdm = JDM({(1, 3): 6, (3, 3): 3}, delta=3)
result = evaluate_jdm(jdm)
print(result["count"])

bounded = evaluate_incidence(capacity_model(4, 3), coefficients=True)
print(bounded["count"], bounded["coefficients"])
colored = evaluate_incidence(proper_model(4, 3, regular=True))
```

The original memoized reference recurrence is available via `ugcount.count.count_classes`; it is not the optimized kernel used for the large computations. For general finite incidence models, see `FiniteModel` and its docstring in [`src/ugcount/incidence.py`](src/ugcount/incidence.py).

### Uniform sampling

For an exact class-uniform sample at a prescribed JDM:

```sh
python -m ugcount --regular 3 6 --samples 5 --seed 0
```

This uses the original reference recurrence and exact unranking, rather than the memory-saving forward count alone. The returned edge lists represent sampled labeled graphs, whose induced distribution on isomorphism classes is uniform. The preprocessing may be expensive for large targets.

## Validation and reproduction

Quick checks (no large counting runs):

```sh
python scripts/build_tables.py --check
python scripts/smoke_check.py --section basic
python scripts/check_examples.py
```

The small-order independent validators are also provided: `scripts/smoke_check.py`, `scripts/incidence_checks.py`, `scripts/colored_oracles.py`, and `scripts/forward_evaluation_checks.py`. The default/full checks can be considerably more expensive than the quick checks; see their source for the validation ranges.

To regenerate the published count tables and the three quantitative plots from the published measurement CSVs (without rerunning enumeration):

```sh
python scripts/build_tables.py
python figures/plot_jdm_mixing_distribution.py
python figures/plot_regular_bounded_degree_times.py
```

The data check verifies stored exact integer identities, complete enumeration domains, archived reference matches, and the typed-cubic partition sums; it is not a replacement for independent enumeration. The supporting measurements were obtained on a single CPU worker on the experimental Linux host; timings on other machines are not expected to match exactly. See [`results/README.md`](results/README.md) for measurement conventions and limitations.

## Citation and license

Please cite [arXiv:2612.23890](https://arxiv.org/abs/2612.23890) when using the algorithms or enumeration data. Citation metadata is available in [`CITATION.cff`](CITATION.cff). The implementation is released under the [MIT License](LICENSE). Reference counts from external sources are identified in the measurement files and remain attributable to their respective sources.
