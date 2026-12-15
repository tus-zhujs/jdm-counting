# Exact enumeration tables

These files reproduce the appendix enumeration tables of the paper using long-form CSVs. The counts are numbers of isomorphism classes of connected finite simple undirected graphs. Intrinsic vertex types and edge colors, when present, are distinguished under isomorphism. Preserve the `count` column as an arbitrary-precision decimal integer (or text), not a spreadsheet floating-point value.

| File | Columns and meaning |
| --- | --- |
| `regular.csv` | `degree`, `n`, `count`: connected regular graphs of degree `degree` on `n` vertices. |
| `bounded_degree.csv` | `max_degree`, `n`, `count`: connected graphs with maximum degree **at most** `max_degree`. |
| `jdm_equal_populations.csv` | `k`, `t`, `count`: $J(k,t)$, with $J_{22}=2k-t$, $J_{23}=2t$, $J_{33}=3k-t$, and all other entries zero. |
| `jdm_equal_population_totals.csv` | `k`, `count`: sums over all $t=0,\ldots,2k$ for each $k$. |
| `jdm_independent_degree_two.csv` | `degree`, `k`, `count`: $J_d(k)$, with $J_{2d}=4k$, $J_{dd}=(d-2)k$, and all other entries zero, for $d=3,4$. |
| `typed_cubic.csv` | `m`, `j`, `count`: $H_m(j)$, cubic graphs with $m$ vertices of each of two distinguished types and exactly $j$ cross-type edges. For the listed even $m$, odd $j$ are necessarily zero (omitted, as in the published tables). |
| `typed_cubic_totals.csv` | `m`, `count`: $T_m$, independently computed without prescribing the cross-type edge count. |
| `proper_edge_colored.csv` | `q`, `n`, `full`, `count`: proper edge colorings with `q` distinguished colors; `full=1` requires every color at every vertex, and `full=0` imposes no such requirement. |

Each CSV contains only the graph-family parameters and exact count. The corresponding row in [`../results/enumeration_measurements.csv`](../results/enumeration_measurements.csv) has the same parameters and count with the recorded performance metrics or analytic certificate. The JDM totals are derived sums. Omitted orders are not to be inferred to have count zero. The regular tables only list orders with $n>d$ and an even degree sum.

Regenerate the exports with `python scripts/build_tables.py` from the repository root, or verify the checked-in exports without modification using `python scripts/build_tables.py --check`.
