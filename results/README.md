# Experimental results

These are the measurements and validation data supporting the paper. The development-run logs, unsuccessful intermediate configurations, internal task identifiers, and duplicate observations have been omitted. The private research records retain the original data; no new performance measurements were taken for these exports.

| File | Contents |
| --- | --- |
| `enumeration_measurements.csv` | A completed measurement or an analytic-zero certificate for each count in Appendix D (626 rows). Includes the regular, bounded-degree, prescribed-JDM, typed-cubic, and properly edge-colored families. |
| `implementation_comparison.csv` | The four original/compact, memoized/forward evaluations of connected 4-regular graphs on 28 vertices (Section 8.1). |
| `memory_limits.csv` | The eleven memory-limited configurations reported in Sections 8.2–8.3. These rows do not represent completed counts. |
| `reference_comparisons.csv` | The archived OEIS and Cheng–Xu reference values that match the reported counts, including the original sequence indices. These are comparisons, not additional enumerations. |
| `validation_counts.csv` | Small-order direct counts, edge-count distributions, and sums over degree populations or JDM fibers used by the independent forward-evaluation checks. |

`enumeration_measurements.csv` selects the completed direct counting query for each family and parameter combination, rather than auxiliary population/fiber-sum runs. Where the original small-order direct query also computed the full edge-count distribution, `coefficient_mode=True` identifies that configuration. If a scalar direct measurement exists, it is preferred. The order-51 quartic measurement used batches of at most 256 candidate types. The `memory_limits.csv` row for the same order used all candidate types together and is separate.

The parameters in the measurement and reference tables match the columns of the corresponding [`data/`](../data/README.md) tables. Blank parameter fields are inapplicable. Use the graph family and its parameters to join counts to measurements; the aggregate JDM totals are sums of individual counts, not independent timing measurements.

## Columns and conventions

- **`count`** and **`burnside_numerator`** are exact decimal integers. When the group order is recorded, the numerator equals the group order times the count. Missing fields are blank, never inferred to be zero. `analytic_zero` identifies a proved zero rather than a timed DP computation; `proof` gives the certificate.
- **`implementation`** and **`evaluation`** use the paper's terms `original`/`compact` and `memoization`/`forward`. The combination `compact-forward` is the main implementation. The family determines which specialized counting kernel is used. `batch_size=all` means candidate types are processed together; otherwise it is the maximum number of types in a batch. The batch count of the order-51 computation is obtained from the recorded number of types and size (23533 and 256).
- **`cycle_type_filter`** identifies the filter used to generate candidate types: `strong` for prescribed degrees and `refined` for finite incidence models. The enumeration table contains the recorded filters, not a separate performance comparison of filters.
- **`query_wall_s`** measures the counting procedure; **`wall_s`** includes process startup, applicable checks and result serialization. Section 8.1 uses the latter; the principal enumeration timings use the former.
- **`peak_rss_mib`** is the measured peak process-tree resident memory, in MiB; **`peak_cgroup_mib`** uses Linux memory-control accounting. A sampled cgroup memory threshold of 16 GiB was used per worker. A memory-limit row has no completed count. `stop_reason` preserves the recorded distinction between reaching the worker threshold and memory pressure.
- **`types`** is the number of admitted cycle types. **`total_expansions`**, **`peak_live_states`**, **`max_layer_width`**, and **`transitions`** measure different aspects of the dynamic program. An unrecorded metric is blank.
- **`validation_counts.csv`**: `direct` is one finite incidence calculation (with `edge_count_distribution` recorded as a JSON object); `degree-population-sum` and `jdm-fiber-sum` are sums over the corresponding complete fibers. These controls are not the procedure used for the main bounded-degree series.
- **`reference_comparisons.csv`**: `reference_index` is the index in the identified external sequence or tabulation, not necessarily the graph order. The references are archived comparisons, not an assertion about their current online ranges. The Cheng–Xu identifier retains the source dataset identifier recorded in the original comparison.

The principal computations used one logical CPU of an Intel Core i7-14700, with 32 GiB RAM, on Linux. The main experimental environment was CPython 3.13.13 with NetworkX 3.7. The figures and tables can be regenerated from these files without rerunning enumeration; a fresh run on other hardware is not expected to reproduce the recorded timings exactly.
