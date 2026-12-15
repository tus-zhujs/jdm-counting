# Quantitative figures

The included PDFs are the quantitative plots in Sections 8.2–8.3 of the manuscript. The two Python scripts regenerate all three from the accompanying `results/` CSV files, without a network connection or access to an original experiment host.

```sh
python figures/plot_jdm_mixing_distribution.py
python figures/plot_regular_bounded_degree_times.py
```

The scripts require Matplotlib and validate the expected support, exact counts or endpoint timings before plotting. The figure data and layout are the same as in the paper; PDF metadata or font embedding may vary with Matplotlib versions. An optional `--results` flag selects another directory of compatible measurement CSVs.
