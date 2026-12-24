# Two Prices, One Value: Auction Noise and Risk Measurement in Indian Equities

Code for the paper. All data are public daily files from NSE and BSE; the first script downloads them (about 1.4 GB).

Needs Python 3.10+ with the packages in `requirements.txt`. Run in this order, from this folder:

| Script | Paper | Printed output |
|---|---|---|
| `replicate.py` | Downloads, samples, Sections 5 and 6.1 to 6.3, Section 7.4, exploratory forecast round | `output.txt` |
| `filter.py` | Twin-close filter and benchmark forecasts (Sections 4.3, 7.3) | `filter_output.txt` |
| `tests2.py` | Primary tests, confidence sets, gap forecasts, portfolios, rupee values, index days (Sections 1, 3, 6.3 to 6.5, 7) | `tests2_output.txt` |
| `power.py` | Simulated size of the gain (Section 7.2) | `power_output.txt` |
| `figures.py` | Figures 1 to 3 | `figures_output.txt` |
| `dev_open.py` | Development of the twin-price model on opening prices from July 2024 (Section 8.1) | none kept |
| `download_old.py` | Downloads daily files, January 2013 to 5 July 2024 | |
| `holdout.py` | Out-of-sample test on opening prices, 2015 to July 2024 (Section 8.2, Table 6) | `holdout_output.txt` |
| `holdout_checks.py` | Checks added after the planned tests: liquidity groups, without 2020 | `holdout_checks_output.txt` |
| `close_frozen.py` | The frozen model on closing prices after the reform | `close_frozen_output.txt` |
| `figure4.py` | Figure 4 | |

`panels.py` holds shared code. `test-plan-2.md` is the plan written before the second-round results were computed. All random seeds are fixed.

`test-plan-3.md` and `twin_model.py` were committed before the out-of-sample test was run; `frozen_hashes.txt` holds their SHA-256 sums. The first run of `holdout.py` stopped while loading the files, before any result. Two loading errors were then fixed: a column name that clashes with a pandas method, and three BSE files with malformed rows. The model, sample rules and tests did not change.

NSE and BSE own the price data. Please download it from them; it is not included here.
