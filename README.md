# Two Closing Prices, One Value: Auction Noise and Risk Measurement in Indian Equities

Code for the paper. All data are public daily files from NSE and BSE; the first script downloads them (about 1.4 GB).

Needs Python 3.10+ with the packages in `requirements.txt`. Run in this order, from this folder:

| Script | Paper | Printed output |
|---|---|---|
| `replicate.py` | Downloads, samples, Sections 5 and 6.1 to 6.3, Section 7.4, exploratory forecast round | `output.txt` |
| `filter.py` | Twin-close filter and benchmark forecasts (Sections 4.3, 7.3) | `filter_output.txt` |
| `tests2.py` | Primary tests, confidence sets, gap forecasts, portfolios, rupee values, index days (Sections 1, 3, 6.3 to 6.5, 7) | `tests2_output.txt` |
| `power.py` | Simulated size of the gain (Section 7.2) | `power_output.txt` |
| `figures.py` | Figures 1 to 3 | `figures_output.txt` |

`panels.py` holds shared code. `test-plan-2.md` is the plan written before the second-round results were computed. All random seeds are fixed.

NSE and BSE own the price data. Please download it from them; it is not included here.
