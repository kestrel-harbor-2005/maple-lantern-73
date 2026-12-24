# Second-round test plan (written 24 Dec 2026, before any of these results were computed)

Already known when this was written: all first-round results, including the fade after September, the two noisiest days (31 Aug, 18 Sep) and the first-round forecast results. The evaluation sample is therefore not untouched. What is new: the filter, its competitors, portfolio results, stakes.

## Method: twin-close filter
State: log efficient price, random walk with variance s2[i,t]. Observations: NSE and BSE closes, each value + noise, noise covariance = s2[i,t] times shares (wN, wB, c), shares pooled over stocks and estimated only from data since 3 Aug, two-day lag; zero before.
s2 is updated by EWMA (decay 0.94, primary) on the noise-corrected innovation.
h-day NSE return forecast: mean = filtered value - NSE close; variance = P + h*s2 + wN*s2.

## Primary tests (Holm-adjusted over the four)
P1. Next-day stock-specific NSE return: the filter mean beats zero in squared error, auction stocks, after 26 Aug.
P2. 5-day 99% VaR quantile loss: filter beats EWMA(0.94).
P3. 5-day 99% VaR quantile loss: twin-close filter beats the same filter using the NSE close alone.
P4. 5-day FZ0 loss (joint 97.5% VaR and expected shortfall): filter beats EWMA(0.94).

## Secondary
S1. Horizons 1, 5, 10; levels 95%, 99%; QLIKE; decay 0.97 and 0.995.
S2. Benchmarks: EWMA(0.94), EWMA(0.995), GARCH, GJR-GARCH, MA(1)-GARCH, Roll-corrected EWMA, open-to-open EWMA, range (Garman-Klass) EWMA, HAR on range. Model confidence set at 90%.
S3. Same comparison on control stocks (should show nothing) and in Oct-Dec only (should be weaker).
S4. Slope of next-day NSE return on the closing gap: before, after, controls, Oct-Dec, after 7 Dec.
S5. Portfolio risk without removing the market: equal and turnover weighted portfolios of auction stocks, random portfolios of 1 to 50 stocks; twin-close share and long-run share by size.
S6. Rupee value of the NSE-BSE gap on stock-futures open interest at monthly expiry.
Exploratory: index-rebalancing days as a source of the noise.

Failed tests are reported.
