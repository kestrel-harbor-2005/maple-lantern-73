# Third-round test plan (written 24 Dec 2026, before any 2013 to July 2024 price was analysed)

Purpose: a genuine out-of-sample test of the twin-price idea. NSE and BSE each run an opening call auction every morning, so every stock also has two opening prices.

Development data: opening prices from 8 July 2024 (already on disk). Fit to Dec 2025, evaluated on 2026. Two variants were tried, which differ only in how the noise shares are set (own autocovariances, or the gap moments of Proposition 3). They gave nearly equal results. The second is used because it does not need uncorrelated true returns. No other setting was tuned.

## Frozen model (`twin_model.py`)
Kalman layer on two prices (decay 0.97), pooled non-negative regression for the variance on 1, 5, 22-day and slow averages of noise-corrected squared returns and of the daily range. Everything is estimated on the two calendar years before each evaluation year.

## Holdout
Evaluation years 2015 to 5 July 2024. For each year: the 200 stocks with the highest median NSE turnover in the previous year, among those priced on both exchanges on at least 95% of days in the two training years. Later survival is not required.
Return: stock-specific open-to-open return, moves above 12% dropped, gaps above 5% dropped.

## Primary tests (Holm-adjusted over eight)
Target: BSE opening price, the noisier venue in the development data. Loss: FZ0 at 97.5% (VaR and expected shortfall). Horizons 1 and 5 days. The twin-price model beats
(a) EWMA(0.995), (b) GARCH(1,1), (c) HAR on range, (d) the same model without the noise layer.
One-sided, block bootstrap of days, 20-day blocks.

## Secondary
QLIKE, 99% VaR loss, next-day R2; own-price-only and "other price as truth" versions; each year separately; NSE opening price as target, where the noise is small and the gain should be close to zero; across years and venues, the gain should rise with the twin-price noise share.
The frozen model is then run once on the closing prices after 3 August 2026, with real-time shares, against the same four benchmarks. Those days were used before, so this is descriptive.

All results are reported, including failures.
