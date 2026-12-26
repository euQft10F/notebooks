# Option P&L attribution that always adds up

`pnl_attribution_explained.py` is a [marimo](https://marimo.io) notebook on splitting an option's daily P&L into delta, delta drift,
gamma, theta and vega with nothing left over, even in the last days before expiry. Black–Scholes only.

The textbook method (greek × change) breaks down for short-dated options. The notebook reprices the option at the 8 combinations of
yesterday's and today's spot, vol and time, and shares the cross terms equally (the Shapley value). It includes sliders to try your own
trades and a test on real SPXW closes.

## Run

With [uv](https://docs.astral.sh/uv/):

```sh
uvx marimo edit pnl_attribution_explained.py --sandbox     # edit
uvx marimo run pnl_attribution_explained.py --sandbox      # app view
```

Without uv: `pip install -r requirements.txt`, then `marimo edit pnl_attribution_explained.py`.

## Data

`data/spxw_daily_closes_2026-12.csv` holds Yahoo Finance daily closes from 24 Nov to 23 Dec 2026, for SPXW options expiring 21 to 31 Dec with
strikes 6850 to 7500. Closes are last trades. To download more (it writes a new file; point the `market_data` cell at it):

```sh
uvx --with yfinance --with pandas python fetch_spxw_daily.py 6850 7500 2026-12-29 2026-12-30
```
