"""Download about a month of daily closes for short-dated SPXW options from Yahoo Finance.

Run:  uvx --with yfinance --with pandas python fetch_spxw_daily.py LOW HIGH EXPIRY [EXPIRY ...]
e.g.  uvx --with yfinance --with pandas python fetch_spxw_daily.py 6850 7500 2026-12-29 2026-12-30

Writes data/spxw_daily_closes_<last date>.csv, one row per option and day, for strikes LOW to HIGH in steps of 50.
Closes are last trades. Yahoo may stop serving expired options, so run it before or soon after expiry.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

STEP = 50


def history(option):
    expiry, kind, strike = option
    symbol = f"SPXW{expiry:%y%m%d}{kind[0].upper()}{strike * 1000:08d}"
    try:
        h = yf.Ticker(symbol).history(period="1mo")
    except Exception as err:
        print("failed", symbol, err)
        return None
    if h.empty:
        return None
    return pd.DataFrame(dict(date=h.index.date, expiry=expiry.date(), type=kind, strike=float(strike),
                             close=h["Close"].round(4).values, volume=h["Volume"].astype(int).values))


if len(sys.argv) < 4:
    sys.exit(__doc__)
low, high = int(sys.argv[1]), int(sys.argv[2])
options = [(pd.Timestamp(e), kind, k) for e in sys.argv[3:] for kind in ("call", "put") for k in range(low, high + 1, STEP)]
with ThreadPoolExecutor(6) as pool:
    found = [h for h in pool.map(history, options) if h is not None]
if not found:
    sys.exit("no data found")

spx = yf.Ticker("^SPX").history(period="1mo")["Close"]
spx.index = spx.index.date
out = pd.concat(found, ignore_index=True)
out["spot"] = out["date"].map(spx).round(2)
out = out.dropna(subset=["spot"]).sort_values(["expiry", "type", "strike", "date"])

path = Path(__file__).parent / "data" / f"spxw_daily_closes_{out['date'].max()}.csv"
path.parent.mkdir(exist_ok=True)
out.to_csv(path, index=False)
print(f"{len(found)} of {len(options)} options found, {len(out)} rows -> {path}")
