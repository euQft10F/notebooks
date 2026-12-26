"""Download the daily series used by copulas_explained.py and save them as CSV files.

Run:  uvx --with pandas python fetch_data.py [out_dir]
Writes data/spx_pput_daily.csv (Cboe: SPX and PPUT; Yahoo: S&P 500 total return) and
data/banks_daily.csv (Yahoo: Citigroup and Bank of America, adjusted closes, 1997-2009).
The saved files are the frozen record used by the notebook. Missing values are left empty, never filled.
"""
import io
import json
import os
import sys
import urllib.request

import pandas as pd

CBOE = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1=0&period2=4000000000&interval=1d"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=60).read()


def cboe(ticker):
    d = pd.read_csv(io.BytesIO(get(CBOE.format(ticker))))
    return pd.Series(d[ticker].to_numpy(), index=pd.to_datetime(d["DATE"], format="%m/%d/%Y"))


def yahoo(ticker):
    r = json.loads(get(YAHOO.format(ticker)))["chart"]["result"][0]
    day = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=day)
    return s[~s.index.duplicated(keep="last")]


def save(series, start, end, path, digits):
    d = pd.DataFrame(series).loc[start:end].round(digits)
    d.index.name = "date"
    d.to_csv(path, date_format="%Y-%m-%d")
    print(f"{path}: {len(d)} rows, {d.index[0].date()} to {d.index[-1].date()}, missing {d.isna().sum().to_dict()}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    os.makedirs(out, exist_ok=True)
    save({"SPX": cboe("SPX"), "PPUT": cboe("PPUT"), "SPXTR": yahoo("%5ESP500TR")},
         "1986-06-30", None, os.path.join(out, "spx_pput_daily.csv"), 4)
    save({"C": yahoo("C"), "BAC": yahoo("BAC")}, "1997-01-01", "2009-12-31", os.path.join(out, "banks_daily.csv"), 6)
