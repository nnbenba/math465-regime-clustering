"""Download daily prices for the multi-asset regime experiments (run on a machine that can reach Yahoo Finance).

Usage: pip install yfinance && python3 download_data.py
Writes one CSV per ticker into ./data/, in the same column layout as 1_original/sp500_daily_2007_2020.csv.
"""
import os
import yfinance as yf

# ticker: (start, end exclusive)
ASSETS = {
    "^GSPC": ("2007-01-01", "2021-01-01"),   # reference, same as the paper
    "GLD": ("2007-01-01", "2021-01-01"),     # gold
    "USO": ("2007-01-01", "2021-01-01"),     # crude oil
    "HG=F": ("2007-01-01", "2021-01-01"),    # copper futures
    "DBC": ("2007-01-01", "2021-01-01"),     # broad commodities
    "QQQ": ("2007-01-01", "2021-01-01"),     # Nasdaq-100
    "XLK": ("2007-01-01", "2021-01-01"),     # US tech sector
    "XLF": ("2007-01-01", "2021-01-01"),     # US financials
    "TLT": ("2007-01-01", "2021-01-01"),     # long Treasuries
    "EFA": ("2007-01-01", "2021-01-01"),     # developed ex-US equities
    "BTC-USD": ("2015-01-01", "2025-01-01"), # Bitcoin (no data before Sep 2014)
}
os.makedirs("data", exist_ok=True)
for tk, (start, end) in ASSETS.items():
    d = yf.download(tk, start=start, end=end, auto_adjust=False, multi_level_index=False, progress=False)
    if d.empty:
        print("FAILED", tk); continue
    d = d[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    d.index.name = "date"
    d.to_csv(f"data/{tk.replace('^', '').replace('=', '_')}.csv")
    print(tk, d.shape, d.index[0].date(), d.index[-1].date())
