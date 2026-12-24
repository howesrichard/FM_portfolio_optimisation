"""How data/asx_prices.csv was made (run once on 23 December 2026 with yfinance 1.9.0).

Running this again will NOT reproduce the committed file exactly: Yahoo revises adjusted
prices every time a dividend is paid. The notebooks use the committed file.

For maintainers. Participants do not need to run this script. If you do run it, every number
quoted in the notebooks has to be recomputed (see data/README.md).

Run from anywhere with:  python3 tools/build_data.py
"""
import os

import yfinance as yf

TICKERS = ["BHP", "CBA", "CSL", "MQG", "RIO", "TCL", "TLS", "WDS", "WES", "WOW", "VAF", "GOLD"]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(REPO_ROOT, "data", "asx_prices.csv")


def main():
    """Download the twelve price series and overwrite data/asx_prices.csv."""
    yahoo_tickers = [ticker + ".AX" for ticker in TICKERS]
    raw = yf.download(yahoo_tickers, start="2015-12-31", end="2026-01-01", auto_adjust=True, progress=False)
    prices = raw["Close"][yahoo_tickers]      # yfinance returns columns alphabetically; put them in our order
    prices.columns = TICKERS
    prices.index.name = "Date"
    prices.round(4).to_csv(OUTPUT_PATH)       # missing values are left empty, never filled


# the download runs only when this file is run as a script, never when it is imported
if __name__ == "__main__":
    main()
