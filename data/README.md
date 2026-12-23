# Data for week 5

This folder holds the one data file the week uses. The notebooks read it through
`portfolio_tools.load_prices()`, so they run without an internet connection and give the same
numbers every time.

### asx_prices.csv

```text
What it is:        Daily adjusted closing prices for ten large ASX shares, one Australian bond ETF
                   and one gold ETF. The only data file of the week.
Source:            Yahoo Finance, through the yfinance library (version 1.9.0),
                   yf.download(..., auto_adjust=True), column "Close".
Retrieved:         23 December 2026.
How it was made:   python3 tools/build_data.py (the exact call is in that file). The committed file
                   was cut from a slightly wider download made the same day with the same settings.
Shape:             2,531 rows by 13 columns (Date and 12 prices); 2015-12-31 to 2025-12-31.
Columns and units: Date (YYYY-MM-DD); BHP, CBA, CSL, MQG, RIO, TCL, TLS, WDS, WES, WOW, VAF, GOLD:
                   Australian dollars per share or unit, 4 decimals. Column names are ASX codes
                   (Yahoo tickers without ".AX").
Price basis:       adjusted close (dividends and splits; not the price that traded on the day)
Missing values:    2, both on 2025-10-24 (VAF and GOLD); left empty in the file, never filled.
                   The notebooks forward-fill them in a visible step.
Caveats:           see below.
```

The first row (31 December 2015) is the base, so the returns cover the ten calendar years 2016
to 2025: 2,530 daily returns.

## The twelve columns

| Column | Yahoo ticker | Security | What it is |
|---|---|---|---|
| BHP | BHP.AX | BHP Group Limited | share; Materials |
| CBA | CBA.AX | Commonwealth Bank of Australia | share; Banks |
| CSL | CSL.AX | CSL Limited | share; Pharmaceuticals, Biotechnology & Life Sciences |
| MQG | MQG.AX | Macquarie Group Limited | share; Financial Services |
| RIO | RIO.AX | Rio Tinto Limited | share; Materials |
| TCL | TCL.AX | Transurban Group | share; Transportation |
| TLS | TLS.AX | Telstra Group Limited | share; Telecommunication Services |
| WDS | WDS.AX | Woodside Energy Group Ltd | share; Energy |
| WES | WES.AX | Wesfarmers Limited | share; Consumer Discretionary Distribution & Retail |
| WOW | WOW.AX | Woolworths Group Limited | share; Consumer Staples Distribution & Retail |
| VAF | VAF.AX | Vanguard Australian Fixed Interest Index ETF | Australian bond ETF |
| GOLD | GOLD.AX | Global X Physical Gold Structured | gold ETF; priced in AUD, not currency hedged |

Where the names come from (checked on 24 December 2026, Sydney time):

- The ten company names and the industry group after each one are as printed in the ASX's list of
  listed companies (`ASXListedCompanies.csv` on asx.com.au; its third column is the GICS industry
  group).
- The two fund names are the display names on the ASX's own pages for the codes VAF and GOLD.
- "Not currency hedged" for GOLD is from the issuer's fund page (Global X ETFs Australia), which
  also says the fund aims to track the gold spot price in Australian dollars before fees and
  expenses.
- "Australian bond ETF" for VAF is a description taken from the fund's name. The index it follows
  and its fees were not checked against the issuer and are not stated here.

An **adjusted close** is the closing price scaled back through time so that dividends,
distributions and share splits do not show up as jumps. A return computed from adjusted closes
therefore includes the income paid, approximately. FM_equity_research (week 2, notebook 1) teaches
the difference between adjusted and unadjusted prices.

## Caveats

1. **Yahoo's adjusted prices are an approximation of total return.** They have not been checked
   against official accumulation indices. Large corporate actions are handled by Yahoo's adjustment,
   not by us. One example: on 1 June 2022 BHP paid an in specie dividend of Woodside shares to its
   shareholders when its petroleum business merged with Woodside (BHP media release "Merger
   completion and in specie distribution", 1 June 2022, on bhp.com).
   Figures that depend on them are quoted in the notebooks as "on Yahoo's adjusted prices".
2. **The ten shares were chosen in 2026 because they are large today.** That is selection with
   hindsight (survivorship bias, FM_momentum, week 4). Their average historical return overstates
   what an investor choosing in 2015 could have expected.
3. **For teaching only.** Not investment advice.
4. **Terms of use.** The data come from Yahoo Finance. Whether this snapshot may be redistributed
   in a public repository is for the course owner to confirm.

## The risk-free rate

The week uses one risk-free rate, 2.0% a year: the average of the RBA cash rate target over
January 2016 to December 2025 (1.97%, rounded). Source: Reserve Bank of Australia, statistical
table F1.1 (Interest Rates and Yields: Money Market), monthly averages, as published 1 December
2026. The rate is a constant in `portfolio_tools.py` (`RISK_FREE_RATE = 0.02`), not a data file.

## Running from the snapshot

The notebooks run from this file. The live download is optional (`USE_LIVE_DATA = True` in
notebook 1) and gives different numbers, because Yahoo revises adjusted prices every time a
dividend is paid. Rerunning `tools/build_data.py` overwrites the snapshot and changes the numbers
quoted in the notebooks. All equity snapshots in the course (weeks 2, 4, 5 and 6) were retrieved
on the same day and are refreshed together, about once a year, with every quoted number
recomputed.
