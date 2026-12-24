# FM_portfolio_optimisation: building portfolios from data

Week 5 of the Financial Modelling course. You start from ten years of prices for ten large ASX
shares, a bond ETF and a gold ETF, and turn them into the inputs a portfolio model needs:
expected returns, volatilities and a covariance matrix. You work the two-asset case by hand, then
use an optimiser to find the minimum-variance portfolio, the maximum-Sharpe portfolio and the
efficient frontier for all twelve assets. The last notebook shows what goes wrong: the inputs are
noisy estimates, the weights the optimiser chooses change a great deal from one period to the
next, and the diversification that the covariance matrix promises can disappear.

## Where this fits

Week 5 of 6.

- Before this: FM_momentum (week 4, backtesting done properly).
- After this: FM_options (week 6).

## Before you start

The week relies on these earlier weeks. Each notebook repeats the pointers it needs.

- **FM_intro (week 1)**, notebooks 6, 8 and 9: functions and your own module, pandas and NumPy
  basics, yfinance with a CSV fallback.
- **FM_equity_research (week 2)**: `assert`, adjusted prices, `resample`, annualising volatility.
- **FM_yield_curve (week 3)**: `pytest`, `scipy.optimize.brentq`, why bond prices fall when
  yields rise.
- **FM_momentum (week 4)**: `shift` and `rolling`, `fig, ax`, `axis=1` on DataFrames, look-ahead
  and survivorship bias, short selling, beta, drawdown, and the Sharpe ratio (defined in week 4
  notebook 6).

Classes are not used this week. Everything is written as functions.

## Getting started in a Codespace

Allow about 15 minutes.

1. **Open this repository in a Codespace.** On the repository page click the green **Code**
   button, choose the **Codespaces** tab, then **Create codespace on main**. The Codespace
   installs the libraries in `requirements.txt` for you while it starts. If a notebook later
   reports a missing library, run `pip install -r requirements.txt` in the terminal.
2. **Open the first notebook**, `1_from_prices_to_inputs.ipynb`. When VS Code asks for a
   kernel, choose **Python 3**.
3. **Work through the notebooks in number order.** Use **Restart Kernel and Run All** if a cell
   gives a strange result.
4. **Run the tests** (optional, and a good habit from week 3). In the terminal:

   ```bash
   python3 -m pytest
   ```

   Every test should pass.

## Contents

| Notebook | What it covers | Core | With optional |
|---|---|---|---|
| `1_from_prices_to_inputs.ipynb` | Loading and checking the price file, simple and log returns, annualising, how uncertain an average return is, covariance and correlation, NumPy for matrices (`axis=`, broadcasting, `@`) | 1.5 h | 1.5 h |
| `2_two_assets_by_hand.ipynb` | Return and risk of a two-asset portfolio, what correlation does, the minimum-variance weight, the Sharpe ratio with a risk-free rate | 1.25 h | 1.25 h |
| `3_many_assets_and_the_efficient_frontier.ipynb` | The feasible set by simulation, `scipy.optimize.minimize`, minimum-variance and maximum-Sharpe portfolios, the efficient frontier, the capital market line, constraints, "Using AI well" | 2.5 h | 2.75 h |
| `4_what_goes_wrong.ipynb` | Estimation error, in-sample against out-of-sample results, weight caps and an equal-weight benchmark, bonds and shares in 2021 to 2022, recap of the week | 1.5 h | 1.5 h |
| Total | | 6.75 h | 7 h |

Allow another 15 minutes for setup.

**What is optional.** Three things, each marked "(optional)": section 13 of
notebook 3 (closed-form solutions, about 15 minutes), the slider cell in section 5 of notebook 2,
and part (c) of exercise 2 in notebook 3. Nothing later depends on them. Exercises marked
"(harder)" are core.

**Notebook 3 is the longest.** It is best done in two sittings: sections 1 to 7, then sections 8
to 13.

Each notebook ends with a **Your turn** section: five exercises with collapsed solutions. Try
each exercise before you open its solution.

The other files:

| Path | Contents |
|---|---|
| `portfolio_tools.py` | The week's module. Each function is written in a notebook first, then imported from here with `import portfolio_tools as pt` |
| `data/` | The price snapshot the notebooks read, and `data/README.md`, which describes it |
| `tests/` | `pytest` tests for the module. Run them with `python3 -m pytest` |
| `tools/` | For maintainers: the script that built the data snapshot. You do not need to run it |
| `requirements.txt` | The Python libraries the week uses |
| `output/` | Where your own work can save files such as charts. It is not committed |

## Data

The notebooks read one committed file, `data/asx_prices.csv`: daily adjusted closing prices in
Australian dollars for twelve ASX-listed assets from 31 December 2015 to 31 December 2025,
downloaded from Yahoo Finance. Because the file is committed, the notebooks run without an
internet connection and everyone gets the same numbers. Notebook 1 shows the live download as an
optional cell that is switched off by default.

The week uses one risk-free rate, 2.0% a year: the average of the Reserve Bank of Australia's
cash rate target over the same ten years. Sources, column descriptions and caveats are in
[`data/README.md`](data/README.md).

## Using AI assistants

**Using AI assistants.** In week 1 you were asked not to use AI coding assistants. From week 2 onward you may use them, for example GitHub Copilot or a chat assistant, on two conditions. You must understand your code and be able to explain any line of it when asked. And anything you submit must say how you used AI: which tool, for what, and how you checked the result. Never paste API keys, passwords or other people's personal information into an assistant. Notebook 3 has a short section, "Using AI well", on how to specify a task, check the answer against a value you already know, and what to do when the answer is wrong.

## Getting help

- **`ModuleNotFoundError`**: run `pip install -r requirements.txt` in the terminal, then restart
  the kernel. If the missing module is `portfolio_tools`, check that the notebook is still in the
  top folder of the repository, next to `portfolio_tools.py`.
- **"My numbers differ from the notebook"**: did you switch on the live download
  (`USE_LIVE_DATA = True` in notebook 1)? Live prices give different numbers, and
  notebook 1 then skips its checks against the snapshot. The committed snapshot is the reference. Results that use random numbers can also differ slightly between
  versions of NumPy; the notebooks say "about" where that applies.
- **`RuntimeError: Optimiser did not converge`**: the optimiser could not find a portfolio that
  meets your constraints, for example a target return that no allowed portfolio can reach. Check
  the target and the bounds.
- **`ValueError: max_weight is too small`**: the cap is so low that the weights cannot sum to 1.
  With twelve assets the cap must be at least 1/12.
- **A cell gives a strange result**: run **Restart Kernel and Run All** so the cells run in
  order.
- Otherwise ask in the course forum or at the next session.

## Glossary additions

These add to the glossaries of the earlier weeks.

### Notation

| Symbol | Meaning | Variable name |
|---|---|---|
| `P_t` | adjusted closing price on day t (AUD) | `prices` (DataFrame) |
| `r_t` | daily simple return `P_t / P_(t-1) - 1` | `returns` (DataFrame of daily simple returns; never used for expected returns) |
| `mu` | vector of estimated expected returns, per year | `mu` (Series) |
| `sigma_i` | volatility of asset i, per year | `vols` (Series) |
| `rho_ij` | correlation between assets i and j | `corr` (DataFrame) |
| `Sigma` | covariance matrix, per year; `Sigma_ij = rho_ij sigma_i sigma_j` | `cov` (DataFrame) |
| `w` | vector of portfolio weights, summing to 1 | `weights`; named portfolios `w_equal`, `w_min_var`, `w_max_sharpe`, `w_capped`, `w_first`, `w_second` |
| `mu_p = w'mu` | portfolio expected return | `portfolio_return` |
| `sigma_p = sqrt(w'Sigma w)` | portfolio volatility | `portfolio_volatility` |
| `r_f` | risk-free rate, per year (2.0%) | `rf` in notebooks; the function argument is `risk_free_rate` |
| `S = (mu_p - r_f) / sigma_p` | Sharpe ratio | `sharpe`; function `portfolio_sharpe_ratio` |
| | number of assets, number of sampled portfolios | `n_assets`, `n_portfolios` |
| | random number generator | `rng` |
| | list of asset names in data order | `tickers` |

All returns, volatilities and rates are decimals per year in code (0.08 means 8% a year) and per
cent a year on chart axes. "Shares" means the ten companies; "assets" means all twelve, including
the two ETFs.

### Terms

| Term | Meaning in this course |
|---|---|
| **expected return** | The mean of the distribution of next period's return. Unknown; this week it is estimated by the historical mean return times 252. |
| **covariance matrix** | Table of covariances between every pair of assets; variances on the diagonal. |
| **weights** | Fractions of portfolio value in each asset, summing to 1. A negative weight is a short position. |
| **long-only** | Every weight is zero or positive. |
| **feasible set** | Every risk and return combination that some allowed portfolio achieves. |
| **efficient frontier** | The feasible portfolios with the highest expected return for their volatility. |
| **minimum-variance portfolio** | The feasible portfolio with the lowest volatility. |
| **risk-free rate** | The return on an asset with no risk over the period. This week: 2.0% a year (average RBA cash rate target, 2016 to 2025). |
| **Sharpe ratio** | (expected return - risk-free rate) / volatility, all annual. The same formula as week 4, applied to expected returns and with a risk-free rate of 2.0% in place of zero. |
| **tangency (maximum-Sharpe) portfolio** | The risky portfolio with the highest Sharpe ratio. |
| **capital market line** | The line from the risk-free asset through the tangency portfolio, when that portfolio is the market portfolio. |
| **estimation error** | The difference between an input estimated from data and its true value. |
| **in-sample / out-of-sample** | Measured on the data used to choose the portfolio / on data not used. |
| **ETF** | Exchange-traded fund: a fund whose units trade on the exchange like a share. |

## Licence

See [LICENSE](LICENSE).
