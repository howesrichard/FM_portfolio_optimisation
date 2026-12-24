# FM_portfolio_optimisation: building portfolios from data (Day 5)

Day 5 of the Financial Modelling course, a six-day taught course for people who work or want to
work in finance and are new to Python. You start from ten years of prices for ten large ASX shares,
a bond ETF and a gold ETF, and turn them into the inputs a portfolio model needs: expected returns,
volatilities and a covariance matrix. You work the two-asset case by hand, then use an
**optimiser** to find the minimum-variance portfolio, the maximum-Sharpe portfolio and the
efficient frontier for all twelve assets. The last notebook shows what goes wrong: the inputs are
noisy estimates, the weights the optimiser chooses change a great deal from one period to the next,
and the diversification that the covariance matrix promises can disappear. The day ends with an AI
session in which you ask for a plan before any code, and review the result as you would a
colleague's work.

## The six days

| Day | Repository | Subject |
|---|---|---|
| 1 | [FM_intro](https://github.com/howesrichard/FM_intro) | Python, pandas and Git: the tools for the rest of the course |
| 2 | [FM_equity_research](https://github.com/howesrichard/FM_equity_research) | Data and valuation: prices, financial statements, a discounted cash flow model, Excel and a PDF report |
| 3 | [FM_yield_curve](https://github.com/howesrichard/FM_yield_curve) | Classes, bank bills and bonds, and a zero curve bootstrapped from market yields |
| 4 | [FM_momentum](https://github.com/howesrichard/FM_momentum) | Backtesting done properly, with momentum as the case study |
| **5 (today)** | **[FM_portfolio_optimisation](https://github.com/howesrichard/FM_portfolio_optimisation)** | **Building portfolios from data, and what goes wrong** |
| 6 | [FM_options](https://github.com/howesrichard/FM_options) | Pricing options three ways, and an introduction to machine learning |

## Before the day

- **Pre-work**: the [FM_intro app](https://howesrichard.github.io/FM_intro/python_basics_app/), completed before
  Day 1: functions, loops, lists and dictionaries, the terminal and Git.
- **Day 1 (FM_intro)**: your own module, `try` and `except`, pandas and NumPy basics, charts.
- **Day 2 (FM_equity_research)**: `assert` and `raise`, adjusted prices, annualised volatility.
- **Day 3 (FM_yield_curve)**: numerical root finding with SciPy, why bond prices fall when yields
  rise, `pytest`, and instruction files for an AI assistant.
- **Day 4 (FM_momentum)**: `shift` and `rolling`, `fig, ax`, look-ahead and survivorship bias, short
  selling, drawdown, the Sharpe ratio, and delegating a task to an agent.

Classes are not used today: everything is written as functions. There is nothing to prepare for Day 5
itself.

## What you will be able to do by the end of the day

1. Turn a price table into the inputs of a portfolio model (expected returns and a covariance
   matrix), annualised, and say how uncertain the expected returns are.
2. Compute the return and risk of a portfolio with `w @ mu` and `np.sqrt(w @ cov @ w)`, and explain
   what correlation does to a two-asset portfolio.
3. Find minimum-variance and maximum-Sharpe portfolios with `scipy.optimize.minimize`, read
   `result.success`, and trace an efficient frontier with constraints.
4. Show with a split sample why an in-sample optimum disappoints out of sample, and name three
   simple remedies.
5. Plan a change with an AI agent before it writes code, and review its work as you would a
   colleague's.

## Run sheet

Times are a guide, and the instructor may move them.

| Time | Min | Activity | Notebook and section |
|---|---|---|---|
| 09:00 | 15 | Opening: quiz on Day 4, today's outcomes | |
| 09:15 | 14 | The question for today; the data; check and clean | Notebook 1, sections 1 to 3 |
| 09:29 | 6 | Simple returns add across assets | Notebook 1, section 4 |
| 09:35 | 7 | Annualising, and how good the estimate is (ends with 3 minutes **hands-on**) | Notebook 1, section 5 |
| 09:42 | 11 | NumPy for matrices: shapes, `axis=`, broadcasting, `@` | Notebook 1, section 6 |
| 09:53 | 13 | Covariance and correlation; a first portfolio; into the module | Notebook 1, sections 7 to 9 |
| 10:06 | 17 | **Hands-on**: the highest and lowest correlations; a 60/40 portfolio | Notebook 1, exercises 1 and 2 |
| 10:23 | 7 | Time in hand | |
| 10:30 | 15 | *Break* | |
| 10:45 | 11 | Two assets, one formula; the function | Notebook 2, sections 1 and 2 |
| 10:56 | 5 | **Hands-on**: a 30/70 mix by hand | Notebook 2, exercise 1 |
| 11:01 | 19 | The opportunity set, the minimum-variance weight, what correlation does, CBA and BHP | Notebook 2, sections 3 to 6 |
| 11:20 | 8 | **Hands-on**: Wesfarmers and Woolworths | Notebook 2, exercise 2 |
| 11:28 | 5 | The Sharpe ratio with a risk-free rate | Notebook 2, section 7 |
| 11:33 | 14 | N assets in matrix form (ends with 3 minutes **hands-on**: a portfolio of your own) | Notebook 3, section 1 |
| 11:47 | 12 | What the theory assumes; twelve assets by simulation | Notebook 3, sections 2 and 3 |
| 11:59 | 15 | An optimiser: minimum variance (ends with 5 minutes **hands-on**: no asset above 50%) | Notebook 3, section 4 |
| 12:14 | 7 | Maximum Sharpe, and why these weights | Notebook 3, section 5 |
| 12:21 | 9 | Time in hand | |
| 12:30 | 60 | *Lunch* | |
| 13:30 | 10 | The efficient frontier (ends with 3 minutes **hands-on**: a portfolio that expects 10%) | Notebook 3, section 6 |
| 13:40 | 11 | The capital market line; constraints change the answer | Notebook 3, sections 7 and 8 |
| 13:51 | 45 | **Lab**: does a diversifier earn its place? | Day 5 Lab 1 |
| 14:36 | 16 | The inputs are estimates; split the sample; two halves, two "optimal" portfolios | Notebook 4, sections 1 to 3 |
| 14:52 | 8 | Time in hand | |
| 15:00 | 15 | *Break* | |
| 15:15 | 9 | Out of sample (4 minutes **hands-on**) | Notebook 4, section 4 |
| 15:24 | 3 | Perturb one input | Notebook 4, section 5 |
| 15:27 | 6 | Simple remedies (4 minutes **hands-on**: a tighter cap) | Notebook 4, section 6 |
| 15:33 | 7 | When bonds stopped cushioning shares; what a careful analyst does | Notebook 4, sections 7 and 8 |
| 15:40 | 52 | **AI session 4**: plan first, then review like a colleague | [ai_session/](ai_session/AI_4_plan_then_review.ipynb) |
| 16:32 | 13 | Time in hand | |
| 16:45 | 15 | Wrap-up, exit ticket, and a first look at the words of Day 6 | |

## Contents

Every notebook has a **Part A, in class**, and a **Part B, going further**, for after class.
Part A runs on its own, and nothing later in the day depends on a Part B. Exercises and hands-on
steps have collapsed solutions. The after-class times are estimates and include the exercises.

| Notebook | In class (Part A) | Min | Going further (Part B) | Min |
|---|---|---|---|---|
| [1_from_prices_to_inputs.ipynb](1_from_prices_to_inputs.ipynb) | Loading and checking the price file, simple returns, annualising, how uncertain an average return is, NumPy for matrices, covariance and correlation, a first portfolio | 68 | The live download, log returns across time, arithmetic mean against compound growth, covariance by hand | 45 |
| [2_two_assets_by_hand.ipynb](2_two_assets_by_hand.ipynb) | Return and risk of a two-asset portfolio, the minimum-variance weight, what correlation does, the Sharpe ratio with a risk-free rate | 48 | From sums to matrices, correlations of -1 and +1 | 50 |
| [3_many_assets_and_the_efficient_frontier.ipynb](3_many_assets_and_the_efficient_frontier.ipynb) | Matrix form, the feasible set by simulation, `scipy.optimize.minimize`, minimum variance, maximum Sharpe, the efficient frontier, the capital market line, constraints | 69 | The four functions written out, three assets, how close simulation gets, what the frontier portfolios hold, other risk-free rates and what the line is called, adding diversifiers, closed forms | 110 |
| [4_what_goes_wrong.ipynb](4_what_goes_wrong.ipynb) | Estimation error, a split sample, in-sample against out-of-sample results, weight caps and an equal-weight benchmark, bonds and shares in 2021 to 2022 | 41 | Ranking two shares, a model check, a change to gold's expected return and 200 perturbed inputs, which input matters more, more on the episode, a walk-forward test | 90 |
| [ai_session/AI_4_plan_then_review.ipynb](ai_session/AI_4_plan_then_review.ipynb) | A plan before code, delegating within limits, a review checklist, recalled against computed numbers | 52 | Reviewing three versions of one function, writing the test that was missing | 35 |

If you have time for one thing after class, do exercise 5 of notebook 4, a walk-forward test. It is
the fairest test of the day's method.

## The lab

**Day 5 Lab 1: does a diversifier earn its place?** (13:51, 45 minutes, in pairs). You compare three
lists of assets (ten shares; the shares and a bond fund; the shares, the bond fund and gold), draw
their efficient frontiers, add a cap, and check whether the correlation behind the answer stayed
put. The labs are not in this repository. The instructor distributes the lab on the day; save it in
this repository's top folder, beside `portfolio_tools.py`, so that its imports work. Git ignores it
there, so your answers are not committed by accident.

## The AI session

**AI session 4: plan first, then review like a colleague** (15:40, 52 minutes), in
[ai_session/](ai_session/AI_4_plan_then_review.ipynb). You ask GitHub Copilot for a plan, edit it, hand
it to an agent, and review the work with a [checklist](ai_session/REVIEW_CHECKLIST.md) and with tests
written beforehand. Then you compare three numbers an assistant recalls with the same numbers computed
from a file. The folder also holds three finished versions of the function to review, so the session
can be done without Copilot. The file
[.github/copilot-instructions.md](.github/copilot-instructions.md) holds this repository's
conventions for an AI assistant.

## Using AI assistants

**Using AI assistants.** On Day 1 you were asked not to use AI coding assistants. From Day 2
onward you may use them, for example GitHub Copilot or a chat assistant, on two conditions. You must
understand your code and be able to explain any line of it when asked. And anything you submit must
say how you used AI: which tool, for what, and how you checked the result. Never paste API keys,
passwords or other people's personal information into an assistant.

Today's AI session, at 15:40, is about agreeing a plan before any code is written and reviewing the
work afterwards.

## Getting started in a Codespace

1. **Open this repository in a Codespace.** On the repository page click the green **Code**
   button, choose the **Codespaces** tab, then **Create codespace on main**. It takes a minute
   or two to start, and it installs the libraries in `requirements.txt` for you.
2. **Open the first notebook**, `1_from_prices_to_inputs.ipynb`. When VS Code asks for a kernel,
   choose **Python 3**.
3. **If an import fails** with `ModuleNotFoundError`, open a terminal
   (menu **Terminal > New Terminal**), run the line below, then restart the kernel.

   ```bash
   pip install -r requirements.txt
   ```

## Data

The notebooks read one committed file, `data/asx_prices.csv`: daily adjusted closing prices in
Australian dollars for twelve ASX-listed assets from 31 December 2015 to 31 December 2025,
downloaded from Yahoo Finance. Because the file is committed, the notebooks run without an internet
connection and everyone gets the same numbers. Notebook 1 can also download live prices. The switch
is off by default, and notebook 1, section G1, explains it.

The day uses one risk-free rate, 2.0% a year: the average of the Reserve Bank of Australia's cash
rate target over the same ten years. Sources, column descriptions and caveats are in
[data/README.md](data/README.md).

## The modules, tests and tools

[portfolio_tools.py](portfolio_tools.py) is the day's module, imported with
`import portfolio_tools as pt`. The notebooks build or explain its functions step by step, then call
them from there.

**Tests.** The [tests/](tests/) folder holds `pytest` tests of the module and of the numbers quoted in
the notebooks. Run them from the repository folder with:

```bash
python3 -m pytest
```

The AI session has its own test file, which fails until the function it tests has been written. The
command above does not run it. The session says how to.

**Tools.** The [tools/](tools/) folder is for the people who maintain the course. One script built the
data file, and two check the notebooks: that Part A runs without Part B, and that every pointer to a
section or an exercise resolves. You do not need to run any of them.

Your own files, such as saved charts, can go in a folder called `output/`, which Git ignores.

## Getting help

- **`ModuleNotFoundError`**: run `pip install -r requirements.txt` in the terminal, then restart
  the kernel. If the missing module is `portfolio_tools`, check that the notebook is still in the
  top folder of the repository, next to `portfolio_tools.py`.
- **`NameError` after a break**: the kernel has stopped. Run every cell above the one you are on.
- **"My numbers differ from the notebook"**: check that `USE_LIVE_DATA` is `False` in notebook 1.
  Live prices give different numbers, and notebook 1 then skips its checks against the snapshot.
  Results that use random numbers can also differ slightly between versions of NumPy; the notebooks
  say "about" where that applies.
- **`RuntimeError: Optimiser did not converge`**: the optimiser could not find a portfolio that
  meets your constraints, for example a target return that no allowed portfolio can reach. Check
  the target and the bounds.
- **`ValueError: max_weight is too small`**: the cap is so low that the weights cannot sum to 1.
  With twelve assets the cap must be at least 1/12.
- **A cell gives a strange result**: run **Restart Kernel and Run All** so the cells run in
  order.
- **An error you do not understand**: read the last line of the traceback first (Day 1).
- Otherwise ask the instructor, or the person next to you.

## Glossary additions

Terms new today. They add to the glossaries of the earlier days. The basics (ticker, library, module,
notebook, Codespace) are in the FM_intro README.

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
| **expected return** | The mean of the distribution of next period's return. Unknown; today it is estimated by the historical mean return times 252. |
| **covariance matrix** | Table of covariances between every pair of assets; variances on the diagonal. |
| **weights** | Fractions of portfolio value in each asset, summing to 1. A negative weight is a short position. |
| **long-only** | Every weight is zero or positive. |
| **feasible set** | Every risk and return combination that some allowed portfolio achieves. |
| **efficient frontier** | The feasible portfolios with the highest expected return for their volatility. |
| **minimum-variance portfolio** | The feasible portfolio with the lowest volatility. |
| **risk-free rate** | The return on an asset with no risk over the period. Today: 2.0% a year (average RBA cash rate target, 2016 to 2025). |
| **Sharpe ratio** | (expected return - risk-free rate) / volatility, all annual. The same formula as Day 4, applied to expected returns and with a risk-free rate of 2.0% in place of zero. |
| **tangency (maximum-Sharpe) portfolio** | The risky portfolio with the highest Sharpe ratio. |
| **capital market line** | The line from the risk-free asset through the tangency portfolio, when that portfolio is the market portfolio. |
| **estimation error** | The difference between an input estimated from data and its true value. |
| **in-sample, out-of-sample** | In-sample: the data used to make a choice, such as a rule, its parameters or a portfolio. Out-of-sample: data that the choice never saw. |
| **ETF** | Exchange-traded fund: a fund whose units trade on the exchange like a share. |
| **weight cap** | An upper limit on every weight, such as 25%. |
| **universe** | The list of assets a portfolio may be chosen from. |
| **scope** (of a delegated task) | What an agent has been asked to do and which files it may change. Anything beyond that is a question for the review. |

## Renamed in the six-day refit

In December 2026 the repository was refitted from self-study to one taught day. The four notebooks
kept their file names, and each was split into Part A and Part B. Use these tables to follow an older
reference. Sections that are not listed kept their numbers.

| Notebook | Old section: new section |
|---|---|
| `1_from_prices_to_inputs.ipynb` | 1 to 9: unchanged, except that "The live route" in 2 is G1, "Log returns add across time" in 4 is G2, and "Arithmetic mean against compound growth" in 5, with the table of every estimate, is G3, and "Covariance by hand" in 6 is G4 |
| `2_two_assets_by_hand.ipynb` | 1 to 6: unchanged, except that the limiting cases in 5 are G2; 7: G1; 8: 7 |
| `3_many_assets_and_the_efficient_frontier.ipynb` | 1: 1, with the functions written out in G1; 2: 2; 3: G2, with the definition of the feasible set and the random weights in 3; 4: 3, with the uniform shortcut in G2; 5: 4; 6: 5; 7: G3; 8: 6 and G4; 9: 7 and G5 (with "What to call the line"); 10: 8; 11: G6; 12: `ai_session/AI_4_plan_then_review.ipynb`; 13: G7 |
| `4_what_goes_wrong.ipynb` | 1 to 8: unchanged, except that the comparison of 45 pairs of shares in 1 is G1, the model check in 4 is G2, the change to gold's expected return and "Many at once" in 5, with the capped trials in 6, are G3, "Which input matters more?" in 5 is G4, and three parts of 7 (falling together, the caveat about the basket, the outside facts) are G5 |

| Old exercises | New exercises |
|---|---|
| Notebook 1: 1, 2, 3, 4, 5 | 3, 1, 4, 5, 2 |
| Notebooks 2, 3 and 4 | unchanged |

The module, its public names and the data file kept their names.

## Licence

MIT. See [LICENSE](LICENSE).
