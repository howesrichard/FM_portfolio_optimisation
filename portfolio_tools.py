"""Portfolio helper functions for FM_portfolio_optimisation (week 5).

Each function is written and explained in one of the notebooks, then imported from here
by the notebooks that follow:  import portfolio_tools as pt

Conventions used by every function:
- returns, expected returns (mu), volatilities and the risk-free rate (risk_free_rate) are
  decimals per year (0.08 means 8% a year) unless the name says "daily";
- weights are fractions of portfolio value that sum to 1;
- cov is the annualised covariance matrix of simple returns;
- inputs may be pandas objects or NumPy arrays; the calculations use NumPy arrays.

A name that starts with an underscore (for example _solve) is a helper for the other
functions in this file. It is not meant to be called from a notebook.
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252

ASX_TICKERS = ["BHP", "CBA", "CSL", "MQG", "RIO", "TCL", "TLS", "WDS", "WES", "WOW", "VAF", "GOLD"]
SHARE_TICKERS = ["BHP", "CBA", "CSL", "MQG", "RIO", "TCL", "TLS", "WDS", "WES", "WOW"]
SNAPSHOT_START = "2015-12-31"
SNAPSHOT_END = "2025-12-31"

# Average RBA cash rate target, January 2016 to December 2025 (1.97%, rounded to 2.0%).
# Source: RBA statistical table F1.1, monthly averages, published 1 December 2026.
RISK_FREE_RATE = 0.02

# The data folder, found from this file's own location, so that load_prices() works
# whatever the working directory is.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ----------------------------------------------------------------------------
# Notebook 1: from prices to inputs
# ----------------------------------------------------------------------------

def load_prices(path=None):
    """Read the committed price snapshot. Missing values are NOT filled: call `.ffill()` on the result.

    path : path to a CSV file with a "Date" column and one price column per asset.
           If None, data/asx_prices.csv next to this module is read (see DATA_DIR).
    Returns a DataFrame of adjusted closing prices in AUD: one row per ASX trading day
    (DatetimeIndex named "Date"), one float column per ticker, exactly as in the file.
    For the committed snapshot the shape is (2531, 12) and two prices are missing.
    Raises FileNotFoundError (from pandas) if the file is missing.
    """
    if path is None:
        path = os.path.join(DATA_DIR, "asx_prices.csv")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def download_asx_prices(codes, start, end):
    """Download adjusted closing prices from Yahoo Finance for ASX codes. Missing values are NOT filled.

    codes : list of ASX codes without the ".AX" suffix, for example ["BHP", "CBA"].
            The function adds ".AX" itself, so do not pass "BHP.AX".
    start, end : "YYYY-MM-DD" strings; end is not included (the yfinance rule)
    Returns a DataFrame laid out like load_prices(): DatetimeIndex named "Date", prices in
    AUD, columns named by ASX code in the order of `codes` (yfinance returns them in
    alphabetical order; this function puts them back in the order you asked for).
    Raises RuntimeError if Yahoo returns no rows. Other yfinance errors are passed on.
    Needs an internet connection; the notebooks use load_prices() by default.
    """
    import yfinance as yf   # imported here so the rest of the module works without it

    yahoo_tickers = [code + ".AX" for code in codes]
    raw = yf.download(yahoo_tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data; use load_prices() instead.")
    prices = raw["Close"][yahoo_tickers]
    prices.columns = list(codes)
    prices.index.name = "Date"
    return prices


def simple_returns(prices):
    """Daily simple returns P_t / P_(t-1) - 1, first row dropped.

    prices : DataFrame of prices with no missing values (forward-fill first)
    Returns a DataFrame with one row fewer than prices. Any row that still contains a
    missing value is dropped as well.
    """
    return prices.pct_change().dropna()


def log_returns(prices):
    """Daily log returns ln(P_t / P_(t-1)), first row dropped.

    prices : DataFrame of prices with no missing values (forward-fill first)
    Returns a DataFrame with one row fewer than prices. Any row that still contains a
    missing value is dropped as well.
    """
    return np.log(prices / prices.shift(1)).dropna()


def estimate_inputs(returns, periods_per_year=TRADING_DAYS):
    """Annualised expected returns and covariance matrix from periodic simple returns.

    returns : DataFrame of simple returns, one column per asset, one row per period
    periods_per_year : number of periods in a year (252 for daily returns)
    Returns (mu, cov): mu is a Series (mean return x periods_per_year), cov is a
    DataFrame (sample covariance, ddof=1, x periods_per_year). Both are decimals per year.
    """
    mu = returns.mean() * periods_per_year
    cov = returns.cov() * periods_per_year
    return mu, cov


def cov_from_vols_and_corr(vols, corr):
    """Covariance matrix from volatilities and a correlation matrix: cov_ij = vol_i vol_j corr_ij.

    vols : n volatilities (decimals)
    corr : n x n correlation matrix
    Returns an n x n NumPy array. Raises ValueError if corr is not n x n.
    """
    vols = np.asarray(vols, dtype=float)
    corr = np.asarray(corr, dtype=float)
    if corr.shape != (len(vols), len(vols)):
        raise ValueError("corr must be a square matrix with one row per volatility.")
    return np.outer(vols, vols) * corr


# ----------------------------------------------------------------------------
# Notebook 2: two assets
# ----------------------------------------------------------------------------

def two_asset_portfolio(r1, r2, sigma1, sigma2, rho, weights=None):
    """Expected return and volatility of mixes of two assets.

    r1, r2 : expected returns of asset 1 and asset 2 (decimals per year)
    sigma1, sigma2 : their volatilities (decimals per year)
    rho : correlation between the two assets, from -1 to 1
    weights : array of weights in asset 1 (asset 2 gets 1 - weight). If None, 101 evenly
              spaced weights from 0 to 1 are used. Weights outside 0 to 1 are allowed and
              mean a short position in one of the assets.
    Returns (weights, returns, volatilities) as arrays of equal length.
    """
    if weights is None:
        weights = np.linspace(0, 1, 101)
    weights = np.asarray(weights, dtype=float)
    returns = weights * r1 + (1 - weights) * r2
    variances = (
        (weights * sigma1) ** 2
        + ((1 - weights) * sigma2) ** 2
        + 2 * weights * (1 - weights) * sigma1 * sigma2 * rho
    )
    return weights, returns, np.sqrt(variances)


def two_asset_min_variance_weight(sigma1, sigma2, rho):
    """Weight in asset 1 of the two-asset minimum-variance portfolio (short sales allowed).

    w1 = (sigma2^2 - rho sigma1 sigma2) / (sigma1^2 + sigma2^2 - 2 rho sigma1 sigma2)
    The result can be negative or above 1, which means a short position in one asset.
    Raises ValueError when the denominator is zero (rho = 1 and sigma1 = sigma2).
    """
    denominator = sigma1 ** 2 + sigma2 ** 2 - 2 * rho * sigma1 * sigma2
    if np.isclose(denominator, 0):
        raise ValueError("The two assets are identical in risk and perfectly correlated.")
    return (sigma2 ** 2 - rho * sigma1 * sigma2) / denominator


# ----------------------------------------------------------------------------
# Notebook 3: many assets
# ----------------------------------------------------------------------------

def portfolio_return(weights, mu):
    """Expected portfolio return w'mu.

    weights : one portfolio (1-D, length n) or many (2-D, shape (m, n), one row each)
    mu : n expected returns (decimals per year)
    Returns a float for one portfolio or an array of length m for many. NumPy raises a
    ValueError if the number of weights does not match the number of assets.
    """
    return np.asarray(weights) @ np.asarray(mu)


def portfolio_volatility(weights, cov):
    """Portfolio volatility sqrt(w' cov w).

    weights : one portfolio (1-D, length n) or many (2-D, shape (m, n), one row each)
    cov : n x n annualised covariance matrix
    Returns a float for one portfolio or an array of length m for many. NumPy raises a
    ValueError if the number of weights does not match the size of cov.
    """
    weights = np.asarray(weights)
    cov = np.asarray(cov)
    if weights.ndim == 1:
        return np.sqrt(weights @ cov @ weights)
    return np.sqrt(np.sum((weights @ cov) * weights, axis=1))


def portfolio_sharpe_ratio(weights, mu, cov, risk_free_rate):
    """Sharpe ratio (w'mu - risk_free_rate) / sqrt(w' cov w) from weights and estimated inputs.

    weights : one portfolio (1-D) or many (2-D, one row each)
    mu, cov : expected returns and covariance matrix (decimals per year)
    risk_free_rate : decimal per year. There is no default: always say which rate you mean.
    Returns a float or an array. (Week 4's sharpe_ratio is a different function: it takes
    a series of realised returns.)
    """
    return (portfolio_return(weights, mu) - risk_free_rate) / portfolio_volatility(weights, cov)


def portfolio_stats(weights, mu, cov, risk_free_rate):
    """Return the tuple (expected return, volatility, Sharpe ratio) for one or many portfolios.

    Arguments as for portfolio_sharpe_ratio. Each element of the tuple is a float for one
    portfolio or an array for many.
    """
    expected = portfolio_return(weights, mu)
    volatility = portfolio_volatility(weights, cov)
    return expected, volatility, (expected - risk_free_rate) / volatility


def sample_weights(n_assets, n_portfolios, rng, alpha=1.0):
    """Random long-only weights from a Dirichlet distribution.

    rng : a NumPy Generator from np.random.default_rng(seed), always passed in
    alpha : concentration. 1.0 is uniform over all long-only weights; below 1 pushes
            portfolios towards a few assets; above 1 pushes them towards equal weights.
    Returns an array of shape (n_portfolios, n_assets); every row is >= 0 and sums to 1.
    Raises ValueError if alpha is not positive.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    return rng.dirichlet(alpha * np.ones(n_assets), size=n_portfolios)


def _weight_bounds(n_assets, min_weight, max_weight):
    """Helper: the list of (min, max) pairs for the optimiser, one pair per asset.

    Raises ValueError if the bounds make it impossible for the weights to sum to 1.
    None for a bound means no bound on that side.
    """
    if max_weight is not None and max_weight * n_assets < 1 - 1e-12:
        raise ValueError("max_weight is too small: the weights could not sum to 1.")
    if min_weight is not None and min_weight * n_assets > 1 + 1e-12:
        raise ValueError("min_weight is too large: the weights could not sum to 1.")
    return [(min_weight, max_weight)] * n_assets


def _weights_sum_to_one(weights):
    """Helper: equality constraint for the optimiser. Zero when the weights sum to 1."""
    return np.sum(weights) - 1.0


def _solve(objective, n_assets, bounds, constraints):
    """Helper: minimise objective(weights) with SLSQP, starting from equal weights.

    Returns the weights as a 1-D array. Raises RuntimeError if the optimiser does not
    converge, so that a failed search never returns a silent guess.
    """
    start = np.ones(n_assets) / n_assets
    result = minimize(objective, start, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success:
        raise RuntimeError("Optimiser did not converge: " + result.message)
    return result.x


def min_variance_weights(cov, min_weight=0.0, max_weight=1.0):
    """Weights of the minimum-variance portfolio.

    cov : n x n annualised covariance matrix
    min_weight, max_weight : bounds applied to every weight. The defaults (0, 1) mean
        long-only with no cap. max_weight=0.25 caps each asset at 25%. min_weight=None
        and max_weight=None remove the bounds, which allows short selling.
    Returns a 1-D array in the column order of cov. Raises ValueError if the bounds make
    it impossible for the weights to sum to 1, and RuntimeError if the optimiser fails.
    """
    cov = np.asarray(cov)
    n_assets = cov.shape[0]

    def variance(weights):
        return weights @ cov @ weights

    constraints = [{"type": "eq", "fun": _weights_sum_to_one}]
    return _solve(variance, n_assets, _weight_bounds(n_assets, min_weight, max_weight), constraints)


def max_sharpe_weights(mu, cov, risk_free_rate, min_weight=0.0, max_weight=1.0):
    """Weights of the maximum-Sharpe (tangency) portfolio.

    mu : n expected returns (decimals per year)
    cov : n x n annualised covariance matrix, assets in the same order as mu
    risk_free_rate : decimal per year
    min_weight, max_weight : bounds applied to every weight, as in min_variance_weights
    Returns a 1-D array in the order of mu. Raises ValueError if the bounds make it
    impossible for the weights to sum to 1, and RuntimeError if the optimiser fails.
    """
    mu = np.asarray(mu)
    cov = np.asarray(cov)
    n_assets = len(mu)

    def negative_sharpe(weights):
        return -(weights @ mu - risk_free_rate) / np.sqrt(weights @ cov @ weights)

    constraints = [{"type": "eq", "fun": _weights_sum_to_one}]
    return _solve(negative_sharpe, n_assets, _weight_bounds(n_assets, min_weight, max_weight), constraints)


def target_return_weights(mu, cov, target_return, min_weight=0.0, max_weight=1.0):
    """Minimum-variance weights among portfolios whose expected return equals target_return.

    mu, cov : expected returns and covariance matrix (decimals per year), same asset order
    target_return : the required expected return w'mu (decimal per year)
    min_weight, max_weight : bounds applied to every weight, as in min_variance_weights
    Returns a 1-D array in the order of mu. Raises ValueError if the bounds make it
    impossible for the weights to sum to 1, and RuntimeError if the optimiser fails,
    which is what happens when no allowed portfolio reaches the target.
    """
    mu = np.asarray(mu)
    cov = np.asarray(cov)
    n_assets = len(mu)

    def variance(weights):
        return weights @ cov @ weights

    def hits_target(weights):
        return weights @ mu - target_return

    constraints = [{"type": "eq", "fun": _weights_sum_to_one}, {"type": "eq", "fun": hits_target}]
    return _solve(variance, n_assets, _weight_bounds(n_assets, min_weight, max_weight), constraints)


def efficient_frontier(mu, cov, n_points=40, min_weight=0.0, max_weight=1.0):
    """Trace the efficient frontier from the minimum-variance portfolio upward.

    mu, cov : expected returns and covariance matrix (decimals per year), same asset order
    n_points : number of portfolios along the frontier
    min_weight, max_weight : bounds applied to every weight, as in min_variance_weights
    Returns a DataFrame with n_points rows and columns "return", "volatility", then one
    weight column per asset (named from mu's index when mu is a Series, else w0, w1, ...).
    The rows run from the minimum-variance portfolio up to the highest expected return
    the bounds allow. Errors as for target_return_weights.
    """
    names = list(mu.index) if isinstance(mu, pd.Series) else [f"w{i}" for i in range(len(mu))]
    mu_array = np.asarray(mu)
    cov_array = np.asarray(cov)
    start_weights = min_variance_weights(cov_array, min_weight, max_weight)
    lowest = start_weights @ mu_array
    if max_weight is None or min_weight is None or min_weight < 0:
        highest = mu_array.max()
    else:
        # highest attainable return inside the bounds: start every asset at min_weight,
        # then give the spare weight to the best assets, each up to max_weight
        spare = 1.0 - min_weight * len(mu_array)
        highest = min_weight * mu_array.sum()
        for position in np.argsort(mu_array)[::-1]:
            extra = min(max_weight - min_weight, spare)
            highest += extra * mu_array[position]
            spare -= extra
            if spare <= 1e-12:
                break
    rows = []
    for target in np.linspace(lowest, highest, n_points):
        weights = target_return_weights(mu_array, cov_array, target, min_weight, max_weight)
        rows.append([target, portfolio_volatility(weights, cov_array)] + list(weights))
    return pd.DataFrame(rows, columns=["return", "volatility"] + names)


# ----------------------------------------------------------------------------
# Notebook 3, "Going further": closed forms with short sales allowed
# ----------------------------------------------------------------------------

def closed_form_min_variance(cov):
    """Global minimum-variance weights with no bounds: inv(cov) 1 / (1' inv(cov) 1).

    cov : n x n annualised covariance matrix
    Returns a 1-D array that sums to 1; weights can be negative (short positions).
    Raises numpy.linalg.LinAlgError if cov is singular.
    """
    cov = np.asarray(cov)
    ones = np.ones(cov.shape[0])
    raw = np.linalg.solve(cov, ones)
    return raw / raw.sum()


def closed_form_tangency(mu, cov, risk_free_rate):
    """Tangency weights with no bounds: inv(cov)(mu - risk_free_rate) scaled to sum to 1.

    mu, cov : expected returns and covariance matrix (decimals per year), same asset order
    risk_free_rate : decimal per year
    Returns a 1-D array that sums to 1; weights can be negative (short positions).
    Raises ValueError when the minimum-variance portfolio's return is not above
    risk_free_rate, because then no maximum-Sharpe portfolio exists and the formula
    returns the wrong branch.
    """
    mu = np.asarray(mu)
    cov = np.asarray(cov)
    raw = np.linalg.solve(cov, mu - risk_free_rate)
    if raw.sum() <= 0:
        raise ValueError("Minimum-variance return is not above the risk-free rate: no tangency portfolio exists.")
    return raw / raw.sum()
