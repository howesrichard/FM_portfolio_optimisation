"""Reference values from the committed snapshot. Run from the repository root with:  python3 -m pytest

These tests pin the numbers the notebooks quote. They use the standard opening cell of
notebooks 2 to 4. Nothing here depends on random numbers. If the snapshot in data/ is
ever refreshed these values change, and the notebooks have to be rerun and reworded.
"""
import numpy as np
import pandas as pd
import pytest

import portfolio_tools as pt

prices = pt.load_prices().ffill()
returns = pt.simple_returns(prices)
mu, cov = pt.estimate_inputs(returns)
vols = pd.Series(np.sqrt(np.diag(cov)), index=mu.index)
corr = returns.corr()
tickers = list(mu.index)
rf = pt.RISK_FREE_RATE


def weights_in_per_cent(weights):
    return pd.Series(weights * 100, index=tickers)


def test_constants():
    assert pt.TRADING_DAYS == 252
    assert pt.RISK_FREE_RATE == 0.02
    assert pt.ASX_TICKERS == ["BHP", "CBA", "CSL", "MQG", "RIO", "TCL", "TLS", "WDS", "WES", "WOW", "VAF", "GOLD"]
    assert pt.SHARE_TICKERS == pt.ASX_TICKERS[:10]
    assert str(prices.index[0].date()) == pt.SNAPSHOT_START
    assert str(prices.index[-1].date()) == pt.SNAPSHOT_END


def test_missing_values_are_where_the_data_readme_says():
    raw = pt.load_prices()
    missing = raw.isna().sum()
    assert missing["VAF"] == 1 and missing["GOLD"] == 1 and missing.sum() == 2
    assert list(raw.index[raw.isna().any(axis=1)].strftime("%Y-%m-%d")) == ["2025-10-24"]


def test_returns_shape_and_first_values():
    assert returns.shape == (2530, 12)
    assert str(returns.index[0].date()) == "2016-01-04"
    assert np.allclose(returns["BHP"].iloc[:2], [-0.003357, -0.012360], atol=5e-7)
    log_returns = pt.log_returns(prices)
    assert log_returns.shape == (2530, 12)
    assert np.allclose(log_returns["BHP"].iloc[:2], [-0.003363, -0.012437], atol=5e-7)
    assert np.isclose(np.exp(log_returns["BHP"].sum()), prices["BHP"].iloc[-1] / prices["BHP"].iloc[0])


def test_inputs_table():
    expected_mu = [20.92, 13.05, 9.31, 16.30, 21.89, 9.38, 5.50, 8.15, 17.24, 8.75, 1.92, 15.67]
    expected_vol = [27.94, 21.60, 24.63, 25.51, 26.53, 20.22, 18.91, 29.22, 20.47, 19.41, 4.21, 15.15]
    assert list(mu.index) == pt.ASX_TICKERS
    assert np.allclose(mu * 100, expected_mu, atol=0.005)
    assert np.allclose(vols * 100, expected_vol, atol=0.005)
    assert np.allclose(cov, pt.cov_from_vols_and_corr(vols, corr))


def test_correlations():
    assert round(corr.loc["BHP", "RIO"], 3) == 0.844
    assert round(corr.loc["MQG", "GOLD"], 3) == -0.282
    assert round(corr.loc["BHP", "CBA"], 3) == 0.358


def test_equal_weight_portfolio():
    w_equal = np.ones(12) / 12
    expected, volatility, sharpe = pt.portfolio_stats(w_equal, mu, cov, rf)
    assert round(expected * 100, 2) == 12.34
    assert round(volatility * 100, 2) == 12.24
    assert round(sharpe, 3) == 0.845
    assert np.isclose(sharpe, pt.portfolio_sharpe_ratio(w_equal, mu, cov, rf))
    daily = returns.values @ w_equal
    assert np.isclose(daily.mean() * 252, expected)
    assert np.isclose(daily.std(ddof=1) * np.sqrt(252), volatility)


def test_two_asset_cba_bhp():
    weight_bhp = pt.two_asset_min_variance_weight(vols["BHP"], vols["CBA"], corr.loc["BHP", "CBA"])
    assert round(weight_bhp * 100, 2) == 30.74
    _, mix_return, mix_vol = pt.two_asset_portfolio(mu["BHP"], mu["CBA"], vols["BHP"], vols["CBA"],
                                                    corr.loc["BHP", "CBA"], weights=[weight_bhp, 0.5])
    assert np.allclose(mix_return * 100, [15.47, 16.99], atol=0.005)
    assert np.allclose(mix_vol * 100, [19.73, 20.49], atol=0.005)


def test_min_variance_long_only():
    weights = pt.min_variance_weights(cov)
    assert np.isclose(weights.sum(), 1)
    assert (weights >= -1e-9).all()
    in_per_cent = weights_in_per_cent(weights)
    expected = {"VAF": 89.27, "GOLD": 2.57, "RIO": 2.22, "WOW": 1.69, "TLS": 1.58, "WDS": 1.42, "CBA": 1.25}
    for ticker in tickers:
        assert abs(in_per_cent[ticker] - expected.get(ticker, 0.0)) < 0.01
    expected_return, volatility, sharpe = pt.portfolio_stats(weights, mu, cov, rf)
    assert round(expected_return * 100, 2) == 3.11
    assert round(volatility * 100, 2) == 4.00
    # 0.27848 sits close to a rounding boundary, so compare with a tolerance and not after rounding
    assert abs(sharpe - 0.27848) < 0.0002


def test_max_sharpe_long_only():
    weights = pt.max_sharpe_weights(mu, cov, rf)
    assert np.isclose(weights.sum(), 1)
    assert (weights >= -1e-9).all()
    in_per_cent = weights_in_per_cent(weights)
    expected = {"GOLD": 53.11, "WES": 17.64, "RIO": 16.55, "MQG": 9.84, "CBA": 2.86}
    for ticker in tickers:
        assert abs(in_per_cent[ticker] - expected.get(ticker, 0.0)) < 0.01
    expected_return, volatility, sharpe = pt.portfolio_stats(weights, mu, cov, rf)
    assert round(expected_return * 100, 2) == 16.96
    assert round(volatility * 100, 2) == 10.06
    assert round(sharpe, 3) == 1.488


def test_max_sharpe_with_25_per_cent_cap():
    weights = pt.max_sharpe_weights(mu, cov, rf, max_weight=0.25)
    assert weights.max() <= 0.25 + 1e-8
    in_per_cent = weights_in_per_cent(weights)
    expected = {"GOLD": 25.00, "VAF": 25.00, "WES": 20.77, "RIO": 18.27, "MQG": 6.10, "CBA": 3.74,
                "TCL": 1.04, "WOW": 0.07}
    for ticker in tickers:
        assert abs(in_per_cent[ticker] - expected.get(ticker, 0.0)) < 0.01
    expected_return, volatility, sharpe = pt.portfolio_stats(weights, mu, cov, rf)
    assert round(expected_return * 100, 2) == 13.57
    assert round(volatility * 100, 2) == 8.80
    assert round(sharpe, 3) == 1.315


def test_max_sharpe_without_bounds_matches_closed_form():
    weights = pt.max_sharpe_weights(mu, cov, rf, min_weight=None, max_weight=None)
    closed_form = pt.closed_form_tangency(mu, cov, rf)
    assert np.allclose(weights, closed_form, atol=1e-4)
    in_per_cent = weights_in_per_cent(closed_form)
    assert round(in_per_cent["GOLD"], 2) == 143.54
    assert round(in_per_cent["VAF"], 2) == -145.71
    expected_return, volatility, sharpe = pt.portfolio_stats(closed_form, mu, cov, rf)
    assert round(expected_return * 100, 2) == 43.40
    assert round(volatility * 100, 2) == 26.40
    assert round(sharpe, 3) == 1.568


def test_closed_form_min_variance_matches_unbounded_optimiser():
    closed_form = pt.closed_form_min_variance(cov)
    weights = pt.min_variance_weights(cov, min_weight=None, max_weight=None)
    assert np.allclose(weights, closed_form, atol=1e-5)
    assert round(weights_in_per_cent(closed_form)["VAF"], 2) == 90.49
    assert round(pt.portfolio_volatility(closed_form, cov) * 100, 2) == 3.97
    assert round(pt.portfolio_return(closed_form, mu) * 100, 2) == 2.94


def test_closed_form_tangency_refuses_at_3_60_per_cent():
    with pytest.raises(ValueError):
        pt.closed_form_tangency(mu, cov, 0.036)


def test_max_sharpe_at_other_risk_free_rates():
    for rate, expected_sharpe in [(0.036, 1.329), (0.0485, 1.206)]:
        weights = pt.max_sharpe_weights(mu, cov, rate)
        assert round(pt.portfolio_sharpe_ratio(weights, mu, cov, rate), 3) == expected_sharpe


def test_efficient_frontier_ends_and_shape():
    frontier = pt.efficient_frontier(mu, cov)
    assert frontier.shape == (40, 14)
    assert list(frontier.columns) == ["return", "volatility"] + tickers
    assert round(frontier["volatility"].iloc[0] * 100, 2) == 4.00
    assert round(frontier["return"].iloc[0] * 100, 2) == 3.11
    assert round(frontier["volatility"].iloc[-1] * 100, 2) == 26.53
    assert round(frontier["return"].iloc[-1] * 100, 2) == 21.89
    assert (frontier["volatility"].diff().dropna() > -1e-9).all()
    assert np.allclose(frontier[tickers].sum(axis=1), 1)


def test_ten_shares_only():
    shares = pt.SHARE_TICKERS
    mu_shares = mu[shares]
    cov_shares = cov.loc[shares, shares]
    weights = pt.max_sharpe_weights(mu_shares, cov_shares, rf)
    expected_return, volatility, sharpe = pt.portfolio_stats(weights, mu_shares, cov_shares, rf)
    assert round(sharpe, 3) == 0.959
    assert round(expected_return * 100, 2) == 19.06
    assert round(volatility * 100, 2) == 17.79
    w_min_var = pt.min_variance_weights(cov_shares)
    assert round(pt.portfolio_volatility(w_min_var, cov_shares) * 100, 2) == 13.32


def test_bad_inputs_raise():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        pt.sample_weights(3, 5, rng, alpha=0)
    with pytest.raises(ValueError):
        pt.cov_from_vols_and_corr([0.2, 0.1], np.eye(3))
    with pytest.raises(ValueError):
        pt.two_asset_min_variance_weight(0.2, 0.2, 1.0)
    with pytest.raises(ValueError):
        pt.max_sharpe_weights(mu, cov, rf, max_weight=0.05)
    with pytest.raises(RuntimeError):
        pt.target_return_weights(mu, cov, 0.50)   # no long-only portfolio returns 50%
    with pytest.raises(FileNotFoundError):
        pt.load_prices("data/no_such_file.csv")


def test_two_asset_default_grid_has_101_points():
    weights, mix_returns, mix_vols = pt.two_asset_portfolio(0.10, 0.06, 0.20, 0.10, 0.2)
    assert len(weights) == len(mix_returns) == len(mix_vols) == 101
    assert np.isclose(weights[25], 0.25)
    assert round(mix_vols[50] * 100, 2) == 12.04
