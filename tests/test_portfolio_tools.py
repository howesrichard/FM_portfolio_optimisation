"""Tests for portfolio_tools.py. Run from the repository root with:  python3 -m pytest"""
import numpy as np
import pandas as pd
import pytest

import portfolio_tools as pt

MU = np.array([0.10, 0.06])
VOLS = np.array([0.20, 0.10])
CORR = np.array([[1.0, 0.2], [0.2, 1.0]])
COV = pt.cov_from_vols_and_corr(VOLS, CORR)
RF = 0.02


def test_cov_from_vols_and_corr():
    assert np.allclose(COV, [[0.04, 0.004], [0.004, 0.01]])


def test_two_asset_min_variance_weight_known_value():
    assert np.isclose(pt.two_asset_min_variance_weight(0.20, 0.10, 0.2), 1 / 7)


def test_two_asset_formula_matches_matrix_form():
    weights, returns, vols = pt.two_asset_portfolio(0.10, 0.06, 0.20, 0.10, 0.2)
    for w1, expected_return, vol in zip(weights, returns, vols):
        w = np.array([w1, 1 - w1])
        assert np.isclose(pt.portfolio_return(w, MU), expected_return)
        assert np.isclose(pt.portfolio_volatility(w, COV), vol)


def test_portfolio_volatility_many_rows_matches_one_at_a_time():
    rng = np.random.default_rng(1)
    weights = pt.sample_weights(2, 50, rng)
    many = pt.portfolio_volatility(weights, COV)
    one_by_one = [pt.portfolio_volatility(w, COV) for w in weights]
    assert np.allclose(many, one_by_one)


def test_sample_weights_are_long_only_and_sum_to_one():
    rng = np.random.default_rng(42)
    weights = pt.sample_weights(12, 1000, rng, alpha=0.3)
    assert weights.shape == (1000, 12)
    assert (weights >= 0).all()
    assert np.allclose(weights.sum(axis=1), 1)


def test_min_variance_optimiser_matches_closed_form():
    weights = pt.min_variance_weights(COV)
    assert np.allclose(weights, [1 / 7, 6 / 7], atol=1e-5)
    assert np.allclose(weights, pt.closed_form_min_variance(COV), atol=1e-5)


def test_max_sharpe_optimiser_matches_closed_form():
    weights = pt.max_sharpe_weights(MU, COV, RF)
    assert np.isclose(weights.sum(), 1)
    assert np.allclose(weights, pt.closed_form_tangency(MU, COV, RF), atol=1e-5)


def test_weight_cap_is_respected():
    mu = np.array([0.10, 0.08, 0.06, 0.04])
    cov = np.diag([0.04, 0.03, 0.02, 0.01])
    weights = pt.max_sharpe_weights(mu, cov, RF, max_weight=0.3)
    assert weights.max() <= 0.3 + 1e-8
    assert np.isclose(weights.sum(), 1)


def test_infeasible_cap_raises():
    with pytest.raises(ValueError):
        pt.min_variance_weights(COV, max_weight=0.4)


def test_efficient_frontier_starts_at_min_variance_and_rises():
    mu = pd.Series(MU, index=["A", "B"])
    frontier = pt.efficient_frontier(mu, COV, n_points=10)
    assert list(frontier.columns) == ["return", "volatility", "A", "B"]
    assert np.isclose(frontier["volatility"].iloc[0], pt.portfolio_volatility(pt.min_variance_weights(COV), COV))
    assert (frontier["volatility"].diff().dropna() > -1e-9).all()
    assert np.isclose(frontier["return"].iloc[-1], 0.10)


def test_closed_form_tangency_refuses_when_rf_too_high():
    with pytest.raises(ValueError):
        pt.closed_form_tangency(MU, COV, 0.09)


def test_snapshot_loads_clean():
    prices = pt.load_prices()   # no argument: the file is found through pt.DATA_DIR
    assert prices.shape == (2531, 12)
    assert list(prices.columns) == pt.ASX_TICKERS
    assert prices.isna().sum().sum() == 2   # the loader never fills
    assert prices.ffill().isna().sum().sum() == 0
