"""Acceptance tests for max_sharpe_weights_ai, written before the function.

The function goes in ai_session/my_optimiser.py. Run the tests from the repository folder with:
python3 -m pytest ai_session/test_my_optimiser.py

Every known value was found in the Day 5 notebooks before anyone asked for code.
"""

import numpy as np
import pandas as pd
import pytest

import portfolio_tools as pt
from my_optimiser import max_sharpe_weights_ai

rf = pt.RISK_FREE_RATE

# Two illustrative assets, A and B (notebook 2)
mu_ab = pd.Series([0.10, 0.06], index=["A", "B"])
cov_ab = pd.DataFrame(pt.cov_from_vols_and_corr([0.20, 0.10], [[1.0, 0.2], [0.2, 1.0]]),
                      index=mu_ab.index, columns=mu_ab.index)

# The twelve assets (notebook 3)
returns = pt.simple_returns(pt.load_prices().ffill())
mu, cov = pt.estimate_inputs(returns)


# Check 1: two assets with a known answer (notebook 2 section 7)

def test_two_assets_weights():
    weights = max_sharpe_weights_ai(mu_ab, cov_ab, rf)
    assert np.allclose(weights, [1 / 3, 2 / 3], atol=1e-5)


def test_two_assets_sharpe_ratio():
    weights = max_sharpe_weights_ai(mu_ab, cov_ab, rf)
    sharpe = pt.portfolio_sharpe_ratio(weights, mu_ab, cov_ab, rf)
    assert sharpe == pytest.approx(0.5164, abs=1e-4)


# Check 2: the twelve assets, long-only (notebook 3 section 5)

def test_twelve_assets_sharpe_ratio():
    weights = max_sharpe_weights_ai(mu, cov, rf)
    assert np.sum(weights) == pytest.approx(1)
    assert np.min(weights) >= -1e-9
    sharpe = pt.portfolio_sharpe_ratio(weights, mu, cov, rf)
    assert sharpe == pytest.approx(1.488, abs=5e-4)


# Check 3: no sampled portfolio does better

def test_no_sampled_portfolio_beats_it():
    weights = max_sharpe_weights_ai(mu, cov, rf)
    sharpe = pt.portfolio_sharpe_ratio(weights, mu, cov, rf)
    rng = np.random.default_rng(42)
    for alpha in [1.0, 0.3]:   # spread evenly, then concentrated in a few assets
        sampled = pt.sample_weights(len(mu), 5000, rng, alpha)
        assert sharpe >= pt.portfolio_sharpe_ratio(sampled, mu, cov, rf).max()


# Check 4: bounds that cannot sum to 1 are refused

def test_impossible_bounds_raise_value_error():
    with pytest.raises(ValueError):
        max_sharpe_weights_ai(mu, cov, rf, max_weight=0.05)   # at most 12 x 5% = 60%
    with pytest.raises(ValueError):
        max_sharpe_weights_ai(mu, cov, rf, min_weight=0.10)   # at least 12 x 10% = 120%
