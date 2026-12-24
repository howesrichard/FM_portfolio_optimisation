"""Maximum-Sharpe portfolio weights.

Written by the course team for a review exercise, in the style of an assistant's answer.
Review it with ai_session/REVIEW_CHECKLIST.md. Do not use it for anything else.
"""

import numpy as np

from portfolio_tools import max_sharpe_weights


def max_sharpe_weights_ai(mu, cov, risk_free_rate, min_weight=0.0, max_weight=1.0):
    """Return the weights of the maximum-Sharpe portfolio, in the order of mu.

    mu : expected returns (decimals per year)
    cov : annualised covariance matrix, assets in the same order as mu
    risk_free_rate : decimal per year
    min_weight, max_weight : bounds applied to every weight
    Raises ValueError if the bounds make it impossible for the weights to sum to 1,
    and RuntimeError if the optimiser fails.
    """
    mu = np.asarray(mu)
    cov = np.asarray(cov)
    n_assets = len(mu)

    # Check the bounds before doing any work
    if n_assets * max_weight < 1 - 1e-12 or n_assets * min_weight > 1 + 1e-12:
        raise ValueError("With these bounds the weights cannot sum to 1.")

    # Find the weights that maximise the Sharpe ratio, subject to the bounds
    weights = max_sharpe_weights(mu, cov, risk_free_rate, min_weight, max_weight)

    # Make sure the result is a clean array that sums to 1
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()
