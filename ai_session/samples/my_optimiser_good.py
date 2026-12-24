"""Maximum-Sharpe portfolio weights.

Written by the course team for a review exercise, in the style of an assistant's answer.
Review it with ai_session/REVIEW_CHECKLIST.md. Do not use it for anything else.
"""

import numpy as np
from scipy.optimize import minimize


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

    # The small allowance keeps rounding error from refusing bounds that sum to exactly 1
    if n_assets * max_weight < 1 - 1e-12 or n_assets * min_weight > 1 + 1e-12:
        raise ValueError("With these bounds the weights cannot sum to 1.")

    def negative_sharpe(weights):
        excess_return = weights @ mu - risk_free_rate
        return -excess_return / np.sqrt(weights @ cov @ weights)

    def sum_minus_one(weights):
        return np.sum(weights) - 1

    start = np.ones(n_assets) / n_assets
    result = minimize(
        negative_sharpe,
        start,
        method="SLSQP",
        bounds=[(min_weight, max_weight)] * n_assets,
        constraints=[{"type": "eq", "fun": sum_minus_one}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError("The optimiser failed: " + result.message)
    return result.x
