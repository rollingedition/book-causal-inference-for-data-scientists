"""The by-hand OLS with HC1 errors agrees with a closed form on a tiny design and with statsmodels at the pin."""
import lib  # noqa: F401
import numpy as np
import statsmodels.api as sm

from lib.ols import hc1_ols


def test_recovers_a_known_line_without_noise():
    x = np.arange(10, dtype=float)
    X = np.column_stack([np.ones(10), x])
    beta, se = hc1_ols(X, 2.0 + 3.0 * x)
    assert np.allclose(beta, [2.0, 3.0])
    assert np.allclose(se, 0.0, atol=1e-10)  # no residuals, so no spread


def test_agrees_with_statsmodels_hc1():
    rng = np.random.default_rng(7)
    X = np.column_stack([np.ones(500), rng.normal(size=500), rng.integers(0, 2, 500)]).astype(float)
    y = X @ np.array([1.0, 0.5, -0.3]) + rng.normal(size=500) * (1 + np.abs(X[:, 1]))
    beta, se = hc1_ols(X, y)
    fit = sm.OLS(y, X).fit(cov_type="HC1")
    assert np.allclose(beta, fit.params, atol=1e-10)
    assert np.allclose(se, fit.bse, atol=1e-10)
