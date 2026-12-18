"""Partially linear and interactive estimators by hand: exact recovery in a noiseless linear world, and the interactive
estimate equals the AIPW mean of its own scores."""
import lib  # noqa: F401
import numpy as np

from lib import dml, doubly_robust as dr


def test_plr_recovers_the_slope_on_residuals():
    rng = np.random.default_rng(6)
    dt = rng.normal(size=500)
    yt = 1.7 * dt                                  # the residualised outcome is exactly theta times the residual
    assert abs(dml.plr_theta(yt, dt) - 1.7) < 1e-12
    assert abs(dml.plr_theta(yt, dt, idx=np.arange(250)) - 1.7) < 1e-12


def test_plr_scores_have_mean_zero_at_the_estimate():
    rng = np.random.default_rng(7)
    dt = rng.normal(size=1000)
    yt = 0.4 * dt + rng.normal(size=1000)
    theta = dml.plr_theta(yt, dt)
    assert abs(dml.plr_scores(yt, dt, theta).mean()) < 1e-10


def test_irm_is_the_aipw_mean_and_is_exact_on_a_constant_effect():
    rng = np.random.default_rng(8)
    n = 100_000
    x = rng.normal(size=n)
    e = 1 / (1 + np.exp(-x))
    t = (rng.random(n) < e).astype(float)
    y = 3.0 * x + 2.0 * t + rng.normal(size=n)     # constant effect 2
    g1, g0 = 3.0 * x + 2.0, 3.0 * x
    est = dml.irm_ate(y, t, g0, g1, e)
    assert abs(est - dr.aipw_ate(y, t, dr.clip(e), g1, g0)) < 1e-12
    assert abs(est - 2.0) < 0.03
    assert abs(dml.irm_scores(y, t, g0, g1, e).mean() - est) < 1e-12
