"""Tests for lib/rd.py: the local weights against statsmodels, the bias correction exact on a quadratic, the density test
quiet on a flat sample and loud on a stacked one, and the donut mask. statsmodels is the pinned library (0.15.0)."""
import numpy as np
import statsmodels.api as sm

from lib import rd


def _grid():
    """Integer cents from 3,000 to 4,999, one user per cent, so the windows are exact."""
    return np.arange(3000, 5000, dtype=float)


def test_intercept_weights_reproduce_a_line_and_sum_to_one():
    x = _grid()
    for side in (+1, -1):
        rows, _, _ = rd.local_fit(x, 2.0 * x, 4000, 400, side, 1)
        assert abs(rows[0].sum() - 1.0) < 1e-9                  # weights sum to one
        assert abs(rows[0] @ (x - 4000.0)) < 1e-6              # and reproduce a linear trend exactly


def test_local_linear_intercept_matches_statsmodels_wls_with_triangular_weights():
    rng = np.random.default_rng(7)
    x = _grid()
    y = 0.3 + 0.001 * (x - 4000) + rng.normal(0, 0.5, len(x))
    for side in (+1, -1):
        rows, _, m = rd.local_fit(x, y, 4000, 400, side, 1)
        in_window = (x >= 4000) & (x < 4400) if side > 0 else (x < 4000) & (x > 3600)   # |d| < 400, as in local_fit
        d = x[in_window] - 4000
        weights = 1.0 - np.abs(d) / 400.0
        fit = sm.WLS(y[in_window], sm.add_constant(d), weights=weights).fit()
        assert m == in_window.sum()
        assert abs(rows[0] @ y - fit.params[0]) < 1e-8


def test_local_linear_effect_on_a_pure_jump_is_the_jump():
    x = _grid()
    y = 0.1 + 0.02 * (x - 4000) / 400 + 0.06 * (x >= 4000)     # linear on each side, a jump of 0.06 at 4,000
    out = rd.local_linear(x, y, 4000, 400)
    assert abs(out["effect"] - 0.06) < 1e-9
    assert out["se"] < 1e-12                                   # no noise, no spread


def test_reported_bias_is_the_conventional_less_the_corrected_effect():
    rng = np.random.default_rng(21)
    x = _grid()
    y = 0.1 + 0.001 * (x - 4000) + 1e-7 * (x - 4000) ** 2 + 0.05 * (x >= 4000) + rng.normal(0, 0.3, len(x))
    out = rd.bias_corrected(x, y, 4000, 400, b=600)
    assert abs((out["conventional"] - out["effect"]) - out["bias"]) < 1e-12


def test_bias_correction_is_exact_for_a_quadratic_with_a_jump():
    x = _grid()
    d = x - 4000.0
    # curvature on each side, larger on the right, so the local linear bias does not cancel in the difference
    y = 0.1 + 0.001 * d + 2e-7 * d ** 2 + 3e-7 * d ** 2 * (x >= 4000) + 0.06 * (x >= 4000)
    conventional = rd.local_linear(x, y, 4000, 400)["effect"]
    out = rd.bias_corrected(x, y, 4000, 400, b=600)
    assert abs(conventional - 0.06) > 1e-3                     # the uncorrected estimate is off
    assert abs(out["effect"] - 0.06) < 1e-9                    # the correction removes it exactly
    assert out["se"] < 1e-12


def test_density_jump_is_quiet_on_a_flat_sample():
    rng = np.random.default_rng(11)
    x = rng.uniform(3000, 5000, 20_000)
    out = rd.density_jump(x, 4000, 400, np.random.default_rng(12), reps=40)
    assert abs(out["theta"]) < 3 * out["se"]
    assert out["p"] > 0.01


def test_density_jump_is_large_when_mass_is_stacked_above_the_line():
    rng = np.random.default_rng(13)
    x = rng.uniform(3000, 5000, 20_000)
    stacked = rng.uniform(4000, 4150, 5_000)                    # extra users piled just above 4,000
    out = rd.density_jump(np.concatenate([x, stacked]), 4000, 400, np.random.default_rng(14), reps=40)
    assert out["theta"] > 0.5
    assert out["p"] < 0.001


def test_donut_drops_only_the_band_around_the_line():
    x = _grid()
    keep = rd.donut_keep(x, 4000, 150)
    assert not keep[(x > 3850) & (x < 4150)].any()             # the band is gone
    assert keep[x == 3850].all() and keep[x == 4150].all()     # its edges are kept (|d| >= width)
    assert keep.sum() == len(x) - 299                          # 3851 to 4149: 299 cents dropped


def test_donut_fit_uses_only_kept_observations():
    x = _grid()
    y = 0.1 + 0.06 * (x >= 4000)
    keep = rd.donut_keep(x, 4000, 150)
    out = rd.local_linear(x, y, 4000, 400, keep=keep)
    assert out["n_plus"] == 250 and out["n_minus"] == 250      # 4,150 to 4,399 and 3,601 to 3,850
    assert abs(out["effect"] - 0.06) < 1e-9


def _appendix_bias_corrected(x, y, c, h, b):
    """An independent implementation of the bias-corrected estimator's weights and variance, from the appendix formula
    (the technical editor's p3_sa_variance.py, ported). Numpy only. The pilot's residuals are taken over the larger of
    h and b, as in lib/rd.py. Returns (effect, se)."""
    n = len(x)

    def side_weights(s):
        d = x - c
        on = (d >= 0) if s > 0 else (d < 0)
        mh = on & (np.abs(d) < h)
        mb = on & (np.abs(d) < b)
        uh = d[mh] / h
        K = 1 - np.abs(uh)
        R = np.vander(uh, 2, increasing=True)
        G = (K[:, None] * R).T @ R / (n * h)
        Lam = (K[:, None] * R).T @ (uh ** 2) / (n * h)
        wp = np.zeros(n)
        wp[mh] = np.linalg.solve(G, (K[:, None] * R).T)[0] / (n * h)
        ub = d[mb] / b
        Kb = 1 - np.abs(ub)
        Rq = np.vander(ub, 3, increasing=True)
        Gq = (Kb[:, None] * Rq).T @ Rq / (n * b)
        wq = np.zeros(n)
        wq[mb] = np.linalg.solve(Gq, (Kb[:, None] * Rq).T)[2] / (n * b)
        beta = np.linalg.solve(Gq * (n * b), (Kb[:, None] * Rq).T @ y[mb])   # the pilot quadratic, in u = (x - c) / b
        mr = on & (np.abs(d) < max(h, b))                                   # residuals over the larger window
        ur = d[mr] / b
        e = np.zeros(n)
        e[mr] = y[mr] - (beta[0] + beta[1] * ur + beta[2] * ur ** 2)
        rho = h / b
        wbc = wp - rho ** 2 * np.linalg.solve(G, Lam)[0] * wq
        return wbc, e

    wp, ep = side_weights(+1)
    wm, em = side_weights(-1)
    effect = float((wp - wm) @ y)
    se = float(np.sqrt(np.sum((wp - wm) ** 2 * (ep + em) ** 2)))
    return effect, se


def test_bias_corrected_se_matches_the_appendix_formula_with_a_pilot_below_the_bandwidth():
    rng = np.random.default_rng(5)                              # a small simulated sample, numpy only
    x = rng.uniform(3000, 5000, 3000)
    y = 0.1 + 0.001 * (x - 4000) + 1e-7 * (x - 4000) ** 2 + 0.05 * (x >= 4000) + rng.normal(0, 0.3, len(x))
    effect, se = _appendix_bias_corrected(x, y, 4000, 400, 300)
    out = rd.bias_corrected(x, y, 4000, 400, b=300)
    assert abs(out["effect"] - effect) < 1e-9
    assert abs(out["se"] - se) < 1e-9 * se                     # the window the pilot residuals use is the larger one
    assert out["se"] > 0
