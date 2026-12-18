"""The by-hand IV functions agree with a closed form, with linearmodels' IV2SLS and with statsmodels at the pin."""
import lib  # noqa: F401
import numpy as np
import pytest
import statsmodels.api as sm
from linearmodels.iv import IV2SLS

from lib import iv


def _design(seed=3, n=2000):
    """A randomised nudge z, a binary take-up d that compliers and always-takers share, and an outcome with an
    unobserved household term that moves both take-up and the outcome, so OLS on d is biased and the IV is not."""
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, n).astype(float)
    household = rng.normal(size=n)
    complier = rng.uniform(size=n) < 0.4
    always = (~complier) & (rng.uniform(size=n) < 0.3)
    d = np.where(complier, z, np.where(always, 1.0, 0.0))
    y = 1.0 + 2.0 * d + household + 0.5 * z * household + rng.normal(size=n)
    return y, d, z, household


def test_wald_recovers_a_noise_free_effect():
    idx = np.arange(100)
    z = (idx % 2).astype(float)              # odd positions are messaged
    d = z * ((idx // 2) % 2)                 # half of the messaged take up; nobody unmessaged does
    y = 1.0 + 2.0 * d                        # the effect is exactly 2 for those who take up
    late, itt, first = iv.wald(y, z, d)
    assert np.isclose(first, 0.5) and np.isclose(itt, 1.0)
    assert np.isclose(late, 2.0)


def test_two_sls_with_one_instrument_and_no_controls_is_the_wald_ratio():
    y, d, z, _ = _design()
    one = np.ones(len(y))
    beta, _ = iv.two_sls(y, d, z[:, None], one[:, None])
    late, _, _ = iv.wald(y, z, d)
    assert np.isclose(beta[1], late, rtol=1e-8, atol=0)


def test_two_sls_equals_ols_when_the_instrument_is_the_regressor():
    rng = np.random.default_rng(5)
    x = rng.normal(size=300)
    y = 0.5 + 1.5 * x + rng.normal(size=300)
    one = np.ones(300)
    beta, _ = iv.two_sls(y, x, x[:, None], one[:, None])
    ols = np.linalg.lstsq(np.column_stack([one, x]), y, rcond=None)[0]
    assert np.allclose(beta, ols, rtol=1e-8, atol=1e-10)


def test_two_sls_agrees_with_linearmodels_point_and_se():
    y, d, z, _ = _design()
    one = np.ones(len(y))
    exog = np.column_stack([one, np.arange(len(y)) / len(y)])
    beta, se = iv.two_sls(y, d, z[:, None], exog)
    fit = IV2SLS(y[:, None], exog, d[:, None], z[:, None]).fit(cov_type="unadjusted", debiased=True)
    assert np.allclose(beta, fit.params.to_numpy(), rtol=1e-8, atol=1e-10)
    assert np.allclose(se, fit.std_errors.to_numpy(), rtol=1e-8, atol=1e-10)


def test_one_instrument_first_stage_f_is_the_squared_t_statistic():
    y, d, z, _ = _design()
    one = np.ones(len(y))
    f, q = iv.first_stage_f(d, z[:, None], one[:, None])
    fit = sm.OLS(d, np.column_stack([one, z])).fit()       # homoskedastic t on the instrument
    assert q == 1
    assert np.isclose(f, fit.tvalues[1] ** 2, rtol=1e-8)


def test_first_stage_f_with_several_instruments_matches_linearmodels():
    y, d, z, _ = _design(n=3000)
    rng = np.random.default_rng(11)
    Z = np.column_stack([z, rng.integers(0, 2, len(z)).astype(float), rng.integers(0, 2, len(z)).astype(float)])
    one = np.ones(len(z))
    f, q = iv.first_stage_f(d, Z, one[:, None])
    fit = IV2SLS(y[:, None], one[:, None], d[:, None], Z).fit(cov_type="unadjusted", debiased=True)
    assert q == 3
    assert np.isclose(f, fit.first_stage.diagnostics["f.stat"].iloc[0], rtol=1e-8)


def test_type_shares_partition_the_users():
    types = {"complier": np.array([1, 0, 0, 0], bool), "always": np.array([0, 1, 0, 0], bool),
             "never": np.array([0, 0, 1, 1], bool)}
    shares = iv.type_shares(types)
    assert shares == pytest.approx({"complier": 0.25, "always": 0.25, "never": 0.5})


def test_type_shares_refuse_overlapping_types():
    types = {"complier": np.array([1, 0], bool), "always": np.array([1, 1], bool)}
    with pytest.raises(AssertionError):
        iv.type_shares(types)


def test_wald_bootstrap_points_match_wald_and_intervals_bracket_them():
    y, d, z, _ = _design(n=600)
    rng = np.random.default_rng(2)
    (late, lo, hi), (itt, _, _), (first, _, _) = iv.wald_bootstrap(y, z, d, rng, B=50)
    point = iv.wald(y, z, d)
    assert np.allclose([late, itt, first], point)
    assert lo <= late <= hi


def test_check_against_iv2sls_passes_on_a_design_and_returns_the_by_hand_numbers():
    y, d, z, _ = _design(n=800)
    one = np.ones(len(y))
    beta, f = iv.check_against_iv2sls(y, d, z[:, None], one[:, None])
    assert np.isclose(beta[-1], iv.wald(y, z, d)[0], rtol=1e-8)
    assert f > 0


def test_with_interval_is_the_coefficient_and_its_normal_interval():
    from lib import report

    assert iv.with_interval(0.5, 0.1) == f"{report.fixed(0.5, 3)} {report.interval(0.304, 0.696, 3)}"


def test_trial_wald_and_itt_read_the_observed_logs(monkeypatch):
    from lib import world

    rng = np.random.default_rng(0)
    n = 300
    z = rng.integers(0, 2, n).astype(float)
    d = z * (rng.random(n) < 0.5)
    y = 1.0 + 2.0 * d + rng.normal(size=n)

    class Fake:
        observed = {"orders": y, "messaged": z, "pass": d}

    monkeypatch.setattr(world, "scenario", lambda name: Fake())
    assert np.isclose(iv.trial_wald("any"), iv.wald(y, z, d)[0])
    assert np.isclose(iv.trial_itt("any"), iv.wald(y, z, d)[1])
    idx = np.arange(0, 200)
    assert np.isclose(iv.trial_wald("any", idx), iv.wald(y[idx], z[idx], d[idx])[0])


def _synthetic_iv(n=400, seed=5):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3))
    endog = z @ np.array([0.5, 0.3, 0.2]) + rng.normal(size=n)
    y = 1.0 + 0.7 * endog + rng.normal(size=n)
    exog = np.column_stack([np.ones(n), rng.normal(size=n)])
    cell = rng.integers(0, 8, n)
    return y, endog, z, exog, cell


def test_clustered_fit_matches_the_separate_functions():
    y, endog, z, exog, cell = _synthetic_iv()
    fit = iv.clustered_fit(y, endog, z, exog, cell)
    b, s = iv.two_sls_sandwich(y, endog, z, exog)
    bc, sc = iv.two_sls_sandwich(y, endog, z, exog, clusters=cell)
    assert np.allclose(fit["b"], b) and np.allclose(fit["s"], s)
    assert np.allclose(fit["bc"], bc) and np.allclose(fit["sc"], sc)
    f, q = iv.first_stage_f(endog, z, exog)
    assert np.isclose(fit["f"], f) and fit["q"] == q == 3


def test_check_sandwich_against_iv2sls_passes_on_synthetic_data():
    y, endog, z, exog, cell = _synthetic_iv()
    iv.check_sandwich_against_iv2sls(y, endog, z, exog, cell)


def test_message_trial_fits_agree_with_the_wald_ratio():
    rng = np.random.default_rng(8)
    n = 400
    z = rng.integers(0, 2, n).astype(float)                     # a binary instrument, as the message trial's is
    pre = rng.poisson(2.0, n).astype(float)
    endog = (rng.random(n) < 0.2 + 0.4 * z).astype(float)       # take-up, moved by the message
    y = 1.0 + 0.7 * endog + 0.3 * pre + rng.normal(size=n)
    out = iv.message_trial_fits(y, endog, z, pre)
    assert np.isclose(out["late0"], iv.wald(y, z, endog)[0])
    assert out["f_dist"] == f"F(1,{n - 2})"
    assert out["se1"] > 0


def test_quarter_designs_shapes_and_the_base_year():
    year = np.array([1930, 1930, 1931, 1932, 1932, 1932])
    quarter = np.array([1, 2, 3, 1, 4, 2])
    q1, exog, instruments = iv.quarter_designs(year, quarter)
    assert q1.shape == (6, 1) and q1[:, 0].tolist() == [1, 0, 0, 1, 0, 0]
    assert exog.shape == (6, 3)                      # intercept and one dummy per year after the first
    assert instruments.shape == (6, 9)               # 3 years by quarters 1, 2, 3
    assert exog[:, 0].tolist() == [1] * 6
