"""Tests for lib/did.py: the 2 by 2 from means, the event study recovering exact effects on a noise-free panel, the CR1
standard errors, and the zone bootstrap's draws. Nothing here times anything or reads a scenario's truth."""
import lib  # noqa: F401
import numpy as np

from lib import did


def _toy_panel():
    """Six zones, eight weeks, zones 0 to 2 treated from week 4 with an effect of +5 a zone-week, plus fixed effects."""
    zone = np.arange(6)[:, None] * 3.0
    week = np.arange(8)[None, :] * 0.5
    effect = np.zeros((6, 8))
    effect[:3, 4:] = 5.0
    return zone + week + effect


def test_two_by_two_recovers_the_planted_att_exactly():
    y = _toy_panel()
    att = did.two_by_two(y, [0, 1, 2], [3, 4, 5], pre=[0, 1, 2, 3], post=[4, 5, 6, 7])
    assert att == 5.0


def test_cell_means_match_the_two_by_two():
    y = _toy_panel()
    cells = did.cell_means(y, [0, 1, 2], [3, 4, 5], pre=[0, 1, 2, 3], post=[4, 5, 6, 7])
    change = (cells["treated_post"] - cells["treated_pre"]) - (cells["control_post"] - cells["control_pre"])
    assert abs(change - 5.0) < 1e-12


def test_event_study_recovers_exact_event_coefficients_on_a_noise_free_panel():
    y = _toy_panel()
    treated = np.array([True, True, True, False, False, False])
    est = did.event_study(y[:, :], treated, open_week=4, weeks=np.arange(8), ref_week=3)
    # week 3 is the baseline (event time -1); the pre-weeks 0 to 2 (event times -4 to -2) are zero, weeks 4 to 7 are +5
    assert sorted(est) == [-4, -3, -2, 0, 1, 2, 3]
    for j in est:
        expected = 0.0 if j < 0 else 5.0
        assert abs(est[j][0] - expected) < 1e-9


def test_cr1_standard_errors_are_positive_and_shaped_by_columns():
    rng = np.random.default_rng(3)
    zone_of = np.repeat(np.arange(4), 5)
    X = np.column_stack([np.ones(20), rng.normal(size=20)])
    resid = rng.normal(size=20)
    se = did.cr1_se(X, resid, zone_of)
    assert se.shape == (2,) and np.all(se > 0)


def test_zone_bootstrap_is_deterministic_and_keeps_both_arms():
    seen = []

    def stat(t_zones, c_zones):
        seen.append((len(t_zones), len(c_zones)))
        return float(np.mean(t_zones) - np.mean(c_zones))

    lo_a, hi_a = did.zone_bootstrap(stat, [0, 1, 2], [3, 4, 5, 6], np.random.default_rng(7), B=50)
    lo_b, hi_b = did.zone_bootstrap(stat, [0, 1, 2], [3, 4, 5, 6], np.random.default_rng(7), B=50)
    assert (lo_a, hi_a) == (lo_b, hi_b)
    assert all(t == 3 and c == 4 for t, c in seen[-50:])


def test_fixed_effects_regression_equals_the_two_by_two():
    """The fixed-effects design's DiD coefficient (column 1) is the 2 by 2 from four means."""
    import numpy as np
    from lib import did
    rng = np.random.default_rng(0)
    y = rng.normal(size=(6, 8)) + np.arange(8)
    s = {"treated": np.array([0, 1, 2]), "never": np.array([3, 4, 5]), "pre": np.arange(0, 4), "post": np.arange(4, 8)}
    y[np.ix_(s["treated"], s["post"])] += 2.0
    frame = did.zone_frame(y, s["treated"], s["never"], np.arange(8), pre_last=3)
    X, yy = did.fixed_effects_design(frame)
    beta = np.linalg.lstsq(X, yy, rcond=None)[0]
    assert abs(beta[1] - did.two_by_two(y, s["treated"], s["never"], s["pre"], s["post"])) < 1e-9


def test_event_study_cov_matches_event_study_and_gives_the_joint_lead_test():
    """`event_study_cov` returns the same coefficients and standard errors as `event_study`, and its covariance's
    diagonal is the squared standard errors; the joint lead test is F = b' V^-1 b / L with F(L, G - 1) p-values."""
    from scipy import stats
    rng = np.random.default_rng(5)
    y = rng.normal(size=(8, 10)) + np.arange(10)
    treated = np.array([True] * 4 + [False] * 4)
    weeks = np.arange(10)
    est, cov = did.event_study_cov(y, treated, open_week=5, weeks=weeks, ref_week=4)
    assert est == did.event_study(y, treated, 5, weeks, 4)
    assert np.allclose(np.sqrt(np.diag(cov)), [s for _, s in est.values()])
    F, p = did.joint_lead_test(est, cov, n_zones=8)
    b = np.array([est[j][0] for j in sorted(est) if j < 0])
    V = cov[:len(b), :len(b)]
    assert abs(F - float(b @ np.linalg.solve(V, b)) / len(b)) < 1e-9
    assert abs(p - stats.f.sf(F, len(b), 7)) < 1e-12
