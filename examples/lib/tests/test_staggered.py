"""Tests for lib/staggered.py: TWFE by double demeaning against a dummy regression, the 2 by 2 weights rebuilding TWFE,
group-time and imputation effects recovered exactly on noise-free panels, and the event-time and overall means.
Nothing here times anything or reads a scenario's truth."""
import lib  # noqa: F401
import numpy as np

from lib import staggered as S


def _panel(seed=3):
    """Nine zones, ten weeks: cohorts open at weeks 3, 5 and 7 (two zones each); three zones never open. The effect is
    +2 at once and +1 more each week after opening, added to additive zone and week effects, with noise."""
    rng = np.random.default_rng(seed)
    open_week = np.array([3, 3, 5, 5, 7, 7, -1, -1, -1])
    Z, T = 9, 10
    zone_fx, week_fx = rng.normal(size=(Z, 1)), rng.normal(size=(1, T))
    D = S.treated_matrix(open_week, T)
    k = np.arange(T)[None, :] - open_week[:, None]
    effect = np.where(D > 0, 2.0 + (k - 0.0), 0.0)
    y = zone_fx + week_fx + effect + 0.05 * rng.normal(size=(Z, T))
    return y, open_week, effect, D


def test_twfe_by_hand_matches_dummy_regression():
    y, open_week, _, D = _panel()
    Z, T = y.shape
    X = np.column_stack([D.ravel()] + [np.repeat(np.eye(Z)[:, j], T) for j in range(Z)]
                        + [np.tile(np.eye(T)[:, j], Z) for j in range(1, T)])
    coef, *_ = np.linalg.lstsq(X, y.ravel(), rcond=None)
    out = S.twfe_by_hand(y, D)
    assert abs(out["coef"] - coef[0]) < 1e-9
    assert out["clusters"] == Z and out["se"] > 0


def test_twfe_decomposition_weights_sum_to_one_and_rebuild_twfe():
    y, open_week, _, D = _panel()
    rows, gap = S.twfe_decomposition(y, open_week)
    assert gap < 1e-9
    assert abs(sum(r["weight"] for r in rows) - 1.0) < 1e-9
    assert {r["kind"] for r in rows} == {"treated against never", "earlier against later",
                                        "later against already treated"}
    # the weighted comparisons reproduce the TWFE coefficient on these outcomes
    total = sum(r["weight"] * r["estimate"] for r in rows)
    assert abs(total - S.twfe_by_hand(y, D)["coef"]) < 1e-9


def test_group_time_recovers_exact_effects_without_noise():
    rng = np.random.default_rng(1)
    open_week = np.array([3, 3, 5, 5, 7, 7, -1, -1, -1])
    Z, T = 9, 10
    D = S.treated_matrix(open_week, T)
    k = np.arange(T)[None, :] - open_week[:, None]
    effect = np.where(D > 0, 2.0 + k, 0.0)
    y = rng.normal(size=(Z, 1)) + rng.normal(size=(1, T)) + effect
    att = S.group_time_att(y, open_week, control="never")
    for (g, t), v in att.items():
        truth = 2.0 + (t - g) if t >= g else 0.0
        assert abs(v - truth) < 1e-9, (g, t)
    att_nyt = S.group_time_att(y, open_week, control="not_yet")
    assert all(abs(v - (2.0 + (t - g) if t >= g else 0.0)) < 1e-9 for (g, t), v in att_nyt.items())


def test_aggregates_weight_cohorts_by_zone_count_and_match_overall():
    open_week = np.array([3, 3, 5, 5, 5, -1, -1])
    att = {(3, 3): 1.0, (3, 4): 2.0, (5, 5): 4.0, (5, 6): 3.0, (3, 2): 0.5}
    sizes = S.cohort_sizes(open_week)
    assert sizes == {3: 2, 5: 3}
    event = S.aggregate_event_time(att, sizes)
    assert abs(event[0][0] - (2 * 1.0 + 3 * 4.0) / 5) < 1e-12 and event[0][1] == 5
    assert event[-1][0] == 0.5 and event[-1][1] == 2          # the lead, from cohort 3 only
    overall, zone_weeks = S.overall_att(att, sizes)
    post = [1.0 * 2, 2.0 * 2, 4.0 * 3, 3.0 * 3]
    assert abs(overall - sum(post) / 10) < 1e-12 and zone_weeks == 10


def test_imputation_recovers_exact_effects_and_event_rows_add_up():
    rng = np.random.default_rng(2)
    y, open_week, effect, D = _panel()
    noise_free = rng.normal(size=(9, 1)) + rng.normal(size=(1, 10)) + effect
    tau = S.impute_effects(noise_free, open_week)
    assert np.allclose(tau[D > 0], effect[D > 0], atol=1e-9)
    assert np.isnan(tau[D == 0]).all()
    rows = S.imputation_event_rows(tau, open_week)
    count = sum(n for _, n in rows.values())
    assert count == int(D.sum())
    assert abs(sum(m * n for m, n in rows.values()) / count - np.nanmean(tau)) < 1e-12


def test_twfe_cell_weights_rebuild_the_coefficient_and_sum_to_zero():
    y, open_week, _, D = _panel()
    w = S.twfe_cell_weights(D)
    assert w.shape == y.shape
    assert abs(w.sum()) < 1e-12                       # a demeaned regressor's weights sum to zero over the cells
    assert abs(float((w * y).sum()) - S.twfe_by_hand(y, D)["coef"]) < 1e-9


def test_comparison_vector_is_a_two_by_two_and_the_comparisons_rebuild_twfe_weights():
    y, open_week, _, D = _panel()
    comps = S.comparison_list(open_week, y.shape[1])
    rows, _ = S.twfe_decomposition(y, open_week)
    c = comps[0]                                      # the first cohort against the never-opened zones
    v = S.comparison_vector(y.shape, c)
    tr, ct, pre, post = c["treated"], c["control"], c["pre"], c["post"]
    assert abs(v[np.ix_(tr, post)].sum() - 1.0) < 1e-12        # the treated zones' post weights sum to one
    assert abs(v[np.ix_(ct, post)].sum() + 1.0) < 1e-12        # and the control zones' sum to minus one
    hand = ((y[np.ix_(tr, post)].mean() - y[np.ix_(tr, pre)].mean())
            - (y[np.ix_(ct, post)].mean() - y[np.ix_(ct, pre)].mean()))
    assert abs(float((v * y).sum()) - hand) < 1e-12
    rebuilt = sum(r["weight"] * S.comparison_vector(y.shape, cc) for r, cc in zip(rows, comps))
    assert np.allclose(rebuilt, S.twfe_cell_weights(D), atol=1e-9)
