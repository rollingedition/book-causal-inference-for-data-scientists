"""The propensity helpers on small cases with known answers: Newton's fit, matching with and without replacement, the
weights, and the balance measure. Nothing here times anything (W-17)."""
import lib  # noqa: F401
import numpy as np

from lib import propensity as P


def test_newton_recovers_known_logit_coefficients():
    rng = np.random.default_rng(3)                        # a test's own seeded generator, not the book's streams
    X = np.column_stack([np.ones(20_000), rng.standard_normal(20_000)])
    p = 1 / (1 + np.exp(-(X @ np.array([-0.5, 1.2]))))
    y = (rng.uniform(size=20_000) < p).astype(float)
    beta, _ = P.logit_newton(X, y)
    assert np.allclose(beta, [-0.5, 1.2], atol=0.05)


def test_match_with_replacement_takes_nearest_and_reuses():
    score_c = np.array([0.1, 0.5, 0.9])
    score_t = np.array([0.52, 0.49, 0.88])
    assert list(P.match_with_replacement(score_t, score_c)) == [1, 1, 2]   # 0.49 is nearer 0.5 than 0.1


def test_match_without_replacement_uses_each_control_once():
    score_c = np.array([0.1, 0.5, 0.9])
    score_t = np.array([0.52, 0.49, 0.88])
    m = P.match_without_replacement(score_t, score_c)
    assert len(set(m)) == 3                                # 0.52 takes 0.5, 0.49 must take 0.1, 0.88 takes 0.9
    assert list(m) == [1, 0, 2]


def test_matching_without_replacement_needs_enough_controls():
    try:
        P.match_without_replacement(np.array([0.1, 0.2]), np.array([0.3]))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_standardised_difference_is_zero_for_identical_groups_and_scales_with_gap():
    x = np.array([0.0, 1.0, 0.0, 1.0])
    t = np.array([True, True, False, False])
    assert abs(P.standardised_mean_difference(x, t)) < 1e-12
    shifted = x + np.array([1.0, 1.0, 0.0, 0.0])
    assert P.standardised_mean_difference(shifted, t) > 0


def test_ate_weights_average_about_one_when_stabilised_and_match_ipw_on_known_case():
    score = np.array([0.5, 0.5, 0.5, 0.5])
    t = np.array([True, False, True, False])
    w = P.ate_weights(score, t)
    assert np.allclose(w, 1.0)                             # constant score: every weight is one after stabilising
    y = np.array([3.0, 1.0, 5.0, 2.0])
    assert abs(P.weighted_difference(y, t, w) - (4.0 - 1.5)) < 1e-12


def test_trim_and_clip_keep_or_drop():
    score = np.array([0.01, 0.5, 0.99])
    assert list(P.trim_mask(score, 0.1, 0.9)) == [False, True, False]
    assert list(P.clip_scores(score, 0.05, 0.95)) == [0.05, 0.5, 0.95]


def test_choice_design_has_one_zone_column_fewer_than_zones():
    logs = {"zone": np.array(["z-a-01", "z-a-02", "z-b-01", "z-a-01"], dtype=object),
            "pre_orders": np.arange(4), "log_basket": np.zeros(4), "new": np.zeros(4, bool),
            "office": np.zeros(4, bool), "platform": np.array([0, 1, 2, 0]), "pass": np.zeros(4, bool)}
    X, names = P.choice_design(logs)
    assert X.shape == (4, 7 + 2)                           # 3 zones: 2 indicators besides the first
    assert sum(n.startswith("zone") for n in names) == 2


def test_overlap_summary_counts_the_overlap_and_the_trim():
    """Hand-checked: treated scores 0.05, 0.2, 0.95; control scores 0.5, 0.3, 0.6; trim to [0.1, 0.9]."""
    score = np.array([0.05, 0.2, 0.5, 0.95, 0.3, 0.6])
    treated = np.array([True, True, False, True, False, False])
    s = P.overlap_summary(score, treated, 0.1, 0.9)
    assert s["lo"] == 0.3 and s["hi"] == 0.6
    assert s["buyers_above"] == 1 and s["others_below"] == 0
    assert s["dropped"] == 2 and abs(s["dropped_share"] - 2 / 6) < 1e-12
    assert s["buyers_dropped"] == 2 and s["others_dropped"] == 0
    assert s["buyers_low"] == 1 and s["others_low"] == 0
    assert s["kept"].tolist() == [False, True, True, False, True, True]


def test_plot_overlap_draws_the_two_trim_bounds():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(1)
    score = rng.uniform(size=100)
    treated = rng.integers(0, 2, size=100).astype(bool)
    fig = P.plot_overlap(score, treated, 0.1, 0.9)
    ax = fig.axes[0]
    dashed = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert len(dashed) == 2
    plt.close(fig)
