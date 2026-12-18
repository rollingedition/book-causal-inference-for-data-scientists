"""Qini curves by hand: the curve starts at zero and ends at the total gain, and a ranking that offers to the treated
responders first has a larger Qini area than the reverse ranking."""
import lib  # noqa: F401
import numpy as np

from lib import uplift


def test_curve_starts_at_zero_and_ends_at_the_total_gain():
    rng = np.random.default_rng(3)
    t = rng.integers(0, 2, size=200)
    y = rng.poisson(1.0, size=200).astype(float)
    share, gain = uplift.qini_curve(rng.normal(size=200), t, y)
    assert gain[0] == 0.0 and share[0] == 0.0 and share[-1] == 1.0
    total = len(y) * (y[t == 1].mean() - y[t == 0].mean())   # offering to everyone: all users times the difference
    assert abs(gain[-1] - total) < 1e-9
    share_o, gain_o = uplift.qini_curve(rng.normal(size=200), t, y, scale="offered")
    total_o = y[t == 1].sum() - y[t == 0].sum() * (t == 1).sum() / (t == 0).sum()   # scikit-uplift's scale
    assert abs(gain_o[-1] - total_o) < 1e-9


def test_curve_at_a_budget_equals_the_budget_gain():
    """Ties broken by user order, as budget_gain does: the curve's point at the budget is the budget's gain."""
    rng = np.random.default_rng(7)
    t = rng.integers(0, 2, size=500)
    y = rng.poisson(1.0, size=500).astype(float)
    score = rng.integers(0, 5, size=500).astype(float)     # many ties, on purpose
    share, gain = uplift.qini_curve(score, t, y)
    gain_at, _, _ = uplift.budget_gain(score, t, y, 100)
    assert abs(gain[np.flatnonzero(np.isclose(share, 0.2))[0]] - gain_at) < 1e-9


def test_ranking_that_offers_to_responders_first_has_the_larger_area():
    rng = np.random.default_rng(11)
    n = 2000
    t = rng.integers(0, 2, size=n)
    responder = rng.integers(0, 2, size=n).astype(float)   # half the users respond to the offer, half do not
    y = rng.poisson(1.0 + t * responder).astype(float)     # the offer adds orders for responders only
    score = responder + 0.01 * rng.random(n)               # ranks responders first, ties broken by noise
    share_good, gain_good = uplift.qini_curve(score, t, y)
    share_bad, gain_bad = uplift.qini_curve(-score, t, y)
    assert uplift.qini_area(share_good, gain_good) > uplift.qini_area(share_bad, gain_bad)


def test_gain_text_gives_the_gain_and_its_standard_error():
    from lib import report

    assert uplift.gain_text(1234.4, 56.7) == f"{report.fixed(1234.4, 0)} (standard error {report.fixed(56.7, 0)})"


def test_paired_text_is_the_difference_of_point_estimates_and_its_paired_standard_error():
    from lib import report

    point = {"a": 10.0, "base": 4.0}
    draws = {"a": np.array([9.0, 11.0, 10.0, 12.0]), "base": np.array([4.0, 5.0, 3.0, 4.5])}
    se = np.std(draws["a"] - draws["base"], ddof=1)
    assert uplift.paired_text(point, draws, "a", "base") == \
        f"{report.fixed(6.0, 0)} (paired standard error {report.fixed(se, 0)})"


def test_binary_qini_by_hand_matches_scikit_uplift():
    rng = np.random.default_rng(9)
    n = 400
    t = rng.integers(0, 2, n)
    yb = (rng.random(n) < 0.3 + 0.2 * t * (rng.random(n) < 0.5)).astype(float)
    hand, library = uplift.binary_qini(rng.normal(size=n), t, yb)
    assert abs(hand - library) < 1e-9


def test_plot_qini_draws_the_random_line_and_one_line_per_ranking():
    import matplotlib.pyplot as plt

    share = np.linspace(0, 1, 50)
    curves = {name: (share, share * k) for k, name in enumerate(
        ["true effect (simulator)", "S-learner", "T-learner", "X-learner", "DR-learner", "R-learner",
         "pre-period orders"], start=1)}
    fig = uplift.plot_qini(curves)
    assert len(fig.axes[0].lines) == 2 + len(curves)   # the random line, one per ranking, and the 20% budget line
    plt.close(fig)
