"""The five learners on a world with one constant effect and confounding: each recovers the effect on average, and every
cross-fitted prediction comes from folds that leave the user out."""
import lib  # noqa: F401
import numpy as np

from lib import metalearners as ml
from lib.doubly_robust import cross_fit_folds


def _world(n=3000, seed=4):
    rng = np.random.default_rng(seed)
    # six columns, as ml_design gives: the last two are category codes (platform, zone) the learners read as categories
    x = np.column_stack([rng.normal(size=(n, 4)), rng.integers(0, 3, n), rng.integers(0, 6, n)]).astype(float)
    p = 1 / (1 + np.exp(-x[:, 0]))               # treatment depends on x: confounding
    t = rng.random(n) < p
    y = 2.0 * t + x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.5, size=n)
    return x, y, t


def test_every_learner_recovers_a_constant_effect_on_average():
    x, y, t = _world()
    folds = cross_fit_folds(len(y), np.random.default_rng(1))
    _, mu0, mu1, _ = ml.nuisances(x, y, t, folds)
    estimates = {"S": ml.s_learner(x, y, t, folds), "T": ml.t_learner(mu0, mu1)}
    estimates.update({k.split("-")[0]: v for k, v in ml.two_stage_learners(x, y, t, folds).items()})
    for name, tau in estimates.items():
        assert tau.shape == (len(y),), name
        assert abs(tau.mean() - 2.0) < 0.3, (name, tau.mean())


def test_two_stage_first_stage_never_sees_the_user_it_scores():
    """The two-stage learners refit their first stage on each outer fold's training users only: changing the outcome of
    a held-out user leaves that user's own two-stage estimate unchanged."""
    x, y, t = _world(n=600, seed=6)
    folds = cross_fit_folds(len(y), np.random.default_rng(3))
    base = ml.two_stage_learners(x, y, t, folds)
    tr, te = folds[0]
    y2 = y.copy()
    y2[te[:1]] += 50.0                             # one held-out user's outcome moves a lot
    moved = ml.two_stage_learners(x, y2, t, folds)
    for name in base:
        assert abs(moved[name][te[0]] - base[name][te[0]]) < 1e-12, name


def test_cross_fit_predicts_every_user_from_folds_that_leave_them_out():
    x, y, t = _world(n=400, seed=5)
    folds = cross_fit_folds(len(y), np.random.default_rng(2))
    for tr, te in folds:
        assert not set(tr) & set(te)
    (pred,) = ml.cross_fit(x, np.full(len(y), 3.0), folds, ml.hgb_regressor)
    assert np.allclose(pred, 3.0)                 # a constant target is predicted exactly from any training fold


def test_quintile_codes_rank_by_predicted_effect_with_ties_by_position():
    assert ml.quintile_codes(np.array([3.0, 1.0, 2.0, 5.0, 4.0])).tolist() == [2, 0, 1, 4, 3]
    assert ml.quintile_codes(np.zeros(10)).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_quintile_mean_se_is_the_mean_and_its_standard_error():
    score = np.array([1.0, 2.0, 3.0, 4.0])
    mean, se = ml.quintile_mean_se(score, np.array([True, False, True, False]))
    assert mean == 2.0 and abs(se - 1.0) < 1e-12


def test_error_and_correlation_of_a_shifted_truth():
    truth = np.array([0.0, 1.0, 2.0, 3.0])
    rmse, corr = ml.error_and_correlation(truth + 1.0, truth)
    assert abs(rmse - 1.0) < 1e-12 and abs(corr - 1.0) < 1e-12


def test_pre_period_bands_split_none_one_to_six_and_more():
    pre = np.array([0, 1, 6, 7])
    bands = {name: mask.tolist() for name, mask in ml.pre_period_bands(pre)}
    assert bands == {"none": [True, False, False, False], "1 to 6": [False, True, True, False],
                     "more than 6": [False, False, False, True]}


def test_five_learners_return_one_effect_per_user_for_each_learner():
    from lib.doubly_robust import book_folds

    rng = np.random.default_rng(2)
    n = 240
    X = rng.normal(size=(n, 6))
    X[:, 4:] = rng.integers(0, 3, size=(n, 2))
    t = rng.integers(0, 2, n).astype(bool)
    y = rng.poisson(1.0, n).astype(float) + t
    out = ml.five_learners(X, y, t, book_folds(n))
    assert list(out) == ["S-learner", "T-learner", "X-learner", "DR-learner", "R-learner"]
    assert all(v.shape == (n,) for v in out.values())


def test_causal_forest_returns_a_fitted_forest_with_one_effect_per_user():
    rng = np.random.default_rng(4)
    n = 300
    X = rng.normal(size=(n, 6))
    t = rng.integers(0, 2, n)
    y = X[:, 0] + t + rng.normal(size=n)
    forest = ml.causal_forest(X, y, t.astype(bool))
    assert forest.effect(X).shape == (n,)
