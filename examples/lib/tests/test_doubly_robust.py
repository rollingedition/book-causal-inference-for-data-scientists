"""Doubly robust pieces: folds partition the users, the outcome predictions are exact on a linear world, AIPW is
consistent when either nuisance is right, and the bootstrap of cross-fitted scores never refits anything."""
import lib  # noqa: F401
import numpy as np

from lib import doubly_robust as dr


def test_folds_partition_the_users():
    folds = dr.cross_fit_folds(103, np.random.default_rng(1), k=5)
    tests = np.concatenate([te for _, te in folds])
    assert sorted(tests.tolist()) == list(range(103))             # every user is in exactly one test fold
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0                    # training and test users never overlap


def test_linear_arm_predictions_recover_a_linear_world():
    rng = np.random.default_rng(2)
    n = 4000
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    t = rng.random(n) < 0.4
    y = 1.0 + 2.0 * X[:, 1] + 0.5 * t + 0.25 * t * X[:, 1]      # the effect varies with x: 0.5 + 0.25 x
    mu1, mu0 = dr.linear_arm_predictions(X, y, t)
    assert np.allclose(mu1 - mu0, 0.5 + 0.25 * X[:, 1], atol=1e-8)
    assert abs(dr.g_computation_att(mu1, mu0, t) - (0.5 + 0.25 * X[t, 1]).mean()) < 1e-8


def test_aipw_is_consistent_when_the_outcome_model_is_right_and_the_choice_model_is_wrong():
    rng = np.random.default_rng(3)
    n = 200_000
    x = rng.normal(size=n)
    e_true = 1 / (1 + np.exp(-x))
    t = rng.random(n) < e_true
    y = 2.0 * x + 1.0 * t + rng.normal(size=n)                    # true ATE = 1
    mu1, mu0 = 2.0 * x + 1.0, 2.0 * x                              # the outcome model is exact
    wrong_e = np.full(n, 0.5)                                      # the choice model says nothing about x
    assert abs(dr.aipw_ate(y, t, wrong_e, mu1, mu0) - 1.0) < 0.02


def test_aipw_is_consistent_when_the_choice_model_is_right_and_the_outcome_model_is_wrong():
    rng = np.random.default_rng(4)
    n = 200_000
    x = rng.normal(size=n)
    e_true = 1 / (1 + np.exp(-x))
    t = rng.random(n) < e_true
    y = 2.0 * x + 1.0 * t + rng.normal(size=n)
    wrong_mu1 = np.zeros(n)                                        # the outcome model predicts nothing useful
    wrong_mu0 = np.zeros(n)
    assert abs(dr.aipw_ate(y, t, e_true, wrong_mu1, wrong_mu0) - 1.0) < 0.05


def test_ratio_bootstrap_holds_the_scores_fixed_and_is_reproducible():
    num = np.array([1.0, 2.0, 3.0, 4.0] * 50)
    den = np.ones(200)
    a = dr.ratio_bootstrap(num, den, np.random.default_rng(5), B=100)
    b = dr.ratio_bootstrap(num, den, np.random.default_rng(5), B=100)
    assert a == b
    assert a[0] < num.mean() < a[1]


def test_three_estimates_recover_a_linear_world_with_both_models_right():
    rng = np.random.default_rng(4)
    n = 20_000
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    t = rng.random(n) < 1 / (1 + np.exp(-X[:, 1]))
    y = 1.0 + 2.0 * X[:, 1] + 0.5 * t
    regression, ipw, aipw = dr.three_ate_estimates(y, t, X, X)
    assert abs(regression - 0.5) < 0.02 and abs(aipw - 0.5) < 0.05 and abs(ipw - 0.5) < 0.1
