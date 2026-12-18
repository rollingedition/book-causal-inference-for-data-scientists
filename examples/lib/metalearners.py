"""The S, T, X, DR and R learners, by hand, from the book's HistGradientBoosting learners (chapter 5). Each returns one
effect per user. No user's own outcome sets its own estimate. The S and T learners are single-stage: each user's estimate
comes from models fitted on folds that leave that user out, and their nuisances (the outcome regressions, the arm means
and the propensity) are cross-fitted once by `nuisances`. The X, DR and R learners are two-stage, so they are fitted by
`two_stage_learners`, which refits the whole first stage inside each outer fold's training users: a user's outcome reaches
the first stage only through models that never predicted that user, and the second stage is fitted on pseudo-outcomes
built from those models, then predicts the held-out fold.
"""
import numpy as np
from threadpoolctl import threadpool_limits

from econml.dml import CausalForestDML

from lib.doubly_robust import CATEGORICAL, clip, cross_fit_folds, hgb_classifier, hgb_regressor

INNER_FOLDS = 3   # the first stage inside each outer fold is cross-fitted on three inner folds: five would not fit the
#                   45-second budget of the examples that run the two-stage learners on the 60,000 offer users


def _reg(categorical):
    return lambda: hgb_regressor(categorical=categorical)


def _clf(categorical):
    return lambda: hgb_classifier(categorical=categorical)


def cross_fit(X, y, folds, make, rows=None, weight=None, proba=False, at=None):
    """Out-of-fold predictions. For each fold, a fresh model from `make` (a function with no arguments) is fitted on the
    training users (only those where `rows` is True, if it is given; weighted by `weight`, if given) and predicts the test
    users at each matrix in `at` (X by default). Returns one array per matrix in `at`, one prediction per user."""
    at = (X,) if at is None else at
    outs = [np.empty(len(y)) for _ in at]
    # one thread per fit: at the book's two threads, HistGradientBoosting spends most of its time waiting on its own pool
    with threadpool_limits(limits=1):
        for tr, te in folds:
            if rows is not None:
                tr = tr[rows[tr]]
            model = make()
            if weight is None:
                model.fit(X[tr], y[tr])
            else:
                model.fit(X[tr], y[tr], sample_weight=weight[tr])
            for out, M in zip(outs, at):
                out[te] = model.predict_proba(M[te])[:, 1] if proba else model.predict(M[te])
    return outs


def nuisances(X, y, t, folds, categorical=CATEGORICAL):
    """The cross-fitted outcome regression for everyone (m), for the control arm (mu0) and the treated arm (mu1), and the
    clipped propensity (e), each at every user. `t` is the 0/1 treatment as a boolean array."""
    reg, clf = _reg(categorical), _clf(categorical)
    m, = cross_fit(X, y, folds, reg)
    mu0, = cross_fit(X, y, folds, reg, rows=~t)
    mu1, = cross_fit(X, y, folds, reg, rows=t)
    e, = cross_fit(X, t.astype(int), folds, clf, proba=True)
    return m, mu0, mu1, clip(e)


def s_learner(X, y, t, folds, categorical=CATEGORICAL):
    """One model on everyone, with the treatment as one more feature. The effect is its prediction with the treatment
    switched on minus its prediction with it switched off, for the same user."""
    n = len(y)
    p1, p0 = cross_fit(np.column_stack([X, t.astype(float)]), y, folds, _reg(categorical),
                       at=(np.column_stack([X, np.ones(n)]), np.column_stack([X, np.zeros(n)])))
    return p1 - p0


def t_learner(mu0, mu1):
    """Two separate outcome models, one per arm (from `nuisances`); the effect is their difference."""
    return mu1 - mu0


def _fit_predict(make, X_fit, y_fit, X_pred, weight=None, proba=False):
    """One model from `make`, fitted on all of (X_fit, y_fit), predicting X_pred (the probability of class 1 with
    `proba=True`). One thread, as in `cross_fit`."""
    with threadpool_limits(limits=1):
        model = make()
        if weight is None:
            model.fit(X_fit, y_fit)
        else:
            model.fit(X_fit, y_fit, sample_weight=weight)
        return model.predict_proba(X_pred)[:, 1] if proba else model.predict(X_pred)


def two_stage_learners(X, y, t, folds, categorical=CATEGORICAL):
    """The X-, DR- and R-learners, each user's effect from a fit that never saw that user's outcome. For each outer fold
    (train users `tr`, held-out users `te`): the first stage is refitted on the training users alone, by `nuisances` on
    inner folds drawn from them, so every training user's pseudo-outcome comes from models that did not predict that user.
    The second stage is fitted on those pseudo-outcomes and predicts `te`. The propensity used to weight the X-learner at
    `te` comes from a model fitted on the training users. Returns a dict of three arrays, one effect per user."""
    n = len(y)
    out = {"X-learner": np.empty(n), "DR-learner": np.empty(n), "R-learner": np.empty(n)}
    for k, fold in enumerate(folds):
        te = fold[1]
        for name, tau in _two_stage_fold(X, y, t, k, fold, categorical).items():
            out[name][te] = tau
    return out


def _two_stage_fold(X, y, t, k, fold, categorical):
    """The three two-stage learners for one outer fold `k` = (train, test), predicting the test users. The first stage
    uses INNER_FOLDS folds of the training users, seeded by `k`, so every fold's draw is fixed."""
    tr, te = fold
    reg, clf = _reg(categorical), _clf(categorical)
    Xtr, ytr, ttr = X[tr], y[tr], t[tr].astype(bool)
    inner = cross_fit_folds(len(tr), np.random.default_rng(k), k=INNER_FOLDS)   # drawn from the training users only
    m, mu0, mu1, e = nuisances(Xtr, ytr, ttr, inner, categorical)   # first stage, out-of-fold within the training users
    Xte = X[te]
    # X-learner: impute each arm's effect from the other arm's first-stage model, fit each arm, weight by the propensity
    tau1 = _fit_predict(reg, Xtr[ttr], (ytr - mu0)[ttr], Xte)
    tau0 = _fit_predict(reg, Xtr[~ttr], (mu1 - ytr)[~ttr], Xte)
    e_te = clip(_fit_predict(clf, Xtr, ttr.astype(int), Xte, proba=True))
    # DR-learner: the doubly robust score of each training user, regressed on X
    tau_dr = _fit_predict(reg, Xtr, dr_scores(ytr, ttr, mu0, mu1, e), Xte)
    # R-learner: the residualised outcome over the residualised treatment, weighted by its square
    rw = ttr.astype(float) - e
    tau_r = _fit_predict(reg, Xtr, (ytr - m) / rw, Xte, weight=rw ** 2)
    return {"X-learner": e_te * tau0 + (1 - e_te) * tau1, "DR-learner": tau_dr, "R-learner": tau_r}


def dr_scores(y, t, mu0, mu1, e):
    """Kennedy's doubly robust score for each user's effect: (T - e)(Y - mu_T) / (e (1 - e)) + mu1 - mu0, where mu_T is
    the arm model for the user's own arm. Its mean within any group of users estimates that group's average effect."""
    w = t.astype(float)
    return (w - e) * (y - np.where(t, mu1, mu0)) / (e * (1 - e)) + mu1 - mu0



def causal_forest(X, y, t):
    """The book's causal forest (chapter 5): EconML's CausalForestDML with the book's HistGradientBoosting nuisances,
    honest splits, 200 trees and the book's seeds, fitted on outcome y and the 0/1 treatment t. Returns the fitted forest."""
    forest = CausalForestDML(
        model_y=hgb_regressor(), model_t=hgb_classifier(),
        discrete_treatment=True,
        honest=True,
        n_estimators=200, min_samples_leaf=20,
        n_jobs=1,
        cv=5, random_state=0,
    )
    forest.fit(y, t.astype(int), X=X)
    return forest


def five_learners(X, y, t, folds):
    """The five meta-learners of chapter 5, one effect per user, keyed by name. The S and T learners share the
    single-stage nuisances; the X, DR and R learners come from `two_stage_learners`."""
    _, mu0, mu1, _ = nuisances(X, y, t, folds)
    two_stage = two_stage_learners(X, y, t, folds)
    return {
        "S-learner": s_learner(X, y, t, folds),
        "T-learner": t_learner(mu0, mu1),
        "X-learner": two_stage["X-learner"],
        "DR-learner": two_stage["DR-learner"],
        "R-learner": two_stage["R-learner"],
    }


def pre_period_bands(pre):
    """Chapter 5's pre-period bands as (name, mask) pairs: no orders before, 1 to 6, and more than 6."""
    return [("none", pre == 0), ("1 to 6", (pre >= 1) & (pre <= 6)), ("more than 6", pre > 6)]


def error_and_correlation(tau, true_effect):
    """The per-user error (RMSE of the estimate against the true effect) and the correlation with the true effect."""
    rmse = np.sqrt(np.mean((tau - true_effect) ** 2))
    corr = np.corrcoef(tau, true_effect)[0, 1]
    return rmse, corr


def quintile_codes(predicted):
    """Each user's quintile of predicted effect: 0 for the lowest fifth, 4 for the highest. Ties go to the earlier
    position, so pass the users in the order of their row numbers (sorted)."""
    order = np.lexsort((np.arange(len(predicted)), predicted))
    quintile = np.empty(len(predicted), dtype=int)
    quintile[order] = np.arange(len(predicted)) * 5 // len(predicted)   # 0 lowest predicted effect, 4 highest
    return quintile


def quintile_mean_se(score, rows):
    """The mean of score over the users in rows (a boolean mask), and its standard error."""
    return score[rows].mean(), score[rows].std(ddof=1) / np.sqrt(rows.sum())
