"""Doubly robust estimators by hand: g-computation (regression standardisation), AIPW (augmented inverse probability
weighting), the book's cross-fitting folds, and the nuisance learners that chapters 4 to 6 share (plan section 8,
chapter 4).

Every function takes numpy arrays. Nothing here reads the planted values. Folds are drawn from a passed Generator,
or from the book's shared stream `analysis/cross-fit/folds` (`book_folds`), so every example that cross-fits gets the
same splits. The nuisance learners are fixed here (HistGradientBoosting, random_state = lib.SEED, early stopping
off): chapters 5 and 6 import them, so change nothing here without rerunning those chapters (P-9).
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import lib
from lib import world
from lib.bootstrap import bootstrap_interval
from lib.ols import hc1_ols
from lib.figures import ACCENT, INK, MUTED, new_figure, save
from lib.propensity import ate_weights, att_weights, propensity_scores, weighted_difference

FOLDS = 5          # the book's cross-fitting folds (plan section 9, P-5)
TRIM = 0.01        # the propensity is kept inside [TRIM, 1 - TRIM] inside the cross-fitted estimators (DoubleML's default)


CATEGORICAL = [4, 5]   # ml_design's platform and zone columns: categories, so the order of the zone codes cannot matter


def hgb_regressor(categorical=CATEGORICAL):
    """The book's regression nuisance: a HistGradientBoosting regressor, random_state fixed, early stopping off, with
    the categorical columns (by default platform and zone, ml_design's) read as categories, so that the estimate cannot
    depend on the arbitrary order of their codes."""
    return HistGradientBoostingRegressor(random_state=lib.SEED, early_stopping=False, categorical_features=categorical)


def hgb_classifier(categorical=CATEGORICAL):
    """The book's choice nuisance: a HistGradientBoosting classifier, the same settings as hgb_regressor."""
    return HistGradientBoostingClassifier(random_state=lib.SEED, early_stopping=False, categorical_features=categorical)


def cross_fit_folds(n, rng, k=FOLDS):
    """k folds of n users, from a Generator: a list of k (train, test) pairs of sorted index arrays. Every user is in
    exactly one test fold, and the training users are the rest."""
    perm = rng.permutation(n)                    # one shuffle, then k contiguous blocks of it
    tests = np.array_split(perm, k)
    return [(np.sort(np.setdiff1d(np.arange(n), te)), np.sort(te)) for te in tests]


def book_folds(n):
    """The book's shared folds for n users, from the named stream every cross-fitting example uses. Shared on purpose:
    chapters 4 to 6 print numbers that should move together, so they must cross-fit over the same splits."""
    return cross_fit_folds(n, world.stream("analysis/cross-fit/folds"))


def cross_fit_predict(X, y, folds, make_model, rows=None, proba=False):
    """Out-of-fold predictions for every user. For each fold, a fresh model is fitted on the training users (only those
    where `rows` is True, if it is given) and predicts every user in the test fold. Returns one prediction per user.

    With `proba=True` the prediction is the fitted probability of class 1 (for a 0/1 target).
    """
    out = np.empty(len(y))
    for tr, te in folds:
        if rows is not None:
            tr = tr[rows[tr]]                    # e.g. only the controls, when predicting their outcome
        model = make_model().fit(X[tr], y[tr])
        out[te] = model.predict_proba(X[te])[:, 1] if proba else model.predict(X[te])
    return out


def linear_arm_predictions(X, y, t):
    """g-computation's outcome models: an OLS fitted on the treated users and another on the controls, each predicting
    for every user. Returns (mu1, mu0): the fitted outcome at treatment 1 and at treatment 0, one per user.

    X must include a column of ones. The two fits differ in their slopes, so the effect may vary across users.
    """
    beta1, _ = hc1_ols(X[t], y[t])
    beta0, _ = hc1_ols(X[~t], y[~t])
    return X @ beta1, X @ beta0


def g_computation_ate(mu1, mu0):
    """The ATE by standardisation: the mean over all users of the predicted difference mu1 - mu0."""
    return float(np.mean(mu1 - mu0))


def g_computation_att(mu1, mu0, t):
    """The ATT by standardisation: the mean over the treated users of the predicted difference mu1 - mu0."""
    return float(np.mean((mu1 - mu0)[t]))


def aipw_scores(y, t, e, mu1, mu0):
    """The per-user AIPW score for the ATE: mu1 - mu0 + t (y - mu1) / e - (1 - t) (y - mu0) / (1 - e).

    Its mean is the AIPW estimate. It is consistent if either the outcome predictions (mu1, mu0) or the propensity e is
    right; the same score is the orthogonal (Neyman) score that the DML estimators average.
    """
    t = t.astype(float)
    return mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)


def aipw_att_terms(y, t, e, mu0):
    """The two per-user numerators of the AIPW ATT: (t - (1 - t) e / (1 - e)) (y - mu0). The estimate is their mean
    over the mean of t, which is the ratio that `ratio_bootstrap` resamples."""
    t = t.astype(float)
    return (t - (1 - t) * e / (1 - e)) * (y - mu0)


def clip(e, trim=TRIM):
    """The propensity kept inside [trim, 1 - trim], as DoubleML's trimming does. The estimate changes only when some
    fitted propensity falls outside that band, so the chosen band is printed beside each cross-fitted estimate."""
    return np.clip(e, trim, 1 - trim)


def aipw_ate(y, t, e, mu1, mu0):
    """The AIPW estimate of the ATE: the mean of the per-user AIPW score."""
    return float(aipw_scores(y, t, e, mu1, mu0).mean())


def aipw_att(y, t, e, mu0):
    """The AIPW estimate of the ATT: the mean numerator over the share of treated users."""
    return float(aipw_att_terms(y, t, e, mu0).mean() / t.mean())


def ratio_bootstrap(num, den, rng, B=500):
    """The percentile interval for mean(num) / mean(den), resampling users, with the per-user scores held fixed.

    The nuisances are never refitted in a draw: each draw only re-averages the cross-fitted per-user scores. For the ATE,
    den is all ones. Returns (lo, hi).
    """
    return bootstrap_interval(lambda idx: num[idx].mean() / den[idx].mean(), len(num), rng, B=B)


def ols_ate(y, t, X):
    """The g-computation ATE from a linear outcome model fitted on the given columns (X includes the intercept)."""
    mu1, mu0 = linear_arm_predictions(X, y, t.astype(bool))
    return g_computation_ate(mu1, mu0)


def ml_design(logs):
    """The covariates the machine-learning nuisances read, for a scenario with zones: pre-period orders, log basket,
    new, office, platform code and zone code (the zones as codes 0 to 47 in sorted ID order; the learners from
    hgb_regressor and hgb_classifier read columns 4 and 5 as categories, so the codes' order does not matter). The same adjustment set as chapter 3's choice model, without its intercept and zone dummies."""
    zone_code = np.unique(logs["zone"], return_inverse=True)[1]   # sorted zone IDs; codes index them
    return np.column_stack([
        logs["pre_orders"].astype(float), logs["log_basket"].astype(float), logs["new"].astype(float),
        logs["office"].astype(float), logs["platform"].astype(float), zone_code.astype(float),
    ])


def three_ate_estimates(y, t, X_outcome, X_choice):
    """Regression, IPW and AIPW for the ATE, with the outcome model on X_outcome and the choice model on X_choice (either
    may leave out a column). Returns (regression, IPW, AIPW)."""
    mu1, mu0 = linear_arm_predictions(X_outcome, y, t)
    score, _ = propensity_scores(X_choice, t)
    return (g_computation_ate(mu1, mu0), weighted_difference(y, t, ate_weights(score, t)),
            aipw_ate(y, t, score, mu1, mu0))


def plot_three_estimators(panels, truth, names, fname):
    """The one-model-wrong figure: one panel per (title, (regression, IPW, AIPW)), each estimator a row with a dot at its
    estimate and a line to the dashed true effect. Saved as examples/figures/{fname}.svg."""
    fig, axes = new_figure(columns=len(panels), sharex=True)
    for ax, (title, values) in zip(axes, panels):
        for i, value in enumerate(values):
            ax.plot([truth, value], [i, i], color=MUTED, lw=0.8)
            ax.scatter([value], [i], color=ACCENT if names[i] == "AIPW" else INK, zorder=3)
        ax.axvline(truth, color=INK, ls="--", lw=0.8)
        ax.set_yticks(range(len(names)), names)
        ax.set_title(title, fontsize=9, loc="left")
        ax.invert_yaxis()
    fig.supxlabel("ATE, orders per user (dashed: true effect, simulator)", fontsize=9)   # one title, not one per panel
    save(fig, fname)


def redeemer_comparison(obs):
    """The discount offer's observational estimates of the ATT among redeemers: the redeemers against every user outside
    the test. Returns the redeemer indicator t, the naive difference, regression, IPW, cross-fitted AIPW and the per-user
    AIPW terms that the bootstrap resamples."""
    test = obs["group"] == "test"
    redeemed = obs["redeemed"].astype(bool)
    keep = redeemed | ~test
    t = redeemed[keep]
    y = obs["orders"].astype(float)[keep]
    new, city, platform, pre = (obs[k][keep].astype(float) for k in ("new", "city", "platform", "pre_orders"))
    n = len(y)
    Xo = np.column_stack([np.ones(n), pre, new, city == 1, city == 2, platform == 1, platform == 2]).astype(float)
    Xm = np.column_stack([pre, new, city, platform]).astype(float)   # the learners' covariates; city and platform categorical
    naive = y[t].mean() - y[~t].mean()
    beta0, _ = hc1_ols(Xo[~t], y[~t])
    regression = float(np.mean((y - Xo @ beta0)[t]))
    score, _ = propensity_scores(Xo, t)
    ipw = weighted_difference(y, t, att_weights(score, t))
    folds = book_folds(n)
    m0 = cross_fit_predict(Xm, y, folds, lambda: hgb_regressor([2, 3]), rows=~t)
    e = cross_fit_predict(Xm, t.astype(int), folds, lambda: hgb_classifier([2, 3]), proba=True)
    terms = aipw_att_terms(y, t, clip(e), m0)
    return {"t": t, "naive": naive, "regression": regression, "ipw": ipw,
            "aipw": float(terms.mean() / t.mean()), "terms": terms}


def clipped_users(e, trim=TRIM):
    """How many users' fitted propensities fall outside the band that clip keeps them in (so clip changes their weights)."""
    return int(np.sum(clip(e, trim) != e))
