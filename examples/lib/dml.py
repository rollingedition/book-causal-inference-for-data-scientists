"""Double machine learning by hand: the partially linear estimator (PLR) and the interactive estimator (IRM), each from
cross-fitted nuisance predictions (plan section 8, chapter 4).

The partially linear model is Y = theta D + g(X) + U with D = m(X) + V. Its estimate is the slope of the residualised
outcome on the residualised treatment. The interactive model reads the effect off the two outcome models and the
propensity: its estimate is the AIPW estimate of the ATE, with the same cross-fitted nuisances. Every function takes the
out-of-fold predictions from `doubly_robust.cross_fit_predict`, so no function fits a model. The bootstrap resamples
users and keeps those predictions fixed.
"""
import numpy as np

from lib.doubly_robust import aipw_ate, aipw_scores, clip


def plr_residuals(y, d, ly, md):
    """The residualised outcome and treatment: y - E[Y|X] and d - E[D|X], from the cross-fitted predictions ly and md."""
    return y - ly, d - md


def plr_theta(yt, dt, idx=None):
    """The partially linear estimate: the sum of dt times yt over the sum of dt squared (the OLS slope of yt on dt, with
    no intercept, since both residuals have mean zero). `idx` restricts the sums to resampled users."""
    if idx is not None:
        yt, dt = yt[idx], dt[idx]
    return float((dt * yt).sum() / (dt * dt).sum())


def plr_scores(yt, dt, theta):
    """The per-user orthogonal score (yt - theta dt) dt, scaled so its mean is zero at the estimate. Its spread gives the
    analytic standard error; the book's interval resamples users instead."""
    return (yt - theta * dt) * dt / np.mean(dt * dt)


def irm_ate(y, d, g0, g1, e, trim=True):
    """The interactive estimate of the ATE: the AIPW mean of g1 - g0 + d (y - g1) / e - (1 - d)(y - g0) / (1 - e), with
    the cross-fitted outcome predictions g0 and g1 and the cross-fitted propensity e (trimmed as DoubleML trims)."""
    e = clip(e) if trim else e
    return aipw_ate(y, d, e, g1, g0)


def irm_scores(y, d, g0, g1, e, trim=True):
    """The per-user interactive score; its mean is irm_ate. The resampling interval averages these scores."""
    e = clip(e) if trim else e
    return aipw_scores(y, d, e, g1, g0)


def variance_weighted_effect(planted):
    """The simulator's value of the partially linear coefficient's target: each user's true effect weighted by the variance
    of the pass given the covariates, e (1 - e), with e the true propensity. Printed as truth only; not an estimate."""
    w = planted["propensity"] * (1 - planted["propensity"])
    return float((w * planted["effect"]).sum() / w.sum())
