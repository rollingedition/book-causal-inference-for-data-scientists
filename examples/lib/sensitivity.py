"""Sensitivity helpers for chapter 6: DoWhy's refuter options, the bias share an estimate carries, and DoubleML's own
sensitivity bound read into plain numbers.

Two traps this module keeps out of the examples. DoWhy 0.14's refuters take their seed as `random_state`. A
`random_seed` keyword reseeds NumPy's global generator, which changes every draw that runs after it, and an integer
`random_state` gives every simulation the same draws, so the data-subset refuter refits one subset over and over. Every
refuter call therefore goes through `refuter_options`, which passes a new generator for each call. And DoubleML
0.11.5's robustness value (RV, RVa) is its own rule: the value of cf_y = cf_d at which its bound reaches the null, with
rho held fixed. It is not Cinelli and Hazlett's robustness value, so `doubleml_bound` returns it under DoubleML's names
only. No E-value is computed here: its formula is not quoted from a source.
"""
import doubleml as dml
import numpy as np
import pandas as pd

from lib.doubly_robust import (aipw_ate, aipw_att, aipw_scores, clip, cross_fit_predict, g_computation_att,
                               hgb_classifier, hgb_regressor, linear_arm_predictions, ml_design, ratio_bootstrap)
from lib.propensity import att_weights, matched_att, weighted_difference

REFUTER_SEED_KEYWORD = "random_state"   # DoWhy 0.14 takes the seed here; "random_seed" reseeds NumPy's global generator


def refuter_options(seed=0, **extra):
    """The keyword arguments for one DoWhy refuter call: a new `np.random.RandomState(seed)` as `random_state`, then
    the refuter's own options. Each call gets its own generator, so the simulations within one call draw different
    numbers, and the same seed replays the same draws. A `random_seed` among the options is refused: it reseeds NumPy's
    global generator."""
    if "random_seed" in extra:
        raise KeyError("DoWhy 0.14 refuters reseed NumPy's global generator from random_seed; "
                       "pass the seed as random_state")
    return {REFUTER_SEED_KEYWORD: np.random.RandomState(seed), **extra}


def bias_share(estimate, truth):
    """The share of an estimate that is bias: (estimate - truth) / estimate. Positive when the estimate is above the
    truth. Undefined at an estimate of zero, so that case is refused."""
    if estimate == 0:
        raise ZeroDivisionError("the share of bias is undefined at an estimate of zero")
    return (estimate - truth) / estimate


def att_estimates(pc, folds):
    """Each estimator's ATT on one world's users, as (name, estimate) pairs in a fixed order. The cross-fitted learners
    use the same folds for every estimator, so the chapter 4 numbers share their splits."""
    y, t, score = pc.outcome, pc.treated, pc.score
    X = ml_design(pc.logs)
    # the cross-fitted nuisances, fitted once and reused by both doubly robust estimators
    mu1 = cross_fit_predict(X, y, folds, hgb_regressor, rows=t)
    mu0 = cross_fit_predict(X, y, folds, hgb_regressor, rows=~t)
    e = clip(cross_fit_predict(X, t.astype(int), folds, hgb_classifier, proba=True))
    ols1, ols0 = linear_arm_predictions(X, y, t)   # chapter 4's g-computation by hand: one straight line per arm
    return [
        ("naive difference in means", float(y[t].mean() - y[~t].mean())),
        ("g-computation, linear arms, ATT", float(g_computation_att(ols1, ols0, t))),
        ("inverse propensity weighting, ATT", float(weighted_difference(y, t, att_weights(score, t)))),
        ("matching on the propensity score, ATT", float(matched_att(y, t, score, replace=True))),
        ("g-computation, cross-fitted learners, ATT", float(g_computation_att(mu1, mu0, t))),
        ("AIPW, cross-fitted learners, ATT", float(aipw_att(y, t, e, mu0))),
    ]


def fit_plr_on_folds(y, D, X, folds):
    """DoubleMLPLR fitted on the book's folds (sample splitting off, the folds set by hand) with the book's learners.
    Returns the fitted model; its `sensitivity_analysis` is then available."""
    frame = pd.DataFrame(np.column_stack([y, D, X]), columns=["orders", "pass"] + [f"x{i}" for i in range(X.shape[1])])
    data = dml.DoubleMLData(frame, "orders", "pass", [f"x{i}" for i in range(X.shape[1])])
    plr = dml.DoubleMLPLR(data, ml_l=hgb_regressor(), ml_m=hgb_regressor(), n_folds=len(folds),
                          draw_sample_splitting=False)
    plr.set_sample_splitting(folds)
    plr.fit(n_jobs_cv=1)
    return plr


def doubleml_bound(plr, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95):
    """DoubleML's sensitivity bound for a fitted DoubleMLPLR, as plain numbers, under DoubleML's own names. Returns a
    dict: theta (the estimate), bound_lower and bound_upper (theta's bounds at the given confounding), ci_lower and
    ci_upper (the bounds' confidence interval), rv_percent and rva_percent (DoubleML's RV and RVa, in percent, at the
    null of zero). The RVs are found by DoubleML's own search over cf_y = cf_d, at the rho given."""
    plr.sensitivity_analysis(cf_y=cf_y, cf_d=cf_d, rho=rho, level=level, null_hypothesis=0.0)
    params = plr.sensitivity_params
    return {
        "theta": float(plr.coef[0]),
        "bound_lower": float(params["theta"]["lower"][0]),
        "bound_upper": float(params["theta"]["upper"][0]),
        "ci_lower": float(params["ci"]["lower"][0]),
        "ci_upper": float(params["ci"]["upper"][0]),
        "rv_percent": 100 * float(params["rv"][0]),
        "rva_percent": 100 * float(params["rva"][0]),
    }


def ate_readout(pc, folds, rng, B=500):
    """The readout's main estimate on one world's users: chapter 4's cross-fitted AIPW ATE over `folds`, with the
    percentile bootstrap of its per-user scores over users, the nuisance predictions held fixed. Returns a dict:
    estimate, lower and upper (the 95 percent interval)."""
    y, t, n = pc.outcome, pc.treated, len(pc.outcome)
    X = ml_design(pc.logs)
    mu1 = cross_fit_predict(X, y, folds, hgb_regressor, rows=t)
    mu0 = cross_fit_predict(X, y, folds, hgb_regressor, rows=~t)
    e = clip(cross_fit_predict(X, t.astype(int), folds, hgb_classifier, proba=True))
    lower, upper = ratio_bootstrap(aipw_scores(y, t, e, mu1, mu0), np.ones(n), rng, B=B)
    return {"estimate": aipw_ate(y, t, e, mu1, mu0), "lower": lower, "upper": upper}


def refute_coefficient(model, estimand, estimate, num_simulations):
    """DoWhy's three refuters on one estimate, each seeded through refuter_options (a new RandomState per call). Returns
    the new effect of each, by name: "placebo", "common cause" and "data subset" (80 percent of the users)."""
    def refute(method, **options):
        return model.refute_estimate(estimand, estimate, method_name=method,
                                     **refuter_options(0, num_simulations=num_simulations, **options)).new_effect
    return {
        "placebo": refute("placebo_treatment_refuter", placebo_type="permute"),
        "common cause": refute("random_common_cause"),
        "data subset": refute("data_subset_refuter", subset_fraction=0.8),
    }


def plr_bound(pc, folds):
    """DoubleML's sensitivity bound at the book's default confounding (cf_y = cf_d = 0.03, rho 1, 95 percent) on the
    partially linear estimate, fitted on `folds`. Returns doubleml_bound's dict."""
    plr = fit_plr_on_folds(pc.outcome, pc.treated.astype(float), ml_design(pc.logs), folds)
    return doubleml_bound(plr, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95)
