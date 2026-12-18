"""Propensity scores by hand, and what the book does with them: standardised mean differences, overlap and trimming,
nearest-neighbour matching, and inverse probability weights (plan section 8, chapter 3).

Every function takes numpy arrays and returns numpy arrays or numbers. None draws random numbers, so a result depends
only on its inputs. Chapter 3's examples print from these functions; chapter 4 imports the scores and the weights, so
change nothing here without rerunning both (P-9). The choice model is a logistic regression of the pass on the seven
pre-treatment covariates the pass graph names, with an intercept.
"""
import numpy as np
from scipy.special import expit


def logit_newton(X, y, tol=1e-10, max_iter=50):
    """Fit a logistic regression of the 0/1 vector y on the columns of X by Newton's method.

    Include a column of ones in X for the intercept. Returns (beta, iterations): the coefficients in the column order
    of X, and the number of Newton steps taken. Raises RuntimeError when the steps do not settle within max_iter.
    """
    beta = np.zeros(X.shape[1])                   # start every coefficient at zero (a score of one half)
    for it in range(1, max_iter + 1):
        p = expit(X @ beta)                       # fitted probabilities at the current coefficients
        grad = X.T @ (y - p)                      # gradient of the log-likelihood (the score)
        w = p * (1.0 - p)                         # the variance of each observation, the weights of the Hessian
        hess = X.T @ (X * w[:, None])             # X' W X: the observed information, positive definite here
        step = np.linalg.solve(hess, grad)        # one Newton step: beta + (X'WX)^-1 X'(y - p)
        beta = beta + step
        if np.max(np.abs(step)) < tol:            # stop when no coefficient moves by more than tol
            return beta, it
    raise RuntimeError(f"logit_newton did not converge in {max_iter} steps")


def propensity_scores(X, treated):
    """The estimated propensity score of each row: the fitted probability of treatment from logit_newton.

    Returns (score, beta). `treated` is a boolean or 0/1 vector; X must include the intercept column.
    """
    beta, _ = logit_newton(X, treated.astype(float))
    return expit(X @ beta), beta


def standardised_mean_difference(x, treated, weights=None):
    """The standardised mean difference of covariate x between treated and control rows.

    The difference of the two (weighted) means, over the pooled standard deviation of the unweighted sample, so the
    value before weighting and after it share one scale (Austin 2011). Dummies work the same way: the mean is the share.
    """
    treated = treated.astype(bool)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    m1 = np.sum(w[treated] * x[treated]) / np.sum(w[treated])
    m0 = np.sum(w[~treated] * x[~treated]) / np.sum(w[~treated])
    s1, s0 = x[treated].std(ddof=1), x[~treated].std(ddof=1)
    return (m1 - m0) / np.sqrt((s1 ** 2 + s0 ** 2) / 2.0)


def overlap_range(score, treated):
    """(lo, hi): the scores both groups cover, from the larger of the two minimums to the smaller of the two maximums.

    Users with a score outside this range have no counterpart in the other group.
    """
    treated = treated.astype(bool)
    lo = max(score[treated].min(), score[~treated].min())
    hi = min(score[treated].max(), score[~treated].max())
    return lo, hi


def trim_mask(score, lo, hi):
    """Which users are kept when trimming to [lo, hi]: True for scores inside the closed interval, False outside.

    Trimming drops users, so it changes which population an estimate describes; clipping (below) keeps every user.
    """
    return (score >= lo) & (score <= hi)


def clip_scores(score, lo, hi):
    """Scores pulled into [lo, hi]: the weights use the clipped score, and no user is dropped (DoWhy's default is 0.05
    and 0.95)."""
    return np.clip(score, lo, hi)


def match_with_replacement(score_t, score_c):
    """For each treated score, the position of its nearest control score, with replacement.

    A control can be the nearest match for many treated users. Ties go to the control with the lower score. Returns an
    integer array of positions into score_c, one per treated user, in the order of score_t.
    """
    order = np.argsort(score_c, kind="stable")    # controls sorted by score; `order` maps back to positions
    cs = score_c[order]
    pos = np.searchsorted(cs, score_t)            # the first control at or above each treated score
    left = np.clip(pos - 1, 0, len(cs) - 1)       # the nearest control below
    right = np.clip(pos, 0, len(cs) - 1)          # the nearest control at or above
    take_right = np.abs(cs[right] - score_t) < np.abs(cs[left] - score_t)   # strict: ties keep the lower score
    return order[np.where(take_right, right, left)]


def match_without_replacement(score_t, score_c):
    """For each treated score, the position of its nearest control that no earlier treated user has taken.

    Treated users are matched in the order given (population order in the examples), one control each. Raises
    ValueError when there are fewer controls than treated users. Returns positions into score_c.
    """
    if len(score_t) > len(score_c):
        raise ValueError("fewer controls than treated users: matching without replacement is impossible")
    order = np.argsort(score_c, kind="stable")
    cs = score_c[order]
    free = np.ones(len(cs), dtype=bool)           # a control, once matched, is not free again
    out = np.empty(len(score_t), dtype=np.int64)
    for i, s in enumerate(score_t):
        pos = np.searchsorted(cs, s)
        below = pos - 1
        while below >= 0 and not free[below]:     # nearest free control below
            below -= 1
        above = pos
        while above < len(cs) and not free[above]:  # nearest free control at or above
            above += 1
        if below < 0 or (above < len(cs) and cs[above] - s < s - cs[below]):
            k = above
        else:
            k = below
        free[k] = False
        out[i] = order[k]
    return out


def matched_att(y, treated, score, replace=True):
    """The matched estimate of the ATT: the mean outcome of the treated minus the mean outcome of their matched controls.

    Matches each treated user to the nearest control on the score; `replace` chooses matching with or without
    replacement. Returns a number.
    """
    treated = treated.astype(bool)
    score_t, score_c = score[treated], score[~treated]
    y_t, y_c = y[treated], y[~treated]
    match = match_with_replacement(score_t, score_c) if replace else match_without_replacement(score_t, score_c)
    return float(y_t.mean() - y_c[match].mean())


def ate_weights(score, treated, stabilised=True):
    """Inverse probability weights for the ATE: 1 / score for the treated, 1 / (1 - score) for the controls.

    Stabilised weights multiply each group's weight by its share of the sample (the treated share for the treated,
    one minus it for the controls), so the weights average about 1 and the narrowest range is kept (What If, 12.3).
    """
    treated = treated.astype(bool)
    w = np.where(treated, 1.0 / score, 1.0 / (1.0 - score))
    if stabilised:
        share = treated.mean()
        w = w * np.where(treated, share, 1.0 - share)
    return w


def att_weights(score, treated):
    """Inverse probability weights for the ATT: 1 for the treated, score / (1 - score) for the controls.

    The controls are reweighted to look like the treated; the treated keep their own weight of 1.
    """
    treated = treated.astype(bool)
    return np.where(treated, 1.0, score / (1.0 - score))


def weighted_difference(y, treated, weights):
    """The normalised (Hajek) weighted estimate: the weighted mean of y among the treated minus the same among controls.

    Each group's weights are divided by their own sum, so the estimate stays inside the range of y for a binary
    outcome. Returns a number.
    """
    treated = treated.astype(bool)
    m1 = np.sum(weights[treated] * y[treated]) / np.sum(weights[treated])
    m0 = np.sum(weights[~treated] * y[~treated]) / np.sum(weights[~treated])
    return float(m1 - m0)


def choice_design(logs):
    """The choice model's design matrix and column names, from a scenario's observed columns (chapter 3's adjustment set).

    Columns: an intercept, pre-period orders, log basket, new, office, Android and web (iOS is the base), then one
    indicator per zone except the first. Zones are nested in cities, so zone indicators stand in for the city dummies,
    which would be collinear with them. Returns (X, names).
    """
    zones, zone_code = np.unique(logs["zone"], return_inverse=True)   # sorted zone IDs; codes index them
    columns = {
        "intercept": np.ones(len(zone_code)),
        "pre_orders": logs["pre_orders"].astype(float),
        "log_basket": logs["log_basket"].astype(float),
        "new": logs["new"].astype(float),
        "office": logs["office"].astype(float),
        "Android": (logs["platform"] == 1).astype(float),
        "web": (logs["platform"] == 2).astype(float),
    }
    for k in range(1, len(zones)):
        columns[f"zone {zones[k]}"] = (zone_code == k).astype(float)
    names = list(columns)
    return np.column_stack([columns[name] for name in names]), names


def overlap_summary(score, treated, trim_lo, trim_hi):
    """The counts behind chapter 3's overlap lines: the overlap range, the users outside it, and what trimming to
    [trim_lo, trim_hi] drops. Returns a dict; "kept" is the mask of users the trim keeps (trim_mask)."""
    treated = treated.astype(bool)
    lo, hi = overlap_range(score, treated)
    kept = trim_mask(score, trim_lo, trim_hi)
    low = score < trim_lo
    return {
        "lo": lo, "hi": hi, "kept": kept,
        "buyers_above": int((score[treated] > hi).sum()),
        "others_below": int((score[~treated] < lo).sum()),
        "dropped": int((~kept).sum()),
        "dropped_share": float((~kept).mean()),
        "buyers_dropped": int((treated & ~kept).sum()),
        "others_dropped": int((~treated & ~kept).sum()),
        "buyers_low": int((treated & low).sum()),
        "others_low": int((~treated & low).sum()),
    }


def plot_overlap(score, treated, trim_lo, trim_hi):
    """The score distribution in each group, with the trimming bounds dashed (chapter 3's overlap figure). Returns the
    figure; the example saves it."""
    from lib.figures import ACCENT, MUTED, new_figure

    treated = treated.astype(bool)
    fig, ax = new_figure()
    bins = np.linspace(0, 1, 41)
    ax.hist(score[treated], bins=bins, color=ACCENT, alpha=0.8, label="bought the pass")
    ax.hist(score[~treated], bins=bins, color=MUTED, alpha=0.6, label="did not buy")
    ax.axvline(trim_lo, color=MUTED, linestyle="--")
    ax.axvline(trim_hi, color=MUTED, linestyle="--")
    ax.set_xlabel("propensity score (fitted probability of buying the pass)")
    ax.set_ylabel("users")
    ax.legend()
    return fig
