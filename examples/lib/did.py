"""Difference-in-differences on zone-week panels, by hand (chapter 8; chapters 9 and 10 add to it).

The book's own code in numpy, for panels of zones by weeks: the 2 by 2 DiD from four means, a single-cohort event study
with zone-clustered standard errors (CR1: G / (G - 1) times (N - 1) / (N - K)), and a zone bootstrap that resamples
treated and control zones within their own arms. Nothing here reads a scenario's planted values; the examples print
those beside the estimates.
"""
import numpy as np


def two_by_two(y, t_idx, c_idx, pre, post):
    """The 2 by 2 DiD: the treated zones' change over the post weeks minus the control zones' change.

    `y` is the zones-by-weeks array; `t_idx` and `c_idx` are zone positions (repeats allowed, as the bootstrap draws
    them); `pre` and `post` are week positions. Each change is a difference of means over the zones and weeks given.
    """
    t_idx, c_idx = np.asarray(t_idx), np.asarray(c_idx)
    pre, post = np.asarray(pre), np.asarray(post)
    treated_change = y[np.ix_(t_idx, post)].mean() - y[np.ix_(t_idx, pre)].mean()
    control_change = y[np.ix_(c_idx, post)].mean() - y[np.ix_(c_idx, pre)].mean()
    return float(treated_change - control_change)


def cell_means(y, t_idx, c_idx, pre, post):
    """The four cell means behind `two_by_two`, as a dict, so an example can print each one."""
    t_idx, c_idx = np.asarray(t_idx), np.asarray(c_idx)
    pre, post = np.asarray(pre), np.asarray(post)
    return {
        "treated_pre": float(y[np.ix_(t_idx, pre)].mean()),
        "treated_post": float(y[np.ix_(t_idx, post)].mean()),
        "control_pre": float(y[np.ix_(c_idx, pre)].mean()),
        "control_post": float(y[np.ix_(c_idx, post)].mean()),
    }


def cr1_cov(X, resid, groups):
    """The full CR1 covariance matrix of the coefficients in X, clustered by `groups`.

    The sandwich: bread (X'X)^-1, meat the sum over clusters of the cluster's score outer product, and the CR1
    correction G / (G - 1) times (N - 1) / (N - K), with K the number of columns of X.
    """
    X = np.asarray(X, dtype=float)
    groups = np.asarray(groups)
    bread = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    labels = np.unique(groups)
    for g in labels:
        rows = groups == g
        score = X[rows].T @ resid[rows]
        meat += np.outer(score, score)
    G, (N, K) = len(labels), X.shape
    return bread @ meat @ bread * (G / (G - 1)) * ((N - 1) / (N - K))


def cr1_se(X, resid, groups):
    """Cluster-robust standard errors for each column of X, clustered by `groups` (CR1): the square roots of
    `cr1_cov`'s diagonal."""
    return np.sqrt(np.diag(cr1_cov(X, resid, groups)))


def event_study(y, treated, open_week, weeks, ref_week):
    """A single-cohort event study, as `event_study_cov` below; returns {event time: (coefficient, zone-clustered
    standard error)} only."""
    return event_study_cov(y, treated, open_week, weeks, ref_week)[0]


def event_study_cov(y, treated, open_week, weeks, ref_week):
    """A single-cohort event study: zone and week fixed effects, one indicator per event time for the treated zones.

    `y` is (zones, len(weeks)) for the sample; `treated` marks the zones that open at `open_week` (the rest are
    controls); `weeks` gives the week number of each column. Event time `k` is week minus `open_week`. The event time
    `ref_week` (a week number) is the omitted baseline, so its event time gets no indicator. Returns (est, cov): est is
    {event time: (coefficient, zone-clustered standard error)} for every other event time the treated zones reach in
    the sample, and cov is the CR1 covariance matrix of those coefficients, in sorted event-time order.
    """
    y = np.asarray(y, dtype=float)
    treated = np.asarray(treated, dtype=bool)
    weeks = np.asarray(weeks, dtype=int)
    Z, W = y.shape
    zone_of = np.repeat(np.arange(Z), W)          # each cell's zone, row by row
    week_pos = np.tile(np.arange(W), Z)           # each cell's column
    k = weeks[week_pos] - open_week               # event time of each cell (meaningful for treated zones)
    is_tr = treated[zone_of]
    event_times = sorted({int(j) for j in k[is_tr]} - {int(ref_week) - int(open_week)})

    n_cols = Z + (W - 1) + len(event_times)       # zone dummies, week dummies (first week dropped), event dummies
    X = np.zeros((Z * W, n_cols))
    X[np.arange(Z * W), zone_of] = 1.0
    later = week_pos > 0
    X[np.flatnonzero(later), Z + week_pos[later] - 1] = 1.0
    first_event = Z + W - 1
    for c, j in enumerate(event_times):
        X[is_tr & (k == j), first_event + c] = 1.0

    yv = y.reshape(-1)
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    V = cr1_cov(X, yv - X @ beta, zone_of)[first_event:, first_event:]
    est = {j: (float(b), float(np.sqrt(V[c, c]))) for c, (j, b) in enumerate(zip(event_times, beta[first_event:]))}
    return est, V


def joint_lead_test(est, cov, n_zones):
    """The Wald test that every lead (event time below zero) is zero, with the CR1 covariance `cov` of `est`.

    F = b' V^-1 b / L for the L leads, referred to F(L, n_zones - 1), the clusters being zones. Returns (F, p)."""
    from scipy import stats
    keys = sorted(est)
    idx = [c for c, j in enumerate(keys) if j < 0]
    b = np.array([est[keys[c]][0] for c in idx])
    F = float(b @ np.linalg.solve(cov[np.ix_(idx, idx)], b) / len(idx))
    return F, float(stats.f.sf(F, len(idx), n_zones - 1))


def zone_bootstrap(stat, t_idx, c_idx, rng, B=500, level=0.95):
    """Percentile interval from resampling zones with replacement, within each arm.

    `stat(t_zones, c_zones)` takes the drawn zone positions (repeats allowed) and returns a number. Each draw keeps
    the treated and control counts of the sample, so every resample has both arms. `rng` is a numpy Generator, normally
    `world.stream("analysis/{example_id}/bootstrap")`. Returns (lo, hi).
    """
    t_idx, c_idx = np.asarray(t_idx), np.asarray(c_idx)
    draws = np.empty(B)
    for b in range(B):
        t_pick = rng.choice(t_idx, size=len(t_idx), replace=True)
        c_pick = rng.choice(c_idx, size=len(c_idx), replace=True)
        draws[b] = stat(t_pick, c_pick)
    tail = (1 - level) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return float(lo), float(hi)


def show_event_study(est, open_week, n_zones, truth, ref_week=43):
    """Print each event time's coefficient with its 95% zone-clustered interval (t with n_zones - 1 degrees of freedom),
    then the truth in the same weeks, one line each; `truth` maps event time to the expected effect. A lead is a
    pre-period difference (treated minus control, from the baseline week `ref_week`), not an effect; a lag is the effect
    in that week against the baseline. Returns the number of leads whose interval excludes zero."""
    from scipy import stats
    from lib import report
    crit = stats.t.ppf(0.975, n_zones - 1)
    leads_apart = 0
    for j in sorted(est):
        b, s = est[j]
        lo, hi = b - crit * s, b + crit * s
        week = open_week + j
        if j < 0:
            leads_apart += int(lo > 0 or hi < 0)
            label = (f"lead (pre-trend), event time {j}, week {week}, treated minus control change from week "
                     f"{ref_week}, orders per zone-week")
        else:
            label = (f"lag, event time {j}, week {week}, effect in that week against week {ref_week}, wave-1 zones, "
                     "orders per zone-week")
        report.show(label, f"{report.fixed(b, 2)} {report.interval(lo, hi, 2)}")
        report.show(f"true effect (simulator), wave-1 zones, week {week}", report.fixed(truth[j], 3))
    return leads_apart


def show_joint_leads(est, cov, n_zones):
    """Print the joint test that all leads are zero, as F and p on separate lines (CR1, F with L and n_zones - 1
    degrees of freedom)."""
    from lib import report
    F, p = joint_lead_test(est, cov, n_zones)
    n_leads = sum(j < 0 for j in est)
    df = f"{n_leads} and {n_zones - 1} degrees of freedom"
    report.show(f"joint test, all {n_leads} leads zero, F (CR1, {df})", report.fixed(F, 2))
    report.show(f"joint test, all {n_leads} leads zero, p (CR1, {df})", report.fixed(p, 4))


def zone_frame(y, t_idx, c_idx, weeks, pre_last):
    """The zone-week rows of a 2 by 2 regression: one row per zone and week, with `orders`, `zone`, `week`, `tp` (the
    DiD term, 1 for treated zones in weeks after `pre_last`) and the zone and week dummies. Returns a dict of arrays."""
    zones = np.concatenate([np.asarray(t_idx), np.asarray(c_idx)])
    z = np.repeat(zones, len(weeks))
    w = np.tile(np.asarray(weeks), len(zones))
    tp = np.repeat(np.isin(zones, t_idx), len(weeks)) & (w > pre_last)
    return {"orders": y[z, w].astype(float), "zone": z, "week": w, "tp": tp.astype(float)}


def fixed_effects_design(frame):
    """The design matrix of the 2 by 2 regression with zone and week fixed effects, from `zone_frame`'s rows: a
    constant, the DiD term `tp` in column 1, then zone and week dummies (first of each dropped). Returns (X, y)."""
    import pandas as pd
    df = pd.DataFrame(frame)
    zone_d = pd.get_dummies(df["zone"], prefix="z", drop_first=True, dtype=float)
    week_d = pd.get_dummies(df["week"], prefix="w", drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=df.index, name="const"), df[["tp"]], zone_d, week_d], axis=1)
    return X.to_numpy(), df["orders"].to_numpy()


def first_wave_two_by_two(panel, pre=range(40, 52), post=range(52, 60)):
    """The first wave's 2 by 2 sample from a rollout panel: wave-1 zones against never-treated zones, weeks `pre` before
    the stores open (week 52) and `post` after. Returns a dict with y, treated, never, pre, post (arrays) and frame
    (`zone_frame`'s rows for the regression)."""
    y, wave = panel["y"], panel["wave"]
    treated, never = np.flatnonzero(wave == 1), np.flatnonzero(wave == 0)
    pre, post = np.asarray(pre), np.asarray(post)
    frame = zone_frame(y, treated, never, np.concatenate([pre, post]), pre_last=pre[-1])
    return {"y": y, "treated": treated, "never": never, "pre": pre, "post": post, "frame": frame}


def show_lead_lag_means(est, truth):
    """Print the mean of the leads, the mean of the lags and the mean true effect over the lags. The leads and the
    lags share the baseline week, so a shared offset moves both means: that is what these lines show."""
    from lib import report
    leads = [b for j, (b, _) in est.items() if j < 0]
    lags = [b for j, (b, _) in est.items() if j >= 0]
    report.show(f"mean of the {len(leads)} leads, orders per zone-week", report.fixed(np.mean(leads), 1))
    report.show(f"mean of the {len(lags)} lags, orders per zone-week", report.fixed(np.mean(lags), 1))
    report.show(f"mean true effect over the {len(lags)} lags (simulator), orders per zone-week",
                report.fixed(np.mean([truth[j] for j in est if j >= 0]), 3))


def pyfixest_crv1(frame, k_fixef="nonnested"):
    """pyfixest's fit of the 2 by 2 regression on `frame` (from `zone_frame`), clustered by zone with CRV1. `k_fixef` is
    pyfixest's small-sample option: its default "nonnested" leaves the zone fixed effects out of the correction, and
    "full" counts them. Returns (coefficient, standard error) of the DiD term."""
    import pandas as pd
    import pyfixest as pf
    kw = {} if k_fixef == "nonnested" else {"ssc": pf.ssc(k_fixef=k_fixef)}
    m = pf.feols("orders ~ tp | zone + week", data=pd.DataFrame(frame), vcov={"CRV1": "zone"}, **kw)
    return float(m.coef()["tp"]), float(m.se()["tp"])
