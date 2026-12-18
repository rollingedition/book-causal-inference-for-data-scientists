"""Staggered difference-in-differences on zone-week panels, by hand (chapter 9).

Every function takes `y`, a (zones, weeks) array of outcomes, and `open_week`, each zone's opening week (-1: never
opens in the panel). Estimates weight zones equally, as the TWFE regression does. The functions read no scenario's
planted values; the examples print those beside the estimates.

Four pieces: the TWFE estimate by double demeaning, with zone-clustered CR1 errors; the TWFE estimate's weights on
the 2 by 2 comparisons it is made of; group-time effects (Callaway and Sant'Anna's form, base period g - 1, never-
treated or not-yet-treated controls) with their aggregation; and the imputation estimator, which fits zone and week
effects on untreated cells only and reads each treated cell's effect as its gap to the imputed untreated outcome.
"""
import numpy as np


def cohort_weeks(open_week):
    """The opening weeks that occur in the panel, sorted (never-treated zones, -1, are not a cohort)."""
    open_week = np.asarray(open_week)
    return sorted(int(g) for g in set(open_week[open_week >= 0]))


def treated_matrix(open_week, T):
    """(zones, weeks) float array: 1 where a zone is open in that week, 0 elsewhere."""
    open_week = np.asarray(open_week)
    weeks = np.arange(T)
    return ((open_week[:, None] >= 0) & (weeks[None, :] >= open_week[:, None])).astype(float)


def _two_way(a):
    """Remove zone means, week means and the grand mean: the residual of a balanced two-way fixed-effects fit."""
    return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()


def twfe_by_hand(y, D):
    """The TWFE coefficient on `D` (zones, weeks), by double demeaning (Frisch-Waugh) on a balanced panel.

    Returns {coef, se, clusters, n}: `se` is the zone-clustered CR1 error (G / (G - 1) times the cluster scores), with
    the fixed effects left out of the small-sample count. The hand value matches pyfixest with k_fixef="none", not with
    its default, "nonnested", which counts the 77 week effects.
    """
    Dt, yt = _two_way(np.asarray(D, dtype=float)), _two_way(np.asarray(y, dtype=float))
    denom = float((Dt * Dt).sum())
    coef = float((Dt * yt).sum() / denom)
    resid = yt - coef * Dt                       # the full regression's residual, fixed effects partialled out
    score = (Dt * resid).sum(axis=1)             # one score per zone: the cluster
    G = y.shape[0]
    var = float((score ** 2).sum()) / denom ** 2 * G / (G - 1)
    return {"coef": coef, "se": float(np.sqrt(var)), "clusters": G, "n": int(y.size)}


def twfe_cell_weights(D):
    """The TWFE coefficient on `D` as weights on the cells, shaped (zones, weeks): coef = (weights * y).sum().

    The weights are the demeaned `D` over its sum of squares, so they sum to zero over the cells.
    """
    Dt = _two_way(np.asarray(D, dtype=float))
    return Dt / float((Dt * Dt).sum())


def comparison_list(open_week, T):
    """The 2 by 2 comparisons a staggered panel contains, as dicts with `kind`, `treated`, `control`, `pre`, `post`.

    Each opening cohort against the never-treated zones (pre: weeks before its opening; post: weeks from it on). For
    each pair of cohorts, earlier (k) and later (l): the earlier against the later (pre: weeks before k opens; post:
    k's opening to just before l's). And the later against the earlier (pre: k's opening to just before l's; post:
    weeks from l's opening on), where the control zones are already treated in both windows.
    """
    open_week = np.asarray(open_week)
    weeks = np.arange(T)
    never = np.flatnonzero(open_week < 0)
    cohorts = cohort_weeks(open_week)
    out = []
    for g in cohorts:
        out.append({"kind": "treated against never", "treated": np.flatnonzero(open_week == g), "control": never,
                    "pre": weeks[weeks < g], "post": weeks[weeks >= g], "g": g})
    for i, k in enumerate(cohorts):
        for l in cohorts[i + 1:]:
            zk, zl = np.flatnonzero(open_week == k), np.flatnonzero(open_week == l)
            mid = weeks[(weeks >= k) & (weeks < l)]
            out.append({"kind": "earlier against later", "treated": zk, "control": zl,
                        "pre": weeks[weeks < k], "post": mid, "g": k})
            out.append({"kind": "later against already treated", "treated": zl, "control": zk,
                        "pre": mid, "post": weeks[weeks >= l], "g": l})
    return out


def comparison_vector(shape, c):
    """A 2 by 2 DiD as weights on the cells: the treated zones' post minus pre, less the control zones' post minus pre."""
    v = np.zeros(shape)
    tr, ct, pre, post = c["treated"], c["control"], c["pre"], c["post"]
    v[np.ix_(tr, post)] += 1.0 / (len(tr) * len(post))
    v[np.ix_(tr, pre)] -= 1.0 / (len(tr) * len(pre))
    v[np.ix_(ct, post)] -= 1.0 / (len(ct) * len(post))
    v[np.ix_(ct, pre)] += 1.0 / (len(ct) * len(pre))
    return v


def twfe_decomposition(y, open_week):
    """The TWFE coefficient as a weighted sum of the 2 by 2 comparisons in `comparison_list`.

    Solves for the weights that rebuild the TWFE weight vector from the comparisons' weight vectors, so it needs no
    formula: a balanced panel's TWFE is linear in the outcomes, and the comparisons span it. Returns a list of dicts
    (kind, treated, control, weight, estimate) and the largest gap between the rebuilt and the TWFE weights.
    """
    y = np.asarray(y, dtype=float)
    Z, T = y.shape
    D = treated_matrix(open_week, T)
    comps = comparison_list(open_week, T)
    V = np.stack([comparison_vector((Z, T), c).ravel() for c in comps], axis=1)
    target = twfe_cell_weights(D).ravel()
    w, *_ = np.linalg.lstsq(V, target, rcond=None)
    gap = float(np.abs(V @ w - target).max())
    est = V.T @ y.ravel()
    rows = [{"kind": c["kind"], "treated": c["treated"], "control": c["control"], "weight": float(w[j]),
             "estimate": float(est[j])} for j, c in enumerate(comps)]
    return rows, gap


def group_time_att(y, open_week, control="never"):
    """Group-time effects ATT(g, t), base period g - 1, for every opening cohort g and every week t.

    Each is the cohort's change from g - 1 to t less the controls' change over the same weeks. `control` is "never"
    (the never-opened zones) or "not_yet" (zones not yet open at max(t, g - 1), plus the never-opened). Returns a dict
    {(g, t): effect}.
    """
    open_week = np.asarray(open_week)
    T = y.shape[1]
    att = {}
    for g in cohort_weeks(open_week):
        tr, base = np.flatnonzero(open_week == g), g - 1
        for t in range(T):
            if control == "never":
                ctl = np.flatnonzero(open_week < 0)
            elif control == "not_yet":
                ctl = np.flatnonzero((open_week < 0) | (open_week > max(t, base)))
            else:
                raise ValueError(f"control must be 'never' or 'not_yet', not {control!r}")
            change_tr = float((y[tr, t] - y[tr, base]).mean())
            change_ctl = float((y[ctl, t] - y[ctl, base]).mean())
            att[(g, t)] = change_tr - change_ctl
    return att


def cohort_sizes(open_week):
    """Zones per opening cohort: {g: count}."""
    open_week = np.asarray(open_week)
    return {g: int((open_week == g).sum()) for g in cohort_weeks(open_week)}


def aggregate_event_time(att, sizes):
    """Group-time effects averaged by event time k = t - g, each cohort weighted by its zone count.

    Returns {k: (effect, zone-weeks)}: `zone-weeks` is the number of cohort zone-weeks behind each k.
    """
    out = {}
    for k in sorted({t - g for (g, t) in att}):
        cells = [(g, t) for (g, t) in att if t - g == k]
        n = np.array([sizes[g] for g, _ in cells], dtype=float)
        v = np.array([att[c] for c in cells])
        out[k] = (float((n * v).sum() / n.sum()), int(n.sum()))
    return out


def overall_att(att, sizes):
    """The overall ATT: every post-opening cell (t at or after g), each cohort weighted by its zone count. Returns
    (effect, zone-weeks)."""
    cells = [(g, t) for (g, t) in att if t >= g]
    n = np.array([sizes[g] for g, _ in cells], dtype=float)
    v = np.array([att[c] for c in cells])
    return float((n * v).sum() / n.sum()), int(n.sum())


def impute_effects(y, open_week):
    """The imputation estimator's effect for every treated cell: outcome minus the imputed untreated outcome.

    Fits zone and week effects by least squares on the untreated cells only (the minimum-norm solution, which gives
    the same fitted values), imputes each treated cell's untreated outcome from them, and returns (zones, weeks) with
    NaN on untreated cells.
    """
    y = np.asarray(y, dtype=float)
    Z, T = y.shape
    D = treated_matrix(open_week, T).astype(bool)
    zi, ti = np.repeat(np.arange(Z), T), np.tile(np.arange(T), Z)
    X = np.zeros((Z * T, Z + T))
    X[np.arange(Z * T), zi] = 1.0
    X[np.arange(Z * T), Z + ti] = 1.0
    keep = ~D.ravel()
    coef, *_ = np.linalg.lstsq(X[keep], y.ravel()[keep], rcond=None)
    y0 = (X @ coef).reshape(Z, T)
    return np.where(D, y - y0, np.nan)


def imputation_event_rows(tau, open_week):
    """The imputation effects averaged by event time: {k: (effect, zone-weeks)}, with k = t - opening week."""
    open_week = np.asarray(open_week)
    out = {}
    zones, weeks = np.nonzero(~np.isnan(tau))
    k = weeks - open_week[zones]
    for kk in sorted(set(k.tolist())):
        vals = tau[zones[k == kk], weeks[k == kk]]
        out[kk] = (float(vals.mean()), int(vals.size))
    return out
