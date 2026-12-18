"""Instrumental variables by hand (plan section 9; chapter 7): the Wald ratio, two-stage least squares in numpy with
the homoskedastic covariance, the partial first-stage F, and the shares of each compliance type.

Every function takes plain arrays and never reads a simulator's planted values; the truths are printed by the
examples, beside these numbers, labelled "true effect (simulator)". linearmodels' IV2SLS is the library check: the
examples assert that these functions and IV2SLS agree at the pin (plan section 9, the chapter's IV syntax).
"""
import numpy as np

from lib.bootstrap import bootstrap_interval


def wald(outcome, instrument, take_up):
    """Return (late, itt, first_stage): the intention-to-treat effect (the outcome's difference by the instrument),
    the take-up difference (the instrument's difference in the treatment) and their ratio, the Wald estimate.

    `instrument` is a 0/1 array (the nudge was sent); `take_up` is a 0/1 array (the treatment was taken up)."""
    z = np.asarray(instrument).astype(bool)
    itt = outcome[z].mean() - outcome[~z].mean()
    first_stage = take_up[z].mean() - take_up[~z].mean()
    return itt / first_stage, itt, first_stage


def wald_bootstrap(outcome, instrument, take_up, rng, B=500):
    """The three numbers of wald(), each with a 95% percentile bootstrap over users (B resamples drawn from `rng`).

    Returns [(late, lo, hi), (itt, lo, hi), (first_stage, lo, hi)], in wald()'s order. One named stream serves all
    three, so the intervals on a page come from one stream, as the book's conventions require."""
    point = wald(outcome, instrument, take_up)
    out = []
    for k, estimate in enumerate(point):
        lo, hi = bootstrap_interval(lambda idx, k=k: wald(outcome[idx], instrument[idx], take_up[idx])[k],
                                    len(outcome), rng, B=B)
        out.append((float(estimate), lo, hi))
    return out


def two_sls(outcome, endog, instruments, exog):
    """Two-stage least squares by hand: return (beta, se) for the regressors [exog, endog], in that column order.

    `endog` is one column of the treatment, `instruments` an (n, q) array of excluded instruments and `exog` an (n, m)
    array of included regressors, with an intercept column if wanted. The coefficient matrix is the projection
    (X' P_Z X)^-1 X' P_Z y with P_Z = Z (Z'Z)^-1 Z', computed without forming the n by n projection. The standard
    errors are homoskedastic: sigma^2 (X' P_Z X)^-1, with sigma^2 from the structural residuals over n - k.
    """
    X = np.column_stack([exog, endog])
    Z = np.column_stack([exog, instruments])
    n, k = X.shape
    # only small cross-products touch the n rows: Z'Z, X'Z and Z'y (P_Z is never formed)
    zz = Z.T @ Z
    xz = X.T @ Z
    a = xz @ np.linalg.solve(zz, xz.T)                  # X' P_Z X
    beta = np.linalg.solve(a, xz @ np.linalg.solve(zz, Z.T @ outcome))   # (X' P_Z X)^-1 X' P_Z y
    resid = outcome - X @ beta              # structural residuals: the endogenous column itself, not its fit
    sigma2 = resid @ resid / (n - k)
    return beta, np.sqrt(np.diag(sigma2 * np.linalg.inv(a)))


def first_stage_f(endog, instruments, exog):
    """Return (F, q): the partial first-stage F for the excluded instruments, homoskedastic.

    The F is the drop in the residual sum of squares of the treatment when the q instruments join the exogenous
    regressors, over q, divided by the unrestricted residual variance on n - k degrees of freedom. With one
    instrument it equals the squared t statistic of the instrument (the Wald first stage). Under a robust covariance
    the same test is a chi-squared statistic with q degrees of freedom instead, so this function is not that one.
    """
    n, q = instruments.shape
    full = np.column_stack([exog, instruments])
    rss_restricted = _rss(endog, exog)
    rss_full = _rss(endog, full)
    k_full = full.shape[1]
    f = ((rss_restricted - rss_full) / q) / (rss_full / (n - k_full))
    return f, q


def check_against_iv2sls(outcome, endog, instruments, exog):
    """Assert that the by-hand 2SLS and first-stage F agree with linearmodels' IV2SLS on these arrays, with the book's
    n - k convention (cov_type="unadjusted", debiased=True): the last coefficient and the first-stage F.

    Returns (beta, f): the by-hand coefficients on [exog, endog] and the by-hand F. The import is local, so modules
    that only need the by-hand code do not load linearmodels."""
    from linearmodels.iv import IV2SLS
    beta, _ = two_sls(outcome, endog, instruments, exog)
    f, _ = first_stage_f(endog, instruments, exog)
    fit = IV2SLS(outcome[:, None], exog, endog[:, None], instruments).fit(cov_type="unadjusted", debiased=True)
    assert np.isclose(beta[-1], fit.params.iloc[-1], rtol=0, atol=1e-8), "by-hand 2SLS differs from IV2SLS"
    assert np.isclose(f, fit.first_stage.diagnostics["f.stat"].iloc[0], rtol=0, atol=1e-6), "by-hand F differs"
    return beta, f


def type_shares(types):
    """Return the share of each compliance type in a dict of 0/1 arrays (for example "complier", "always_taker",
    "never_taker"). The shares must partition the users: each user is in exactly one type, asserted here."""
    stacked = np.column_stack([np.asarray(v).astype(bool) for v in types.values()])
    assert (stacked.sum(axis=1) == 1).all(), "compliance types must partition the users"
    return {name: float(v.mean()) for name, v in types.items()}


def two_sls_sandwich(outcome, endog, instruments, exog, clusters=None):
    """Two-stage least squares as two_sls() returns it, with a sandwich covariance instead of the homoskedastic one.

    With clusters None the covariance is heteroskedasticity-robust, scaled by n over n minus k (HC1). With `clusters`
    (one label per user) it is clustered: G over G minus 1, times n minus 1 over n minus k. Return (beta, se) on
    [exog, endog], in that column order. The moments are the instruments times the structural residuals.
    """
    X = np.column_stack([exog, endog])
    Z = np.column_stack([exog, instruments])
    n, k = X.shape
    zz = Z.T @ Z
    xz = X.T @ Z
    mz = np.linalg.solve(zz, xz.T).T                    # X'Z (Z'Z)^-1, k by l
    a = xz @ np.linalg.solve(zz, xz.T)                  # X' P_Z X
    beta = np.linalg.solve(a, xz @ np.linalg.solve(zz, Z.T @ outcome))
    moments = Z * (outcome - X @ beta)[:, None]         # each user's instrument moments
    if clusters is None:
        meat = moments.T @ moments * n / (n - k)
    else:
        _, codes = np.unique(np.asarray(clusters), return_inverse=True)
        g = int(codes.max()) + 1
        sums = _cluster_sums(moments, codes, g)
        meat = sums.T @ sums * (g / (g - 1)) * ((n - 1) / (n - k))
    t = np.linalg.solve(a, mz)                          # (X'P_Z X)^-1 X'Z (Z'Z)^-1
    return beta, np.sqrt(np.diag(t @ meat @ t.T))


def first_stage_cluster_wald(endog, instruments, exog, clusters):
    """Return (F, q, conditioning): the cluster-robust Wald F of the excluded instruments in the first stage, an OLS of
    the treatment on exog and instruments, with the scaling of two_sls_sandwich. `conditioning` is the largest singular
    value of the instruments' cluster scores over the size of all their scores; near zero, the clustered covariance is
    singular and F is not reported."""
    X = np.column_stack([exog, instruments])
    n, k = X.shape
    q = instruments.shape[1]
    xx_inv = np.linalg.inv(X.T @ X)
    b = xx_inv @ (X.T @ endog)
    scores = X * (endog - X @ b)[:, None]
    _, codes = np.unique(np.asarray(clusters), return_inverse=True)
    g = int(codes.max()) + 1
    sums = _cluster_sums(scores, codes, g)
    meat = sums.T @ sums * (g / (g - 1)) * ((n - 1) / (n - k))
    v = (xx_inv @ meat @ xx_inv)[-q:, -q:]
    # the instruments' cluster scores against the size of all the scores: near zero, no cluster moves the instruments,
    # so the clustered covariance is singular (the normal equations make each cluster's score zero when a cluster is an
    # instrument's cell)
    sv = np.linalg.svd(sums[:, -q:], compute_uv=False)
    size = np.sqrt(np.sum(scores[:, -q:] ** 2))
    f = float(b[-q:] @ np.linalg.solve(v, b[-q:]) / q)
    return f, q, float(sv.max() / size)


def partial_r2(endog, instruments, exog):
    """The partial R-squared of the excluded instruments: the share of the treatment's variance, net of exog, that they
    explain in the first stage."""
    rss_restricted = _rss(endog, exog)
    rss_full = _rss(endog, np.column_stack([exog, instruments]))
    return (rss_restricted - rss_full) / rss_restricted


def _cluster_sums(values, codes, g):
    """Sum each column of `values` within each of the g clusters, by label code."""
    return np.column_stack([np.bincount(codes, weights=values[:, j], minlength=g) for j in range(values.shape[1])])


def _rss(y, X):
    """Residual sum of squares of y on the columns of X, by least squares."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(resid @ resid)


def trial_arrays(name):
    """The observed outcome, instrument (messaged) and take-up (pass) of a trial scenario, as float arrays."""
    from lib import world

    logs = world.scenario(name).observed
    return logs["orders"].astype(float), logs["messaged"].astype(float), logs["pass"].astype(float)


def trial_wald(name, idx=None):
    """The Wald (LATE) estimate in a trial scenario, on all its users (idx None) or on resampled users idx."""
    y, z, d = trial_arrays(name)
    if idx is not None:
        y, z, d = y[idx], z[idx], d[idx]
    return wald(y, z, d)[0]


def trial_itt(name):
    """The intention-to-treat effect on orders in a trial scenario, all users."""
    y, z, d = trial_arrays(name)
    return wald(y, z, d)[1]


def with_interval(b, se):
    """A coefficient with its normal-approximation 95% interval (1.96 standard errors), to three decimals."""
    from lib import report

    return f"{report.fixed(b, 3)} {report.interval(b - 1.96 * se, b + 1.96 * se, 3)}"


def clustered_fit(outcome, endog, instruments, exog, cell):
    """The 2SLS fit on one set of arrays, as chapter 7's quarter-of-birth example prints it: the robust and the
    clustered (by cell) coefficients and standard errors, the homoskedastic first-stage F and its clustered Wald
    version, the number of excluded instruments, and the conditioning of the clustered covariance (a dict)."""
    b, s = two_sls_sandwich(outcome, endog, instruments, exog)
    bc, sc = two_sls_sandwich(outcome, endog, instruments, exog, clusters=cell)
    f, q = first_stage_f(endog, instruments, exog)
    fc, _, conditioning = first_stage_cluster_wald(endog, instruments, exog, cell)
    return {"b": b, "s": s, "bc": bc, "sc": sc, "f": f, "fc": fc, "q": q, "conditioning": conditioning}


def check_sandwich_against_iv2sls(outcome, endog, instruments, exog, cell):
    """Assert that the by-hand 2SLS, first-stage F and the robust and clustered standard errors on the last coefficient
    agree with linearmodels' IV2SLS on these arrays (the book's n - k convention for the F)."""
    from linearmodels.iv import IV2SLS

    check_against_iv2sls(outcome, endog, instruments, exog)
    fit = IV2SLS(outcome[:, None], exog, endog[:, None], instruments)
    _, s = two_sls_sandwich(outcome, endog, instruments, exog)
    _, sc = two_sls_sandwich(outcome, endog, instruments, exog, clusters=cell)
    assert np.isclose(s[-1], fit.fit(cov_type="robust", debiased=True).std_errors.iloc[-1], rtol=1e-6, atol=0), \
        "robust SE differs from IV2SLS"
    assert np.isclose(sc[-1], fit.fit(cov_type="clustered", clusters=cell, debiased=True).std_errors.iloc[-1],
                      rtol=1e-6, atol=0), "clustered SE differs from IV2SLS"


def message_trial_fits(y, endog, z, pre):
    """Chapter 7's two 2SLS fits on the message trial, by hand, each asserted against linearmodels' IV2SLS and the Wald
    ratio: with the instrument alone, and with pre-period orders as a control. Returns a dict: the LATE and its standard
    error with each set of controls, the by-hand first-stage F, and linearmodels' F distribution as a string."""
    from linearmodels.iv import IV2SLS

    n = len(y)
    one = np.ones(n)
    beta0, se0 = two_sls(y, endog, z[:, None], one[:, None])
    late, _, _ = wald(y, z, endog)
    assert np.isclose(beta0[1], late, rtol=1e-8, atol=0), "2SLS with one instrument should equal the Wald ratio"
    lm0 = IV2SLS(y[:, None], one[:, None], endog[:, None], z[:, None]).fit(cov_type="unadjusted", debiased=True)
    assert np.isclose(beta0[1], lm0.params.iloc[1], rtol=0, atol=1e-8), "by-hand 2SLS differs from IV2SLS"
    assert np.isclose(se0[1], lm0.std_errors.iloc[1], rtol=0, atol=1e-8), "by-hand SE differs from IV2SLS"

    exog = np.column_stack([one, pre])
    beta1, se1 = two_sls(y, endog, z[:, None], exog)
    lm1 = IV2SLS(y[:, None], exog, endog[:, None], z[:, None]).fit(cov_type="unadjusted", debiased=True)
    assert np.allclose(beta1, lm1.params.to_numpy(), rtol=0, atol=1e-8), "by-hand 2SLS differs from IV2SLS with a control"

    f_hand, _ = first_stage_f(endog, z[:, None], one[:, None])
    diag = lm0.first_stage.diagnostics
    assert np.isclose(f_hand, diag["f.stat"].iloc[0], rtol=0, atol=1e-6), "by-hand F differs from linearmodels"
    assert diag["f.dist"].iloc[0] == f"F(1,{n - 2})", "linearmodels did not report an F on n - k"
    return {"late0": beta0[1], "se0": se0[1], "late1": beta1[-1], "se1": se1[-1], "f": f_hand,
            "f_dist": diag["f.dist"].iloc[0]}


def quarter_designs(year, quarter):
    """Chapter 7's quarter-of-birth instruments: the first-quarter indicator (one instrument, as an n x 1 column), and
    thirty instruments (quarter by year of birth) with year dummies as controls, the first year being the base.
    Returns (q1, exog, instruments)."""
    one = np.ones(len(year))
    years = np.unique(year)
    q1 = (quarter == 1).astype(float)[:, None]
    exog = np.column_stack([one] + [(year == t).astype(float) for t in years[1:]])
    instruments = np.column_stack([((year == t) & (quarter == k)).astype(float) for t in years for k in (1, 2, 3)])
    return q1, exog, instruments
