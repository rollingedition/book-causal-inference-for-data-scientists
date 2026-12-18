"""Regression discontinuity by hand: local linear fits on each side of a cutoff, the bias-corrected estimate with a robust
interval, a density test for manipulation at the cutoff, and the donut (plan section 8, chapter 11).

Every function takes numpy arrays and the cutoff `c`. Nothing here reads the planted values. Weights are triangular,
K(u) = 1 - |u| on |u| < 1, in u = (x - c) / h. A point at the cutoff itself is on the right (side +1), as in the book's
"above the line" column.

What the research digest supports, and what it does not:
- Local linear is the default point estimator, and a robust bias correction is the monograph's recommendation:
  Cattaneo, Idrobo and Titiunik (2019), arXiv:1911.09511. The estimator below is the bias-corrected local linear
  estimator of Calonico, Cattaneo and Farrell, arXiv:1809.00236v4, supplemental appendix (S.2.2)-(S.2.3), checked to six
  decimals in the research gap-fill: the local linear bias at the cutoff is the curvature of the regression times the sum
  of the intercept's equivalent-kernel weights times (x - c)^2, with the curvature from a local quadratic at a pilot
  bandwidth b. The default b = h (rho = 1) is the monograph's practical choice. The variance has the structure of their
  V_BC: the corrected estimator's weights times squared pilot residuals, so it counts the noise the correction adds.
  The bandwidths are fixed, not MSE-optimal, so the coverage result of Calonico, Cattaneo and Titiunik (2014) is not
  claimed for these numbers.
- The density test follows Cattaneo, Jansson and Ma (2020), arXiv:1811.11512: a local polynomial smooth of the
  empirical distribution function, with no pre-binning. Their analytic variance was not opened; the standard error here
  is the standard deviation of a bootstrap over users, drawn from the caller's generator.
- No data-driven bandwidth selector is implemented: the digest did not open Imbens and Kalyanaraman (2012) or CCT's
  selector. The examples use fixed bandwidths and say so.
- The donut (dropping users near the line) follows Cattaneo, Idrobo and Titiunik's monograph, section 5.4 (opened in
  the digest's gap-fill). Barreca et al. (2011) was not opened and is not quoted.
- rdrobust and rddensity (GPL-3.0-only) are named as reference implementations, never run and never copied.
"""
import numpy as np
from scipy import stats

Z95 = 1.959963984540054   # the 97.5th percentile of the standard normal, for 95% intervals


def local_fit(x, y, c, h, side, degree=1, keep=None, scale=None):
    """A weighted local polynomial on one side of c, inside the triangular window of half-width h (or `scale`).

    side +1 uses x >= c, side -1 uses x < c. `keep` is an optional boolean mask of observations allowed in the fit (the
    donut drops some). Returns (rows, resid, m): rows[k] is the weight each observation has in the k-th coefficient
    (intercept, slope, curvature in u), so rows[k] @ y is that coefficient; resid is each observation's residual from
    this fit (zero outside the window); m is the number of observations in the window.
    """
    scale = h if scale is None else scale
    y = np.asarray(y, dtype=float)
    d = x - c
    inside = (d >= 0) if side > 0 else (d < 0)
    if keep is not None:
        inside = inside & keep
    idx = np.flatnonzero(inside & (np.abs(d) < scale))
    u = d[idx] / scale
    w = 1.0 - np.abs(u)
    X = np.vander(u, degree + 1, increasing=True)
    WX = w[:, None] * X
    A = np.linalg.solve(X.T @ WX, WX.T)          # (degree + 1, m): the coefficient weights of the window
    rows = np.zeros((degree + 1, len(x)))
    rows[:, idx] = A
    resid = np.zeros(len(x))
    resid[idx] = y[idx] - X @ (A @ y[idx])
    return rows, resid, len(idx)


def local_linear(x, y, c, h, keep=None):
    """The local linear effect at c with bandwidth h, and its conventional (not bias-corrected) 95% interval.

    Returns a dict: effect, se, lo, hi (the interval), mu_plus, mu_minus (the two intercepts), n_plus, n_minus.
    """
    y = np.asarray(y, dtype=float)
    lp, rp, n_plus = local_fit(x, y, c, h, +1, 1, keep)
    lm, rm, n_minus = local_fit(x, y, c, h, -1, 1, keep)
    v = lp[0] - lm[0]                             # the effect is linear in y: its weight on each observation
    effect = float(v @ y)
    se = float(np.sqrt(np.sum(v ** 2 * (rp + rm) ** 2)))
    return {"effect": effect, "se": se, "lo": effect - Z95 * se, "hi": effect + Z95 * se,
            "mu_plus": float(lp[0] @ y), "mu_minus": float(lm[0] @ y), "n_plus": n_plus, "n_minus": n_minus}


def _pilot_residuals(x, y, c, side, rows, b, reach, keep=None):
    """Residuals from one side's pilot quadratic, at every observation inside `reach` (the larger of h and b).

    `rows` are the quadratic's coefficient weights from local_fit at scale b. The residuals are taken over the larger
    window, not only the pilot's own, so an observation inside h but outside b keeps its variance in the corrected
    estimate's standard error. Where b >= h, this is the pilot's own window and the residuals are the same as before.
    """
    d = x - c
    inside = (d >= 0) if side > 0 else (d < 0)
    if keep is not None:
        inside = inside & keep
    mask = inside & (np.abs(d) < reach)
    u = d[mask] / b
    beta = rows @ y                                   # the quadratic's intercept, slope and curvature in u
    resid = np.zeros(len(x))
    resid[mask] = y[mask] - (beta[0] + beta[1] * u + beta[2] * u ** 2)
    return resid


def bias_corrected(x, y, c, h, b=None, keep=None):
    """The bias-corrected effect at c, bandwidth h, pilot b (default h, rho = 1), and its robust 95% interval.

    The local linear intercept at c has bias (curvature / 2) times sum(w * (x - c)^2) on each side, where w are its
    equivalent-kernel weights. The curvature is the quadratic term of a local quadratic fit at the pilot b, so the corrected effect is the
    local linear effect less the difference of those biases. It is linear in y, so its variance is the sum of squared
    weights times squared pilot residuals, with the residuals taken over the larger of h and b (robust to
    heteroskedasticity, and it counts the correction's own noise). The point estimate does not depend on that window;
    the standard error does.

    Returns a dict: effect (bias-corrected), se, lo, hi, conventional (the local linear effect at h), bias (the
    estimated bias of the local linear effect).
    """
    y = np.asarray(y, dtype=float)
    b = h if b is None else b
    d = x - c
    total = np.zeros(len(x))
    bias = 0.0
    residual_sq = np.zeros(len(x))
    for side in (+1, -1):
        lh, _, _ = local_fit(x, y, c, h, side, 1, keep)
        lb, _, _ = local_fit(x, y, c, h, side, 2, keep, scale=b)
        s = float(np.sum(lh[0] * (d / h) ** 2))   # sum of intercept weights times (u)^2, u = (x - c) / h
        factor = side * (h / b) ** 2 * s          # bias = factor * curvature in pilot units, sign from the side
        total += side * lh[0] - factor * lb[2]
        bias += factor * float(lb[2] @ y)            # factor carries the side's sign already
        residual_sq += _pilot_residuals(x, y, c, side, lb, b, max(h, b), keep) ** 2
    effect = float(total @ y)
    se = float(np.sqrt(np.sum(total ** 2 * residual_sq)))
    conventional = local_linear(x, y, c, h, keep)["effect"]
    return {"effect": effect, "se": se, "lo": effect - Z95 * se, "hi": effect + Z95 * se,
            "conventional": conventional, "bias": bias}


def _edf_slopes(sample, c, h):
    """The density at c from each side: the slope at c of a local quadratic fit to the empirical distribution function (at
    the sample's own points, so no histogram), as (f plus, f minus). A local linear slope is biased by order h at a
    boundary on a sloped density, which made a smooth density look like a jump; the quadratic removes that first-order
    term (the book's check: natural baskets, which have no jump, must give a near-zero log ratio)."""
    xs = np.sort(sample)
    F = np.searchsorted(xs, sample, side="right") / len(sample)
    out = []
    for side in (+1, -1):
        rows, _, _ = local_fit(sample, F, c, h, side, 2)
        out.append(float(rows[1] @ F) / h)       # slope in u, divided by h, is the slope in cents
    return out


def density_jump(x, c, h, rng, reps=500):
    """The log density ratio at c, log f(c+) - log f(c-), its bootstrap standard error over users, and the two-sided
    p-value from the normal approximation. The bootstrap uses `rng`, a numpy Generator the caller builds from the
    book's stream, so a rerun gives the same numbers.

    Returns a dict: theta, se, p, f_plus, f_minus (densities per cent, as shares of users).
    """
    x = np.asarray(x, dtype=float)
    fp, fm = _edf_slopes(x, c, h)
    theta = float(np.log(fp) - np.log(fm))
    draws = []
    for _ in range(reps):
        sample = x[rng.integers(0, len(x), len(x))]
        a, b = _edf_slopes(sample, c, h)
        draws.append(np.log(a) - np.log(b))
    se = float(np.std(draws, ddof=1))
    p = float(2 * stats.norm.sf(abs(theta / se)))
    return {"theta": theta, "se": se, "p": p, "f_plus": fp, "f_minus": fm}


def donut_keep(x, c, width):
    """A mask that drops the observations within `width` of c on either side: the donut sample."""
    return np.abs(np.asarray(x, dtype=float) - c) >= width


def binned_figure(x, y, edges, c):
    """The binned-outcomes figure: each 100-cent bin's share who returned, the h = 400 local linear fit on each side of
    the cutoff `c`, and under it the users in each bin, so the pile-up just above the cutoff shows. Returns the figure and
    the users per bin."""
    from lib.figures import ACCENT, INK, MUTED, new_figure

    fig, (ax, count_ax) = new_figure(rows=2, height=4.4)
    bin_of = np.digitize(x, edges) - 1
    rates = np.array([y[bin_of == k].mean() for k in range(len(edges) - 1)])
    ax.scatter(edges[:-1] + 50, rates, color=ACCENT, s=14, zorder=3, label="each 100-cent bin")
    for side in (+1, -1):
        rows, _, _ = local_fit(x, y, c, 400, side, 1)
        a, b = rows[0] @ y, rows[1] @ y                   # intercept and slope, in units of the bandwidth
        d = np.linspace(0 if side > 0 else -400, 400 if side > 0 else 0, 50)
        ax.plot(c + d, a + b * d / 400, color=INK, label="local linear fit, 400 cents" if side > 0 else None)
    ax.axvline(c, color=MUTED, linewidth=0.8, linestyle=":", label="free-delivery line")
    ax.set_ylabel("share who returned")
    ax.legend(loc="upper left", fontsize=9)
    counts = np.histogram(x, bins=edges)[0]
    count_ax.bar(edges[:-1] + 50, counts, width=80, color=MUTED)
    count_ax.axvline(c, color=MUTED, linewidth=0.8, linestyle=":")
    count_ax.set(xlabel="basket, cents", ylabel="users per bin")
    return fig, counts
