"""Synthetic control by hand (chapter 10): non-negative donor weights that sum to one, fitted on the pre-period, the
pre-period fit, the post-period gap, and the placebo loop that ranks a unit's post/pre fit ratio among its donors'.

Outcome-only: the weights match the treated unit's pre-period outcome series and nothing else. The objective is the
mean squared pre-period error, divided by the squared pre-period mean of the treated unit so SLSQP sees numbers near
one (the optimum is the same). The solver starts from equal weights and reports its loss beside the weights; the
test checks it against a projected-gradient solver on both panels (plan T-42, T-25).

Analysis code: nothing here reads a panel's truth fields (`mu0`, `mu1`, `tau`, `truth`); examples print truths.
"""
import numpy as np
from scipy import optimize

from . import datasets, panels as P, world


def fit_weights(Y0, y1):
    """Weights w (J,) on the simplex minimising the pre-period squared error of Y0 @ w against y1.

    `Y0` is (T, J): the donors' pre-period outcomes, one column per donor. `y1` is (T,): the treated unit's. Returns
    (w, rmspe): the weights, and the pre-period root mean squared error in the outcome's own units."""
    T, J = Y0.shape
    scale = float(np.mean(y1)) ** 2

    def loss(w):
        r = y1 - Y0 @ w
        return float(r @ r) / (T * scale)

    def grad(w):
        return -2.0 * (Y0.T @ (y1 - Y0 @ w)) / (T * scale)

    res = optimize.minimize(
        loss, np.full(J, 1.0 / J), jac=grad, method="SLSQP",   # equal weights start
        bounds=[(0.0, 1.0)] * J,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(J)}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    w = np.clip(res.x, 0.0, None)   # SLSQP can leave a value a hair below zero
    w = w / w.sum()
    return w, rmspe(y1, Y0, w, rows=slice(0, T))


def rmspe(y1, Y0, w, rows):
    """Root mean squared error of y1 against Y0 @ w over the rows (a slice or an index array)."""
    r = y1[rows] - Y0[rows] @ w
    return float(np.sqrt(np.mean(r * r)))


def gap(y1, Y0, w):
    """The treated unit minus its synthetic control, every week: y1 - Y0 @ w, with Y0 (T, J)."""
    return y1 - Y0 @ w


def placebo_ratios(Y, pool, pre, post):
    """Post/pre RMSPE ratio for each unit in `pool` against its own synthetic control from the other pool units.

    `Y` is (units, T) observed outcomes; `pool` lists the row indices that take part. A unit that is itself a donor
    is never in its own control. Returns a dict {unit index: ratio}. A unit's ratio is large when its post-period
    gap is large against how well it fitted before."""
    out = {}
    for i in pool:
        donors = [j for j in pool if j != i]
        w, _ = fit_weights(Y[donors][:, pre].T, Y[i, pre])
        Y0 = Y[donors].T
        pre_fit = rmspe(Y[i], Y0, w, rows=pre)
        post_fit = rmspe(Y[i], Y0, w, rows=post)
        out[int(i)] = post_fit / pre_fit
    return out


def pilot_setup():
    """The pilot panel's observed outcomes and index sets (chapter 10): `y` (48 zones by weeks), `zone` (IDs), `week`,
    `pilot` (its row), `donors` (North and Hill rows; Harbour is left out for spillover), `pre` (weeks 0 to 39) and
    `post` (weeks 40 to 51). Reads the observed panel only, never its truths."""
    panel = P.panel("dark-store-pilot")
    return {
        "y": panel["y"].astype(float), "zone": panel["zone_id"], "week": panel["week"],
        "pilot": int(np.flatnonzero(panel["zone_id"] == P.PILOT_ZONE)[0]),
        "donors": np.flatnonzero(np.isin(world.zones().city, [0, 2])),
        "pre": np.arange(P.PILOT_PRE[0], P.PILOT_PRE[1] + 1),
        "post": np.arange(P.PILOT_POST[0], P.PILOT_POST[1] + 1),
    }


# The donor exclusions for Proposition 99: the four states with a statewide tobacco-control programme in 1989 to 2000,
# the seven that raised their cigarette tax by 50 cents or more over 1989 to 2000, and D.C. (Abadie, Diamond and
# Hainmueller 2010, section 3.2, doi:10.1198/jasa.2009.ap08746, JASA 105(490): 493-505). Their donor pool is 38 states.
CDC_EXCLUDED = (
    "Massachusetts", "Arizona", "Oregon", "Florida",
    "Alaska", "Hawaii", "Maryland", "Michigan", "New Jersey", "New York", "Washington",
    "District of Columbia",
)


def cdc_setup():
    """The CDC cigarette table as units by years (chapter 10): `M`, the donors (every state except California and the
    CDC_EXCLUDED units; 38 states) then California in the last row; `names` (the same order); `years` (1970 to 2019);
    `excluded` (the units dropped from the pool, in CDC_EXCLUDED's order). The pool follows Abadie, Diamond and
    Hainmueller's exclusions. The weights are outcome-only (no covariates), so they are not theirs."""
    wide = datasets.load_table("cdc-tobacco", "cig_sales_state_year.csv").pivot(
        index="year", columns="state", values="packs_per_capita").astype(float)
    if wide.isna().any().any():
        raise ValueError("the CDC table has a missing state-year")
    missing = [s for s in CDC_EXCLUDED if s not in wide.columns]
    if missing:
        raise ValueError(f"the CDC table lacks excluded units: {missing}")
    donors = [c for c in wide.columns if c != "California" and c not in CDC_EXCLUDED]
    names = donors + ["California"]
    return {"M": wide[names].to_numpy().T, "names": names, "years": wide.index.to_numpy(),
            "excluded": list(CDC_EXCLUDED)}
