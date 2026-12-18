"""Tests for lib/synth.py: the weights lie on the simplex, SLSQP from equal weights reaches the projected-gradient optimum
on the simulator's pilot panel and on the CDC table, and the placebo ratios cover their pool. No timing here."""
import lib  # noqa: F401
import numpy as np
import pytest

from lib import panels as P
from lib import synth
from lib import world


def project_to_simplex(v):
    """Euclidean projection of v onto {w >= 0, sum w = 1} (the sort-based algorithm)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / k > 0)[0][-1]
    theta = css[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def projected_gradient(Y0, y1, iters=40000):
    """Accelerated projected gradient on the same objective as synth.fit_weights, from equal weights. Slow, exact."""
    T, J = Y0.shape
    scale = float(np.mean(y1)) ** 2
    A = Y0 / np.sqrt(T * scale)
    b = y1 / np.sqrt(T * scale)
    L = 2.0 * np.linalg.norm(A, 2) ** 2
    w = np.full(J, 1.0 / J)
    z, t = w.copy(), 1.0
    for _ in range(iters):
        g = 2.0 * A.T @ (A @ z - b)
        w_new = project_to_simplex(z - g / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + ((t - 1) / t_new) * (w_new - w)
        w, t = w_new, t_new
    return w


def loss_of(Y0, y1, w):
    scale = float(np.mean(y1)) ** 2
    r = y1 - Y0 @ w
    return float(r @ r) / (len(y1) * scale)


def pilot_panel():
    """The pilot's donors (North and Hill) and its pre-period matrix, weeks 0 to 39."""
    panel = P.panel("dark-store-pilot")
    y = panel["y"].astype(float)
    city = world.zones().city
    donors = np.flatnonzero(np.isin(city, [0, 2]))
    pilot = int(np.flatnonzero(panel["zone_id"] == P.PILOT_ZONE)[0])
    pre = np.arange(P.PILOT_PRE[0], P.PILOT_PRE[1] + 1)
    return y[np.ix_(donors, pre)].T, y[pilot, pre]


def cdc_panel():
    """California's pre-period (1970 to 1988) against the 38-state donor pool (Abadie, Diamond and Hainmueller)."""
    s = synth.cdc_setup()
    pre = s["years"] <= 1988
    return s["M"][:-1, pre].T, s["M"][-1, pre]


def test_cdc_donor_pool_has_38_states_and_excludes_california():
    s = synth.cdc_setup()
    donors = s["names"][:-1]
    assert len(donors) == 38
    assert len(set(donors)) == 38
    assert "California" not in donors
    assert s["names"][-1] == "California"
    assert not set(s["excluded"]) & set(donors)
    assert len(s["excluded"]) == 12
    assert "District of Columbia" not in donors


@pytest.mark.parametrize("panel", [pilot_panel, cdc_panel], ids=["pilot", "cdc"])
def test_slsqp_from_equal_weights_reaches_the_projected_gradient_optimum(panel):
    Y0, y1 = panel()
    w, rmspe = synth.fit_weights(Y0, y1)
    w_pg = projected_gradient(Y0, y1)
    assert np.isclose(w.sum(), 1.0, atol=1e-12)
    assert (w >= 0).all()
    assert loss_of(Y0, y1, w) <= loss_of(Y0, y1, w_pg) + 1e-9
    assert rmspe == pytest.approx(np.sqrt(loss_of(Y0, y1, w)) * abs(np.mean(y1)), rel=1e-9)


def test_weights_fit_a_known_convex_combination():
    rng = np.random.default_rng(7)
    Y0 = rng.normal(10.0, 1.0, size=(30, 5)) + np.linspace(0, 3, 30)[:, None]
    true_w = np.array([0.5, 0.3, 0.2, 0.0, 0.0])
    w, rmspe = synth.fit_weights(Y0, Y0 @ true_w)
    assert np.allclose(w, true_w, atol=1e-4)
    assert rmspe < 1e-4


def test_placebo_ratios_cover_the_pool_and_use_other_units_only():
    rng = np.random.default_rng(3)
    Y = rng.normal(5.0, 0.2, size=(6, 12))
    Y[2, 8:] += 4.0                     # one unit with a jump after week 7
    ratios = synth.placebo_ratios(Y, pool=[0, 1, 2, 3, 4], pre=np.arange(8), post=np.arange(8, 12))
    assert sorted(ratios) == [0, 1, 2, 3, 4]
    assert max(ratios, key=ratios.get) == 2
    assert all(r > 0 for r in ratios.values())
