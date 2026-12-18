"""Zone-week panels for the dark-store scenarios (chapters 8 to 10).

Each scenario is simulated at zone level from the users' expected orders: `world.expected_orders` summed over each
zone's users gives the zone's expected orders in a week, times the zone's planted trend. Every zone-week has two
potential outcomes, with the store (`y1`) and without it (`y0`), drawn with common random numbers: one uniform per
zone-week, shared by both worlds, through the Poisson inverse cdf. So a zone-week's outcome is known in both worlds,
and before a zone opens the two agree exactly. The observed panel is the with-store world (`y`).

Truths are expected values (`mu1 - mu0`, averaged over the cells named), never realised differences. Analysis code
must not import the truth fields or any truth function of `world`; they are for the printing lines only.

Design (plan section 2.3; choices in notes/probes/simulator-panels.md; second pass changes marked):
- Panel population: each simulated user stands for `PANEL_USER_SCALE` (12) users at the same rates (second pass:
  the zone's own noise is about 1.2% a week, not 4%). Truths scale with it.
- `dark-store-pilot`: 48 zones x 52 weeks. `z-harbour-01` opens at week 40 (+8% on orders, ramped over 2 weeks).
  The other 15 Harbour zones get +3% from week 40 (shared couriers). Donors for the synthetic control: North and Hill.
- `dark-store-rollout`: 48 x 78. The 36 zones that ever open are all 12 Hill, all 20 North, and 4 of the 16 Harbour
  (second pass: was 24 zones). Three waves of 12 open at weeks 52, 60, 68. Relative effect
  `0.12 x (1 - exp(-(k+1)/24))` at `k` weeks since opening (second pass: time constant 24, was 6). The other 12
  Harbour zones never open.
- `dark-store-rollout-chosen`: the same 36 zones and effect. Wave 1 is the 12 of those 36 with the steepest log-orders
  trend over weeks 40 to 51 (read from the untreated outcomes, before any planted trend). From week 30, wave 1 gets a
  planted extra trend of +0.15% a week on both potential outcomes (third pass: was +0.6%, which left the biases far
  larger than the lesson needs). Waves 2 and 3 are drawn from the other 24.
"""
import functools

import numpy as np
from scipy import stats as sps

from . import world

N_ZONES = 48
N_WEEKS = 78
PANEL_WEEKS = {"dark-store-pilot": 52, "dark-store-rollout": 78, "dark-store-rollout-chosen": 78}

# Panel population (second pass). Each simulated user stands for PANEL_USER_SCALE users at the same rates, so a zone's
# expected weekly orders are that many times the 120,000-user population's (754 a zone-week on average becomes about
# 9,050; the pilot zone about 7,080 a week). The zone's own Poisson noise is then about 1.2% of its level, not 4%.
# The user-level scenarios are unaffected: they read `world.population()` directly.
PANEL_USER_SCALE = 12

PILOT_ZONE = "z-harbour-01"
PILOT_OPEN = 40
PILOT_EFFECT = 0.08           # relative on orders, at full strength
PILOT_RAMP_WEEKS = 2          # ramps linearly: half strength in the opening week
SPILL_EFFECT = 0.03           # other Harbour zones, from PILOT_OPEN (plan 2.3 had 0.02: see notes)
PILOT_POST = (40, 51)         # the pilot's post weeks (inclusive)
PILOT_PRE = (0, 39)           # weights are fitted on these weeks

ROLLOUT_WAVE_WEEKS = (52, 60, 68)
TREATED_HARBOUR = 4           # the rollouts open all 12 Hill and all 20 North zones, plus 4 of 16 Harbour (second pass)
WAVE_SIZE = 12                # 36 treated zones in three waves of 12; 12 never open (second pass: was 8 of 24)
EFFECT_MAX = 0.12
EFFECT_TIME_WEEKS = 24.0      # second pass: was 6.0 (the effect keeps growing through the post weeks; see notes)
CHOSEN_TREND = 0.0015         # weekly, on wave 1 of the chosen design (third pass: was 0.006; see notes)
CHOSEN_TREND_WEEK = 30
SELECT_WEEKS = (40, 51)       # the weeks the first wave is chosen on
TWO_BY_TWO_PRE = (40, 51)
TWO_BY_TWO_POST = (52, 59)


def zone_ids():
    """The 48 zone IDs in `world.zones()` order (North, Harbour, Hill)."""
    return tuple(world.zones().zone_id)


def _pilot_row():
    return zone_ids().index(PILOT_ZONE)


@functools.lru_cache(maxsize=1)
def expected_zone_weeks():
    """Untreated expected orders per zone-week (48, 78), before any planted trend.

    Week by week: each user's expected orders over days 7w to 7w+6 (`world.expected_orders`, courier penalty
    included), summed over the zone's users and times PANEL_USER_SCALE. The season table in `world` now runs to day
    1999, so every week is asked of it directly. SEASON sums to 7 over each full week and every user is active from
    week 0, so the series is flat; that is a property of the season, and the weeks are still computed, not reused.
    `tests/test_panels.py` checks the weekly series against `world.expected_orders` directly.

    The world's zone trend (`world/zones/trend`) is not used here. With it, the imputation estimator (unit and time
    effects) is biased by +12.7% on noise-free outcomes, because a zone's log trend is not an additive unit-plus-time
    effect. Without it the estimator is exact on noise-free outcomes. The planted chosen-wave trend is the only trend.
    """
    pop = world.population()
    out = np.empty((N_ZONES, N_WEEKS))
    for w in range(N_WEEKS):
        per_user = world.expected_orders(pop, 7 * w, 7 * w + 6)
        out[:, w] = np.bincount(pop.zone, weights=per_user, minlength=N_ZONES) * PANEL_USER_SCALE
    return out


def _uniforms(name, rep, shape):
    """One uniform per zone-week from the scenario's own stream. Replicate 0 is the book's world; other replicates
    (used only for the placebo rank check at layout time) draw their own noise, with the same design."""
    field = f"scenario/{name}/orders" + ("" if rep == 0 else f"/r{rep:03d}")
    return world.stream(field).random((N_ZONES, N_WEEKS))[:, :shape[1]]


def _treated_set():
    """The 36 zones that ever open in the rollouts: all 12 Hill and all 20 North zones, plus 4 of the 16 Harbour
    zones (a named draw). The 12 Harbour zones not drawn never open. (Second pass: was 24 zones, 12 of 20 North.)"""
    city = world.zones().city
    hill = np.flatnonzero(city == 2)
    north = np.flatnonzero(city == 0)
    harbour = np.flatnonzero(city == 1)
    draw = world.stream("scenario/dark-store-rollout/treated-harbour").random(len(harbour))
    pick = harbour[np.argsort(draw, kind="stable")[:TREATED_HARBOUR]]
    return np.sort(np.concatenate([hill, north, pick]))


def _slope(y, weeks):
    """Least-squares slope of each row of log(y) against the weeks (rows are zones)."""
    x = np.asarray(weeks, dtype=float)
    x = x - x.mean()
    logy = np.log(y)
    return (logy - logy.mean(axis=1, keepdims=True)) @ x / (x @ x)


@functools.lru_cache(maxsize=None)
def design(name):
    """The design of a scenario: the opening week per zone (-1: never opens in the panel), the wave of each zone
    (0 for never), and the planted trend factor per zone-week (48, T). Deterministic; uses replicate 0's noise
    only for the chosen wave, which is picked from the untreated outcomes."""
    T = PANEL_WEEKS[name]
    open_wk = np.full(N_ZONES, -1, dtype=np.int64)
    wave = np.zeros(N_ZONES, dtype=np.int64)
    trend = np.ones((N_ZONES, T))
    if name == "dark-store-pilot":
        open_wk[_pilot_row()] = PILOT_OPEN
        wave[_pilot_row()] = 1
        return open_wk, wave, trend
    treated = _treated_set()
    if name == "dark-store-rollout":
        order = treated[np.argsort(world.stream(f"scenario/{name}/wave").random(len(treated)), kind="stable")]
        groups = [order[i * WAVE_SIZE:(i + 1) * WAVE_SIZE] for i in range(3)]
    elif name == "dark-store-rollout-chosen":
        base = expected_zone_weeks()[:, :T]
        y0 = sps.poisson.ppf(_uniforms(name, 0, base.shape), base)     # untreated, before any planted trend
        lo, hi = SELECT_WEEKS
        slopes = _slope(y0[treated][:, lo:hi + 1], np.arange(lo, hi + 1))
        first = np.sort(treated[np.argsort(-slopes, kind="stable")[:WAVE_SIZE]])
        rest = treated[~np.isin(treated, first)]
        order = rest[np.argsort(world.stream(f"scenario/{name}/wave").random(len(rest)), kind="stable")]
        groups = [first, order[:WAVE_SIZE], order[WAVE_SIZE:]]
        trend[first] = (1.0 + CHOSEN_TREND) ** np.maximum(0, np.arange(T) - CHOSEN_TREND_WEEK)[None, :]
    else:
        raise KeyError(f"not a panel scenario: {name}")
    for w, zones in enumerate(groups, start=1):
        open_wk[zones] = ROLLOUT_WAVE_WEEKS[w - 1]
        wave[zones] = w
    return open_wk, wave, trend


@functools.lru_cache(maxsize=None)
def panel(name, rep=0):
    """The zone-week panel of a scenario (48, T), built once per scenario and replicate.

    Returns a dict: `zone_id` (48,), `week` (T,), `open_week` (48,), `wave` (48,), `treated` (48, T) bool (the
    observed treatment indicator), `mu0`, `mu1` (expected orders without and with the store), `y0`, `y1` (the
    realised counts in each world, common random numbers), `y` (the observed panel: `y1`), `tau` (the relative
    effect with the store, expected), and `truth` (a dict of expected values, orders per zone-week).
    """
    if name not in PANEL_WEEKS:
        raise KeyError(f"not a panel scenario: {name}")
    T = PANEL_WEEKS[name]
    open_wk, wave, planted = design(name)
    mu0 = expected_zone_weeks()[:, :T] * planted
    t = np.arange(T)
    k = t[None, :] - open_wk[:, None]
    treated = (open_wk[:, None] >= 0) & (k >= 0)
    if name == "dark-store-pilot":
        p = _pilot_row()
        tau = np.zeros((N_ZONES, T))
        tau[p] = np.where(k[p] >= 0, PILOT_EFFECT * np.minimum(1.0, (k[p] + 1) / PILOT_RAMP_WEEKS), 0.0)
        harbour = (world.zones().city == 1) & (np.arange(N_ZONES) != p)
        tau[harbour] = np.where(t >= PILOT_OPEN, SPILL_EFFECT, 0.0)
    else:
        tau = np.where(treated, EFFECT_MAX * (1.0 - np.exp(-(k + 1) / EFFECT_TIME_WEEKS)), 0.0)
    u = _uniforms(name, rep, (N_ZONES, T))
    mu1 = mu0 * (1.0 + tau)
    y0 = sps.poisson.ppf(u, mu0).astype(np.int64)
    y1 = sps.poisson.ppf(u, mu1).astype(np.int64)
    return {
        "zone_id": np.array(zone_ids(), dtype=object), "week": t, "open_week": open_wk, "wave": wave,
        "treated": treated, "mu0": mu0, "mu1": mu1, "y0": y0, "y1": y1, "y": y1, "tau": tau,
        "truth": _truth(name, mu0, mu1, tau, treated, wave, k),
    }


def _truth(name, mu0, mu1, tau, treated, wave, k):
    """Expected values: the ATT over treated zone-weeks, by wave and by event time; or the pilot's post-week ATT."""
    diff = mu1 - mu0
    if name == "dark-store-pilot":
        p = _pilot_row()
        lo, hi = PILOT_POST
        return {
            "att_pilot_post": float(diff[p, lo:hi + 1].mean()),
            "att_pilot_post_rel": float(tau[p, lo:hi + 1].mean()),
        }
    out = {"att_overall": float(diff[treated].mean()), "att_overall_rel": float(tau[treated].mean())}
    for w in (1, 2, 3):
        cells = treated & (wave[:, None] == w)
        out[f"att_wave{w}"] = float(diff[cells].mean())
    for j in range(int(k[treated].max()) + 1):
        cells = treated & (k == j)
        if cells.any():
            out[f"att_event_{j:02d}"] = float(diff[cells].mean())
    return out
