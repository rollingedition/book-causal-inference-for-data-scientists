"""The simulated users of the book: 48 zones in three cities, and the user-level scenarios the book plants in them.

Adapted from the simulator of Experimentation and A/B Testing (Rolling Edition, MIT), commit 8c627ca.

What is kept from that simulator: the named streams (`stream`), the user model (cities, platforms, new users,
office accounts, base order rates, basket locations), the Poisson quantile that keeps common random numbers (a
higher order rate never gives fewer orders for any user), the courier model that sets each city's ordering penalty,
integer cents, and the rule that every truth is an expectation, never a realised value.
What is replaced: the daily tables and the app-level arms (the panel scenarios simulate zone-weeks at zone level);
the import of `lib.assign` (randomised assignment is `_half`, a named stream); the single `N_USERS` (each scenario
takes its own sample, `make_users(n)` returns the first n users of one fixed population).

Interface for the zone-week panel task (`zones()`):
- `zones()` returns `Zones`, one row per zone, in the order North (20 zones), Harbour (16), Hill (12). Zone IDs are
  `z-north-07`, `z-harbour-03`, `z-hill-11`, numbered in order of creation. Fields: `zone_id`, `city` (index into
  `CITIES`), `size_share` (share of all users, sums to 1), `within_city` (share of its city's users, sums to 1 in
  each city), `choice_effect` (the zone random effect on the pass choice; a planted confounder, not for panels),
  `rate_mult` (multiplier on base orders, lognormal with sd 0.10 on the log), `trend` (weekly log trend in orders).
- `population().zone` gives each user's zone index into `zones()`. Every user lives in exactly one zone.
- Zone sizes, effects and trends come from the shared streams `world/zones/*`, so the same zone is the same zone in
  every world and in every scenario.
- `expected_orders(users, first, last)` gives each user's expected orders over a window of days (the courier
  penalty included). A panel sums it over the users of a zone to get the zone's expected orders in a week.

Two things the analysis code must never read: `UserWorld.planted` and `UserWorld.truth`, and the truth functions
(`expected_means`, `expected_difference`, `cate_truth`, `global_worlds`). They are for the lines that print what was
planted. A test asserts that no analysis module imports them.
"""
import dataclasses
import functools
import hashlib
import math
from dataclasses import dataclass, fields

import numpy as np
from scipy import stats as sps
from scipy.special import expit

ROOT_SEED = 20261217
POPULATION_SIZE = 120_000  # the largest scenario (pass-discount-offer: 60,000 in the test plus 60,000 outside)
SCENARIO_SIZES = {
    "delivery-pass": 20_000,
    "delivery-pass-hidden": 20_000,
    "pass-discount-offer": 60_000,   # plus 60,000 outside users, in the same scenario
    "pass-trial-message": 40_000,
    "pass-trial-reminder": 40_000,
    "pass-trial-weak": 40_000,
    "free-delivery-line": 60_000,
}
SCENARIOS = tuple(SCENARIO_SIZES)

# ---------------------------------------------------------------------------------------------------------------
# Cities, platforms, users (copied from the companion, with the per-scenario sizes)
# ---------------------------------------------------------------------------------------------------------------

CITIES = ("North", "Harbour", "Hill")
CITY_SHARE = (0.40, 0.35, 0.25)
CITY_MULT = np.array([1.00, 0.95, 1.10])
CITY_LOGIT = np.array([0.0, -0.2, 0.4])        # pass choice: Harbour -0.2, Hill +0.4, North 0 (plan 2.3)
PLATFORMS = ("iOS", "Android", "web")
PLATFORM_SHARE = (0.52, 0.38, 0.10)
PLATFORM_MULT = np.array([1.00, 0.90, 0.80])
PLATFORM_LOGIT = np.array([0.3, 0.0, -0.5])    # pass choice: iOS +0.3, web -0.5, Android 0 (plan 2.3)
NEW_SHARE = 0.15
NEW_MULT = 0.60
OFFICE_SHARE = 0.003
BASE_RATE_SHAPE, BASE_RATE_SCALE = 0.5, 0.10   # G_i: base orders per day (mean 0.05)
BASKET_LOG_MEAN = math.log(2400)               # median basket 2,400 cents before the per-user location
BASKET_LOG_LOC_SD = 0.25                       # per-user location spread
BASKET_SIGMA = 0.45                            # per-order spread
BASKET_MIN = 100
OFFICE_BASKET = 20_000                         # office accounts order large baskets
SEASON = np.array([0.95, 0.95, 0.98, 1.02, 1.12, 1.18, 0.80])  # Monday first; day 0 is a Monday; sums to 7
HOUR_WEIGHTS = np.array([
    0.010, 0.005, 0.003, 0.002, 0.002, 0.004, 0.012, 0.030, 0.050, 0.060, 0.065, 0.080,
    0.090, 0.075, 0.050, 0.045, 0.050, 0.065, 0.085, 0.090, 0.070, 0.050, 0.030, 0.015,
])
HOUR_W = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

# Households (planner addition, plan 2.3 "hidden household"): size 1 + Poisson(1.5), capped at 5.
HOUSEHOLD_LAMBDA = 1.5
HOUSEHOLD_CAP = 5

# Courier model (copied): couriers per city and hour band (peak, day, night); rows are cities.
PEAK_HOURS = (11, 12, 13, 17, 18, 19, 20)
NIGHT_HOURS = (23, 0, 1, 2, 3, 4, 5, 6, 7)
BAND = np.array([0 if h in PEAK_HOURS else 2 if h in NIGHT_HOURS else 1 for h in range(24)])
COURIERS = np.array([[136, 98, 46], [114, 82, 38], [94, 68, 32]])
COURIERS_BY_HOUR = COURIERS[:, BAND]                 # (3, 24)
DELAY_FREE_MINUTES = 22.0
DELAY_PER_MINUTE = 0.01
BASE_MINUTES = 18.0
MINUTES_PER_LOAD2 = 14.0
LOAD_CAP = 2.5
REFERENCE_USERS = 150_000                            # the courier roster is sized for this population

# Zones (plan 2.1): 20, 16 and 12 zones; the size spread and the effects are planner choices (plan 2.3).
ZONE_COUNTS = (20, 16, 12)
ZONE_SIZE_SD = 0.35
ZONE_RATE_SD = 0.10
ZONE_CHOICE_SD = 1.00             # zone random effect on the pass choice (recalibration: was 0.40; see notes/probes/simulator-users.md)
ZONE_TREND_SD = 0.001

# ---------------------------------------------------------------------------------------------------------------
# Windows, fees and the planted effects (plan 2.3)
# ---------------------------------------------------------------------------------------------------------------

PRE_WINDOW = (-56, -1)            # weeks -8 to -1 (56 days)
POST_WINDOW = (0, 55)             # weeks 0 to 7 (56 days)

FEE_CENTS = 399                   # a non-holder pays this on each order under the line
FEE_LINE_CENTS = 4_000
FEE_COEF = 0.0098                 # orders scale by exp(-FEE_COEF x fee per order / 100)

PASS_DIRECT = 0.06                # direct relative effect on orders: 0.06 x m_new x m_small x (1 - office)
PASS_M_NEW = 1.5                  # new-user direct effect (plan 2.3); the trial worlds use TRIAL_M_NEW
PASS_M_SMALL = (1.5, 0.6)         # (small basket, large basket); planner change from (1.3, 0.8): see notes
PASS_INTERCEPT = -1.4             # calibrated so that uptake is about 25% (recalibration: was -1.6)
PASS_CHOICE_PRE = 0.1             # z-score of pre-period orders (recalibration: was 1.2; the naive gap was 8.1 times the ATT)
PASS_CHOICE_BASKET = 0.6          # z-score of log basket
PASS_CHOICE_NEW = -0.8
PASS_CHOICE_OFFICE = -3.0
PASS_CHOICE_CORNER = -3.5         # overlap corner: lowest decile of pre-period orders, and new (recalibration: was -1.2; the pre-period loading fell, so the corner carries the overlap failure)
PASS_CHOICE_HOUSEHOLD = 0.25      # per person above two (hidden household)
HOUSEHOLD_ORDER_LOG = 0.10        # per person above two, on the post-window order rate (hidden household)
HIDDEN_CHOICE_HOUSEHOLD = 0.60    # the hidden-household pass world only: pass logit per person above two
HIDDEN_ORDER_LOG = 0.30           # the hidden-household pass world only: post-window log order rate per person above two
BASKET_OBS_SD = BASKET_SIGMA / 2  # the observed log basket: location plus the mean of about four orders' noise

RATING_INTERCEPT, RATING_PASS, RATING_ORDERS = 3.0, 0.9, 0.03    # the collider (plan 2.3; orders 0.015 changed to 0.03)

TRIAL_COMPLIER_NEW = 0.90         # complier probability for new users (plan 2.3 had 0.45; changed, see notes)
TRIAL_COMPLIER_ESTABLISHED = 0.15  # plan 2.3 had 0.25; changed with the new-user value
TRIAL_COMPLIER_WEAK = 0.01        # pass-trial-weak: compliers 1.0% of users, the rest unchanged
TRIAL_ALWAYS_BASE = 0.12          # always-takers: 0.12 plus 0.04 per person above two (more with bigger households)
TRIAL_ALWAYS_PER_PERSON = 0.04
TRIAL_REMINDER_LIFT = 0.02        # pass-trial-reminder: messaged users get +2% on orders, bought or not
TRIAL_M_NEW = 3.0                 # new-user direct effect in the trial worlds (plan 2.3 had 1.5; changed, see notes)

OFFER_TAKE_INTERCEPT = -0.95      # redemption logit if offered (plan 2.3 had -0.6; changed, see notes)
OFFER_TAKE_NEW = 0.8
OFFER_TAKE_PRE = -0.4
OFFER_TAU_BASE = 0.10             # relative effect of redeeming, tau_i
OFFER_TAU_PRE = -0.04
OFFER_TAU_NEW = 0.05
OUTSIDE_NEW_SHARE = 0.70          # the outside group signed up after the test started, so it is newer
OFFER_BUDGET = 0.20

LINE_CENTS = 4_000                # free delivery at 4,000 cents or more (chapter 11)
BUNCH_LOW_CENTS = 3_400           # natural baskets in [3,400, 4,000) top up with probability 0.30
BUNCH_PROB = 0.30
BUNCH_HIGH_CENTS = 4_150          # to a basket in [4,000, 4,150)
RETURN_BASE = 0.30
RETURN_BASKET_SLOPE = 0.02        # per sd of the log basket
RETURN_AT_LINE = 0.06             # the planted effect at the line
RETURN_BUNCHER_BUMP = 0.08        # users who top up return more, whatever the line does


# ---------------------------------------------------------------------------------------------------------------
# Streams and samplers
# ---------------------------------------------------------------------------------------------------------------

def stream(name):
    """Return the numpy Generator for a named stream.

    The stream's spawn key is the first four bytes of SHA-256 over the name. Names are of the form
    "scope/table/field", for example "world/users/city" or "scenario/delivery-pass/choice".
    """
    key = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(ROOT_SEED, spawn_key=(key,))))


def _categorical(u, shares):
    """Map uniforms to category indices with the given shares (cumulative inverse CDF)."""
    cum = np.cumsum(shares)
    return np.minimum(np.searchsorted(cum, u, side="right"), len(shares) - 1)


POISSON_RECURSION_MAX = 100.0   # above this rate the pmf recursion is replaced by scipy's exact inverse cdf


def _poisson_quantile(u, lam):
    """Poisson quantile: the smallest k with P(X <= k) >= u, for each u and rate lam (broadcast).

    For rates up to POISSON_RECURSION_MAX, counts the k with P(X <= k) < u, building the cdf from the pmf recursion
    (fast on the user-level samples, whose rates are small). Above it, the recursion's exp(-lam) underflows near
    lam = 745 and the loop never ends, so scipy's `poisson.ppf` (the same inverse-cdf definition, computed exactly
    and deterministically) is used instead. Monotone in lam for a fixed u, which is what makes common random numbers
    work. The user-level scenarios have rates far below the threshold, so their draws are the recursion's, as before.
    """
    u, lam = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(lam, dtype=float))
    out = np.zeros(u.shape, dtype=np.int64)
    small = lam <= POISSON_RECURSION_MAX
    if small.any():
        out[small] = _poisson_quantile_recursion(u[small], lam[small])
    if not small.all():
        out[~small] = sps.poisson.ppf(u[~small], lam[~small]).astype(np.int64)
    return out


def _poisson_quantile_recursion(u, lam):
    pmf = np.exp(-lam)
    cdf = pmf + np.zeros(u.shape)
    count = np.zeros(u.shape, dtype=np.int64)
    k = 0
    while True:
        below = cdf < u
        if not below.any():
            return count
        count += below
        k += 1
        pmf = pmf * lam / k
        cdf = cdf + pmf


def _u(scen, field, n):
    """The scenario's own uniforms: one per user, from its own named stream."""
    return stream(f"scenario/{scen}/{field}").random(n)


def _half(n, name):
    """Exactly half of n users (rounded down), chosen by the order of a named stream's uniforms."""
    order = np.argsort(stream(name).random(n), kind="stable")
    flags = np.zeros(n, dtype=bool)
    flags[order[: n // 2]] = True
    return flags


def _zscore(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std()


# ---------------------------------------------------------------------------------------------------------------
# Zones (the interface for the panel task; see the module docstring)
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Zones:
    """The 48 zones, one row each. See the module docstring for what each field means."""

    zone_id: np.ndarray
    city: np.ndarray
    size_share: np.ndarray
    within_city: np.ndarray
    choice_effect: np.ndarray
    rate_mult: np.ndarray
    trend: np.ndarray

    def __len__(self):
        return len(self.zone_id)

    def index(self, zone_id):
        """The row of a zone ID such as "z-harbour-01"."""
        return int(np.flatnonzero(self.zone_id == zone_id)[0])


@functools.lru_cache(maxsize=1)
def zones():
    """Return the 48 zones, shared by every scenario."""
    city, number, within = [], [], []
    sizes = stream("world/zones/size").normal(0.0, ZONE_SIZE_SD, sum(ZONE_COUNTS))
    weights = np.exp(sizes)
    start = 0
    for c, count in enumerate(ZONE_COUNTS):
        block = weights[start:start + count]
        within.extend(block / block.sum())
        city.extend([c] * count)
        number.extend(range(1, count + 1))
        start += count
    city = np.array(city, dtype=np.int64)
    within = np.array(within)
    zone_id = np.array([f"z-{CITIES[c].lower()}-{k:02d}" for c, k in zip(city, number)], dtype=object)
    size_share = np.array(CITY_SHARE)[city] * within
    return Zones(
        zone_id=zone_id,
        city=city,
        size_share=size_share,
        within_city=within,
        choice_effect=stream("world/zones/choice").normal(0.0, ZONE_CHOICE_SD, len(zone_id)),
        rate_mult=np.exp(stream("world/zones/rate").normal(0.0, ZONE_RATE_SD, len(zone_id))),
        trend=stream("world/zones/trend").normal(0.0, ZONE_TREND_SD, len(zone_id)),
    )


# ---------------------------------------------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Users:
    """The users of a sample, one row each, in population order.

    `uidx` is the row in the fixed population (0 to POPULATION_SIZE - 1). `base_rate` is G_i, the base orders per
    day; `rate` is G_i times the city, platform, new-user and zone multipliers (before season, courier penalty and
    any scenario effect). `basket_mu` is the log of the user's basket location; `log_basket` is the observed log
    basket (the location plus noise from the user's pre-period orders). `hh_extra` is the number of household
    members above two.
    """

    uidx: np.ndarray
    city: np.ndarray
    zone: np.ndarray
    platform: np.ndarray
    is_new: np.ndarray
    signup_week: np.ndarray
    is_office: np.ndarray
    base_rate: np.ndarray
    zone_rate: np.ndarray
    rate: np.ndarray
    basket_mu: np.ndarray
    log_basket: np.ndarray
    hh_size: np.ndarray
    hh_extra: np.ndarray

    def __len__(self):
        return len(self.uidx)

    @property
    def ids(self):
        """The user IDs, "u-000042" style, as an object array."""
        return np.array([f"u-{i:06d}" for i in self.uidx], dtype=object)

    def take(self, rows):
        """Return the users at the given rows, as a new Users."""
        return Users(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})


def _rate(base, city, platform, is_new, zone_rate):
    """Base orders per day after the city, platform, new-user and zone multipliers."""
    return (base * CITY_MULT[city] * PLATFORM_MULT[platform] * np.where(is_new, NEW_MULT, 1.0) * zone_rate)


@functools.lru_cache(maxsize=1)
def population():
    """Draw every user of the fixed population, once. Each user's numbers depend only on the user's row."""
    n = POPULATION_SIZE
    z = zones()
    city = _categorical(stream("world/users/city").random(n), CITY_SHARE)
    zone = np.empty(n, dtype=np.int64)
    u_zone = stream("world/users/zone").random(n)
    for c in range(len(CITIES)):
        rows = city == c
        idx = np.flatnonzero(z.city == c)
        cum = np.cumsum(z.within_city[idx])
        zone[rows] = idx[np.minimum(np.searchsorted(cum, u_zone[rows], side="right"), len(idx) - 1)]
    platform = _categorical(stream("world/users/platform").random(n), PLATFORM_SHARE)
    is_new = stream("world/users/is_new").random(n) < NEW_SHARE
    signup = np.where(
        is_new,
        stream("world/users/signup_new").integers(-4, 0, n),           # weeks -4 to -1
        stream("world/users/signup_established").integers(-60, -4, n),  # weeks -60 to -5
    )
    is_office = stream("world/users/office").random(n) < OFFICE_SHARE
    base = stream("world/users/base_rate").gamma(BASE_RATE_SHAPE, BASE_RATE_SCALE, n)
    basket_mu = BASKET_LOG_MEAN + stream("world/users/basket_location").normal(0.0, BASKET_LOG_LOC_SD, n)
    basket_mu = np.where(is_office, math.log(OFFICE_BASKET), basket_mu)
    log_basket = basket_mu + BASKET_OBS_SD * stream("world/users/basket_observed").standard_normal(n)
    hh_size = np.minimum(1 + _poisson_quantile(stream("world/households/size").random(n), HOUSEHOLD_LAMBDA),
                         HOUSEHOLD_CAP)
    zone_rate = z.rate_mult[zone]
    return Users(
        uidx=np.arange(n), city=city, zone=zone, platform=platform, is_new=is_new,
        signup_week=signup.astype(np.int64), is_office=is_office, base_rate=base, zone_rate=zone_rate,
        rate=_rate(base, city, platform, is_new, zone_rate), basket_mu=basket_mu, log_basket=log_basket,
        hh_size=hh_size.astype(np.int64), hh_extra=np.maximum(hh_size - 2, 0).astype(np.int64),
    )


def make_users(n):
    """Return the first n users of the population (a scenario's sample)."""
    if not 0 < n <= POPULATION_SIZE:
        raise ValueError(f"n must be between 1 and {POPULATION_SIZE}")
    full = population()
    return full if n == POPULATION_SIZE else full.take(np.arange(n))


# ---------------------------------------------------------------------------------------------------------------
# Expected orders: the window, the courier penalty and the fee
# ---------------------------------------------------------------------------------------------------------------

_SEASON_OFFSET = 400            # the table starts at day -400
_SEASON_END = 2000              # runs to day 1999: windows past day 399 are supported (a 78-week panel needs 545)
_SEASON_DAYS = np.arange(-_SEASON_OFFSET, _SEASON_END)
_SEASON_CUM = np.concatenate([[0.0], np.cumsum(SEASON[_SEASON_DAYS % 7])])


def active_season(first, last, signup_week):
    """Sum of SEASON over the days in [first, last] on which each user is active (from day 7 x signup_week)."""
    if first < -_SEASON_OFFSET or last >= _SEASON_END:
        raise ValueError(f"season table covers days {-_SEASON_OFFSET} to {_SEASON_END - 1}, asked for [{first}, {last}]")
    lo = np.clip(np.maximum(first, 7 * np.asarray(signup_week, dtype=np.int64)), first, last + 1)
    return _SEASON_CUM[last + 1 + _SEASON_OFFSET] - _SEASON_CUM[lo + _SEASON_OFFSET]


@functools.lru_cache(maxsize=1)
def courier_penalty():
    """The ordering penalty by city (3,), from the courier model at the reference population's expected loads.

    Expected orders per day per city: REFERENCE_USERS x city share x mean base rate x city multiplier x mean
    platform and new-user multipliers. The penalty is the hour-weighted average of exp(-0.01 x minutes over 22).
    """
    e_platform = float(np.dot(PLATFORM_SHARE, PLATFORM_MULT))
    e_new = 1.0 - NEW_SHARE + NEW_SHARE * NEW_MULT
    per_city = (REFERENCE_USERS * np.array(CITY_SHARE) * BASE_RATE_SHAPE * BASE_RATE_SCALE * CITY_MULT
                * e_platform * e_new)
    load = np.minimum(per_city[:, None] * HOUR_W[None, :] / (2 * COURIERS_BY_HOUR), LOAD_CAP)
    minutes = BASE_MINUTES + MINUTES_PER_LOAD2 * load ** 2
    penalty_hour = np.exp(-DELAY_PER_MINUTE * np.maximum(0.0, minutes - DELAY_FREE_MINUTES))
    return penalty_hour @ HOUR_W


def expected_orders(users, first, last, multiplier=1.0):
    """Each user's expected orders over the days [first, last]: rate x active season x penalty x multiplier."""
    return (users.rate * active_season(first, last, users.signup_week) * courier_penalty()[users.city]
            * multiplier)


def expected_fee_cents(basket_mu, is_office):
    """Expected fee per order a non-holder pays: FEE_CENTS on each order under the line, zero for office accounts."""
    p_small = sps.norm.cdf((math.log(FEE_LINE_CENTS) - basket_mu) / BASKET_SIGMA)
    return np.where(is_office, 0.0, FEE_CENTS * p_small)


# ---------------------------------------------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class UserWorld:
    """One scenario's users. `observed` holds the columns an analysis may read. `planted` and `truth` are for the
    truth functions only (see the module docstring)."""

    name: str
    n: int
    observed: dict
    planted: dict
    truth: dict


def _ids(users):
    return users.ids


def _pass_world(name, scen, household):
    """The delivery pass: choice, effects and outcome. `scen` is the stream prefix (the hidden world reuses the
    delivery-pass streams, so the two worlds share users and differ only in the household terms)."""
    n = SCENARIO_SIZES[name]
    users = make_users(n)
    z = zones()
    pre = _poisson_quantile(_u(scen, "orders_pre", n), expected_orders(users, *PRE_WINDOW))
    z_pre = _zscore(pre)
    z_basket = _zscore(users.log_basket)
    small = users.log_basket < np.median(users.log_basket)
    rank = np.empty(n, dtype=np.int64)
    rank[np.lexsort((users.uidx, pre))] = np.arange(n)
    corner = (rank < 0.10 * n) & users.is_new
    hh_choice = HIDDEN_CHOICE_HOUSEHOLD * users.hh_extra if household else np.zeros(n)
    logit = (PASS_INTERCEPT + PASS_CHOICE_PRE * z_pre + PASS_CHOICE_BASKET * z_basket
             + PASS_CHOICE_NEW * users.is_new + PLATFORM_LOGIT[users.platform] + CITY_LOGIT[users.city]
             + PASS_CHOICE_OFFICE * users.is_office + z.choice_effect[users.zone]
             + PASS_CHOICE_CORNER * corner + hh_choice)
    propensity = expit(logit)
    holds = _u(scen, "choice", n) < propensity

    m_new = np.where(users.is_new, PASS_M_NEW, 1.0)
    m_small = np.where(small, PASS_M_SMALL[0], PASS_M_SMALL[1])
    delta = np.where(users.is_office, 0.0, PASS_DIRECT * m_new * m_small)
    hh_post = np.exp(HIDDEN_ORDER_LOG * users.hh_extra) if household else np.ones(n)
    lam = expected_orders(users, *POST_WINDOW, multiplier=hh_post)
    fee = expected_fee_cents(users.basket_mu, users.is_office)
    fee_factor = np.exp(-FEE_COEF * fee / 100.0)
    mu0 = lam * fee_factor
    mu1 = lam * (1.0 + delta)
    u_post = _u(scen, "orders_post", n)
    y0 = _poisson_quantile(u_post, mu0)
    y1 = _poisson_quantile(u_post, mu1)
    orders = np.where(holds, y1, y0)
    noise = stream(f"scenario/{scen}/rating_noise").standard_normal(n)
    rating = np.clip(np.rint(RATING_INTERCEPT + RATING_PASS * holds + RATING_ORDERS * orders + noise), 1, 5)

    total = mu1 - mu0
    fee_part = lam * (1.0 - fee_factor)
    direct_part = lam * delta
    truth = {
        "ATE": total.mean(),
        "ATT": total[holds].mean(),
        "ATT relative": total[holds].sum() / mu0[holds].sum(),
        "fee share of ATT": fee_part[holds].sum() / total[holds].sum(),
        "direct share of ATT": direct_part[holds].sum() / total[holds].sum(),
    }
    observed = {
        "user_id": _ids(users), "zone": z.zone_id[users.zone], "city": users.city, "platform": users.platform,
        "new": users.is_new, "office": users.is_office, "pre_orders": pre, "log_basket": users.log_basket,
        "pass": holds, "fee_per_order": np.where(holds, 0.0, fee), "orders": orders, "rating": rating.astype(np.int64),
    }
    planted = {
        "propensity": propensity, "delta": delta, "lam": lam, "mu0": mu0, "mu1": mu1, "fee": fee,
        "hh_extra": users.hh_extra, "small": small, "effect": total,
    }
    return UserWorld(name, n, observed, planted, truth)


def _trial_world(name, weak=False, reminder=False):
    """The message that asks users to buy the pass. Compliers buy only if messaged, always-takers buy in both arms,
    never-takers never buy. The household terms are on."""
    n = SCENARIO_SIZES[name]
    users = make_users(n)
    pre = _poisson_quantile(_u(name, "orders_pre", n), expected_orders(users, *PRE_WINDOW))
    z_basket = _zscore(users.log_basket)
    small = users.log_basket < np.median(users.log_basket)
    messaged = _half(n, f"scenario/{name}/assign")
    u_type = _u(name, "type", n)
    complier_p = (np.full(n, TRIAL_COMPLIER_WEAK) if weak
                  else np.where(users.is_new, TRIAL_COMPLIER_NEW, TRIAL_COMPLIER_ESTABLISHED))
    always_p = TRIAL_ALWAYS_BASE + TRIAL_ALWAYS_PER_PERSON * users.hh_extra
    complier = u_type < complier_p
    always = (~complier) & (u_type < complier_p + always_p)
    never = (~complier) & (~always)
    buys = (complier & messaged) | always

    m_new = np.where(users.is_new, TRIAL_M_NEW, 1.0)
    m_small = np.where(small, PASS_M_SMALL[0], PASS_M_SMALL[1])
    delta = np.where(users.is_office, 0.0, PASS_DIRECT * m_new * m_small)
    lam = expected_orders(users, *POST_WINDOW, multiplier=np.exp(HOUSEHOLD_ORDER_LOG * users.hh_extra))
    fee = expected_fee_cents(users.basket_mu, users.is_office)
    fee_factor = np.exp(-FEE_COEF * fee / 100.0)
    mu0 = lam * fee_factor
    mu1 = lam * (1.0 + delta)
    lift = 1.0 + TRIAL_REMINDER_LIFT * messaged if reminder else np.ones(n)
    mu_obs = np.where(buys, mu1, mu0) * lift
    orders = _poisson_quantile(_u(name, "orders_post", n), mu_obs)

    total = mu1 - mu0
    truth = {
        "ATE": total.mean(),
        "LATE (compliers)": total[complier].mean(),
        "LATE relative to ATE": abs(total[complier].mean() - total.mean()) / total.mean(),
    }
    observed = {
        "user_id": _ids(users), "zone": zones().zone_id[users.zone], "city": users.city,
        "platform": users.platform, "new": users.is_new, "office": users.is_office, "pre_orders": pre,
        "log_basket": users.log_basket, "messaged": messaged, "pass": buys, "fee_per_order": np.where(buys, 0.0, fee),
        "orders": orders,
    }
    planted = {
        "complier": complier, "always_taker": always, "never_taker": never, "delta": delta, "lam": lam,
        "mu0": mu0, "mu1": mu1, "hh_extra": users.hh_extra, "effect": total, "lift": lift,
        "complier_share": complier.mean(),
    }
    return UserWorld(name, n, observed, planted, truth)


def _discount_world(name):
    """The discount offer: half of the test is offered, a quarter of the offered redeem. Outside users signed up
    after the test started, so they are newer."""
    n_test = SCENARIO_SIZES[name]
    n_out = n_test
    both = make_users(n_test + n_out)
    test = both.take(np.arange(n_test))
    out = both.take(np.arange(n_test, n_test + n_out))
    out_new = stream(f"scenario/{name}/outside_new").random(n_out) < OUTSIDE_NEW_SHARE
    new_signup = stream(f"scenario/{name}/outside_signup_new").integers(-4, 0, n_out)
    est_signup = stream(f"scenario/{name}/outside_signup_est").integers(-60, -4, n_out)
    out = dataclasses.replace(
        out, is_new=out_new, signup_week=np.where(out_new, new_signup, est_signup).astype(np.int64),
        rate=_rate(out.base_rate, out.city, out.platform, out_new, out.zone_rate),
    )
    users = Users(**{f.name: np.concatenate([getattr(test, f.name), getattr(out, f.name)]) for f in fields(test)})
    n = len(users)
    is_test = np.arange(n) < n_test
    pre = _poisson_quantile(_u(name, "orders_pre", n), expected_orders(users, *PRE_WINDOW))
    pre_test = pre[:n_test]
    z_pre = (pre - pre_test.mean()) / pre_test.std()
    offered = np.zeros(n, dtype=bool)
    offered[:n_test] = _half(n_test, f"scenario/{name}/assign")
    take_p = expit(OFFER_TAKE_INTERCEPT + OFFER_TAKE_NEW * users.is_new + OFFER_TAKE_PRE * z_pre)
    redeem = offered & (_u(name, "redeem", n) < take_p)
    tau = OFFER_TAU_BASE + OFFER_TAU_PRE * z_pre + OFFER_TAU_NEW * users.is_new
    lam = expected_orders(users, *POST_WINDOW)
    mu0 = lam
    mu1 = lam * (1.0 + tau)
    u_post = _u(name, "orders_post", n)
    y0 = _poisson_quantile(u_post, mu0)
    y1 = _poisson_quantile(u_post, mu1)
    orders = np.where(redeem, y1, y0)

    offer_effect = take_p * lam * tau      # per user, in orders: the chance of redeeming times the effect
    offer_rel = take_p * tau               # per user, relative: the same, as a share of the no-offer mean
    att_mask = redeem
    budget = int(round(OFFER_BUDGET * n_test))
    cate_pick = np.argsort(-offer_effect[:n_test], kind="stable")[:budget]
    pred_pick = np.argsort(-lam[:n_test], kind="stable")[:budget]
    gain_cate = offer_effect[:n_test][cate_pick].sum()
    gain_pred = offer_effect[:n_test][pred_pick].sum()
    truth = {
        "ITT offered (orders)": offer_effect[:n_test][offered[:n_test]].mean(),
        "ITT offered relative": offer_rel[:n_test][offered[:n_test]].mean(),
        "ATT redeemers": (lam * tau)[att_mask].mean(),
        "ATT redeemers relative": (lam * tau)[att_mask].sum() / lam[att_mask].sum(),
        "gain ratio, CATE vs predicted orders": gain_cate / gain_pred,
    }
    observed = {
        "user_id": _ids(users), "group": np.where(is_test, "test", "outside"), "offered": offered,
        "redeemed": redeem, "new": users.is_new, "city": users.city, "platform": users.platform,
        "pre_orders": pre, "orders": orders,
    }
    planted = {
        "take_p": take_p, "tau": tau, "lam": lam, "mu0": mu0, "mu1": mu1, "effect": offer_effect,
        "effect_rel": offer_rel, "is_test": is_test, "cate_pick": cate_pick, "pred_pick": pred_pick,
        "z_pre": z_pre,
    }
    return UserWorld(name, n, observed, planted, truth)


def _free_line_world(name):
    """Free delivery at 4,000 cents or more, one order each. Some users top up to the line; those users return more."""
    n = SCENARIO_SIZES[name]
    users = make_users(n)
    z_order = stream(f"scenario/{name}/basket").standard_normal(n)
    natural = np.maximum(BASKET_MIN, np.rint(np.exp(BASKET_LOG_MEAN + BASKET_SIGMA * z_order)))
    in_band = (natural >= BUNCH_LOW_CENTS) & (natural < LINE_CENTS)
    buncher = in_band & (_u(name, "bunch", n) < BUNCH_PROB)
    topup = LINE_CENTS + np.floor(_u(name, "topup", n) * (BUNCH_HIGH_CENTS - LINE_CENTS))
    basket = np.where(buncher, topup, natural).astype(np.int64)
    above = basket >= LINE_CENTS
    z_basket = _zscore(np.log(basket))
    p_return = np.clip(RETURN_BASE + RETURN_BASKET_SLOPE * z_basket + RETURN_AT_LINE * above
                       + RETURN_BUNCHER_BUMP * buncher, 0.0, 1.0)
    returned = _u(name, "return", n) < p_return
    truth = {"effect at the line": RETURN_AT_LINE}
    observed = {
        "user_id": _ids(users), "basket_cents": basket, "above_line": above, "returned": returned,
        "city": users.city, "platform": users.platform, "new": users.is_new,
    }
    planted = {
        "p_return": p_return, "buncher": buncher, "natural": natural.astype(np.int64),
        "effect": RETURN_AT_LINE * above,
    }
    return UserWorld(name, n, observed, planted, truth)


_BUILDERS = {
    "delivery-pass": lambda: _pass_world("delivery-pass", "delivery-pass", household=False),
    "delivery-pass-hidden": lambda: _pass_world("delivery-pass-hidden", "delivery-pass", household=True),
    "pass-discount-offer": lambda: _discount_world("pass-discount-offer"),
    "pass-trial-message": lambda: _trial_world("pass-trial-message"),
    "pass-trial-reminder": lambda: _trial_world("pass-trial-reminder", reminder=True),
    "pass-trial-weak": lambda: _trial_world("pass-trial-weak", weak=True),
    "free-delivery-line": lambda: _free_line_world("free-delivery-line"),
}


@functools.lru_cache(maxsize=None)
def scenario(name):
    """The user-level world of a scenario, built once (its sample size is SCENARIO_SIZES[name])."""
    if name not in _BUILDERS:
        raise KeyError(f"unknown user-level scenario: {name}")
    return _BUILDERS[name]()


# ---------------------------------------------------------------------------------------------------------------
# Truth functions (read the planted values; for the lines that print what was planted only)
# ---------------------------------------------------------------------------------------------------------------

def expected_means(name, arm):
    """The mean expected orders per user over the scenario's sample under an arm: "untreated" or "treated"
    (for the pass: no pass, or the pass for everyone; for the offer: no redemption, or redemption)."""
    w = scenario(name)
    key = {"untreated": "mu0", "treated": "mu1"}[arm]
    return float(w.planted[key].mean())


def expected_difference(name, estimand):
    """The expected value of an estimand (a key of the scenario's truth table, e.g. "ATT" or "LATE (compliers)")."""
    return float(scenario(name).truth[estimand])


def cate_truth(name):
    """Each user's planted effect of the scenario's treatment, in the outcome's units (orders, or returns for the
    free-delivery line): (user IDs, effect)."""
    w = scenario(name)
    return w.observed["user_id"], w.planted["effect"]


def global_worlds(name="pass-trial-message"):
    """The planted parameters of a scenario family, for the lines that print what was planted."""
    base = {
        "pass": {"direct": PASS_DIRECT, "m_new": PASS_M_NEW, "m_small": PASS_M_SMALL,
                 "fee_cents": FEE_CENTS, "fee_coef": FEE_COEF},
        "trial": {"complier_new": TRIAL_COMPLIER_NEW, "complier_established": TRIAL_COMPLIER_ESTABLISHED,
                  "reminder_lift": TRIAL_REMINDER_LIFT, "household_order_log": HOUSEHOLD_ORDER_LOG},
        "offer": {"tau_base": OFFER_TAU_BASE, "tau_pre": OFFER_TAU_PRE, "tau_new": OFFER_TAU_NEW},
        "line": {"line_cents": LINE_CENTS, "bunch_prob": BUNCH_PROB, "effect_at_line": RETURN_AT_LINE,
                 "buncher_bump": RETURN_BUNCHER_BUMP},
    }
    family = "pass" if name.startswith("delivery-pass") else "trial" if name.startswith("pass-trial") else \
        "offer" if name.startswith("pass-discount") else "line"
    return base[family]


def stream_names():
    """Every stream name the simulator uses, for the uniqueness test (one entry per name)."""
    shared = [f"world/{s}" for s in (
        "users/city", "users/zone", "users/platform", "users/is_new", "users/signup_new",
        "users/signup_established", "users/office", "users/base_rate", "users/basket_location",
        "users/basket_observed", "zones/size", "zones/choice", "zones/rate", "zones/trend", "households/size")]
    fields_ = {
        "delivery-pass": ("orders_pre", "choice", "orders_post", "rating_noise"),
        "pass-discount-offer": ("orders_pre", "orders_post", "assign", "redeem", "outside_new",
                                "outside_signup_new", "outside_signup_est"),
        "pass-trial-message": ("orders_pre", "orders_post", "assign", "type"),
        "pass-trial-reminder": ("orders_pre", "orders_post", "assign", "type"),
        "pass-trial-weak": ("orders_pre", "orders_post", "assign", "type"),
        "free-delivery-line": ("basket", "bunch", "topup", "return"),
    }
    names = list(shared)
    for scen, items in fields_.items():
        names += [f"scenario/{scen}/{item}" for item in items]
    return names
