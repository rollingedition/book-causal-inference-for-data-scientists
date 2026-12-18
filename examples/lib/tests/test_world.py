"""Simulator tests for the user-level scenarios: determinism, stream names, truths, common random numbers, zones,
the clean and hidden worlds, and the rule that the simulator never draws from global random state."""
import os
import re
import subprocess
import sys

import lib  # noqa: F401
import numpy as np
import pytest

from lib import world

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.dirname(HERE)


def _run_child(hash_seed):
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    env["PYTHONPATH"] = os.path.dirname(LIB)
    out = subprocess.run([sys.executable, "-W", "error", os.path.join(HERE, "_child.py")], env=env,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_same_numbers_in_separate_processes_and_hash_seeds():
    """The same digest in fresh processes under PYTHONHASHSEED 0 and 1, and again under 0."""
    digests = {_run_child(0), _run_child(1), _run_child(0)}
    assert len(digests) == 1


def test_streams_are_unique_names():
    """No two stream names share a spawn key."""
    import hashlib
    names = world.stream_names()
    keys = [int.from_bytes(hashlib.sha256(n.encode()).digest()[:4], "big") for n in names]
    assert len(set(names)) == len(names)
    assert len(set(keys)) == len(keys)


def test_root_seed_is_the_book_seed():
    assert world.ROOT_SEED == 20261217


def test_zones_are_48_with_the_plan_counts_and_ids():
    z = world.zones()
    assert len(z) == 48
    assert [int(np.sum(z.city == c)) for c in range(3)] == [20, 16, 12]
    assert z.index("z-harbour-01") >= 0
    assert all(zid.startswith(f"z-{world.CITIES[c].lower()}-") for zid, c in zip(z.zone_id, z.city))
    assert np.isclose(z.size_share.sum(), 1.0)


def test_zone_sizes_meet_the_acceptance_check_at_20000_users():
    counts = np.bincount(world.make_users(20_000).zone, minlength=48)
    assert counts.min() >= 150
    assert counts.max() <= 4 * counts.min()


def test_hidden_world_differs_only_in_household_terms():
    """The clean and hidden worlds share every stream; only the household terms differ."""
    clean = world.scenario("delivery-pass")
    hidden = world.scenario("delivery-pass-hidden")
    for column in ("pre_orders", "log_basket", "new", "city", "platform", "office", "zone", "user_id"):
        assert np.array_equal(clean.observed[column], hidden.observed[column]), column
    ratio = hidden.planted["mu0"] / clean.planted["mu0"]
    expected = np.exp(world.HIDDEN_ORDER_LOG * hidden.planted["hh_extra"])
    assert np.allclose(ratio, expected, rtol=1e-12)


def test_history_is_identical_with_and_without_the_pass_and_household():
    """Pre-period orders depend on neither the pass nor the household terms."""
    clean = world.scenario("delivery-pass")
    hidden = world.scenario("delivery-pass-hidden")
    assert np.array_equal(clean.observed["pre_orders"], hidden.observed["pre_orders"])
    n = len(clean.observed["pre_orders"])
    users = world.make_users(n)
    pre = world._poisson_quantile(world._u("delivery-pass", "orders_pre", n), world.expected_orders(users, *world.PRE_WINDOW))
    assert np.array_equal(pre, clean.observed["pre_orders"])


def test_planted_truth_is_the_mean_of_per_user_differences():
    """expected_difference equals the mean over holders of each user's expected (pass minus no pass)."""
    w = world.scenario("delivery-pass")
    holds = w.observed["pass"]
    per_user = w.planted["mu1"] - w.planted["mu0"]
    assert world.expected_difference("delivery-pass", "ATT") == pytest.approx(per_user[holds].mean(), rel=1e-12)


def test_planted_relative_truth_is_within_the_plan_range():
    """The ATT is between 9% and 12% of the holders' no-pass mean (plan 2.3)."""
    assert 0.09 <= world.scenario("delivery-pass").truth["ATT relative"] <= 0.12


def test_office_accounts_have_no_effect():
    w = world.scenario("delivery-pass")
    assert np.all(w.planted["mu1"][w.observed["office"]] == w.planted["mu0"][w.observed["office"]])


def test_common_random_numbers_never_reduce_orders():
    """A higher expected rate gives at least as many orders for every user (same uniform, monotone quantile)."""
    w = world.scenario("delivery-pass")
    n = len(w.observed["pass"])
    users = world.make_users(n)
    u = world._u("delivery-pass", "orders_post", n)
    low = world._poisson_quantile(u, world.expected_orders(users, *world.POST_WINDOW))
    high = world._poisson_quantile(u, 1.05 * world.expected_orders(users, *world.POST_WINDOW))
    assert np.all(high >= low)
    assert np.all(w.planted["mu1"] >= w.planted["mu0"])


def test_poisson_quantile_matches_scipy():
    """The simulator's Poisson quantile is scipy's inverse cdf, except where the cdf hits u exactly."""
    from scipy import stats as sps
    rng = np.random.default_rng(3)
    u = rng.random(200_000)
    lam = rng.gamma(0.5, 0.1, 200_000) * 56
    ours = world._poisson_quantile(u, lam)
    theirs = np.maximum(sps.poisson.ppf(u, lam), 0)
    assert np.mean(ours == theirs) > 0.9999


def test_poisson_quantile_is_finite_fast_and_monotone_for_large_rates():
    """Second pass: rates past the recursion's underflow (about 745) give finite quantiles, monotone in the rate."""
    rng = np.random.default_rng(5)
    u = rng.random(100_000)
    lam = rng.uniform(150.0, 2000.0, 100_000)
    q = world._poisson_quantile(u, lam)
    assert q.dtype == np.int64 and np.all(np.abs(q - lam) < 8 * np.sqrt(lam))
    grid = np.linspace(100.0, 2000.0, 400)
    assert np.all(np.diff(world._poisson_quantile(np.full(400, 0.37), grid)) >= 0)


def test_expected_orders_past_day_399_matches_a_brute_force_season_sum():
    """Second pass: windows past day 399 are supported (the table runs to day 1999); each sum is checked by brute force."""
    from lib.world import SEASON
    for signup in (0, 3, 60):
        for first, last in ((395, 420), (7 * 77, 7 * 77 + 6), (1500, 1510)):
            days = np.arange(first, last + 1)
            live = days[days >= 7 * signup]
            brute = SEASON[live % 7].sum()
            assert np.isclose(world.active_season(first, last, np.array([signup]))[0], brute, rtol=1e-12)
    with pytest.raises(ValueError, match="season table covers"):
        world.active_season(0, 2000, np.array([0]))


def test_truth_is_an_expectation_not_a_realised_value():
    """The offer's truth uses the planted take-up and effect, never the realised redemptions."""
    w = world.scenario("pass-discount-offer")
    expected = (w.planted["take_p"] * w.planted["lam"] * w.planted["tau"])[w.planted["is_test"]]
    assert w.truth["ITT offered (orders)"] == pytest.approx(
        expected[w.observed["offered"][w.planted["is_test"]]].mean(), rel=1e-12)


def test_offer_exclusion_and_one_sided_noncompliance():
    w = world.scenario("pass-discount-offer")
    red, off, test = w.observed["redeemed"], w.observed["offered"], w.observed["group"] == "test"
    assert not np.any(red & ~off)
    assert not np.any(red & ~test)


def test_trial_compliance_shares_are_inside_the_plan_ranges():
    w = world.scenario("pass-trial-message")
    assert 0.25 <= w.planted["complier"].mean() <= 0.30
    assert 0.10 <= w.planted["always_taker"].mean() <= 0.20
    assert 0.50 <= w.planted["never_taker"].mean() <= 0.60


def test_never_takers_never_buy_and_compliers_buy_only_if_messaged():
    w = world.scenario("pass-trial-message")
    buys, msg = w.observed["pass"], w.observed["messaged"]
    assert not np.any(buys[w.planted["never_taker"]])
    assert not np.any(buys[w.planted["complier"] & ~msg])
    assert np.all(buys[w.planted["complier"] & msg])


def test_free_line_truth_is_the_planted_effect():
    assert world.expected_difference("free-delivery-line", "effect at the line") == pytest.approx(0.06)


@pytest.mark.parametrize("name", world.SCENARIOS)
def test_each_scenario_builds(name):
    """Each scenario builds at its planned size (speed is checked by the examples' time limit, not here)."""
    world.scenario.cache_clear()
    w = world.scenario(name)
    assert w.n >= world.SCENARIO_SIZES[name]  # the offer adds its outside users beside the test


def test_no_hash_builtin_or_global_random_in_simulator_code():
    """The simulator never uses hash(), numpy's global random functions or the random module."""
    banned = re.compile(r"(?<![\w.])hash\(|numpy\.random\.(?!Generator|PCG64|SeedSequence)|np\.random\.(?!Generator|PCG64|SeedSequence)|^import random|^from random ")
    with open(os.path.join(LIB, "world.py"), encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            code = line.split("#")[0]
            assert not banned.search(code), f"world.py:{number}: {line.strip()}"


def test_no_analysis_module_reads_the_truth_functions():
    """Only world.py may name the truth functions or the planted tables. Analysis modules in lib/ never do."""
    banned = re.compile(r"\b(expected_means|expected_difference|cate_truth|global_worlds|\.planted|\.truth)\b")
    for name in sorted(os.listdir(LIB)):
        if not name.endswith(".py") or name == "world.py":
            continue
        with open(os.path.join(LIB, name), encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                assert not banned.search(line.split("#")[0]), f"{name}:{number}: {line.strip()}"
