"""Tests for lib/panels.py: shapes, determinism, common random numbers, the weekly series, and the truths."""
import hashlib
import os
import subprocess
import sys

import lib  # noqa: F401
import numpy as np
import pytest

from lib import panels as P
from lib import world

EXAMPLES = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.parametrize("name", P.PANEL_WEEKS)
def test_shapes_and_treatment_counts(name):
    p = P.panel(name)
    T = P.PANEL_WEEKS[name]
    assert p["y"].shape == p["y0"].shape == p["y1"].shape == (48, T)
    assert p["treated"].shape == (48, T)
    assert len(p["zone_id"]) == 48
    if name == "dark-store-pilot":
        assert int(p["treated"].sum()) == T - P.PILOT_OPEN
        assert p["zone_id"][P._pilot_row()] == P.PILOT_ZONE
    else:
        assert np.bincount(p["wave"]).tolist() == [12, 12, 12, 12]
        assert int(p["treated"].sum()) == 12 * (T - 52) + 12 * (T - 60) + 12 * (T - 68)


def test_rollout_waves_and_never_zones_match_the_design():
    """Second pass: 36 treated in three waves of 12; 12 never open (all Harbour)."""
    open_wk, wave, _ = P.design("dark-store-rollout")
    treated = open_wk >= 0
    assert treated.sum() == 36
    assert set(open_wk[treated]) == set(P.ROLLOUT_WAVE_WEEKS)
    assert np.bincount(wave[treated]).tolist() == [0, 12, 12, 12]
    from lib import world as w
    city = w.zones().city
    assert (city[treated] == 2).sum() == 12 and (city[treated] == 0).sum() == 20
    assert (city[treated] == 1).sum() == P.TREATED_HARBOUR
    assert (city[~treated] == 1).sum() == 16 - P.TREATED_HARBOUR and (~treated).sum() == 12


def test_pilot_zone_noise_is_about_one_percent_of_its_level():
    """Second pass: the zone's own Poisson noise is 1 to 1.5% of its level, so the 2% pre-period target is reachable."""
    p = P.panel("dark-store-pilot")
    level = p["mu0"][P._pilot_row(), :40].mean()
    assert 0.010 <= 1 / np.sqrt(level) <= 0.015


def test_untreated_outcomes_identical_with_and_without_the_store_before_opening():
    for name in P.PANEL_WEEKS:
        p = P.panel(name)
        before = np.arange(P.PANEL_WEEKS[name])[None, :] < np.where(
            p["open_week"] >= 0, p["open_week"], P.PANEL_WEEKS[name])[:, None]
        if name == "dark-store-pilot":
            before = np.arange(52)[None, :] < 40
            before = np.broadcast_to(before, p["y0"].shape)
        assert np.array_equal(p["y0"][before], p["y1"][before]), name


def test_common_random_numbers_never_reduce_orders():
    for name in P.PANEL_WEEKS:
        p = P.panel(name)
        assert (p["y1"] >= p["y0"]).all(), name


def test_weekly_series_is_computed_week_by_week_from_the_world():
    """Second pass: every one of the 78 weeks is asked of world.expected_orders (no reused week), scaled by the
    panel's user scale. The series is flat, because SEASON sums to 7 over each full week and users are active."""
    pop = world.population()
    series = P.expected_zone_weeks()
    assert series.shape == (48, P.N_WEEKS)
    for t in range(P.N_WEEKS):
        week = np.bincount(pop.zone, weights=world.expected_orders(pop, 7 * t, 7 * t + 6), minlength=48)
        assert np.allclose(series[:, t], week * P.PANEL_USER_SCALE, rtol=1e-12), t


def test_world_season_table_covers_the_panel_weeks():
    """The season table reaches day 545 (the last panel week), and asking past it is a clear error."""
    pop = world.population()
    world.expected_orders(pop, 7 * 77, 7 * 77 + 6)
    with pytest.raises(ValueError, match="season table covers"):
        world.expected_orders(pop, 7 * 300, 7 * 300 + 6)


def test_truths_are_expectations_of_the_planted_effect():
    p = P.panel("dark-store-rollout")
    diff = p["mu1"] - p["mu0"]
    assert np.isclose(p["truth"]["att_overall"], diff[p["treated"]].mean())
    p = P.panel("dark-store-pilot")
    assert np.isclose(p["truth"]["att_pilot_post_rel"], p["tau"][P._pilot_row(), 40:52].mean())


def test_pilot_spillover_sits_on_other_harbour_zones_only():
    p = P.panel("dark-store-pilot")
    city = world.zones().city
    others = (city == 1) & (np.arange(48) != P._pilot_row())
    assert np.allclose(p["tau"][others, 40:], P.SPILL_EFFECT)
    assert np.allclose(p["tau"][(city != 1), :], 0.0)


def _digest_in_subprocess(hash_seed):
    code = ("import sys; sys.path.insert(0, %r); import lib, hashlib; from lib import panels as P;"
            "h=hashlib.sha256();"
            "[h.update(P.panel(n)['y'].tobytes()) for n in P.PANEL_WEEKS];"
            "print(h.hexdigest())") % EXAMPLES
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_same_panels_twice_and_under_two_hash_seeds():
    first = _digest_in_subprocess(0)
    assert first == _digest_in_subprocess(0)
    assert first == _digest_in_subprocess(1)
    h = hashlib.sha256()
    for n in P.PANEL_WEEKS:
        h.update(P.panel(n)["y"].tobytes())
    assert h.hexdigest() == first


def test_chosen_wave_carries_only_the_damped_trend_and_the_same_ramp():
    """Third pass: wave 1 of the chosen design carries CHOSEN_TREND from week 30 and nothing else differs from the
    clean rollout's effect ramp; waves 2 and 3 carry no trend."""
    name = "dark-store-rollout-chosen"
    open_wk, wave, trend = P.design(name)
    T = P.PANEL_WEEKS[name]
    t = np.arange(T)
    expected = (1.0 + P.CHOSEN_TREND) ** np.maximum(0, t - P.CHOSEN_TREND_WEEK)
    assert np.allclose(trend[wave == 1], expected[None, :])
    assert np.all(trend[wave != 1] == 1.0)
    p = P.panel(name)
    k = t[None, :] - p["open_week"][:, None]
    treated = p["treated"]
    ramp = P.EFFECT_MAX * (1.0 - np.exp(-(k + 1) / P.EFFECT_TIME_WEEKS))
    assert np.allclose(p["tau"][treated], ramp[treated])
