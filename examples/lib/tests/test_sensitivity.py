"""Unit checks for lib/sensitivity.py: the seed the refuters take, the bias share, and the readout helpers' shapes.
No timing here."""
import numpy as np
import pytest

from lib.sensitivity import REFUTER_SEED_KEYWORD, bias_share, refuter_options


def test_refuter_options_put_a_generator_for_the_seed_in_random_state():
    options = refuter_options(3, num_simulations=5)
    assert REFUTER_SEED_KEYWORD == "random_state"
    assert set(options) == {"random_state", "num_simulations"}
    assert options["num_simulations"] == 5
    assert isinstance(options["random_state"], np.random.RandomState)
    # the same seed replays the same draws, from a generator of its own
    assert options["random_state"].randint(10**6) == np.random.RandomState(3).randint(10**6)


def test_refuter_options_give_each_call_its_own_generator():
    first = refuter_options(0)["random_state"]
    second = refuter_options(0)["random_state"]
    assert first is not second
    assert first.randint(10**6) == second.randint(10**6)   # the same start, so the same first draw


def test_refuter_options_refuse_random_seed():
    with pytest.raises(KeyError):
        refuter_options(0, random_seed=0)


def test_bias_share_is_the_share_of_the_estimate_that_is_bias():
    assert bias_share(0.5, 0.25) == pytest.approx(0.5)   # half of 0.5 is bias when the truth is 0.25
    assert bias_share(0.2, 0.25) == pytest.approx(-0.25)  # an estimate below the truth gives a negative share
