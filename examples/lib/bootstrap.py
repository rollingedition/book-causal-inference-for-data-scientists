"""Percentile bootstrap over users, the book's interval for a user-level estimate (plan section 9: B = 500, 95%).

The book's own code: each resample draws users with replacement from one named stream, and the interval is read off
the sorted resample estimates. Chapter 3 reuses it; the examples that call it pass their own stream, so no two
examples share draws.
"""
import numpy as np


def bootstrap_interval(estimate, n, rng, B=500, level=0.95):
    """Return (lo, hi): the percentile interval of `estimate(idx)` over B resamples of n users.

    `estimate` takes an array of user positions (with repeats) and returns a number. `rng` is a numpy Generator,
    normally `world.stream("analysis/{example_id}/bootstrap")`.
    """
    draws = np.empty(B)
    for b in range(B):
        # one resample: n positions drawn with replacement, so a user can appear twice or not at all
        draws[b] = estimate(rng.integers(0, n, size=n))
    tail = (1 - level) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return float(lo), float(hi)
