"""The percentile bootstrap: a constant statistic has a zero-width interval, and draws come only from the stream."""
import lib  # noqa: F401
import numpy as np

from lib import world
from lib.bootstrap import bootstrap_interval


def test_constant_statistic_has_zero_width():
    lo, hi = bootstrap_interval(lambda idx: 1.5, 100, np.random.default_rng(0), B=50)
    assert lo == hi == 1.5


def test_same_stream_gives_same_interval():
    y = np.arange(200, dtype=float)
    stat = lambda idx: y[idx].mean()
    a = bootstrap_interval(stat, 200, world.stream("analysis/test-bootstrap/bootstrap"), B=100)
    b = bootstrap_interval(stat, 200, world.stream("analysis/test-bootstrap/bootstrap"), B=100)
    assert a == b
    assert a[0] < y.mean() < a[1]
