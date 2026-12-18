"""Number formats for outputs and prose: counts with commas, fixed decimals, intervals, percentages, p-values."""
import lib  # noqa: F401
from lib import report


def test_count_uses_commas():
    assert report.count(20000) == "20,000"
    assert report.count(999) == "999"


def test_interval_takes_the_estimates_decimals():
    assert report.interval(0.6, 0.8, 2) == "[0.60, 0.80]"
    assert report.interval(-0.0514, 0.2031, 3) == "[-0.051, 0.203]"


def test_percent_has_one_decimal():
    assert report.percent(0.2734) == "27.3%"


def test_p_value_is_three_decimals_or_below_threshold():
    assert report.p_value(0.042) == "p = 0.042"
    assert report.p_value(0.0004) == "p < 0.001"
