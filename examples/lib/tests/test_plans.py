"""The committed plan and truth files of the delivery-pass experiment load, and the plan has no truth in it."""
import lib  # noqa: F401
from lib import plans


def test_plan_loads_and_names_its_experiment():
    plan = plans.load_plan("delivery-pass")
    assert plan["name"] == "delivery-pass"
    assert "truth" not in plan  # analysis reads the plan; truths live in truth.toml


def test_truth_file_loads_with_the_att():
    truth = plans.load_truth("delivery-pass")
    assert round(truth["truth"]["att"]["expected_value"], 3) == 0.245
