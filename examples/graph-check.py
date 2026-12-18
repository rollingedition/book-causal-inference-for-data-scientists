"""Each independence a graph implies is tested on the logs, and the verdict uses Holm's step-down rule at 5% within
each block. The corrected graph's implications all pass; the earlier, simpler graph implies five the logs reject."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report, world
from lib.graphs import Graph, holm_rejections, implied_tests, plan_graph

# the pre-treatment covariates and the pass; the earlier graph's check adds the outcome
NODES = ("city", "log_basket", "new", "office", "platform", "pass", "pre_orders", "zone")
CATEGORICAL = {"city", "platform", "zone"}
ALPHA = 0.05

# a simpler graph someone could plausibly draw: no arrows from city, platform or zone to orders, no latent order rate,
# and an arrow from pre_orders to orders in its place
OLD = Graph([("pre_orders", "pass"), ("log_basket", "pass"), ("new", "pass"), ("platform", "pass"),
             ("city", "pass"), ("zone", "pass"), ("office", "pass"), ("pre_orders", "orders"), ("new", "orders"),
             ("pass", "orders"), ("pass", "fee"), ("fee", "orders"), ("pass", "rating"), ("orders", "rating")])

logs = world.scenario("delivery-pass").observed


def show(label, tests):
    """Print each test's p-value under its label."""
    for a, b, Z, p in tests:
        given = ", ".join(Z) if Z else "nothing"
        report.show(f"{label}, {a} and {b} independent given {given}", report.p_value(p))


# 1. the corrected graph: its implications among the tested nodes should all pass under the rule
corrected = plan_graph("delivery-pass")
tests, left_out = implied_tests(logs, corrected, NODES, CATEGORICAL)
show("corrected graph", tests)
threshold = ALPHA / len(tests)              # Holm's first step: the smallest p-value must beat alpha / m
report.show("corrected graph, independences tested", report.count(len(tests)))
report.show("corrected graph, pairs not tested because both nodes are categorical (city, platform, zone)",
            report.count(left_out))
report.show("corrected graph, Holm threshold for the smallest p-value (5% over the tests)", report.fixed(threshold, 4))
report.show("corrected graph, rejections under Holm at 5%",
            report.count(holm_rejections([t[3] for t in tests], ALPHA)))

# 2. the earlier graph: its implications the corrected graph does not make, tested on the same logs
old_tests, _ = implied_tests(logs, OLD, NODES + ("orders",), CATEGORICAL, skip_if=corrected)
show("old graph", old_tests)
report.show("old graph, independences the corrected graph does not imply, tested", report.count(len(old_tests)))
report.show("old graph, rejections under Holm at 5%",
            report.count(holm_rejections([t[3] for t in old_tests], ALPHA)))
