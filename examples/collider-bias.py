"""The planted rating is a collider: the pass and the orders both cause it. Adding it to the adjustment set moves the
regression's pass coefficient away from the truths, beside which the two estimates are printed. The point the prose
rests on is the second estimate's distance from the first."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.bootstrap import bootstrap_interval
from lib.graphs import adjustment_design, resampled_coefficient
from lib.ols import hc1_ols

# the book's minimal adjustment set (chapter 2's backdoor section), then the same set with the rating added
MINIMAL = ("city", "log_basket", "new", "office", "platform", "pre_orders", "zone")

logs = world.scenario("delivery-pass").observed
y = logs["orders"].astype(float)
n = len(y)
X, names = adjustment_design(logs, MINIMAL)
assert names[1] == "pass"                       # the pass coefficient is column 1, after the intercept
X_rating = np.column_stack([X, logs["rating"].astype(float)])


def pass_coefficient(design):
    """The regression's pass coefficient, on the whole sample (the point estimate)."""
    beta, _ = hc1_ols(design, y)
    return beta[1]


def interval(design, purpose):
    """A 95% percentile bootstrap over users (B = 500), drawn from the example's own named stream."""
    return bootstrap_interval(lambda idx: resampled_coefficient(design, y, idx),
                              n, world.stream(f"analysis/collider-bias/{purpose}"), B=500)


est_minimal = pass_coefficient(X)
lo_m, hi_m = interval(X, "bootstrap-minimal")
est_rating = pass_coefficient(X_rating)
lo_r, hi_r = interval(X_rating, "bootstrap-with-rating")

report.show("n", report.count(n))
report.show("adjusted for", "the seven pre-treatment covariates in chapter 2's minimal set")
report.show("regression's pass coefficient, minimal set (orders per user)",
            f"{report.fixed(est_minimal, 3)} {report.interval(lo_m, hi_m, 3)}")
report.show("regression's pass coefficient, minimal set plus rating (collider, orders per user)",
            f"{report.fixed(est_rating, 3)} {report.interval(lo_r, hi_r, 3)}")
report.show("shift from adding the rating (orders per user)", report.fixed(est_rating - est_minimal, 3))
report.show("method", "percentile bootstrap over users, B = 500, 95%; each line is a regression, not the ATT or the ATE")
report.show("true effect (simulator), ATT for buyers, orders per user",
            report.fixed(world.expected_difference("delivery-pass", "ATT"), 3))
report.show("true effect (simulator), ATE for all users, orders per user",
            report.fixed(world.expected_difference("delivery-pass", "ATE"), 3))
