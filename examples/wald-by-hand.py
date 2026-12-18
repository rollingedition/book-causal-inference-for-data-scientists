"""The Wald estimate by hand on the message trial (pass-trial-message): the intention-to-treat difference in orders,
averaged over all users in the test (messaged minus not), divided by the first-stage difference in buying (messaged
minus not). Each interval is a percentile bootstrap over users. It also prints the regression of orders on buying with
an HC1 interval, and the simulator's LATE (compliers) and ATE truths, labelled as such. It asserts that the Wald
interval covers the LATE truth and that the regression's interval misses it."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import iv, report, world
from lib.ols import hc1_ols

NAME = "pass-trial-message"
logs = world.scenario(NAME).observed
y = logs["orders"].astype(float)            # outcome: orders in the post-window
bought = logs["pass"].astype(float)         # take-up: the pass was bought
messaged = logs["messaged"].astype(float)   # the instrument: the message was sent, at random
n = len(y)
rng = world.stream("analysis/wald-by-hand/bootstrap")   # one named stream for every interval on this page

(late, lo_w, hi_w), (itt, lo_i, hi_i), (gap, lo_g, hi_g) = iv.wald_bootstrap(y, messaged, bought, rng, B=500)

# the regression of orders on buying, HC1: the naive comparison the household spoils
X = np.column_stack([np.ones(n), bought])
beta, se = hc1_ols(X, y)
ols_lo, ols_hi = beta[1] - 1.96 * se[1], beta[1] + 1.96 * se[1]   # normal approximation, 1.96 x SE

report.show("n", report.count(n))
report.show("ITT, orders per user (messaged minus not)", f"{report.fixed(itt, 2)} {report.interval(lo_i, hi_i, 2)}")
report.show("first stage, share buying (messaged minus not)",
            f"{report.percent(gap)} {report.interval(100 * lo_g, 100 * hi_g, 1)} percentage points")
report.show("Wald estimate, LATE (compliers), orders per user",
            f"{report.fixed(late, 3)} {report.interval(lo_w, hi_w, 3)}")
report.show("OLS of orders on buying, HC1 (not the LATE or the ATE)",
            f"{report.fixed(beta[1], 3)} {report.interval(ols_lo, ols_hi, 3)}")

# the simulator's truths, printed beside the estimates, labelled with their estimands
late_truth = world.expected_difference(NAME, "LATE (compliers)")
report.show("true effect (simulator), LATE (compliers), orders per user, n = " + report.count(n),
            report.fixed(late_truth, 3))
report.show("true effect (simulator), ATE, all users, orders per user, n = " + report.count(n),
            report.fixed(world.expected_difference(NAME, "ATE"), 3))

# the claims the prose relies on: the Wald interval covers the LATE truth, the OLS interval does not
assert lo_w <= late_truth <= hi_w, "the Wald interval should cover the LATE truth"
assert not (ols_lo <= late_truth <= ols_hi), "the OLS interval should miss the LATE truth"
