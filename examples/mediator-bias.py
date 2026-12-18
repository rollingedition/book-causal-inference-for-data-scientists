"""The planted fee is a mediator: the pass removes the fee for its holders, and the fee moves the orders. Holding the
fee fixed gives a controlled direct effect at zero fee, which extrapolates to the one fee level no holder pays; the
printed truth for the direct part of the ATT shows whether its interval holds that part."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.bootstrap import bootstrap_interval
from lib.graphs import adjustment_design, resampled_coefficient
from lib.ols import hc1_ols

# chapter 2's minimal set; the total effect leaves the fee out, the direct estimate holds it fixed
MINIMAL = ("city", "log_basket", "new", "office", "platform", "pre_orders", "zone")

logs = world.scenario("delivery-pass").observed
y = logs["orders"].astype(float)
n = len(y)
X_total, names = adjustment_design(logs, MINIMAL)
assert names[1] == "pass"
# the fee is zero for every holder, so with the fee held fixed the pass coefficient reads only the non-holders' fee
# slope, extrapolated down to zero: the only non-holders who pay no fee are office accounts, so the interval is wide
X_direct = np.column_stack([X_total, logs["fee_per_order"].astype(float)])

no_fee = (logs["pass"] == 0) & (logs["fee_per_order"] == 0)
assert (logs["office"][no_fee] == 1).all()  # every non-holder with no fee is an office account


def interval(design, purpose):
    """A 95% percentile bootstrap over users (B = 500), drawn from the example's own named stream."""
    return bootstrap_interval(lambda idx: resampled_coefficient(design, y, idx),
                              n, world.stream(f"analysis/mediator-bias/{purpose}"), B=500)


total = hc1_ols(X_total, y)[0][1]
lo_t, hi_t = interval(X_total, "bootstrap-total")
direct = hc1_ols(X_direct, y)[0][1]
lo_d, hi_d = interval(X_direct, "bootstrap-direct")

att = world.expected_difference("delivery-pass", "ATT")
truth = world.scenario("delivery-pass").truth
direct_part = att * truth["direct share of ATT"]   # the direct part of the ATT, in orders per user
assert lo_d <= direct_part <= hi_d         # the direct interval holds the direct part (the example's claim)

report.show("n", report.count(n))
report.show("total, regression's pass coefficient, fee not adjusted for (orders per user)",
            f"{report.fixed(total, 3)} {report.interval(lo_t, hi_t, 3)}")
report.show("direct, regression's pass coefficient, fee adjusted for (orders per user)",
            f"{report.fixed(direct, 3)} {report.interval(lo_d, hi_d, 3)}")
report.show("shift from adjusting for the fee (orders per user)", report.fixed(direct - total, 3))
report.show("non-holders who pay no fee", report.count(int(no_fee.sum())))
report.show("method", "percentile bootstrap over users, B = 500, 95%; each line is a regression, not the ATT or the ATE")
report.show("true effect (simulator), ATT for buyers, orders per user", report.fixed(att, 3))
report.show("true fee channel share of the ATT (simulator)", report.fixed(truth["fee share of ATT"], 3))
report.show("true direct share of the ATT (simulator)", report.fixed(truth["direct share of ATT"], 3))
report.show("true direct part of the ATT (simulator), orders per user", report.fixed(direct_part, 3))
