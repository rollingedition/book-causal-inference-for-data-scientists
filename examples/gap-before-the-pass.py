"""The same buyers-minus-others difference, on the eight weeks before week 0, when the pass had not started. Orders
before week 0 cannot be an effect of the pass, so this gap is selection: it is the confounding the naive difference
carries. The true effect before week 0 is zero by construction: the simulator plants the pass's effect only on
orders from week 0. The point the prose draws from it: buyers already ordered more before the pass."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.bootstrap import bootstrap_interval

logs = world.scenario("delivery-pass").observed
bought = logs["pass"]
before = logs["pre_orders"].astype(float)  # orders in weeks -8 to -1, before the pass existed

n = len(bought)


def gap(idx):
    """Buyers minus others on pre-period orders, among the users at positions idx."""
    y, b = before[idx], bought[idx]
    return y[b].mean() - y[~b].mean()


estimate = gap(np.arange(n))
lo, hi = bootstrap_interval(gap, n, world.stream("analysis/gap-before-the-pass/bootstrap"), B=500)

report.show("pre-period gap, buyers minus others, orders per user, weeks -8 to -1",
            f"{report.fixed(estimate, 2)} {report.interval(lo, hi, 2)}")
report.show("interval", "95% percentile bootstrap over users, B = 500")
report.show("n, buyers and others", f"{report.count(bought.sum())} and {report.count(n - bought.sum())}")
# no pass before week 0, so the simulator's effect there is zero: the gap is all selection
report.show("true effect before week 0 (simulator), orders per user", report.fixed(0.0, 3))
assert estimate > 0, "buyers should already order more before week 0 in this world"
