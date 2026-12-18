"""Load the delivery-pass logs and describe who bought the pass. It prints the sizes of the two groups and the orders
per user before and after week 0 for each group. The point the prose draws from it: buyers already ordered more
before the pass existed, so the groups differ before any treatment."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world

logs = world.scenario("delivery-pass").observed  # the columns an analysis may read; no planted values

bought = logs["pass"]                     # True if the user bought the monthly pass at week 0
before = logs["pre_orders"].astype(float) # orders in weeks -8 to -1 (56 days)
after = logs["orders"].astype(float)      # orders in weeks 0 to 7 (56 days)

report.show("users", report.count(len(bought)))
report.show("buyers (bought the pass at week 0)", report.count(bought.sum()))
report.show("buy rate", report.percent(bought.mean()))

# two rows, in a fixed order: buyers first, then others
for label, mask in (("buyers", bought), ("others", ~bought)):
    report.show(f"{label}, n", report.count(mask.sum()))
    report.show(f"{label}, orders per user before (weeks -8 to -1)", report.fixed(before[mask].mean(), 2))
    report.show(f"{label}, orders per user after (weeks 0 to 7)", report.fixed(after[mask].mean(), 2))

# the logs hold every user of the scenario exactly once: a check, not a finding
assert np.unique(logs["user_id"]).size == len(bought)
