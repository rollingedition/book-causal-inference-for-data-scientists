"""The 2 by 2 DiD for the first wave of dark stores: its zones before and after against the never-treated zones, over
weeks 40 to 51 (before) and 52 to 59 (after). It prints the simulator's ATT for wave-1 zone-weeks in the same weeks
beside the estimate. The point the prose draws from it: the difference of changes lands near that truth, and it rests
on the control zones changing the way the treated zones would have without the store."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import did, report
from lib import panels as P

panel = P.panel("dark-store-rollout")
y = panel["y"]
wave = panel["wave"]

treated_zones = np.flatnonzero(wave == 1)    # the 12 zones that open in wave 1, at week 52
never_zones = np.flatnonzero(wave == 0)      # the 12 Harbour zones that never open
pre = np.arange(40, 52)                      # weeks 40 to 51, before the first opening
post = np.arange(52, 60)                     # weeks 52 to 59, the first eight weeks after it

att = did.two_by_two(y, treated_zones, never_zones, pre, post)
cells = did.cell_means(y, treated_zones, never_zones, pre, post)

# the truth in the same cells: expected orders with the store minus without it, over wave-1 zone-weeks in weeks 52 to 59
mu_gap = panel["mu1"] - panel["mu0"]
true_att = float(mu_gap[np.ix_(treated_zones, post)].mean())

report.show("zones treated in wave 1 (n)", report.count(len(treated_zones)))
report.show("never-treated zones (n)", report.count(len(never_zones)))
report.show("treated, before, orders per zone-week", report.fixed(cells["treated_pre"], 1))
report.show("treated, after, orders per zone-week", report.fixed(cells["treated_post"], 1))
report.show("control, before, orders per zone-week", report.fixed(cells["control_pre"], 1))
report.show("control, after, orders per zone-week", report.fixed(cells["control_post"], 1))
report.show("treated change, after less before, orders per zone-week",
            report.fixed(cells["treated_post"] - cells["treated_pre"], 1))
report.show("control change, after less before, orders per zone-week",
            report.fixed(cells["control_post"] - cells["control_pre"], 1))
report.show("2 by 2 DiD, ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week", report.fixed(att, 2))
report.show("true effect (simulator), ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week",
            report.fixed(true_att, 3))
report.show("DiD minus the true ATT, relative to the true ATT", report.percent(att / true_att - 1))
