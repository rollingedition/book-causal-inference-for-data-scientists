"""Standardised mean differences of the adjustment set before weighting, after the ATT weights and after the ATE weights.
The point the prose draws from it: weighting by the score removes the covariate gaps (every value is inside 0.1 after
weighting, against a basket gap of 0.42 before), and it does so for all 48 zones, not only the cities."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report
from lib.choice import fitted_pass_choice
from lib.propensity import ate_weights, att_weights, standardised_mean_difference

pc = fitted_pass_choice()
logs, t, score = pc.logs, pc.treated, pc.score
w_att = att_weights(score, t)              # the controls reweighted to look like the buyers
w_ate = ate_weights(score, t)              # stabilised: buyers and others both reweighted toward everyone

# the covariates by name: continuous, then the indicators (city and zone are read from the same columns)
covariates = {
    "pre-period orders": logs["pre_orders"].astype(float),
    "log basket": logs["log_basket"].astype(float),
    "new": logs["new"].astype(float),
    "office": logs["office"].astype(float),
    "city Harbour": (logs["city"] == 1).astype(float),
    "city Hill": (logs["city"] == 2).astype(float),
    "platform Android": (logs["platform"] == 1).astype(float),
    "platform web": (logs["platform"] == 2).astype(float),
}
report.show("standardised mean difference: before | after ATT weights | after ATE weights", "")
def row(x):
    """The three standardised differences for one covariate: before, after ATT weights, after ATE weights."""
    return (standardised_mean_difference(x, t), standardised_mean_difference(x, t, weights=w_att),
            standardised_mean_difference(x, t, weights=w_ate))

rows = {name: row(x) for name, x in covariates.items()}
for name in sorted(rows):                                  # sorted by name, so the table is stable
    report.show(f"  {name}", " | ".join(report.fixed(v, 3) for v in rows[name]))

# the 48 zone indicators, summarised by the largest absolute difference (48 rows would hide the point)
zones, zone_code = np.unique(logs["zone"], return_inverse=True)
zone_rows = [row((zone_code == k).astype(float)) for k in range(len(zones))]
zone_before, zone_att, zone_ate = ([abs(r[j]) for r in zone_rows] for j in range(3))
report.show("zones", report.count(len(zones)))
report.show("log basket, standardised difference before weighting", report.fixed(rows["log basket"][0], 3))
report.show("largest absolute difference over zone indicators, before weighting", report.fixed(max(zone_before), 3))
report.show("largest absolute difference over zone indicators, after ATT weights", report.fixed(max(zone_att), 3))
report.show("largest absolute difference over zone indicators, after ATE weights", report.fixed(max(zone_ate), 3))

# the 0.1 convention (Austin 2011, citing Normand et al. 2001): no agreed threshold, so the count is printed, not judged
after_att = [abs(r[1]) for r in rows.values()] + zone_att
report.show("covariates and zone indicators with an absolute difference under 0.1, after ATT weights",
            f"{sum(v < 0.1 for v in after_att)} of {len(after_att)}")
assert max(after_att) < 0.1, "after the ATT weights, balance should be inside 0.1"
