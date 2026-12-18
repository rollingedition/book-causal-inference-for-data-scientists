"""The message trial with a weaker message (pass-trial-weak), in which only 1 in 100 users complies. It prints the
first-stage difference in buying and its homoskedastic F by hand, linearmodels' default first-stage statistic beside
it, the intention-to-treat difference (averaged over all users in the test), the Wald and two-stage estimate with a
percentile bootstrap interval over users, the OLS estimate with an HC1 interval, and the simulator's LATE and ATE truths.
It asserts that the first-stage F is below 10."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
from linearmodels.iv import IV2SLS

from lib import iv, report, world
from lib.ols import hc1_ols

NAME = "pass-trial-weak"
w = world.scenario(NAME)
logs = w.observed
y = logs["orders"].astype(float)
endog = logs["pass"].astype(float)
z = logs["messaged"].astype(float)
n = len(y)
one = np.ones(n)
rng = world.stream("analysis/weak-message/bootstrap")   # one named stream for every interval on this page

# the Wald ratio (= 2SLS with one instrument) with its bootstrap interval, and the first stage with its F (by hand)
(late, lo, hi), (itt, _, _), (take_up, _, _) = iv.wald_bootstrap(y, z, endog, rng, B=500)
f_stat, q = iv.first_stage_f(endog, z[:, None], one[:, None])
assert f_stat < 10, "this scenario should sit below the rule-of-thumb first-stage F of 10"

# linearmodels, with its default robust covariance: the first-stage statistic is a chi-squared, not an F
robust = IV2SLS(y[:, None], one[:, None], endog[:, None], z[:, None]).fit()
robust_stat = robust.first_stage.diagnostics["f.stat"].iloc[0]
robust_dist = robust.first_stage.diagnostics["f.dist"].iloc[0]

# the two-stage estimate, by hand (one instrument, no controls): it must equal the Wald ratio (rounding ~1e-9)
beta, se = iv.two_sls(y, endog, z[:, None], one[:, None])
assert np.isclose(beta[1], late, rtol=1e-8, atol=0), "2SLS with one instrument should equal the Wald ratio"

# the regression of orders on buying, HC1: steady, and aimed at the wrong number
X = np.column_stack([one, endog])
b_ols, se_ols = hc1_ols(X, y)
ols_lo, ols_hi = b_ols[1] - 1.96 * se_ols[1], b_ols[1] + 1.96 * se_ols[1]

report.show("n", report.count(n))
report.show("first stage, share buying (messaged minus not)", report.percent(take_up))
report.show("first-stage F, homoskedastic, 1 instrument (by hand)", report.fixed(f_stat, 1))
report.show("first-stage statistic, linearmodels default covariance (" + robust_dist + ", not an F)",
            report.fixed(robust_stat, 1))
report.show("ITT, orders per user (messaged minus not)", report.fixed(itt, 2))
report.show("2SLS, LATE (compliers), orders per user, by hand", f"{report.fixed(late, 3)} {report.interval(lo, hi, 3)}")
report.show("interval method, 2SLS line", "percentile bootstrap over users, B = 500")
report.show("OLS of orders on buying, HC1 (not the LATE or the ATE)",
            f"{report.fixed(b_ols[1], 3)} {report.interval(ols_lo, ols_hi, 3)}")
report.show("true effect (simulator), LATE (compliers), orders per user, n = " + report.count(n),
            report.fixed(world.expected_difference(NAME, "LATE (compliers)"), 3))
report.show("true effect (simulator), ATE, all users, orders per user, n = " + report.count(n),
            report.fixed(world.expected_difference(NAME, "ATE"), 3))
