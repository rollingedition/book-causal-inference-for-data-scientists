"""One regression adjustment: orders after week 0 on the pass, with pre-period orders, city and platform as controls.
The coefficient on the pass is computed by hand in numpy (normal equations, HC1 standard errors), then checked
against statsmodels at the pin. The point the prose draws from it: adjusting for history moves the estimate past the
truth, because the set chosen here is a rough one (chapter 2 checks it against the graph)."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
import statsmodels.api as sm

from lib import report, world
from lib.estimates import adjusted_pass, pass_design
from lib.ols import hc1_ols

logs = world.scenario("delivery-pass").observed
X, names = pass_design(logs)          # intercept, pass, pre-period orders, city and platform dummies
y = logs["orders"].astype(float)
j = names.index("pass")

# by hand: the book's own code, normal equations and the HC1 sandwich
beta, se = hc1_ols(X, y)
coef, coef_se = beta[j], se[j]
lo, hi = coef - 1.96 * coef_se, coef + 1.96 * coef_se   # normal approximation

# the same fit from statsmodels with its own HC1 covariance; the two must agree
fit = sm.OLS(y, X).fit(cov_type="HC1")
assert np.allclose(beta, fit.params, rtol=0, atol=1e-8), "by-hand coefficients differ from statsmodels"
assert np.allclose(se, fit.bse, rtol=0, atol=1e-8), "by-hand HC1 errors differ from statsmodels"
assert report.fixed(coef, 3) == report.fixed(fit.params[j], 3)

# the helper the readout uses must give the same number
assert report.fixed(adjusted_pass(logs)[0], 3) == report.fixed(coef, 3)

report.show("adjusted for", "pre-period orders, city, platform")
report.show("not adjusted for", "new, office, log_basket, zone")
report.show("n", report.count(len(y)))
report.show("OLS pass coefficient, by hand (not the ATT or the ATE)",
            f"{report.fixed(coef, 3)} {report.interval(lo, hi, 3)}")
report.show("OLS pass coefficient, HC1 SE",
            f"{report.fixed(coef_se, 3)} (interval: normal approximation, 1.96 x SE)")
report.show("OLS pass coefficient, statsmodels HC1",
            f"{report.fixed(fit.params[j], 3)} (SE {report.fixed(fit.bse[j], 3)})")
report.show("pre-period orders coefficient", report.fixed(beta[names.index("pre_orders")], 3))

# the simulator's truths, printed beside the estimate, labelled with their estimands
report.show("true effect (simulator), ATT for buyers, orders per user",
            report.fixed(world.expected_difference("delivery-pass", "ATT"), 3))
report.show("true effect (simulator), ATE for all users, orders per user",
            report.fixed(world.expected_difference("delivery-pass", "ATE"), 3))
