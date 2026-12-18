"""Two-stage least squares by hand, checked against linearmodels' IV2SLS, on the message trial (pass-trial-message): one
instrument with no controls, and with pre-period orders as a control. It asserts that the by-hand coefficients, standard
errors and first-stage F equal IV2SLS's and the Wald ratio's. It prints each 2SLS estimate with a normal-approximation
interval (1.96 times the homoskedastic standard error), the first-stage F, and the simulator's LATE and ATE truths."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import iv, report, world

NAME = "pass-trial-message"
logs = world.scenario(NAME).observed
y = logs["orders"].astype(float)
endog = logs["pass"].astype(float)              # the treatment: buying the pass
z = logs["messaged"].astype(float)              # the excluded instrument: the message
pre = logs["pre_orders"].astype(float)          # an included control (random assignment: precision only)
n = len(y)

fit = iv.message_trial_fits(y, endog, z, pre)   # asserts: by hand = Wald = IV2SLS, and the F = linearmodels' F

report.show("n", report.count(n))
report.show("2SLS, intercept only, LATE (compliers), orders per user, by hand = IV2SLS = Wald",
            iv.with_interval(fit["late0"], fit["se0"]))
report.show("2SLS, with pre-period orders as a control, LATE (compliers), orders per user, by hand = IV2SLS",
            iv.with_interval(fit["late1"], fit["se1"]))
report.show("interval method, both 2SLS lines", "normal approximation, 1.96 x SE, homoskedastic")
report.show("first-stage F, homoskedastic, 1 instrument (by hand = IV2SLS diagnostics)", report.fixed(fit["f"], 1))
report.show("first-stage F, linearmodels f.dist", fit["f_dist"])

# the simulator's truths, labelled, beside the estimates
report.show("true effect (simulator), LATE (compliers), orders per user, n = " + report.count(n),
            report.fixed(world.expected_difference(NAME, "LATE (compliers)"), 3))
report.show("true effect (simulator), ATE, all users, orders per user, n = " + report.count(n),
            report.fixed(world.expected_difference(NAME, "ATE"), 3))
