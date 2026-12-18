"""Predict each user's orders with the pass and without it, then average the predicted differences: g-computation.
The point the prose draws from it: the same two fitted outcome models give an ATT (over buyers) and an ATE (over all
users), and they differ, because the effect varies across users. The interval refits both models in every bootstrap
draw, which is cheap for OLS; the cross-fitted examples never refit."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.choice import fitted_pass_choice
from lib.doubly_robust import g_computation_ate, g_computation_att, linear_arm_predictions

pc = fitted_pass_choice()
scenario, t, y, X = pc.scenario, pc.treated, pc.outcome, pc.X   # X: intercept, pre-period orders, basket, zones...
n = len(y)

# the two outcome models: an OLS on the buyers and an OLS on the others, each predicting for every user
mu1, mu0 = linear_arm_predictions(X, y, t)
att = g_computation_att(mu1, mu0, t)     # the mean predicted difference over the buyers
ate = g_computation_ate(mu1, mu0)        # the mean predicted difference over all users

report.show("buyers (n)", report.count(int(t.sum())))
report.show("users (n)", report.count(n))
report.show("ATT, g-computation, orders per user", report.fixed(att, 2))
report.show("ATE, g-computation, orders per user", report.fixed(ate, 2))
report.show("true effect (simulator), ATT over the buyers, orders per user", report.fixed(scenario.truth["ATT"], 3))
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(scenario.truth["ATE"], 3))

# the interval: a percentile bootstrap over users (B = 500). Each draw refits both OLS models on the resample, and both
# estimates come from the same draw; the stream is this example's own
rng = world.stream("analysis/g-computation/bootstrap")
draws = np.empty((500, 2))
for b in range(500):
    idx = rng.integers(0, n, size=n)     # n users, drawn with replacement
    m1, m0 = linear_arm_predictions(X[idx], y[idx], t[idx])
    draws[b] = g_computation_att(m1, m0, t[idx]), g_computation_ate(m1, m0)
(att_lo, ate_lo), (att_hi, ate_hi) = np.quantile(draws, [0.025, 0.975], axis=0)
report.show("ATT, g-computation, interval", f"{report.fixed(att, 2)} {report.interval(att_lo, att_hi, 2)}")
report.show("ATE, g-computation, interval", f"{report.fixed(ate, 2)} {report.interval(ate_lo, ate_hi, 2)}")
report.show("interval method", "95% percentile bootstrap over users, B = 500; both outcome models refitted in each draw")
report.show("difference of unrounded estimates, ATE minus ATT, orders per user", report.fixed(ate - att, 3))
