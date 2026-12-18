"""Five meta-learners by hand on the delivery pass: each learner's effect for every user, set against the simulator's true
effect for that user. The point the prose draws from it rests on the per-user error (RMSE) lines: a learner can match the
average and still miss the users one by one. The band lines print the true effect by pre-period orders, the variation the
learners are trying to find, beside the share of users and the buy rate in each band: the effect varies a great deal
while buying barely follows it."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import metalearners as ml, report, world
from lib.choice import fitted_pass_choice
from lib.doubly_robust import book_folds, ml_design

pc = fitted_pass_choice()
ids, true_effect = world.cate_truth("delivery-pass")
assert np.array_equal(ids, pc.logs["user_id"])     # the truth is read user by user, in the logs' order
X = ml_design(pc.logs)                             # the covariates the learners read
t = pc.treated.astype(bool)
y = pc.outcome
estimates = ml.five_learners(X, y, t, book_folds(len(y)))   # the book's shared folds, so these numbers move with chapter 4's

report.show("users (n)", report.count(len(y)))
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(pc.scenario.truth["ATE"], 3))
report.show("true effect (simulator), ATT over the buyers, orders per user", report.fixed(pc.scenario.truth["ATT"], 3))
report.show("true effect (simulator), mean of each user's own effect, orders per user", report.fixed(true_effect.mean(), 3))

pre = pc.logs["pre_orders"].astype(float)          # the pre-period orders: the band a user falls in
for band, rows in ml.pre_period_bands(pre):
    report.show(f"pre-period orders {band}, share of users", report.percent(rows.mean()))
    report.show(f"pre-period orders {band}, buy rate (share who bought the pass)",
                report.percent(t[rows].mean()))
    report.show(f"true effect (simulator), pre-period orders {band}, orders per user",
                report.fixed(true_effect[rows].mean(), 3))

for name, tau in estimates.items():
    rmse, corr = ml.error_and_correlation(tau, true_effect)   # error per user, averaged over users
    report.show(f"{name}, mean estimated effect, orders per user", report.fixed(tau.mean(), 3))
    report.show(f"{name}, error per user (RMSE against the true effect, simulator), orders", report.fixed(rmse, 3))
    report.show(f"{name}, correlation with each user's true effect (simulator)", report.fixed(corr, 3))
