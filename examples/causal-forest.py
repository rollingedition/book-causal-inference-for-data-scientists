"""A causal forest on the delivery pass: the average effect, doubly robust, with its standard error and 95% interval, and
each user's effect set against the simulator's truth. The main line is the doubly robust ATE (`ate_`, with `ate_stderr_`).
The conservative bound from `ate_inference(X).conf_int_mean()` is printed for comparison only: it is built from the per-user
standard errors, is wider than the ATE's interval, and does not shrink as users are added."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.choice import fitted_pass_choice
from lib.doubly_robust import ml_design
from lib.metalearners import causal_forest, error_and_correlation

pc = fitted_pass_choice()
ids, true_effect = world.cate_truth("delivery-pass")
assert np.array_equal(ids, pc.logs["user_id"])     # the truth is read user by user, in the logs' order
X = ml_design(pc.logs)
y = pc.outcome
forest = causal_forest(X, y, pc.treated)           # the pass is 0 or 1: the treatment model is a classifier

tau = forest.effect(X)                              # each user's estimated effect
ate, se = float(np.ravel(forest.ate_)[0]), float(np.ravel(forest.ate_stderr_)[0])   # the doubly robust ATE and its SE
lo, hi = ate - 1.96 * se, ate + 1.96 * se           # the ATE's own 95% interval
bound = forest.ate_inference(X=X).conf_int_mean()   # a conservative bound from the per-user standard errors, not the ATE's
rmse, corr = error_and_correlation(tau, true_effect)

report.show("users (n)", report.count(len(y)))
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(pc.scenario.truth["ATE"], 3))
report.show("causal forest, doubly robust ATE, orders per user", report.fixed(ate, 3))
report.show("causal forest, doubly robust ATE, standard error, orders per user", report.fixed(se, 3))
report.show("causal forest, doubly robust ATE, interval (95%), orders per user", report.interval(lo, hi, 3))
report.show("causal forest, doubly robust ATE, interval contains the true ATE (simulator)",
            "yes" if lo <= pc.scenario.truth["ATE"] <= hi else "no")
report.show("causal forest, doubly robust ATE, interval excludes zero", "yes" if lo > 0 or hi < 0 else "no")
report.show("causal forest, mean of the per-user predictions, orders per user", report.fixed(tau.mean(), 3))
report.show("causal forest, conservative bound from the per-user standard errors, not the ATE's interval, orders per user",
            report.interval(*bound, 3))
report.show("causal forest, error per user (RMSE against the true effect, simulator), orders", report.fixed(rmse, 3))
report.show("causal forest, correlation with each user's true effect (simulator)", report.fixed(corr, 3))
