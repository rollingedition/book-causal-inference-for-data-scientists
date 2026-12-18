"""Double machine learning by hand: the partially linear coefficient and the interactive ATE, both from one set of
cross-fitted predictions on the book's folds. The point the prose draws from it: the partially linear coefficient is a
weighted average of effects, not the ATE; the intervals resample the per-user scores and hold the predictions fixed."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.bootstrap import bootstrap_interval
from lib.choice import fitted_pass_choice
from lib.doubly_robust import book_folds, clipped_users, cross_fit_predict, hgb_classifier, hgb_regressor, ml_design, ratio_bootstrap
from lib.dml import irm_ate, irm_scores, plr_residuals, plr_theta, variance_weighted_effect

pc = fitted_pass_choice()
scenario, t, y = pc.scenario, pc.treated, pc.outcome
D = t.astype(float)                          # the treatment as 0/1, for the regressions
X = ml_design(pc.logs)                       # the covariates the learners read
n = len(y)

# one cross-fit serves both estimators; every prediction comes from a fold it did not train on
folds = book_folds(n)
ly = cross_fit_predict(X, y, folds, hgb_regressor)                 # E[Y|X]
md = cross_fit_predict(X, D, folds, hgb_regressor)                 # E[D|X], as a regression on the 0/1 pass
e = cross_fit_predict(X, t.astype(int), folds, hgb_classifier, proba=True)   # the propensity P(pass | X)
g1 = cross_fit_predict(X, y, folds, hgb_regressor, rows=t)         # E[Y|X, pass = 1], at every user
g0 = cross_fit_predict(X, y, folds, hgb_regressor, rows=~t)        # E[Y|X, pass = 0], at every user

# the partially linear coefficient: the slope of the residualised outcome on the residualised pass
yt, dt = plr_residuals(y, D, ly, md)
theta = plr_theta(yt, dt)
lo_plr, hi_plr = bootstrap_interval(lambda idx: plr_theta(yt, dt, idx), n, world.stream("analysis/dml-by-hand/bootstrap-plr"), B=500)

# the interactive estimate: the AIPW mean of the per-user scores, on the same cross-fitted predictions
ate = irm_ate(y, D, g0, g1, e)
lo_irm, hi_irm = ratio_bootstrap(irm_scores(y, D, g0, g1, e), np.ones(n), world.stream("analysis/dml-by-hand/bootstrap-irm"), B=500)

report.show("users (n)", report.count(n))
report.show("partially linear coefficient (a weighted average of effects, not the ATE), orders per user",
            f"{report.fixed(theta, 2)} {report.interval(lo_plr, hi_plr, 2)}")
report.show("interactive estimate of the ATE, cross-fitted, orders per user",
            f"{report.fixed(ate, 2)} {report.interval(lo_irm, hi_irm, 2)}")
report.show("interactive estimate of the ATE, propensity not clipped, orders per user", report.fixed(irm_ate(y, D, g0, g1, e, trim=False), 2))
report.show("users with propensity clipped (n)", report.count(clipped_users(e)))
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(scenario.truth["ATE"], 3))
report.show("true effect (simulator), ATT over the buyers, orders per user", report.fixed(scenario.truth["ATT"], 3))
report.show("true effect (simulator), variance-weighted average of effects, orders per user",
            report.fixed(variance_weighted_effect(scenario.planted), 3))
report.show("interactive interval contains the true ATE (simulator)", "yes" if lo_irm <= scenario.truth["ATE"] <= hi_irm else "no")
report.show("interval method", "95% percentile bootstrap over users, B = 500; cross-fitted per-user scores resampled, "
            "nuisances not refitted")
report.show("folds", "5, the book's shared folds; propensity clipped to [0.01, 0.99]")
