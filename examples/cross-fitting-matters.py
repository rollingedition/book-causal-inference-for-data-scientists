"""AIPW with machine-learning nuisances, fitted on the same users they score, then cross-fitted. The point the prose
draws from it: an in-sample nuisance predicts its own users better than users it never saw (the R-squared lines), and
here that advantage moves the AIPW estimate by only a few thousandths of an order. Both versions use the same learners,
the same covariates and the same propensity clipping."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
from sklearn.metrics import r2_score

from lib import report
from lib.choice import fitted_pass_choice
from lib.doubly_robust import (book_folds, clip, cross_fit_predict, hgb_classifier, hgb_regressor, ml_design,
                               aipw_ate)

pc = fitted_pass_choice()
scenario, t, y = pc.scenario, pc.treated, pc.outcome
X = ml_design(pc.logs)                      # the covariates the learners read
treated_int = t.astype(int)                 # a 0/1 label for the classifier
n = len(y)

# in-sample nuisances: each learner is fitted on the users it then predicts, which is the bias this example shows
e_in = hgb_classifier().fit(X, treated_int).predict_proba(X)[:, 1]        # the propensity
g1_in = hgb_regressor().fit(X[t], y[t]).predict(X)                        # the outcome among buyers, at every user
g0_in = hgb_regressor().fit(X[~t], y[~t]).predict(X)                      # the outcome among the others, at every user

# cross-fitted nuisances: the same learners, each user predicted by a model that never saw that user (the book's folds)
folds = book_folds(n)
e_cf = cross_fit_predict(X, treated_int, folds, hgb_classifier, proba=True)
g1_cf = cross_fit_predict(X, y, folds, hgb_regressor, rows=t)
g0_cf = cross_fit_predict(X, y, folds, hgb_regressor, rows=~t)

ate_in = aipw_ate(y, t, clip(e_in), g1_in, g0_in)
ate_cf = aipw_ate(y, t, clip(e_cf), g1_cf, g0_cf)

report.show("users (n)", report.count(n))
report.show("ATE, AIPW, nuisances fitted on the users they score, orders per user", report.fixed(ate_in, 2))
report.show("ATE, AIPW, cross-fitted (5 folds), orders per user", report.fixed(ate_cf, 2))
report.show("difference, orders per user (3 decimals)", report.fixed(ate_in - ate_cf, 3))
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(scenario.truth["ATE"], 3))

# the mechanism: the outcome model among the others, scored on those same users in-sample and out of fold
r2_in = r2_score(y[~t], g0_in[~t])
r2_cf = r2_score(y[~t], g0_cf[~t])
report.show("outcome model among the others, R-squared on its own users, fitted in-sample", report.fixed(r2_in, 3))
report.show("outcome model among the others, R-squared on those users, cross-fitted", report.fixed(r2_cf, 3))
assert r2_in > r2_cf, "the in-sample fit should score its own users higher than held-out users"
report.show("in-sample fit beats the cross-fitted fit on its own users", "yes")
report.show("propensity clipped to [0.01, 0.99]", "applied to both versions")
