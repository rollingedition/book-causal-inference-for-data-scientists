"""The partially linear estimator from two libraries, on the book's folds and learners: EconML's LinearDML and
DoubleML's DoubleMLPLR. The point the prose draws from it: with the same folds and the same nuisance learners, the
libraries reproduce the same partially linear coefficient. DoubleMLIRM is in interactive-ate-from-doubleml. The
intervals printed here are the libraries' own analytic ones, not the book's bootstrap."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import doubleml as dml
import numpy as np
import pandas as pd
from econml.dml import LinearDML

from lib import report
from lib.choice import fitted_pass_choice
from lib.doubly_robust import book_folds, hgb_regressor, ml_design

pc = fitted_pass_choice()
scenario, t, y = pc.scenario, pc.treated, pc.outcome
D = t.astype(float)
X = ml_design(pc.logs)
n = len(y)
folds = book_folds(n)                        # the same five (train, test) pairs dml-by-hand cross-fits over

# EconML: the partially linear model with the book's folds through cv= (a list of index pairs); no n_jobs argument
# exists for LinearDML, so its cross-fitting runs at the example's two threads
ldml = LinearDML(model_y=hgb_regressor(), model_t=hgb_regressor(), discrete_treatment=False, cv=folds,
                 random_state=lib.SEED)
ldml.fit(y, D, X=None, W=X)                  # a constant effect: no effect modifiers in X
econml_theta = float(ldml.const_marginal_ate())
econml_lo, econml_hi = ldml.const_marginal_ate_interval(alpha=0.05)
econml_lo, econml_hi = float(np.ravel(econml_lo)[0]), float(np.ravel(econml_hi)[0])

# DoubleML: the same data in its container; the folds are passed in, so draw_sample_splitting is off (T-1)
columns = [f"x{i}" for i in range(X.shape[1])]
frame = pd.DataFrame(np.column_stack([y, D, X]), columns=["orders", "pass"] + columns)
data = dml.DoubleMLData(frame, "orders", "pass", columns)

plr = dml.DoubleMLPLR(data, ml_l=hgb_regressor(), ml_m=hgb_regressor(), n_folds=5, draw_sample_splitting=False)
plr.set_sample_splitting(folds)
plr.fit(n_jobs_cv=1)                         # one cross-fitting job at a time, as the thread limit asks
plr_theta = float(plr.coef[0])
plr_lo, plr_hi = plr.confint(level=0.95).to_numpy()[0]

report.show("users (n)", report.count(n))
report.show("partially linear coefficient, LinearDML (EconML), orders per user",
            f"{report.fixed(econml_theta, 2)} {report.interval(econml_lo, econml_hi, 2)}")
report.show("partially linear coefficient, DoubleMLPLR (DoubleML), orders per user",
            f"{report.fixed(plr_theta, 2)} {report.interval(plr_lo, plr_hi, 2)}")
report.show("difference, LinearDML minus DoubleMLPLR (6 decimals)", f"{econml_theta - plr_theta:.6f}")
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(scenario.truth["ATE"], 3))
report.show("interval method", "analytic intervals from each library's own standard errors (95%); "
            "the book's bootstrap is in dml-by-hand")
report.show("folds and learners", "the book's five folds; HistGradientBoosting, random_state fixed, early stopping off")
assert abs(econml_theta - plr_theta) < 1e-6, "LinearDML and DoubleMLPLR should agree on the same folds and learners"
