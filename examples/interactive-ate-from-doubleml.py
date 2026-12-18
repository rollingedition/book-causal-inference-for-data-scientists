"""DoubleML's interactive estimator, DoubleMLIRM, on the book's folds and learners: the ATE without the partially
linear model's constant-effect assumption, set beside the truth. Split from dml-libraries-agree so each example runs
inside the time budget; the folds, learners and design are the same. The interval is DoubleML's own analytic one."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import doubleml as dml
import numpy as np
import pandas as pd

from lib import report
from lib.choice import fitted_pass_choice
from lib.doubly_robust import book_folds, hgb_classifier, hgb_regressor, ml_design

pc = fitted_pass_choice()
scenario, t, y = pc.scenario, pc.treated, pc.outcome
D = t.astype(float)
X = ml_design(pc.logs)
n = len(y)
folds = book_folds(n)                        # the same five (train, test) pairs dml-by-hand cross-fits over

columns = [f"x{i}" for i in range(X.shape[1])]
frame = pd.DataFrame(np.column_stack([y, D, X]), columns=["orders", "pass"] + columns)
data = dml.DoubleMLData(frame, "orders", "pass", columns)

irm = dml.DoubleMLIRM(data, ml_g=hgb_regressor(), ml_m=hgb_classifier(), n_folds=5, score="ATE",
                      trimming_threshold=0.01, draw_sample_splitting=False)  # clips to [0.01, 0.99]
irm.set_sample_splitting(folds)
irm.fit(n_jobs_cv=1)
irm_ate = float(irm.coef[0])
irm_lo, irm_hi = irm.confint(level=0.95).to_numpy()[0]

report.show("users (n)", report.count(n))
report.show("interactive ATE, DoubleMLIRM (DoubleML), orders per user",
            f"{report.fixed(irm_ate, 2)} {report.interval(irm_lo, irm_hi, 2)}")
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(scenario.truth["ATE"], 3))
report.show("interval method", "analytic interval from DoubleML's own standard error (95%); "
            "the book's bootstrap is in dml-by-hand")
report.show("folds and learners", "the book's five folds; HistGradientBoosting, random_state fixed, early stopping off; "
            "propensity clipped to [0.01, 0.99]")
