"""pysyncon's Synth, given the pilot's pre-period matrix, beside the book's hand-fitted weights. The predictor weights
are fixed to ones (`custom_V`), so the outer search over predictor weights never runs and `optim_method` is unused:
the donor weights come from pysyncon's inner SLSQP. The point the prose draws from it: the gap to the book's estimate
closes when that inner solver's tolerance is tightened, so the difference comes from where the solver stops."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
import pandas as pd
from pysyncon import Synth

from lib import report, synth

s = synth.pilot_setup()
y, zone, pilot, donors, pre, post = (s[k] for k in ("y", "zone", "pilot", "donors", "pre", "post"))

# pysyncon's predictors are the pre-period weeks: one row per week, one column per donor, and the same series as Z
X0 = pd.DataFrame(y[donors][:, pre].T, index=pre, columns=[zone[j] for j in donors])
X1 = pd.Series(y[pilot, pre], index=pre, name="pilot")


def post_gap(W):
    """The pilot minus its synthetic control, averaged over weeks 40 to 51, in orders per zone-week."""
    return float((y[pilot, post] - (y[donors].T @ W)[post]).mean())


w_book, rmspe_book = synth.fit_weights(X0.to_numpy(), X1.to_numpy())
model = Synth()
model.fit(X0=X0, X1=X1, Z0=X0, Z1=X1, custom_V=np.ones(len(pre)))
w_py = np.asarray(model.W, dtype=float)

# The same inner solver, rerun on the rows as `fit` rescales them, with a tolerance tight enough to stop at the optimum.
X = pd.concat([X0, X1], axis=1)
Xs = X.divide(X.std(axis=1), axis=0)
W_tight = Synth.w_optimize(np.eye(len(pre)), Xs.drop(columns=X1.name).to_numpy(), Xs[X1.name].to_numpy(),
                           qp_options={"maxiter": 1000, "ftol": 1e-14})[0]

est_book, est_py, est_tight = post_gap(w_book), post_gap(w_py), post_gap(W_tight)
diff = est_py - est_book

report.show("book, SLSQP on the simplex, pre-period RMSPE, orders per zone-week", report.fixed(rmspe_book, 1))
report.show("pysyncon, inner SLSQP at default tolerance, pre-period RMSPE, orders per zone-week",
            report.fixed(synth.rmspe(y[pilot], y[donors].T, w_py, rows=pre), 1))
report.show("book, estimate, gap over weeks 40 to 51, orders per zone-week", report.fixed(est_book, 1))
report.show("pysyncon, inner SLSQP at default tolerance, estimate, gap over weeks 40 to 51, orders per zone-week",
            report.fixed(est_py, 1))
report.show("pysyncon, inner SLSQP with ftol 1e-14, estimate, gap over weeks 40 to 51, orders per zone-week",
            report.fixed(est_tight, 1))
report.show("estimate difference, pysyncon at default tolerance less book, orders per zone-week", report.fixed(diff, 2))
report.show("estimate difference, percent of the book's estimate", report.percent(diff / est_book))
report.show("largest weight difference, pysyncon at default tolerance against the book",
            report.fixed(np.abs(w_py - w_book).max(), 4))
report.show("predictor rows, largest standard deviation over smallest",
            report.fixed(float(X.std(axis=1).max() / X.std(axis=1).min()), 2))
# agreement: the estimates within 0.5 per cent, a bar set before the comparison
assert abs(diff / est_book) < 0.005, "the estimates differ by more than the stated tolerance"
assert abs(est_tight - est_book) < abs(diff), "tightening the inner solver should close the gap to the book"
