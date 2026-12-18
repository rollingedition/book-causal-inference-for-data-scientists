"""The choice model fitted by hand, Newton's method in numpy, then by scikit-learn with no penalty. The point the prose
draws from it: the two fits give the same coefficients (the printed ones agree to three decimals), so the propensity
score is one well-defined object, not a property of the library that fits it."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
from sklearn.linear_model import LogisticRegression

from lib import report, world
from lib.propensity import choice_design, logit_newton, propensity_scores

logs = world.scenario("delivery-pass").observed
X, names = choice_design(logs)            # intercept, the pre-period covariates, platform, then zone indicators
t = logs["pass"].astype(bool)             # the pass bought at week 0

# by hand: Newton's method on the log-likelihood, from zero
beta, steps = logit_newton(X, t.astype(float))
score, _ = propensity_scores(X, t)

# scikit-learn with no penalty (its default is an L2 penalty, which would shrink the coefficients); fit on the same X
# with no intercept added, since X already has one
# its Newton solver (solver="newton-cholesky") is the same method, so the two fits agree to rounding error
sk = LogisticRegression(penalty=None, fit_intercept=False, solver="newton-cholesky", tol=1e-10,
                        max_iter=100).fit(X, t)
assert np.allclose(beta, sk.coef_[0], rtol=0, atol=1e-8), "by-hand coefficients differ from scikit-learn's"
assert np.allclose(score, sk.predict_proba(X)[:, 1], rtol=0, atol=1e-8), "by-hand scores differ from scikit-learn's"

report.show("covariates in the choice model", f"{len(names) - 1} plus an intercept (zone indicators stand in for city)")
report.show("users, buyers and others", f"{report.count(len(t))}, {report.count(t.sum())}, {report.count((~t).sum())}")
report.show("Newton steps to converge", str(steps))
for j in range(7):                         # the intercept and the six covariates before the zone indicators
    report.show(f"coefficient, {names[j]}: by hand | scikit-learn",
                f"{report.fixed(beta[j], 3)} | {report.fixed(sk.coef_[0][j], 3)}")
report.show("largest absolute difference, all coefficients",
            report.fixed(np.max(np.abs(beta - sk.coef_[0])), 3))
report.show("score, 1st, 50th and 99th percentile of users",
            " | ".join(report.fixed(q, 3) for q in np.quantile(score, [0.01, 0.5, 0.99])))
