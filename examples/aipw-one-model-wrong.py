"""Regression, IPW and AIPW for the ATE, with the outcome model, then the choice model, leaving out pre-period orders (the
planted confounder: heavier past orderers buy the pass and order more anyway). The point the prose draws from it: AIPW stays
near the true ATE when only one model leaves pre-period orders out, while each single-model estimator misses when its own model does."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report
from lib.choice import fitted_pass_choice
from lib.doubly_robust import plot_three_estimators, three_ate_estimates

pc = fitted_pass_choice()
scenario, t, y, X, names = pc.scenario, pc.treated, pc.outcome, pc.X, pc.names
keep = [i for i, name in enumerate(names) if name != "pre_orders"]   # every column except pre-period orders
X_no_pre = X[:, keep]           # the planted omission: pre-period orders are left out of one model at a time
truth = scenario.truth["ATE"]

cases = [
    ("both models include pre-period orders", X, X),
    ("outcome model leaves out pre-period orders", X_no_pre, X),
    ("choice model leaves out pre-period orders", X, X_no_pre),
]
results = {}
for label, X_out, X_choice in cases:
    results[label] = three_ate_estimates(y, t, X_out, X_choice)
    for name, value in zip(["regression", "IPW", "AIPW"], results[label]):
        report.show(f"ATE, {name}, {label}, orders per user", report.fixed(value, 2))
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(truth, 3))
report.show("buyers (n)", report.count(int(t.sum())))
SHORT_TITLES = {"outcome model leaves out pre-period orders": "outcome model omits pre-period orders",
                    "choice model leaves out pre-period orders": "choice model omits pre-period orders"}   # fit the panels
plot_three_estimators([(SHORT_TITLES[label], results[label]) for label, _, _ in cases[1:]], truth,
                      ["regression", "IPW", "AIPW"], "one-model-wrong")
