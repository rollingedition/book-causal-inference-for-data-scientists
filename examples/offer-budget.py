"""Orders gained by offering the discount to 20% of the test users, under each ranking, under a random fifth and under the
simulator's true effect. A ranking's gain is the budget times the offered-minus-held-out difference among the users it
picks, with its standard error. The baseline is a random fifth of the test, which needs no model. Each ranking's gain is
also set against the baseline's and the pre-period rule's with a paired bootstrap over test users (B = 500, the book's
draws, from one named stream): every draw recomputes all the gains in one resample, so the differences share their users.
The lines show the picks' true gains beside the estimates; the paired lines show which differences the test can separate
from zero."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, uplift, world

B = 500
w_sc = world.scenario("pass-discount-offer")
d = uplift.offer_test()
t, y = d["treated"], d["y"]
eff = w_sc.planted["effect"][w_sc.observed["group"] == "test"]   # the simulator's per-user effect: printed beside the estimates only
budget = int(round(0.20 * len(y)))                  # 20% of the test users: 12,000 of 60,000
report.show("users in the test (n)", report.count(len(y)))
report.show("users the budget offers to (n)", report.count(budget))
report.show("true effect (simulator), ATE of the offer over all test users, orders per user", report.fixed(eff.mean(), 3))

rand_gain, rand_se = uplift.random_fifth_gain(t, y, budget)
report.show("offering to a random 20%, orders gained at the budget, estimated", uplift.gain_text(rand_gain, rand_se))
report.show("offering to a random 20%, orders gained at the budget, true effect (simulator)",
            report.fixed(budget * eff.mean(), 0))

truth_pick = np.argsort(-eff, kind="stable")[:budget]
report.show("true effect (simulator), orders gained at the budget under the truth",
            report.fixed(eff[truth_pick].sum(), 0))
orders = {name: np.argsort(-np.asarray(s, dtype=float), kind="stable") for name, s in d["scores"].items()}
for name, score in d["scores"].items():
    gain, se, pick = uplift.budget_gain(score, t, y, budget)
    report.show(f"{name}, orders gained at the budget under this ranking, estimated", uplift.gain_text(gain, se))
    report.show(f"{name}, true effect (simulator), orders gained at the budget under this ranking",
                report.fixed(budget * eff[pick].mean(), 0))
    report.show(f"{name}, true effect (simulator) among the users it offers to, orders per user",
                report.fixed(eff[pick].mean(), 3))
    report.show(f"{name}, overlap with the users the truth offers to (share of the budget)",
                report.percent(np.isin(pick, truth_pick).mean()))

point, draws = uplift.paired_bootstrap(orders, t, y, budget, B, world.stream("analysis/offer-budget/bootstrap"))
for name in orders:
    if name != "pre-period orders":                 # the rule is one candidate, so it is set against the baseline and the rule's own line is 0
        report.show(f"{name}, estimated gain minus the pre-period rule's, orders",
                    uplift.paired_text(point, draws, name, "pre-period orders"))
    report.show(f"{name}, estimated gain minus random 20%'s, orders", uplift.paired_text(point, draws, name, "random 20%"))
