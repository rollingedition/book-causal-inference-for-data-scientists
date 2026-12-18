"""Qini curves by hand on the discount offer's test users, for five learners and the pre-period ranking, with the simulator's
true effect as a reference. Each curve counts the orders gained by offering to the top share of all test users, on the
scale of offer-budget: the value at the budget (20%) is that ranking's gain at the budget, checked by an assert. The Qini
area is the area between a curve and the random-ranking line. The truth lines show the simulator's planted effect, read
here and nowhere else in the library. The binary lines show scikit-uplift's ratio on its own scale, with the same binary
outcome, and an assert that the hand curve matches it; the ratio is near zero for any real ranking, because its normaliser
is an oracle no ranking can reach."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, uplift, world
from lib.figures import save

d = uplift.offer_test()
t, y = d["treated"], d["y"]
w_sc = world.scenario("pass-discount-offer")
eff = w_sc.planted["effect"][w_sc.observed["group"] == "test"]   # the simulator's per-user effect: a reference, not an estimate
n = len(y)
budget = int(round(0.20 * n))
report.show("test users (n)", report.count(n))
report.show("offered share of the test", report.fixed(t.mean(), 3))

rankings = dict(d["scores"], **{"true effect (simulator)": eff})
curves = {}
for name, score in rankings.items():
    share, gain = uplift.qini_curve(score, t, y)       # the orders curve, by hand, on the all-users scale
    curves[name] = (share, gain)
    report.show(f"Qini area, {name}, orders", report.fixed(uplift.qini_area(share, gain), 1))

for name, score in d["scores"].items():                # the curve at the budget is the budget's gain
    gain_at, _, _ = uplift.budget_gain(score, t, y, budget)
    assert abs(curves[name][1][budget] - gain_at) < 1e-6, name
report.show("ranking by the true effect (simulator), Qini curve at the budget, orders gained on the test's outcomes",
            report.fixed(curves["true effect (simulator)"][1][budget], 0))

# scikit-uplift takes a binary outcome only: a user ordered at least once in the 8 weeks. uplift.binary_qini checks the
# hand curve against scikit-uplift's ratio, on its scale and tie convention.
yb = (y > 0).astype(float)
report.show("binary outcome, ordered at least once in the 8 weeks, share of users", report.fixed(yb.mean(), 3))
for name in ("DR-learner", "pre-period orders"):
    hand, library = uplift.binary_qini(d["scores"][name], t, yb)
    report.show(f"binary Qini ratio by hand, {name}", f"{hand:.2g}")        # two significant figures: a ratio near zero
    report.show(f"binary Qini ratio, scikit-uplift qini_auc_score, {name}", f"{library:.2g}")

save(uplift.plot_qini(curves), "qini-curves")
