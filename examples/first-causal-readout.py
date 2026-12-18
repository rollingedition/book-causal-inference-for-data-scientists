"""The first readout: the naive difference and the adjusted pass coefficient, each with its interval, against the true
ATT the simulator was built with. It draws one figure of the three and prints how far each estimate lies from the
truth. The point the prose draws from it: adjustment removes most of the naive difference's distance from the truth
but lands below it, and the interval of the adjusted estimate still misses the truth in this world."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.estimates import adjusted_pass, naive_difference
from lib.figures import ACCENT, INK, new_figure, save

logs = world.scenario("delivery-pass").observed

# the naive difference uses the stream of naive-difference.py, so its interval is the one that example printed
naive_est, naive_lo, naive_hi = naive_difference(logs, world.stream("analysis/naive-difference/bootstrap"))
adj_est, _, adj_lo, adj_hi, _, _ = adjusted_pass(logs)  # HC1 normal approximation: no draws

att = world.expected_difference("delivery-pass", "ATT")  # the truths, printed beside the estimates
ate = world.expected_difference("delivery-pass", "ATE")
report.show("true effect (simulator), ATT for buyers, orders per user", report.fixed(att, 3))
report.show("true effect (simulator), ATE for all users, orders per user", report.fixed(ate, 3))
report.show("naive difference, buyers minus others (ATT is the target), orders per user",
            f"{report.fixed(naive_est, 2)} {report.interval(naive_lo, naive_hi, 2)}")
report.show("adjusted OLS pass coefficient (not an ATT), orders per user",
            f"{report.fixed(adj_est, 3)} {report.interval(adj_lo, adj_hi, 3)}")

for label, est, lo, hi in (("naive difference", naive_est, naive_lo, naive_hi),
                           ("adjusted OLS pass coefficient", adj_est, adj_lo, adj_hi)):
    miss = est - att
    report.show(f"{label}, distance from the true ATT, orders per user", report.fixed(miss, 3))
    report.show(f"{label}, distance from the true ATT, relative", report.percent(miss / att))
    report.show(f"{label}, interval contains the true ATT", "yes" if lo <= att <= hi else "no")

# adjustment removes most of the naive gap and lands below the truth: both are facts this world shows, so they are asserts
assert abs(adj_est - att) < abs(naive_est - att), "adjustment should move the estimate toward the truth"
assert abs(adj_est - att) > 0.05, "adjustment should not close the whole gap"
assert adj_est < att, "the adjusted coefficient lands below the truth in this world"
assert naive_lo > att, "the naive interval should sit above the true ATT"
assert adj_hi < att, "the adjusted interval should sit below the true ATT"
report.show("adjusted OLS pass coefficient, below the true ATT, orders per user", report.fixed(att - adj_est, 3))

# the one figure: the two estimates with their intervals, and the true ATT as a dashed line
fig, ax = new_figure()
x = np.array([0.0, 1.0])
est = np.array([naive_est, adj_est])
yerr = np.array([[naive_est - naive_lo, adj_est - adj_lo], [naive_hi - naive_est, adj_hi - adj_est]])
ax.errorbar(x, est, yerr=yerr, fmt="o", color=ACCENT, capsize=4, label="estimate, 95% interval")
ax.axhline(att, color=INK, linestyle="--", label="true ATT (simulator)")
ax.set_xticks(x, ["naive difference", "adjusted pass coefficient"])
ax.set_xlim(-0.5, 1.5)
ax.set_ylabel("orders per user, weeks 0 to 7")
ax.legend(loc="upper right")
save(fig, "naive-adjusted-true")
