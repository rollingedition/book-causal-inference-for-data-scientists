"""The local linear effect at the free-delivery line, by a fit on each side at bandwidths 200, 400 and 600 cents, each with
its count of users and its 95% interval, beside the simulator's effect at the line. The simulator's expected returns get
the 400-cent fit twice: as they are, and with the extra returns of the users who top up taken out. The figure draws the
binned return rates either side of the line, with the 400-cent fits (binned-outcomes)."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import rd, report, world
from lib.figures import save

LINE = world.LINE_CENTS                                   # free delivery at 4,000 cents or more
w = world.scenario("free-delivery-line")
x = w.observed["basket_cents"].astype(float)              # the running variable: the basket, in cents
y = w.observed["returned"].astype(float)                  # 1 if the user returned, 0 if not

truth = world.expected_difference("free-delivery-line", "effect at the line")
report.show("users, all baskets (n)", report.count(len(x)))
report.show("true effect (simulator), effect at the line, in percentage points", report.percent(truth))

for h in (200, 400, 600):
    r = rd.local_linear(x, y, LINE, h)                    # each side's intercept at the line, then the difference
    n = r["n_plus"] + r["n_minus"]
    report.show(f"users within {h} cents of the line (n)", report.count(n))
    report.show(f"local linear effect at the line, bandwidth {h} cents, in percentage points",
                f"{report.percent(r['effect'])} [{report.percent(r['lo'])}, {report.percent(r['hi'])}]")

# the same fit on the simulator's expected returns, one per user, so no sampling noise; the second takes out the extra
# returns of the users who top up (the bump the simulator adds to each buncher's return rate)
p = w.planted["p_return"]
p0 = p - world.RETURN_BUNCHER_BUMP * w.planted["buncher"]
report.show("expected local linear effect at the line (simulator), bandwidth 400 cents, in percentage points",
            report.percent(rd.local_linear(x, p, LINE, 400)["effect"]))
report.show("expected local linear effect at the line, top-up users' extra returns taken out (simulator), "
            "bandwidth 400 cents, in percentage points",
            report.percent(rd.local_linear(x, p0, LINE, 400)["effect"]))

# the figure: 100-cent bins of the observed rates, the h = 400 local linear fit on each side, and the users per bin
edges = np.arange(3000, 5001, 100)
fig, counts = rd.binned_figure(x, y, edges, LINE)
report.show("users in the 100-cent bin just above the line (n)", report.count(counts[list(edges).index(LINE)]))
save(fig, "binned-outcomes")
