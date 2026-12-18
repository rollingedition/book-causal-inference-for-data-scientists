"""The effect at the free-delivery line with a donut: the users whose baskets fall within 150 cents of the line, on both
sides, are dropped, and the local linear fit at bandwidth 400 cents runs on the rest. The 150 cents is the scenario's
top-up band, the first 150 cents above the line. It prints each fit beside the other, with the count of users in its
window and its conventional 95% interval, and the simulator's effect at the line. The simulator's expected returns get
the same two fits, with no sampling noise (the expected lines)."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import rd, report, world

LINE = world.LINE_CENTS
BANDWIDTH = 400          # cents on each side of the line
DONUT = 150              # cents dropped on each side of the line
w = world.scenario("free-delivery-line")
x = w.observed["basket_cents"].astype(float)
y = w.observed["returned"].astype(float)

keep = rd.donut_keep(x, LINE, DONUT)
full = rd.local_linear(x, y, LINE, BANDWIDTH)
donut = rd.local_linear(x, y, LINE, BANDWIDTH, keep=keep)

truth = world.expected_difference("free-delivery-line", "effect at the line")
report.show("users dropped inside the donut, 150 cents each side (n)", report.count(int((~keep).sum())))
report.show("true effect (simulator), effect at the line, in percentage points", report.percent(truth))
for label, r in (("no donut", full), ("donut", donut)):
    n = r["n_plus"] + r["n_minus"]
    report.show(f"users within 400 cents of the line, {label} (n)", report.count(n))
    report.show(f"{label} effect at the line, bandwidth 400 cents, in percentage points",
                f"{report.percent(r['effect'])} [{report.percent(r['lo'])}, {report.percent(r['hi'])}]")

# the same two fits on the simulator's expected returns, one per user, so no sampling noise: a truth, printed beside
expected = w.planted["p_return"]
report.show("expected no donut effect at the line (simulator), bandwidth 400 cents, in percentage points",
            report.percent(rd.local_linear(x, expected, LINE, BANDWIDTH)["effect"]))
report.show("expected donut effect at the line (simulator), bandwidth 400 cents, in percentage points",
            report.percent(rd.local_linear(x, expected, LINE, BANDWIDTH, keep=keep)["effect"]))
