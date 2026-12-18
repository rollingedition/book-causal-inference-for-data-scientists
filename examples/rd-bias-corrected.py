"""The effect at the free-delivery line at bandwidth 400 cents: the local linear estimate with its conventional interval, and
the bias-corrected estimate with its robust interval, with the pilot for the curvature equal to the bandwidth (lib/rd.py).
It prints the estimated bias correction, the corrected estimate at pilots of 300 and 600 cents as points only, and the
corrected estimate on the simulator's expected returns, beside the simulator's effect at the line. Bandwidths are fixed,
so no coverage claim is made."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import rd, report, world

LINE = world.LINE_CENTS
BANDWIDTH = 400          # cents on each side of the line
PILOT = 400              # the pilot bandwidth for the curvature, equal to the bandwidth (rho = 1)
w = world.scenario("free-delivery-line")
x = w.observed["basket_cents"].astype(float)
y = w.observed["returned"].astype(float)
expected = w.planted["p_return"]                          # the simulator's expected return per user (a truth)

truth = world.expected_difference("free-delivery-line", "effect at the line")
conv = rd.local_linear(x, y, LINE, BANDWIDTH)
bc = rd.bias_corrected(x, y, LINE, BANDWIDTH, b=PILOT)
n = conv["n_plus"] + conv["n_minus"]

report.show("users within 400 cents of the line (n)", report.count(n))
report.show("true effect (simulator), effect at the line, in percentage points", report.percent(truth))
report.show("conventional local linear effect, bandwidth 400 cents, in percentage points",
            f"{report.percent(conv['effect'])} [{report.percent(conv['lo'])}, {report.percent(conv['hi'])}]")
report.show("estimated bias correction, pilot 400 cents, in percentage points", report.percent(bc["bias"]))
report.show("bias-corrected effect, bandwidth 400 cents, pilot 400 cents, in percentage points",
            f"{report.percent(bc['effect'])} [{report.percent(bc['lo'])}, {report.percent(bc['hi'])}]")
report.show("robust interval width less conventional width, in percentage points",
            report.percent((bc["hi"] - bc["lo"]) - (conv["hi"] - conv["lo"])))

# points only: the prose needs the estimate at each pilot, not an interval for it
for pilot in (300, 600):
    r = rd.bias_corrected(x, y, LINE, BANDWIDTH, b=pilot)
    report.show(f"bias-corrected effect, bandwidth 400 cents, pilot {pilot} cents, in percentage points",
                report.percent(r["effect"]))

# the same correction on the expected returns, one per user, so no sampling noise
report.show("expected bias-corrected effect (simulator), bandwidth 400 cents, pilot 400 cents, in percentage points",
            report.percent(rd.bias_corrected(x, expected, LINE, BANDWIDTH, b=PILOT)["effect"]))
