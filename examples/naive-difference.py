"""The naive difference: orders per user after week 0 for buyers minus everyone else, with a percentile bootstrap
interval over users. It prints the simulator's true ATT beside it. The point the prose draws from it: the naive
difference lands far above the true effect on the buyers, because buyers were already ordering more."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report, world
from lib.estimates import naive_difference

logs = world.scenario("delivery-pass").observed
bought = logs["pass"]

n = len(bought)
n_buyers = int(bought.sum())

# the interval is over users, from this example's named stream (first-causal-readout reuses these draws)
estimate, lo, hi = naive_difference(logs, world.stream("analysis/naive-difference/bootstrap"))

true_att = world.expected_difference("delivery-pass", "ATT")  # the simulator's truth, printed beside the estimate

report.show("users (n)", report.count(n))
report.show("buyers (n)", report.count(n_buyers))
report.show("others (n)", report.count(n - n_buyers))
report.show("naive difference, buyers minus others, orders per user, weeks 0 to 7",
            f"{report.fixed(estimate, 2)} {report.interval(lo, hi, 2)}")
report.show("interval", "95% percentile bootstrap over users, B = 500")
report.show("true effect (simulator), ATT for buyers, orders per user", report.fixed(true_att, 3))
report.show("naive difference as a multiple of the true ATT", report.fixed(estimate / true_att, 2))
