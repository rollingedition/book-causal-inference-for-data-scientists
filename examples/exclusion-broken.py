"""The Wald estimate in two simulated trials: the message alone (pass-trial-message) and the message with a reminder that
raises messaged users' orders by a relative 2% whether or not they buy (pass-trial-reminder). The reminder trial is a
fresh draw of who is messaged and who complies, not the same trial with a reminder added. Each estimate has a percentile
bootstrap interval over users. It prints the ITT, the simulator's LATE truth for each trial, and, from the simulator's
planted arrays, the expected ITT the reminder adds, the expected Wald estimate with the reminder and its bias. It asserts
that the reminder's estimate sits above its truth."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import iv, report, world
from lib.bootstrap import bootstrap_interval

CLEAN, BROKEN = "pass-trial-message", "pass-trial-reminder"
rng = world.stream("analysis/exclusion-broken/bootstrap")   # one named stream for every interval on this page

rows = []
for name, label in [(CLEAN, "message only (exclusion holds)"), (BROKEN, "message and reminder (exclusion fails)")]:
    n = len(world.scenario(name).observed["orders"])
    lo, hi = bootstrap_interval(lambda idx, name=name: iv.trial_wald(name, idx), n, rng, B=500)
    rows.append((label, name, n, iv.trial_wald(name), lo, hi))

for label, name, n, estimate, lo, hi in rows:
    report.show(f"Wald estimate, LATE (compliers), {label}, n = {report.count(n)}",
                f"{report.fixed(estimate, 3)} {report.interval(lo, hi, 3)}")
    report.show(f"ITT, orders per user, {label}", report.fixed(iv.trial_itt(name), 2))
    report.show(f"true effect (simulator), LATE (compliers), {label}, n = {report.count(n)}",
                report.fixed(world.expected_difference(name, "LATE (compliers)"), 3))

# the reminder's planted lift: a relative effect on messaged users' expected orders (the simulator's parameter)
lift = world.global_worlds(BROKEN)["reminder_lift"]
report.show("planted reminder lift, messaged users, relative (simulator)", report.percent(lift))

# expectations from the planted arrays, not estimates: who buys if messaged and if not, then the reminder's lift on
# every messaged user; the ITT averages over all users in the test, messaged minus not
p = world.scenario(BROKEN).planted
base_msg = np.where(p["complier"] | p["always_taker"], p["mu1"], p["mu0"])   # expected orders if messaged, no reminder
base_unmsg = np.where(p["always_taker"], p["mu1"], p["mu0"])                 # expected orders if not messaged
exp_added = (lift * base_msg).mean()                                          # the reminder's part of the ITT
exp_itt = ((1 + lift) * base_msg - base_unmsg).mean()
exp_wald = exp_itt / p["complier"].mean()
broken_truth = world.expected_difference(BROKEN, "LATE (compliers)")
report.show("expected ITT the reminder adds, orders per user (simulator, expected)", report.fixed(exp_added, 3))
report.show("expected Wald estimate, LATE (compliers), message and reminder (simulator, expected)",
            report.fixed(exp_wald, 3))
report.show("expected bias of the Wald estimate, message and reminder (simulator, expected)",
            report.fixed(exp_wald - broken_truth, 3))

# the claim the prose relies on: with the reminder, the Wald estimate sits above the complier truth
broken_estimate = rows[1][3]
assert broken_estimate > broken_truth, "the reminder should push the Wald estimate above the complier truth"
