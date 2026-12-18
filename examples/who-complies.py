"""The planted compliance types in the message trial (pass-trial-message): the count and share of compliers, always-takers
and never-takers, the complier share for new and established users, and the randomised message's split, with a balance
check of pre-period orders and the share of new users across the messaged and unmessaged groups. It asserts that no
never-taker bought, no unmessaged complier bought, and every always-taker bought."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import iv, report, world

NAME = "pass-trial-message"
w = world.scenario(NAME)
logs = w.observed
planted = w.planted
n = len(logs["pass"])

# the simulator's planted types: a user is in exactly one, and the shares must partition the sample
types = {"complier": planted["complier"], "always-taker": planted["always_taker"], "never-taker": planted["never_taker"]}
shares = iv.type_shares(types)
report.show("users", report.count(n))
for label, mask in types.items():
    report.show(f"{label}s, planted (simulator)", f"{report.count(mask.sum())} ({report.percent(shares[label])})")

# the complier share by kind of user: new users are far more likely to comply than established ones
new = logs["new"].astype(bool)
report.show("complier share, new users, planted (simulator)", report.percent(planted["complier"][new].mean()))
report.show("complier share, established users, planted (simulator)", report.percent(planted["complier"][~new].mean()))

# the randomised message: exactly half of the users, chosen by a named stream
messaged = logs["messaged"].astype(bool)
bought = logs["pass"].astype(bool)
report.show("messaged", f"{report.count(messaged.sum())} of {report.count(n)}")
# balance: the check a practitioner runs on a randomised assignment, before the outcome is read
pre = logs["pre_orders"].astype(float)
report.show("pre-period orders per user, messaged / not messaged (balance)",
            f"{report.fixed(pre[messaged].mean(), 2)} / {report.fixed(pre[~messaged].mean(), 2)}")
report.show("share of new users, messaged / not messaged (balance)",
            f"{report.percent(new[messaged].mean())} / {report.percent(new[~messaged].mean())}")

# why OLS of orders on buying sits low here: the message adds buyers who are mostly new, and new users ordered less
# before week 0, so the buyers it adds start from a lower base (all observed columns, no planted values)
report.show("share of new users among buyers, messaged", report.percent(new[bought & messaged].mean()))
report.show("share of new users among buyers, not messaged", report.percent(new[bought & ~messaged].mean()))
report.show("pre-period orders per user, new users", report.fixed(pre[new].mean(), 2))
report.show("pre-period orders per user, established users", report.fixed(pre[~new].mean(), 2))

# what the types imply, checked against the buying the simulator produced
assert not bought[planted["never_taker"]].any(), "a never-taker bought the pass"
assert not bought[planted["complier"] & ~messaged].any(), "an unmessaged complier bought the pass"
assert bought[planted["always_taker"]].all(), "an always-taker did not buy the pass"
