"""The 2 by 2 and the event study when the first wave is chosen on its realised orders. Wave 1 is the twelve zones whose
orders rose most steeply in weeks 40 to 51. The simulator's untreated orders get that slope from noise alone, so the choice
picks zones that happened to rise, and then the simulator plants a weekly trend of 0.15% on wave 1 from week 30. The
2 by 2 over those weeks compares the chosen zones with zones that never open, and the event study on the same zones and
weeks, baseline week 43, puts the leads in the selection weeks. It prints both against the simulator's true ATT for
wave-1 zone-weeks, with a joint test that all eight leads are zero. The observed data cannot split the leads into the
part from the planted trend and the part from the choice, so no line does. The point the prose draws from it: the
planted trend biases the 2 by 2, and the choice inflates the leads."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import did, report
from lib import panels as P

panel = P.panel("dark-store-rollout-chosen")
y = panel["y"]
wave = panel["wave"]
OPEN = 52
REF = 43
weeks = np.arange(43, 60)

treated_zones = np.flatnonzero(wave == 1)
never_zones = np.flatnonzero(wave == 0)
pre = np.arange(40, 52)
post = np.arange(52, 60)

att = did.two_by_two(y, treated_zones, never_zones, pre, post)
cells = did.cell_means(y, treated_zones, never_zones, pre, post)
mu_gap = panel["mu1"] - panel["mu0"]
true_att = float(mu_gap[np.ix_(treated_zones, post)].mean())

report.show("planted trend, wave-1 zones, relative per week (simulator)", f"{100 * P.CHOSEN_TREND:.2f}%")
report.show("planted trend starts, week", str(P.CHOSEN_TREND_WEEK))
report.show("wave 1 chosen on, weeks 40 to 51", "slope of untreated realised orders")
report.show("zones in wave 1 (n)", report.count(len(treated_zones)))
report.show("never-treated zones (n)", report.count(len(never_zones)))
report.show("treated, before, orders per zone-week", report.fixed(cells["treated_pre"], 1))
report.show("control, before, orders per zone-week", report.fixed(cells["control_pre"], 1))
report.show("2 by 2 DiD, ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week", report.fixed(att, 2))
report.show("true effect (simulator), ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week",
            report.fixed(true_att, 3))
report.show("2 by 2 minus the true ATT, relative to the true ATT", report.percent(att / true_att - 1))

# the event study on the same zones and weeks as event-study.py, baseline week 43
sample = np.flatnonzero((wave == 1) | (wave == 0))
treated = wave[sample] == 1
est, cov = did.event_study_cov(y[np.ix_(sample, weeks)], treated, OPEN, weeks, REF)
report.show("interval", f"95% from zone-clustered CR1 standard errors, {sample.size} zones, t with "
                        f"{sample.size - 1} degrees of freedom")
truth = {j: float(mu_gap[treated_zones, OPEN + j].mean()) for j in est}
report.show("leads whose interval excludes zero (of 8)", str(did.show_event_study(est, OPEN, int(sample.size), truth,
                                                                                    ref_week=REF)))
did.show_joint_leads(est, cov, int(sample.size))
