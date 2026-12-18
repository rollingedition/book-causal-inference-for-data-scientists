"""The chosen-wave rollout: wave 1 was picked for the steepest pre-period trend in untreated orders, so its zones
would have grown faster even without the stores. The 2 by 2 for wave 1, then TWFE, group-time and imputation over
all waves, each beside the simulator's truth. The point the prose draws from it rests on the 2 by 2 and the overall
lines: every estimator sits above the truth, and the 2 by 2 sits furthest above it. Group-time is nearest only in this
realised draw: run on expected outcomes, it is about as far above the truth as TWFE. Expected outcomes are the
simulator's check, printed only."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import did, panels as P, report, staggered as S

panel = P.panel("dark-store-rollout-chosen")
y, open_week = panel["y"], panel["open_week"]
mu1 = panel["mu1"]                                    # the simulator's expected outcomes, with the store
diff = mu1 - panel["mu0"]                             # the simulator's expected effect in each zone-week
truth = panel["truth"]["att_overall"]

# the first wave's 2 by 2 against the never-opened zones: weeks 40 to 51 before, 52 to 59 after
first = did.first_wave_two_by_two(panel)
est_2x2 = did.two_by_two(y, first["treated"], first["never"], first["pre"], first["post"])
truth_2x2 = float(diff[np.ix_(first["treated"], first["post"])].mean())

D = S.treated_matrix(open_week, y.shape[1])
twfe = S.twfe_by_hand(y, D)["coef"]                  # the pooled TWFE coefficient over every zone-week
att = S.group_time_att(y, open_week)                 # group-time effects, never-opened controls
sizes = S.cohort_sizes(open_week)
gt_overall, _ = S.overall_att(att, sizes)
att_nyt = S.group_time_att(y, open_week, control="not_yet")   # controls: not yet open, plus never-opened
gt_nyt, _ = S.overall_att(att_nyt, sizes)
tau = S.impute_effects(y, open_week)                 # the imputation estimator's effect in each treated zone-week
imputed = float(np.nanmean(tau))

# Simulator check, printed only: the same estimators on the expected outcomes, with no draw in them.
twfe_mu = S.twfe_by_hand(mu1, D)["coef"]
gt_mu, _ = S.overall_att(S.group_time_att(mu1, open_week), sizes)

report.show("wave 1 zones (n)", report.count(first["treated"].size))
report.show("never-opened zones (n)", report.count(first["never"].size))
report.show("true effect (simulator), wave 1 against never, weeks 52 to 59 (orders per zone-week)",
            report.fixed(truth_2x2, 3))
report.show("2 by 2, wave 1 against never, weeks 52 to 59 (orders per zone-week)", report.fixed(est_2x2, 2))
report.show("2 by 2, relative to its truth", report.percent(est_2x2 / truth_2x2 - 1))
report.show("true effect (simulator), ATT over treated zone-weeks (orders per zone-week)", report.fixed(truth, 3))
report.show("TWFE pooled coefficient (orders per zone-week)", report.fixed(twfe, 2))
report.show("TWFE, relative to the truth", report.percent(twfe / truth - 1))
report.show("group-time overall ATT, never-opened controls (orders per zone-week)", report.fixed(gt_overall, 2))
report.show("group-time overall ATT, never-opened controls, relative to the truth", report.percent(gt_overall / truth - 1))
report.show("group-time overall ATT, not-yet-treated and never-opened controls, relative to the truth", report.percent(gt_nyt / truth - 1))
report.show("imputation overall ATT (orders per zone-week)", report.fixed(imputed, 2))
report.show("imputation overall ATT, relative to the truth", report.percent(imputed / truth - 1))
report.show("TWFE on expected outcomes, simulator, relative to the truth", report.percent(twfe_mu / truth - 1))
report.show("group-time on expected outcomes, simulator, relative to the truth", report.percent(gt_mu / truth - 1))
