"""The event study for the first wave of dark stores, against the never-treated zones over weeks 43 to 59, with week 43
as the omitted baseline. Each lead is a pre-period difference, the treated zones' change from week 43 minus the control
zones' change, and each lag is the effect in that week against week 43. It prints each event time's coefficient with its
zone-clustered interval beside the simulator's true effect in the same weeks, a joint test that all eight leads are zero,
and the mean of the leads and of the lags, which share the baseline. The figure draws the same estimates, with the
baseline week as a hollow point at zero. The point the prose draws from it: the leads sit near zero, which is consistent
with parallel trends and cannot prove it, and the lags rise with the ramp the simulator planted."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
from scipy import stats

from lib import did, report
from lib import panels as P
from lib.figures import ACCENT, INK, MUTED, new_figure, save

OPEN = 52                                    # wave 1 opens in week 52
REF = 43                                     # the omitted baseline week: event time -9
weeks = np.arange(43, 60)                    # weeks 43 to 59: eight leads, the baseline, eight lags

panel = P.panel("dark-store-rollout")
wave = panel["wave"]
sample = np.flatnonzero((wave == 1) | (wave == 0))   # wave-1 zones and the never-treated zones
treated = wave[sample] == 1
y = panel["y"][np.ix_(sample, weeks)]

est, cov = did.event_study_cov(y, treated, OPEN, weeks, REF)   # {event time: (coefficient, se)}, and the CR1 covariance
G = int(treated.size)                                # clusters: the zones in the sample

# the truth in each event time: expected orders with the store minus without it, over wave-1 zones in that week
mu_gap = panel["mu1"] - panel["mu0"]
truth = {j: float(mu_gap[wave == 1, OPEN + j].mean()) for j in sorted(est)}

report.show("zones in the sample (n)", report.count(G))
report.show("treated, wave 1 (n)", report.count(int(treated.sum())))
report.show("weeks in the event study", "43 to 59; week 43 omitted (event time -9)")
report.show("baseline, omitted", f"event time -9, week {REF}")
report.show("interval", f"95% from zone-clustered CR1 standard errors, {G} zones, t with {G - 1} degrees of freedom")
report.show("leads whose interval excludes zero (of 8)", str(did.show_event_study(est, OPEN, G, truth, ref_week=REF)))
did.show_joint_leads(est, cov, G)
did.show_lead_lag_means(est, truth)

fig, ax = new_figure()
ks = sorted(est)
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.errorbar(ks, [est[j][0] for j in ks], fmt="o", color=ACCENT, ecolor=ACCENT, capsize=2,
            yerr=[stats.t.ppf(0.975, G - 1) * est[j][1] for j in ks], label="estimate, 95% interval")
ax.scatter([-9], [0], s=36, facecolors="none", edgecolors=INK, zorder=3, label="baseline")
ax.plot(ks, [truth[j] for j in ks], color=INK, linestyle="--", label="true effect (simulator)")
ax.axvline(-0.5, color=MUTED, linewidth=0.8)
ax.set_xlabel("weeks since opening")
ax.set_ylabel("orders per zone-week")
ax.tick_params(labelsize=11)                # larger type: the figure is read on a phone too
ax.legend(loc="upper left", fontsize=11)
save(fig, "event-study-with-truth")
