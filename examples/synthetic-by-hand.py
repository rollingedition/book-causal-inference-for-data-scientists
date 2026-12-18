"""The pilot zone against its synthetic control, fitted by hand: non-negative weights on the 32 North and Hill zones
that sum to one, fitted to weeks 0 to 39 only. It prints the top weights, the pre-period error as a share of the pilot's
level, and the post-period gap beside the simulator's expected effect. It also prints the equal-weight average of the
same donors, to show what the design avoids. The point the prose draws from it: the gap over weeks 40 to 51 is the
estimate, and it stands only if the pre-period fit is tight, which the printed share shows."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import panels as P, report, synth
from lib.figures import ACCENT, INK, MUTED, new_figure, save

s = synth.pilot_setup()
y, zone, pilot, donors, pre, post = (s[k] for k in ("y", "zone", "pilot", "donors", "pre", "post"))
w, rmspe = synth.fit_weights(y[donors][:, pre].T, y[pilot, pre])   # the weights see weeks 0 to 39 only
synthetic = y[donors].T @ w                                         # every week, from the same weights
level = float(y[pilot, pre].mean())
est = float((y[pilot] - synthetic)[post].mean())

w_eq = np.full(len(donors), 1 / len(donors))                        # the equal-weight average, for contrast
gap_eq = y[pilot] - y[donors].T @ w_eq


order = sorted(range(len(donors)), key=lambda j: (-w[j], zone[donors[j]]))   # weight, then name, for ties
report.show("donors (n)", report.count(len(donors)))
report.show("donors with weight above 0.001 (n)", report.count(int((w > 0.001).sum())))
for j in order[:5]:
    report.show(f"weight on {zone[donors[j]]}", report.fixed(w[j], 3))
report.show("pilot, mean orders per zone-week, weeks 0 to 39", report.fixed(level, 1))
report.show("pre-period RMSPE, orders per zone-week", report.fixed(rmspe, 1))
report.show("pre-period RMSPE, percent of the pilot's level", report.percent(rmspe / level))
report.show("estimate, gap over weeks 40 to 51, orders per zone-week", report.fixed(est, 1))
report.show("estimate, relative to the synthetic control", report.percent(est / float(synthetic[post].mean())))
report.show("equal-weight average of the donors, pre-period RMSPE, orders per zone-week",
            report.fixed(synth.rmspe(y[pilot], y[donors].T, w_eq, rows=pre), 1))
report.show("equal-weight average of the donors, estimate, gap over weeks 40 to 51, orders per zone-week",
            report.fixed(float(gap_eq[post].mean()), 1))
report.show("expected effect (simulator), ATT for the pilot, weeks 40 to 51, orders per zone-week",
            report.fixed(P.panel("dark-store-pilot")["truth"]["att_pilot_post"], 1))
report.show("expected effect (simulator), relative, weeks 40 to 51",
            report.percent(P.panel("dark-store-pilot")["truth"]["att_pilot_post_rel"]))

fig, ax = new_figure()   # the pilot against its synthetic control over all 52 weeks
ax.plot(s["week"], y[pilot], color=ACCENT, label="pilot zone")
ax.plot(s["week"], synthetic, color=INK, linestyle="--", label="synthetic control")
ax.axvline(P.PILOT_OPEN, color=MUTED, linewidth=0.8)
ax.set_xlabel("week")
ax.set_ylabel("orders per zone-week")
ax.legend(loc="lower left")
save(fig, "pilot-against-synthetic")
