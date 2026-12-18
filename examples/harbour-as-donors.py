"""What the pilot's synthetic control does when the other Harbour zones are let in as donors. The book's fit uses the 32
North and Hill zones; this one uses every zone except the pilot, 47 of them, 15 of which are Harbour and share the
city's couriers with the pilot. Both fit weeks 0 to 39. The point the prose draws from it: the Harbour zones take a
large share of the weight, the pre-period fit improves, and the estimate moves away from the expected effect, because
the simulator gives them a spillover that the donors then copy."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import panels as P
from lib import report, synth, world

s = synth.pilot_setup()
y, pilot, donors, pre, post = (s[k] for k in ("y", "pilot", "donors", "pre", "post"))
city = world.zones().city
allz = np.array([i for i in range(len(y)) if i != pilot])          # every zone but the pilot
harbour = allz[city[allz] == 1]                                    # the other Harbour zones among them

w_book, rmspe_book = synth.fit_weights(y[donors][:, pre].T, y[pilot, pre])
w_all, rmspe_all = synth.fit_weights(y[allz][:, pre].T, y[pilot, pre])
est_book = float((y[pilot, post] - (y[donors].T @ w_book)[post]).mean())
est_all = float((y[pilot, post] - (y[allz].T @ w_all)[post]).mean())

panel = P.panel("dark-store-pilot")
spill = float(panel["tau"][harbour][:, post].mean())               # the simulator's relative spillover, a truth
report.show("donors with the other Harbour zones (n)", report.count(len(allz)))
report.show("other Harbour zones among them (n)", report.count(len(harbour)))
report.show("weight on the other Harbour zones, total", report.fixed(float(w_all[city[allz] == 1].sum()), 3))
report.show("pre-period RMSPE with Harbour donors, orders per zone-week", report.fixed(rmspe_all, 1))
report.show("pre-period RMSPE without them, orders per zone-week", report.fixed(rmspe_book, 1))
report.show("estimate with Harbour donors, gap over weeks 40 to 51, orders per zone-week", report.fixed(est_all, 1))
report.show("estimate without them, gap over weeks 40 to 51, orders per zone-week", report.fixed(est_book, 1))
report.show("planted spillover on the other Harbour zones from week 40", report.percent(spill))
report.show("expected effect (simulator), ATT for the pilot, weeks 40 to 51, orders per zone-week",
            report.fixed(panel["truth"]["att_pilot_post"], 1))

# The same fit on the simulator's noise-free panel: how much of the miss is this draw's noise, not the design's.
mu = panel["mu1"]
w_mu, _ = synth.fit_weights(mu[donors][:, pre].T, mu[pilot, pre])
report.show("estimate on the simulator's noise-free panel, orders per zone-week",
            report.fixed(float((mu[pilot, post] - (mu[donors].T @ w_mu)[post]).mean()), 1))
