"""Two-way fixed effects on the clean rollout, against the simulator's truth. One pooled coefficient over every zone-week,
from pyfixest and from the book's own double demeaning: the two agree, and both sit well below the effect on treated
zone-weeks. The point the prose draws from it rests on the relative line at the end."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
import pandas as pd
import pyfixest as pf

from lib import panels as P, report, staggered as S

panel = P.panel("dark-store-rollout")
y = panel["y"]                                         # zones by weeks: observed orders
D = S.treated_matrix(panel["open_week"], y.shape[1])   # 1 on treated zone-weeks, every wave from its opening week
truth = panel["truth"]["att_overall"]                  # the simulator's ATT over treated zone-weeks, expected orders

by_hand = S.twfe_by_hand(y, D)                         # double demeaning; standard error clustered by zone
zone, week = np.indices(y.shape)                       # zone and week labels for every zone-week
frame = pd.DataFrame({"orders": y.ravel(), "treated": D.ravel(),
                      "zone": zone.ravel(), "week": week.ravel()})
# one pooled coefficient on `treated`, zone and week fixed effects, errors clustered by zone (CRV1)
fit = pf.feols("orders ~ treated | zone + week", data=frame, vcov={"CRV1": "zone"})
pyfixest_coef, pyfixest_se = float(fit.coef()["treated"]), float(fit.se()["treated"])
assert abs(pyfixest_coef - by_hand["coef"]) < 1e-6     # the two routes give the same coefficient

report.show("zones (n)", report.count(y.shape[0]))
report.show("zone-weeks (n)", report.count(y.size))
report.show("treated zone-weeks (n)", report.count(D.sum()))
report.show("clusters for the standard errors (zones, n)", report.count(y.shape[0]))
report.show("TWFE pooled coefficient, pyfixest (orders per zone-week)", report.fixed(pyfixest_coef, 2))
report.show("TWFE pooled coefficient, by hand (orders per zone-week)", report.fixed(by_hand["coef"], 2))
report.show("standard error, pyfixest, by zone (orders per zone-week)", report.fixed(pyfixest_se, 2))
report.show("standard error, by hand, by zone (orders per zone-week)", report.fixed(by_hand["se"], 2))
report.show("true effect (simulator), ATT over treated zone-weeks (orders per zone-week)", report.fixed(truth, 2))
report.show("TWFE pooled coefficient minus the true effect, relative", report.percent(pyfixest_coef / truth - 1))
