"""The imputation estimator on the clean rollout: zone and week effects fitted on untreated zone-weeks only, each treated
zone-week's effect as its outcome minus the imputed untreated outcome. The effects are averaged by event time, the
overall ATT is computed by hand from those rows, and pyfixest's did2s is printed beside it. The point the prose draws
from it: the overall estimate is within about 3 percent of the truth, and did2s gives the same value to two decimals."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
import pandas as pd
import pyfixest as pf

from lib import panels as P, report, staggered as S

panel = P.panel("dark-store-rollout")
y, open_week = panel["y"], panel["open_week"]
D = S.treated_matrix(open_week, y.shape[1])
truth = panel["truth"]

tau = S.impute_effects(y, open_week)                  # treated zone-weeks: outcome minus imputed untreated outcome
rows = S.imputation_event_rows(tau, open_week)        # {event time: (effect, zone-weeks)}
zone_weeks = sum(n for _, n in rows.values())
overall = sum(m * n for m, n in rows.values()) / zone_weeks   # by hand, from the event-time rows
assert abs(overall - np.nanmean(tau)) < 1e-9          # the same as the mean over every treated zone-week

zone, week = np.indices(y.shape)
frame = pd.DataFrame({"orders": y.ravel(), "treated": D.ravel(), "zone": zone.ravel(), "week": week.ravel()})
# the two-stage estimator: untreated zone-weeks fix the zone and week effects, then the treated coefficient
did2s = pf.did2s(frame, yname="orders", first_stage="~ 0 | zone + week", second_stage="~ treated",
                 treatment="treated", cluster="zone")
did2s_coef = float(did2s.coef()["treated"])

report.show("treated zone-weeks (n)", report.count(zone_weeks))
for k in (0, 7, 16):                                  # the opening week, a week and a half later, and the mid-run lag
    m, n = rows[k]
    report.show(f"event time {k}, effect (orders per zone-week)", report.fixed(m, 2))
    report.show(f"event time {k}, zone-weeks (n)", report.count(n))
    report.show(f"event time {k}, true effect (simulator)", report.fixed(truth[f"att_event_{k:02d}"], 2))
report.show("overall ATT, imputation, by hand (orders per zone-week)", report.fixed(overall, 2))
report.show("overall ATT, pyfixest did2s (orders per zone-week)", report.fixed(did2s_coef, 2))
report.show("true effect (simulator), ATT over treated zone-weeks (orders per zone-week)",
            report.fixed(truth["att_overall"], 2))
report.show("imputation overall, relative to the truth", report.percent(overall / truth["att_overall"] - 1))
report.show("did2s, relative to the truth", report.percent(did2s_coef / truth["att_overall"] - 1))
