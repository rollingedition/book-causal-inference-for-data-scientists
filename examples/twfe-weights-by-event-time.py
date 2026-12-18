"""Where TWFE's miss comes from, on the clean rollout. TWFE puts no negative weight on any treated zone-week in this design,
so the miss is not a sign problem. Its weights lean toward the first weeks after an opening: event times 0 to 9 carry a
larger share of the weight than of the treated zone-weeks, and event times 18 to 25 carry much less. The effect is still
ramping in those early weeks. The miss is measured against the ATT, the mean effect over treated zone-weeks. The
expected-outcome lines are the simulator's check, printed only: they run TWFE on expected outcomes, with no draw in them,
and they are not an analysis step. The point the prose draws from it rests on the band lines and the two "only" lines:
the same weights miss by about as much when the effect depends on weeks since opening alone, and hardly at all when it
depends on the cohort alone."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import panels as P, report, staggered as S

panel = P.panel("dark-store-rollout")
y, open_week = panel["y"], panel["open_week"]
tr = S.treated_matrix(open_week, y.shape[1]) > 0             # True on treated zone-weeks
w = S.twfe_cell_weights(tr)                                   # TWFE's weight on each zone-week
k = np.arange(y.shape[1])[None, :] - open_week[:, None]      # event time: weeks since the zone's opening week
mu0, mu1 = panel["mu0"], panel["mu1"]                        # simulator's expected outcomes, printed checks only
diff = mu1 - mu0                                             # the simulator's expected effect in each zone-week
att = float(diff[tr].mean())                                 # the ATT against which every miss is measured

for lo, hi in ((0, 9), (10, 17), (18, 25)):                  # all three cohorts; waves 1 and 2; wave 1 only
    m = tr & (k >= lo) & (k <= hi)
    report.show(f"event times {lo} to {hi}, share of TWFE weight", report.percent(w[m].sum()))
    report.show(f"event times {lo} to {hi}, share of treated zone-weeks", report.percent(m.sum() / tr.sum()))
    report.show(f"event times {lo} to {hi}, true effect (simulator)", report.fixed(diff[m].mean(), 1))
report.show("negative TWFE weights on treated zone-weeks (n)", report.count(int((w[tr] < 0).sum())))


def effect_by(key):
    """TWFE on expected outcomes when each treated zone-week takes the mean effect of its key, relative to the ATT."""
    a = np.zeros_like(diff)
    for v in np.unique(key[tr]):
        m = tr & (key == v)
        a[m] = diff[m].mean()
    return S.twfe_by_hand(mu0 + a, tr)["coef"] / att - 1


# Simulator check, printed only: TWFE on expected outcomes, not an analysis step.
twfe_mu = S.twfe_by_hand(mu1, tr)["coef"]
report.show("TWFE on expected outcomes, simulator (orders per zone-week)", report.fixed(twfe_mu, 2))
report.show("TWFE on expected outcomes, relative to the truth", report.percent(twfe_mu / att - 1))
report.show("effect by event time only, TWFE relative to the truth", report.percent(effect_by(k)))
report.show("effect by cohort only, TWFE relative to the truth",
            report.percent(effect_by(np.broadcast_to(open_week[:, None], diff.shape))))

# Each 2 by 2 comparison's part of the expected miss: its TWFE weight times its expected-outcome gap from the ATT.
rows, _ = S.twfe_decomposition(y, open_week)
part = {}
for r, c in zip(rows, S.comparison_list(open_week, y.shape[1])):
    gap = float((S.comparison_vector(y.shape, c) * mu1).sum()) - att   # simulator check, printed only
    part[r["kind"]] = part.get(r["kind"], 0.0) + r["weight"] * gap
assert abs(sum(part.values()) - (twfe_mu - att)) < 1e-6      # the parts add up to the expected miss
for kind, g in part.items():
    report.show(f"{kind}, share of the expected miss", report.percent(g / (twfe_mu - att)))
    report.show(f"{kind}, part of the expected miss (orders per zone-week)", report.fixed(g, 1))
