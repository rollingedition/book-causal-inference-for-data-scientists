"""The TWFE estimate on the clean rollout, split into the 2 by 2 comparisons it is made of. Each comparison has a weight,
found by solving for the weights that rebuild TWFE from the comparisons; the weights sum to one, and here, where the effect
grows, each comparison that uses an already-treated zone as its control gets a negative estimate. The point the prose draws from it: the
already-treated comparisons carry a small share of the weight, and their estimates are negative."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import panels as P, report, staggered as S
from lib.figures import ACCENT, INK, MUTED, new_figure, save

panel = P.panel("dark-store-rollout")
y, open_week = panel["y"], panel["open_week"]
truth = panel["truth"]["att_overall"]               # the true ATT over treated zone-weeks, for the figure's line

rows, gap = S.twfe_decomposition(y, open_week)      # weights and 2 by 2 estimates, from the outcomes only
assert gap < 1e-9                                   # the weighted comparisons rebuild the TWFE weights exactly
total = sum(r["weight"] * r["estimate"] for r in rows)
assert abs(sum(r["weight"] for r in rows) - 1.0) < 1e-9
assert abs(total - S.twfe_by_hand(y, S.treated_matrix(open_week, y.shape[1]))["coef"]) < 1e-6


def opens(g):
    return f"zones opening week {g}"

order = {"treated against never": 0, "earlier against later": 1, "later against already treated": 2}
rows.sort(key=lambda r: (order[r["kind"]], int(open_week[r["treated"][0]]), int(open_week[r["control"][0]])))
for i, r in enumerate(rows, start=1):
    t_g, c_g = int(open_week[r["treated"][0]]), int(open_week[r["control"][0]])
    control = "never opened" if c_g < 0 else opens(c_g)
    label = f"{i}. {r['kind']}, {opens(t_g)}, control {control}"
    report.show(f"{label}, share of TWFE weight", report.percent(r["weight"]))
    report.show(f"{label}, estimate (orders per zone-week)", report.fixed(r["estimate"], 2))

already = sum(r["weight"] for r in rows if r["kind"] == "later against already treated")
report.show("sum of the weights", report.fixed(sum(r["weight"] for r in rows), 3))
report.show("share of TWFE weight on already-treated controls", report.percent(already))
report.show("true effect (simulator), ATT over treated zone-weeks (orders per zone-week)", report.fixed(truth, 2))

fig, ax = new_figure(height=3.4)
for r in rows:
    bad = r["kind"] == "later against already treated"
    ax.scatter(100 * r["weight"], r["estimate"], s=38, color=ACCENT if bad else MUTED, zorder=3)
ax.axhline(truth, color=INK, linestyle="--", label="true effect (simulator)")
ax.axhline(0, color=INK, linewidth=0.6)
ax.set_xlabel("share of the TWFE weight (%)")
ax.set_ylabel("estimate, orders per zone-week")
ax.scatter([], [], color=ACCENT, label="control already treated")
ax.scatter([], [], color=MUTED, label="other comparisons")
ax.legend(loc="center right", fontsize=9)
save(fig, "twfe-comparisons")
