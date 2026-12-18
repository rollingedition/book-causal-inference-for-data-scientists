"""Group-time effects on the clean rollout, by hand: each opening cohort's change from the week before it opened, less the
controls' change over the same weeks. The controls are the never-opened zones, the headline here, and the zones not yet
open at that week (with the never-opened zones), the not-yet-treated run. Averaging them by event time and overall gives
an estimate beside the simulator's truth, computed over the same cells. The point the prose draws from it: the lead
sits near zero, and the overall estimate is set beside the truth under each control."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import panels as P, report, staggered as S

panel = P.panel("dark-store-rollout")
y, open_week = panel["y"], panel["open_week"]
sizes = S.cohort_sizes(open_week)                     # zones per opening cohort, 12 each
att = S.group_time_att(y, open_week, control="never")  # {(opening week, week): effect}, base week = opening - 1

# the simulator's effect in the same cells, averaged the same way: the truth beside each estimate
diff = panel["mu1"] - panel["mu0"]
true_cells = {(g, t): float(diff[open_week == g, t].mean()) for (g, t) in att}
event = S.aggregate_event_time(att, sizes)            # {event time: (effect, zone-weeks)}
event_true = S.aggregate_event_time(true_cells, sizes)
overall, zone_weeks = S.overall_att(att, sizes)
overall_true, _ = S.overall_att(true_cells, sizes)
assert abs(overall_true - panel["truth"]["att_overall"]) < 1e-6   # the truth agrees with the simulator's own

report.show("opening cohorts (n)", report.count(len(sizes)))
report.show("zones per cohort (n)", report.count(sizes[52]))
report.show("never-opened control zones (n)", report.count((open_week < 0).sum()))
report.show("base week for every cohort", "the week before it opens")
for g in sorted(sizes):
    for k in (0, 7):                                  # the opening week and seven weeks on
        t = g + k
        if t < y.shape[1]:
            label = f"group opening week {g}, week {t}, event time {k}"
            report.show(f"{label}, effect (orders per zone-week)", report.fixed(att[(g, t)], 2))
            report.show(f"{label}, true effect (simulator)", report.fixed(true_cells[(g, t)], 2))
for k in (-2, 0, 7):
    label = f"event time {k}, all cohorts open at that lag"
    report.show(f"{label}, effect (orders per zone-week)", report.fixed(event[k][0], 2))
    report.show(f"{label}, true effect (simulator)", report.fixed(event_true[k][0], 2))
report.show("overall ATT, treated zone-weeks, effect (orders per zone-week)", report.fixed(overall, 2))
report.show("overall ATT, treated zone-weeks, true effect (simulator)", report.fixed(overall_true, 2))
report.show("overall ATT, relative to the truth", report.percent(overall / overall_true - 1))
att_nyt = S.group_time_att(y, open_week, control="not_yet")   # the same cells, controls not yet open or never opened
overall_nyt, _ = S.overall_att(att_nyt, sizes)
report.show("overall ATT, not-yet-treated and never-opened controls, effect (orders per zone-week)", report.fixed(overall_nyt, 2))
report.show("overall ATT, not-yet-treated and never-opened controls, relative to the truth", report.percent(overall_nyt / overall_true - 1))
