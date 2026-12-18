"""Overlap of the propensity scores, the users with no counterpart in the other group, and what trimming to [0.1, 0.9]
keeps. The point the prose draws from it: the corner of low scores (new users who rarely buy) has buyers' counterparts
only thinly, so trimming it is the cost the ATE pays: the true ATE over the users kept is 0.244, against 0.237 over all
users, while the ATT over the buyers kept barely moves."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report
from lib.choice import fitted_pass_choice
from lib.figures import save
from lib.propensity import overlap_summary, plot_overlap

TRIM_LO, TRIM_HI = 0.1, 0.9   # the rule Crump, Hotz, Imbens and Mitnik (2009) propose, as Imbens and Xu (2025) state it

pc = fitted_pass_choice()
t = pc.treated
effect = pc.scenario.planted["effect"]        # the simulator's per-user effect: read for the truth lines only
s = overlap_summary(pc.score, t, TRIM_LO, TRIM_HI)   # who has a counterpart, and who trimming drops
assert s["buyers_above"] > 0 and s["others_below"] > 0, "expected some users outside the overlap"

report.show("overlap of the scores, both groups", f"{report.fixed(s['lo'], 3)} to {report.fixed(s['hi'], 3)}")
report.show("buyers above the overlap (no control with a score that high)", report.count(s["buyers_above"]))
report.show("others below the overlap (no buyer with a score that low)", report.count(s["others_below"]))
report.show(f"trimmed to scores in [{TRIM_LO}, {TRIM_HI}]: users dropped",
            f"{report.count(s['dropped'])} ({report.percent(s['dropped_share'])} of users)")
report.show("buyers dropped by the trim", report.count(s["buyers_dropped"]))
report.show("others dropped by the trim", report.count(s["others_dropped"]))
report.show(f"buyers with a score below {TRIM_LO}", report.count(s["buyers_low"]))
report.show(f"others with a score below {TRIM_LO}", report.count(s["others_low"]))
kept = s["kept"]
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(effect.mean(), 3))
report.show("true effect (simulator), ATE over the users kept after trimming, orders per user",
            report.fixed(effect[kept].mean(), 3))
report.show("true effect (simulator), ATT over the buyers kept after trimming, orders per user",
            report.fixed(effect[kept & t].mean(), 3))
report.show("true effect (simulator), ATT over all buyers, orders per user",
            report.fixed(pc.scenario.truth["ATT"], 3))

save(plot_overlap(pc.score, t, TRIM_LO, TRIM_HI), "overlap-of-scores")
