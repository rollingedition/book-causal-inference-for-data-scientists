"""Nearest-neighbour matching on the estimated score, one control per buyer, with and without replacement, for the ATT.
The points the prose draws from it: on this sample the matched ATT with replacement lands far below the true ATT, and a
few controls serve many buyers. Matching without replacement, in the order the buyers are listed, leaves the buyers with
the highest scores far from any free non-buyer."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.bootstrap import bootstrap_interval
from lib.choice import fitted_pass_choice
from lib.propensity import match_with_replacement, match_without_replacement, matched_att

pc = fitted_pass_choice()
scenario, t, y, score = pc.scenario, pc.treated, pc.outcome, pc.score

# the matched estimates, on the book's score
att_with = matched_att(y, t, score, replace=True)        # a control may be the match of many buyers
att_without = matched_att(y, t, score, replace=False)   # each control matched at most once, in population order
report.show("matched ATT, nearest neighbour with replacement, orders per user", report.fixed(att_with, 3))
report.show("matched ATT, nearest neighbour without replacement, orders per user", report.fixed(att_without, 3))
report.show("buyers (n)", report.count(t.sum()))
report.show("true effect (simulator), ATT over the buyers, orders per user", report.fixed(scenario.truth["ATT"], 3))

# the interval: a percentile bootstrap over users (B = 500), reusing the fitted scores (not refitted in each draw), with
# matching redone within each resample; the stream is this example's own
def att_on(idx):
    return matched_att(y[idx], t[idx], score[idx], replace=True)

lo, hi = bootstrap_interval(att_on, len(y), world.stream("analysis/match-for-att/bootstrap"), B=500)
report.show("matched ATT, with replacement, interval", f"{report.fixed(att_with, 3)} {report.interval(lo, hi, 3)}")
report.show("interval method", "95% percentile bootstrap over users, B = 500; the scores are not refitted in each draw")
report.show("interval contains the true ATT (simulator)", "yes" if lo <= scenario.truth["ATT"] <= hi else "no")
report.show("distance from the true ATT, orders per user", report.fixed(att_with - scenario.truth["ATT"], 3))

# how concentrated the matches are: the most buyers that one control is matched to
pos = match_with_replacement(score[t], score[~t])
report.show("controls used as a match", report.count(len(np.unique(pos))))
report.show("most buyers matched to one control", report.count(np.bincount(pos).max()))

# why the two versions differ: how far each buyer's match lies in score, for all buyers and for the highest-scoring tenth
ctl = score[~t]
pos_without = match_without_replacement(score[t], ctl)    # buyers in list order, each control used once
gap_with = np.abs(score[t] - ctl[pos])
gap_without = np.abs(score[t] - ctl[pos_without])
assert np.isclose(y[t].mean() - y[~t][pos_without].mean(), att_without), "the gap calculation differs from matched_att"
top = score[t] >= np.quantile(score[t], 0.9)
report.show("buyers matched more than 0.05 away in score, with replacement", report.percent((gap_with > 0.05).mean()))
report.show("buyers matched more than 0.05 away in score, without replacement", report.percent((gap_without > 0.05).mean()))
report.show("mean score gap, highest tenth of buyers, with replacement", report.fixed(gap_with[top].mean(), 3))
report.show("mean score gap, highest tenth of buyers, without replacement", report.fixed(gap_without[top].mean(), 3))
report.show("distance from the true ATT without replacement, orders per user",
            report.fixed(att_without - scenario.truth["ATT"], 3))
