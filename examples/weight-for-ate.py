"""Inverse probability weights for the ATE, stabilised and normalised, with a bootstrap interval, the largest weights of
each kind, what clipping at 0.05 and 0.95 costs, and the ATE and ATT over the users kept after trimming to [0.1, 0.9].
The point the prose draws from it: the ATE weights are large where buyers are rare, so the ATE is the estimate the
corner of low scores pushes around. Its largest weight (on a buyer with a score near zero) is several times the ATT's
largest (on a control with a score near one); the two truths are close (0.237 and 0.245), so the gap between the
estimates is noise and overlap, not the difference between the estimands."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.bootstrap import bootstrap_interval
from lib.choice import fitted_pass_choice
from lib.propensity import ate_weights, att_weights, clip_scores, trim_mask, weighted_difference

pc = fitted_pass_choice()
scenario, t, y, score = pc.scenario, pc.treated, pc.outcome, pc.score
effect = scenario.planted["effect"]        # the simulator's per-user effect: read for the truth lines only

# the ATE: stabilised, normalised weights over every user
w_ate = ate_weights(score, t)
ate = weighted_difference(y, t, w_ate)
lo, hi = bootstrap_interval(lambda idx: weighted_difference(y[idx], t[idx], ate_weights(score[idx], t[idx])),
                            len(y), world.stream("analysis/weight-for-ate/bootstrap"), B=500)
report.show("IPW ATE, stabilised and normalised, orders per user", f"{report.fixed(ate, 3)} {report.interval(lo, hi, 3)}")
report.show("interval method", "95% percentile bootstrap over users, B = 500; the scores are not refitted in each draw")
report.show("true effect (simulator), ATE over all users, orders per user",
            report.fixed(scenario.truth["ATE"], 3))

# the largest weight of each kind, with the score it sits at
w_att = att_weights(score, t)
i_ate = int(np.argmax(w_ate))
i_att = int(np.argmax(np.where(t, 0.0, w_att)))   # the largest ATT weight, on a control (the buyers all weigh 1)
report.show("largest ATE weight (a buyer)", f"{report.fixed(w_ate[i_ate], 2)} at score {report.fixed(score[i_ate], 3)}")
report.show("largest ATT weight (a control)", f"{report.fixed(w_att[i_att], 2)} at score {report.fixed(score[i_att], 3)}")
assert t[i_ate] and not t[i_att], "the largest ATE weight should sit on a buyer, the largest ATT weight on a control"

# the ATT by weighting, for comparison: buyers keep weight 1, controls take score / (1 - score)
att_w = weighted_difference(y, t, w_att)
report.show("IPW ATT, controls weighted by score / (1 - score), orders per user", report.fixed(att_w, 3))
report.show("true effect (simulator), ATT over the buyers, orders per user", report.fixed(scenario.truth["ATT"], 3))

# what clipping costs: the score pulled into [0.05, 0.95] (DoWhy's default), every user kept
clipped = weighted_difference(y, t, ate_weights(clip_scores(score, 0.05, 0.95), t))
report.show("IPW ATE with scores clipped to [0.05, 0.95], orders per user", report.fixed(clipped, 3))
report.show("change from clipping, orders per user", report.fixed(clipped - ate, 3))

# trimming instead: drop users outside [0.1, 0.9], then the same ATE over the users kept
kept = trim_mask(score, 0.1, 0.9)
trimmed = weighted_difference(y[kept], t[kept], ate_weights(score[kept], t[kept]))
report.show("IPW ATE after trimming to [0.1, 0.9], users kept", report.count(kept.sum()))
report.show("IPW ATE after trimming, orders per user", report.fixed(trimmed, 3))
report.show("true effect (simulator), ATE over the users kept after trimming, orders per user",
            report.fixed(effect[kept].mean(), 3))
report.show("largest ATE weight after trimming", report.fixed(ate_weights(score[kept], t[kept]).max(), 2))
