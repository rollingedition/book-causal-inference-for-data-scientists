"""DoWhy's propensity-score matching and weighting estimators, fed the book's own scores, beside the book's estimates.
The point the prose draws from it: the two libraries agree to the printed decimals once they are given the same score
and the same target. DoWhy's matching ATE matches each buyer to a non-buyer and each non-buyer to a buyer, so it is a
nearest-neighbour estimate of the ATE, and it differs from the book's IPW ATE because the estimator differs."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report
from lib.choice import dowhy_model, fitted_pass_choice
from lib.propensity import att_weights, ate_weights, clip_scores, matched_att, weighted_difference

pc = fitted_pass_choice()
scenario, t, y, score = pc.scenario, pc.treated, pc.outcome, pc.score

# the book's estimates on the same score
book_match_att = matched_att(y, t, score, replace=True)
book_w_att = weighted_difference(y, t, att_weights(score, t))
book_w_ate = weighted_difference(y, t, ate_weights(score, t))
book_clipped = weighted_difference(y, t, ate_weights(clip_scores(score, 0.05, 0.95), t))

# DoWhy over the same rows, with the book's score in the column DoWhy reads
model, estimand = dowhy_model(pc)

def dowhy(method, target, **extra):
    """DoWhy's estimate for one method and target: target_units is an argument of estimate_effect, not of the method."""
    params = dict(propensity_score_column="propensity_score", **extra)
    return float(model.estimate_effect(estimand, method_name=method, target_units=target, method_params=params).value)

dw_match_att = dowhy("backdoor.propensity_score_matching", "att")
dw_match_ate = dowhy("backdoor.propensity_score_matching", "ate")
dw_w_att = dowhy("backdoor.propensity_score_weighting", "att", min_ps_score=0.0, max_ps_score=1.0)
dw_w_ate = dowhy("backdoor.propensity_score_weighting", "ate", min_ps_score=0.0, max_ps_score=1.0)
dw_clipped = dowhy("backdoor.propensity_score_weighting", "ate")   # DoWhy's own default: clip to [0.05, 0.95]

report.show("matching, ATT: book | DoWhy", f"{report.fixed(book_match_att, 3)} | {report.fixed(dw_match_att, 3)}")
report.show("weighting, ATT (unclipped): book | DoWhy", f"{report.fixed(book_w_att, 3)} | {report.fixed(dw_w_att, 3)}")
report.show("weighting, ATE (unclipped): book | DoWhy", f"{report.fixed(book_w_ate, 3)} | {report.fixed(dw_w_ate, 3)}")
report.show("weighting, ATE clipped to [0.05, 0.95]: book | DoWhy default",
            f"{report.fixed(book_clipped, 3)} | {report.fixed(dw_clipped, 3)}")
report.show("matching, DoWhy's ATE (the size-weighted ATT and ATC matches)",
            report.fixed(dw_match_ate, 3))
report.show("true effect (simulator), ATT over the buyers, orders per user", report.fixed(scenario.truth["ATT"], 3))
report.show("true effect (simulator), ATE over all users, orders per user", report.fixed(scenario.truth["ATE"], 3))

# agreement: the same definitions give the same numbers, to the precision of floating point
assert abs(book_match_att - dw_match_att) < 1e-9, "matching ATT differs from DoWhy's"
assert abs(book_w_att - dw_w_att) < 1e-9, "weighting ATT differs from DoWhy's"
assert abs(book_w_ate - dw_w_ate) < 1e-9, "weighting ATE differs from DoWhy's"
assert abs(book_clipped - dw_clipped) < 1e-9, "clipped weighting ATE differs from DoWhy's"
report.show("agreement, matching ATT and weighting ATT and ATE, to 1e-9", "yes")
