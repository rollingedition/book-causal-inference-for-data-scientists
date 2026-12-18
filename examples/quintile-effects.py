"""Effects by quintile of a forest's predicted effect, from doubly robust scores. The forest is fitted on one half of the
users and ranks the other half, so no user's outcome sets the rank it is scored in. Each quintile's estimated effect is the
mean of its users' doubly robust scores, with its standard error, beside the mean of the simulator's true effects. The point
the prose draws from it rests on the standard-error lines: with 2,000 users a quintile's estimate is good to about 0.1 to
0.3 orders, so the estimated gap between the top and bottom quintiles is much smaller than the true gap."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import metalearners as ml, report, world
from lib.choice import fitted_pass_choice
from lib.doubly_robust import book_folds, ml_design

pc = fitted_pass_choice()
ids, true_effect = world.cate_truth("delivery-pass")
assert np.array_equal(ids, pc.logs["user_id"])
X = ml_design(pc.logs)
t = pc.treated.astype(bool)
y = pc.outcome
n = len(y)

split = world.stream("analysis/quintile-effects/split").permutation(n)   # a fixed random half, drawn from a named stream
fit_rows, rank_rows = np.sort(split[: n // 2]), np.sort(split[n // 2:])
forest = ml.causal_forest(X[fit_rows], y[fit_rows], t[fit_rows])        # the forest never sees the users it ranks
predicted = forest.effect(X[rank_rows])

_, mu0, mu1, e = ml.nuisances(X, y, t, book_folds(n))                   # the book's shared cross-fitted nuisances
score = ml.dr_scores(y, t, mu0, mu1, e)[rank_rows]                      # each ranked user's doubly robust score
truth = true_effect[rank_rows]
quintile = ml.quintile_codes(predicted)                                  # 0 lowest predicted effect, 4 highest

report.show("users ranked (n), the other half of the sample", report.count(len(rank_rows)))
se_of = {}
for q in range(5):
    rows = quintile == q
    est, se = ml.quintile_mean_se(score, rows)
    se_of[q] = se
    report.show(f"quintile {q + 1}, users (n)", report.count(rows.sum()))
    report.show(f"quintile {q + 1}, predicted effect (mean), orders per user", report.fixed(predicted[rows].mean(), 3))
    report.show(f"quintile {q + 1}, estimated effect (doubly robust mean), orders per user",
                f"{report.fixed(est, 3)} (standard error {report.fixed(se, 3)})")
    report.show(f"quintile {q + 1}, true effect (simulator), orders per user", report.fixed(truth[rows].mean(), 3))
# the quintiles are disjoint users, so the gap's variance is the sum of the two quintiles' variances
gap_se = np.sqrt(se_of[4] ** 2 + se_of[0] ** 2)
report.show("top minus bottom quintile, estimated effect, orders per user",
            f"{report.fixed(score[quintile == 4].mean() - score[quintile == 0].mean(), 3)} "
            f"(standard error {report.fixed(gap_se, 3)})")
report.show("top minus bottom quintile, true effect (simulator), orders per user",
            report.fixed(truth[quintile == 4].mean() - truth[quintile == 0].mean(), 3))
