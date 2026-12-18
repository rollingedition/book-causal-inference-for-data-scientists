"""Every estimator from chapters 1 to 4 on the same users, in the clean world and in the hidden-household world, each
printed beside the simulator's true ATT. The point the prose draws from it: adjusting for what was logged leaves a bias
in both worlds, and the hidden household changes each estimator's bias by a different amount. In the hidden world every
bias is positive. The truths are read from the scenario only to print beside the estimates; no estimator sees them."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report
from lib.choice import fitted_pass_choice
from lib.doubly_robust import book_folds
from lib.figures import ACCENT, INK, MUTED, new_figure, save
from lib.sensitivity import att_estimates, bias_share

WORLDS = [("clean world", "delivery-pass"), ("hidden-household world", "delivery-pass-hidden")]


results = {}
for label, name in WORLDS:
    pc = fitted_pass_choice(name)
    truth = pc.scenario.truth["ATT"]
    rows = att_estimates(pc, book_folds(len(pc.outcome)))
    results[label] = (truth, rows)
    report.show(f"{label}, true effect (simulator), ATT over the buyers, orders per user", report.fixed(truth, 3))
    for estimator, value in rows:
        report.show(f"{label}, {estimator}, estimate, orders per user", report.fixed(value, 3))
        report.show(f"{label}, {estimator}, bias (estimate minus truth), orders per user",
                    report.fixed(value - truth, 3))

# the share of the hidden world's doubly robust estimate that is bias, from the printed lines above
hidden_truth, hidden_rows = results["hidden-household world"]
aipw_hidden = dict(hidden_rows)["AIPW, cross-fitted learners, ATT"]
report.show("hidden-household world, AIPW, ATT, share of its estimate that is bias",
            report.percent(bias_share(aipw_hidden, hidden_truth)))

# the household changes the true effect as well as the choice: the two truths differ, so each world is read against its own
clean_truth, clean_rows = results["clean world"]
report.show("hidden world truth minus clean world truth, ATT, orders per user",
            report.fixed(hidden_truth - clean_truth, 3))

# the figure: each estimator's estimate in both worlds, against that world's true ATT (a dashed line)
fig, axes = new_figure(columns=2, sharex=False)
names = [name for name, _ in hidden_rows]
for ax, (label, _) in zip(axes, WORLDS):
    truth, rows = results[label]
    ys = np.arange(len(rows))[::-1]
    ax.axvline(truth, color=INK, linestyle="--", linewidth=1)
    ax.scatter([value for _, value in rows], ys, color=ACCENT if label.startswith("hidden") else MUTED, zorder=3)
    ax.set_title(f"{label.replace('hidden-household', 'hidden')}, true ATT {truth:.3f}", color=INK, fontsize=9)
    ax.set_yticks(ys, names, fontsize=9)
    ax.tick_params(labelleft=ax is axes[0])                      # the same rows: the names are read once, on the left
    ax.set_xlabel("orders per user, ATT", color=INK, fontsize=9)
save(fig, "bias-from-the-household")
