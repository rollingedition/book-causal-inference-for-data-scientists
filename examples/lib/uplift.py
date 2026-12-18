"""Qini curves by hand, for a randomised offer (chapter 5). A ranking orders the users by a score, highest first. The
Qini curve, at each share of users offered, counts the orders gained by offering to that share of all users: the
difference in mean orders between offered and held-out users among them, times their number. So the curve at the budget
is the gain at the budget. The area between that curve and the random-ranking line is the Qini area. This module reads
only observed data; the examples read the simulator's truths themselves.
"""
import numpy as np

from lib import metalearners as ml, report, world
from lib.doubly_robust import book_folds


def qini_curve(score, treated, y, scale="all", group_ties=False):
    """The Qini curve of a ranking: (share, gain). `share` is the share of all users offered, from 0 to 1, and `gain` the
    orders gained by offering to the top k, highest score first. On the all-users scale (the default) the gain at k is
    k times the offered-minus-held-out difference in mean orders among those k users, the scale of `budget_gain`: the
    curve at the budget is the gain at the budget. `scale="offered"` gives N_T(k) times that difference instead, the
    treated users' scale that scikit-uplift uses, for the binary check. Ties are broken by user order, as in
    `budget_gain`. `group_ties=True` offers users with equal scores together, the scikit-uplift convention, and is used
    only for the binary check, so that the two curves match. The curve starts at 0."""
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="stable")
    t = np.asarray(treated)[order].astype(float)
    yy = np.asarray(y, dtype=float)[order]
    k = np.arange(1, len(s) + 1, dtype=float)
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    both = (n_t > 0) & (n_c > 0)                          # the difference needs both arms among the top k
    diff = np.where(both, np.cumsum(t * yy) / np.maximum(n_t, 1) - np.cumsum((1 - t) * yy) / np.maximum(n_c, 1), 0.0)
    per_user = k * diff if scale == "all" else n_t * diff
    cut = np.arange(len(s))
    if group_ties:
        cut = np.concatenate([np.flatnonzero(np.diff(s[order]) != 0), [len(s) - 1]])   # the last user with each score
    return np.concatenate([[0.0], (cut + 1) / len(s)]), np.concatenate([[0.0], per_user[cut]])


def qini_area(share, gain):
    """The area between a Qini curve and the random ranking's line (from 0 to the curve's total gain), in orders. The
    curve's total gain is offering to every user, so the area is measured on the all-users scale of `qini_curve`."""
    return float(np.trapezoid(gain - gain[-1] * share, share))


OFFER_CATEGORICAL = [2, 3]   # the offer's design: columns 2 and 3 are the platform and city codes, read as categories


def offer_test():
    """The discount offer's test users (group "test", 60,000), with their orders and whether each was offered, and each
    ranking's score: the S-, T-, X-, DR- and R-learner effects, fitted on the test's own users, and the pre-period orders
    as a ranking that uses no effect model. Only observed data: the planted effect and the truths are read by the
    examples, beside the estimates they check."""
    w = world.scenario("pass-discount-offer")
    obs = w.observed
    sel = obs["group"] == "test"
    X = np.column_stack([obs["pre_orders"], obs["new"], obs["platform"], obs["city"]]).astype(float)[sel]
    t = obs["offered"][sel].astype(bool)
    y = obs["orders"][sel].astype(float)
    folds = book_folds(len(y))
    _, mu0, mu1, _ = ml.nuisances(X, y, t, folds, categorical=OFFER_CATEGORICAL)
    two_stage = ml.two_stage_learners(X, y, t, folds, categorical=OFFER_CATEGORICAL)
    scores = {
        "S-learner": ml.s_learner(X, y, t, folds, categorical=OFFER_CATEGORICAL),
        "T-learner": ml.t_learner(mu0, mu1),
        "X-learner": two_stage["X-learner"],
        "DR-learner": two_stage["DR-learner"],
        "R-learner": two_stage["R-learner"],
        "pre-period orders": obs["pre_orders"][sel].astype(float),
    }
    return {"y": y, "treated": t, "scores": scores}


def budget_gain(score, treated, y, budget):
    """Orders gained by offering to the top `budget` users of a ranking, from the randomised test: the budget times the
    difference in mean orders between offered and held-out users among those users, with its standard error. Ties are
    broken by user order. Returns (gain, standard error, the users offered, as row indices)."""
    pick = np.argsort(-np.asarray(score, dtype=float), kind="stable")[:budget]
    tt, yy = np.asarray(treated)[pick].astype(bool), np.asarray(y, dtype=float)[pick]
    diff = yy[tt].mean() - yy[~tt].mean()
    se_diff = np.sqrt(yy[tt].var(ddof=1) / tt.sum() + yy[~tt].var(ddof=1) / (~tt).sum())
    return budget * diff, budget * se_diff, pick


def random_fifth_gain(treated, y, budget):
    """Orders gained by offering to a random fifth of the test: the budget times the difference over all users, with its
    standard error. No model: a random fifth has the same expected difference as everyone."""
    tt, yy = np.asarray(treated).astype(bool), np.asarray(y, dtype=float)
    diff = yy[tt].mean() - yy[~tt].mean()
    se_diff = np.sqrt(yy[tt].var(ddof=1) / tt.sum() + yy[~tt].var(ddof=1) / (~tt).sum())
    return budget * diff, budget * se_diff


def gains_in_resample(orders, treated, y, budget, weights):
    """The gain at the budget of each ranking, and of the random fifth, in one resample. `orders` maps each ranking's name to
    its users' positions, best first. `weights` counts how often each user was drawn: a user drawn twice counts twice toward
    the budget. The picks are a ranking's top users up to `budget` units; with all weights 1 they are `budget_gain`'s picks."""
    t, n = np.asarray(treated).astype(bool), len(y)
    yy = np.asarray(y, dtype=float)
    out = {}
    for name, order in orders.items():
        wo = weights[order]
        cum = np.cumsum(wo)
        k = int(np.searchsorted(cum, budget))       # the position at which the budget's units run out
        take = np.zeros(n)
        take[:k] = wo[:k]
        take[k] = budget - (cum[k - 1] if k > 0 else 0.0)   # only part of this user's draws fill the last units
        tt, yo = t[order], yy[order]
        m1 = np.sum(take * tt * yo) / np.sum(take * tt)
        m0 = np.sum(take * (~tt) * yo) / np.sum(take * (~tt))
        out[name] = budget * (m1 - m0)
    out["random 20%"] = budget * (np.sum(weights * t * yy) / np.sum(weights * t)
                                  - np.sum(weights * (~t) * yy) / np.sum(weights * (~t)))
    return out


def paired_bootstrap(orders, treated, y, budget, B, rng):
    """Paired bootstrap over test users: B draws, each resampling the users with replacement and recomputing
    every ranking's gain and the random fifth's in that same resample, so differences between them share their users.
    Returns (point, draws): the gains on the test as it is, and a dict of B draws per name. The standard error of a
    difference is the standard deviation of its draws."""
    n = len(y)
    draws = {name: np.empty(B) for name in list(orders) + ["random 20%"]}
    for b in range(B):
        weights = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)
        for name, g in gains_in_resample(orders, treated, y, budget, weights).items():
            draws[name][b] = g
    return gains_in_resample(orders, treated, y, budget, np.ones(n)), draws


def gain_text(gain, se):
    """A gain with its standard error, to whole orders: "gain (standard error se)"."""
    return f"{report.fixed(gain, 0)} (standard error {report.fixed(se, 0)})"


def paired_text(point, draws, name, base):
    """A ranking's gain minus a base ranking's, from the paired bootstrap, to whole orders: "difference (paired standard
    error se)", where the standard error is over the draws, which share their users."""
    se = np.std(draws[name] - draws[base], ddof=1)
    return f"{report.fixed(point[name] - point[base], 0)} (paired standard error {report.fixed(se, 0)})"


def binary_qini(score, treated, yb):
    """The Qini ratio of a ranking for a 0/1 outcome yb, by hand and from scikit-uplift: (hand, library). The hand curve
    uses scikit-uplift's scale and tie convention, so the two must agree, and an assert checks that they do."""
    from sklift.metrics import perfect_qini_curve, qini_auc_score

    x_p, y_p = perfect_qini_curve(yb, treated, negative_effect=True)   # scikit-uplift's optimum, the normaliser
    perfect = qini_area(x_p / x_p[-1], y_p)                             # scikit-uplift counts users, not shares
    share, gain = qini_curve(score, treated, yb, scale="offered", group_ties=True)
    hand = qini_area(share, gain) / perfect
    library = qini_auc_score(yb, score, treated, negative_effect=True)
    assert abs(hand - library) < 1e-9, "the hand Qini curve differs from scikit-uplift"
    return hand, library


def plot_qini(curves):
    """Chapter 5's Qini figure: the true effect dashed and dark, the learners in muted grey with a line style each, the
    random ranking dotted, and the budget marked at 20%. `curves` maps each ranking to its (share, gain). Returns the
    figure; every curve ends at the gain from offering to everyone, which all rankings share."""
    from lib.figures import ACCENT, INK, MUTED, new_figure

    fig, ax = new_figure(height=4.0)
    total = curves["DR-learner"][1][-1]
    ax.plot([0, 1], [0, total], color=MUTED, linestyle=":", linewidth=1, label="random ranking")
    styles = {"S-learner": "-", "T-learner": (0, (1, 1)), "X-learner": "-.", "DR-learner": (0, (5, 2)),
              "R-learner": (0, (3, 1, 1, 1)), "pre-period orders": "-"}
    for name, (x, g) in curves.items():
        keep = np.unique(np.linspace(0, len(x) - 1, 201).astype(int))   # 200 steps: the shape, in a file small enough to serve
        if name.startswith("true"):
            ax.plot(x[keep], g[keep], color=INK, linestyle=(0, (6, 2)), linewidth=2, label=name)
        else:
            ax.plot(x[keep], g[keep], color=ACCENT if name == "pre-period orders" else MUTED,
                    linestyle=styles[name], linewidth=1.3, label=name)
    ax.axvline(0.2, color=MUTED, linewidth=0.6, label="20% budget")
    ax.set_xlabel("share of all test users offered, highest score first")
    ax.set_ylabel("orders gained, all test users")
    ax.tick_params(labelsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)   # below the axes, clear of the curves
    return fig
