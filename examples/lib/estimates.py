"""The estimates chapter 1's examples share, so the readout uses the same numbers the earlier examples print.

Each reads a scenario's observed columns only (never the planted values). `naive_difference` is the buyers-minus-others
difference with a percentile bootstrap over users. `adjusted_pass` is one OLS fit with HC1 errors: the pass on the
logs, with the controls the caller names (chapter 1's set is pre-period orders, city and platform).
"""
import numpy as np

from lib.bootstrap import bootstrap_interval
from lib.ols import hc1_ols

CONTROLS = ("pre_orders", "city", "platform")  # chapter 1's rough set; chapter 2 checks it against the graph


def naive_difference(logs, stream):
    """Return (estimate, lo, hi): buyers minus others on post-period orders, with a 95% percentile bootstrap over
    users (B = 500) drawn from `stream`. Callers pass the stream of their own example."""
    bought = logs["pass"]
    after = logs["orders"].astype(float)

    def diff(idx):
        y, b = after[idx], bought[idx]
        return y[b].mean() - y[~b].mean()

    estimate = diff(np.arange(len(bought)))
    lo, hi = bootstrap_interval(diff, len(bought), stream, B=500)
    return estimate, lo, hi


def pass_design(logs, controls=CONTROLS):
    """The design matrix and its column names: an intercept, the pass, then the controls. City and platform enter as
    dummies (North and iOS are the bases). Returns (X, names)."""
    n = len(logs["pass"])
    columns = {"intercept": np.ones(n), "pass": logs["pass"].astype(float)}
    for control in controls:
        if control == "pre_orders":
            columns["pre_orders"] = logs["pre_orders"].astype(float)
        elif control == "city":
            columns["city Harbour"] = (logs["city"] == 1).astype(float)
            columns["city Hill"] = (logs["city"] == 2).astype(float)
        elif control == "platform":
            columns["platform Android"] = (logs["platform"] == 1).astype(float)
            columns["platform web"] = (logs["platform"] == 2).astype(float)
        else:
            raise KeyError(f"no dummy or column for control {control!r}")
    names = list(columns)
    return np.column_stack([columns[name] for name in names]), names


def adjusted_pass(logs, controls=CONTROLS):
    """Return (coef, se, lo, hi, names, beta): the OLS pass coefficient with HC1 errors and a 1.96 x SE interval,
    the full coefficient vector and the column names."""
    X, names = pass_design(logs, controls)
    y = logs["orders"].astype(float)
    beta, se = hc1_ols(X, y)
    j = names.index("pass")
    lo, hi = beta[j] - 1.96 * se[j], beta[j] + 1.96 * se[j]
    return beta[j], se[j], lo, hi, names, beta
