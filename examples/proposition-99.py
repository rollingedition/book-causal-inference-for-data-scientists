"""California's per-capita cigarette sales against a synthetic California, from the CDC table. The donor pool is the 38
states that Abadie, Diamond and Hainmueller (2010) keep (their exclusions are in lib/synth.py). The design is
outcome-only, with no covariates, so the weights are not theirs. Weights are fitted to 1970 to 1988; the gap after 1988
is the effect. California's post/pre fit ratio is ranked against the placebo states for two windows, 1989 to 2000 (the
window the donor screen covers) and 1989 to 2019, as in Abadie, Diamond and Hainmueller (2010), where each placebo
state's control is built from the other 37 donors and California."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, synth

s = synth.cdc_setup()
M, names, years = s["M"], s["names"], s["years"]     # 38 donors, then California in the last row
Y0, ca, donors = M[:-1], M[-1], names[:-1]
pre = np.flatnonzero((years >= 1970) & (years <= 1988))
post = np.flatnonzero(years >= 1989)
early = np.flatnonzero((years >= 1989) & (years <= 2000))
late = np.flatnonzero((years >= 2001) & (years <= 2019))

w, rmspe = synth.fit_weights(Y0[:, pre].T, ca[pre])
syn = Y0.T @ w
gap = ca - syn
n_units = len(M)

report.show("design", "outcome-only, no covariates, so the weights are not Abadie et al.'s")
report.show("donors (n)", report.count(len(donors)))
report.show("excluded units, programmes or tax rises in 1989 to 2000", ", ".join(s["excluded"]))
report.show("donors with weight above 0.001 (n)", report.count(int((w > 0.001).sum())))
report.show("pre-period RMSPE, packs per capita", report.fixed(rmspe, 2))
report.show("gap, 1989 to 2000, mean, packs per capita", report.fixed(float(gap[early].mean()), 2))
report.show("gap, 2001 to 2019, mean, packs per capita", report.fixed(float(gap[late].mean()), 2))
report.show("mean gap as a percent of the mean synthetic control, 1989 to 2000",
            report.percent(float(gap[early].mean() / syn[early].mean())))
report.show("mean gap as a percent of the mean synthetic control, 2001 to 2019",
            report.percent(float(gap[late].mean() / syn[late].mean())))

# Placebo in space: each state, California included, gets a control from the other states in the pool. California is the
# last row of M; its ratio is removed from the placebo ratios and ranked among all units, 1 being the largest.
for label, rows in (("1989 to 2000", early), ("1989 to 2019", post)):
    placebo = synth.placebo_ratios(M, pool=np.arange(n_units), pre=pre, post=rows)
    ca_ratio = placebo.pop(n_units - 1)
    rank = 1 + sum(r > ca_ratio for r in placebo.values())
    top = max(placebo, key=lambda i: (placebo[i], names[i]))
    report.show(f"California post/pre RMSPE ratio, {label}", report.fixed(ca_ratio, 2))
    report.show(f"largest placebo ratio, {label}, {names[top]}", report.fixed(placebo[top], 2))
    report.show(f"California rank among {n_units} units, {label} (1 is largest)", report.count(rank))
    report.show(f"permutation p, {label}", report.p_value(rank / n_units))

report.show("placebo donors (n)", report.count(n_units - 1))
report.show(f"smallest permutation p this design can give, 1 over {n_units}", report.fixed(1 / n_units, 3))
