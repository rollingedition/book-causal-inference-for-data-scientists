"""Where the pilot zone ranks among placebo zones. Each of the 32 North and Hill zones is treated in turn as if it had
opened, with a synthetic control from the other 31; the pilot gets one from all 32. Each unit's post/pre RMSPE ratio
is then ranked. The point the prose draws from it: the pilot ranks first of 33, and the smallest permutation p this
design can give is 1 over 33."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report, synth

s = synth.pilot_setup()
y, zone, pilot, donors, pre, post = (s[k] for k in ("y", "zone", "pilot", "donors", "pre", "post"))

# A placebo donor's control leaves out the pilot: the pilot is treated after week 40 and would sit inside it.
ratios = synth.placebo_ratios(y, pool=donors, pre=pre, post=post)
w, _ = synth.fit_weights(y[donors][:, pre].T, y[pilot, pre])
pilot_ratio = synth.rmspe(y[pilot], y[donors].T, w, rows=post) / synth.rmspe(y[pilot], y[donors].T, w, rows=pre)

n_units = len(ratios) + 1
rank = 1 + sum(r > pilot_ratio for r in ratios.values())     # 1 is the largest ratio
top = max(ratios, key=lambda i: (ratios[i], zone[i]))       # the largest placebo, ties by name
gap = float((y[pilot, post] - y[donors].T[post] @ w).mean())

report.show("units ranked (pilot and placebo donors, n)", report.count(n_units))
report.show("pilot post/pre RMSPE ratio", report.fixed(pilot_ratio, 2))
report.show(f"largest placebo ratio, {zone[top]}", report.fixed(ratios[top], 2))
report.show(f"pilot rank among {n_units} units (1 is largest)", report.count(rank))
report.show("smallest permutation p this design can give, 1 over the units", report.fixed(1 / n_units, 3))
report.show("estimate, gap over weeks 40 to 51, orders per zone-week", report.fixed(gap, 1))
