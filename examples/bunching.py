"""Bunching at the free-delivery line, and the density test at the line by hand (lib/rd.py). It counts the observed baskets
from 3,400 to 3,999 cents and from 4,000 to 4,149 cents, and the simulator's natural baskets in the upper band before any
top-up. The density test runs on the observed baskets, then on the natural baskets, which have no jump, as the check
that the test is quiet when nothing bunches. Each log density ratio comes with its bootstrap interval over users and a
p-value from the normal approximation."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import rd, report, world

LINE = world.LINE_CENTS
BANDWIDTH = 400          # cents on each side of the line
w = world.scenario("free-delivery-line")
x = w.observed["basket_cents"].astype(float)        # the observed baskets, with the top-ups
natural = w.planted["natural"].astype(float)        # the simulator's baskets before any top-up (a truth, printed only)

below = np.count_nonzero((x >= 3400) & (x < LINE))
above = np.count_nonzero((x >= LINE) & (x < 4150))
report.show("observed baskets from 3,400 to 3,999 cents (n)", report.count(below))
report.show("observed baskets from 4,000 to 4,149 cents (n)", report.count(above))
report.show("true natural baskets from 4,000 to 4,149 cents (simulator, before top-ups)",
            report.count(np.count_nonzero((natural >= LINE) & (natural < 4150))))

obs = rd.density_jump(x, LINE, BANDWIDTH, world.stream("analysis/bunching/density-observed"), reps=500)
lo, hi = obs["theta"] - rd.Z95 * obs["se"], obs["theta"] + rd.Z95 * obs["se"]
report.show("density test with the bunchers, log density ratio at 4,000 cents, bandwidth 400 cents",
            f"{report.fixed(obs['theta'], 3)} {report.interval(lo, hi, 3)} {report.p_value(obs['p'])}")

nat = rd.density_jump(natural, LINE, BANDWIDTH, world.stream("analysis/bunching/density-natural"), reps=500)
lo, hi = nat["theta"] - rd.Z95 * nat["se"], nat["theta"] + rd.Z95 * nat["se"]
report.show("density test without the bunchers (simulator), log density ratio at 4,000 cents",
            f"{report.fixed(nat['theta'], 3)} {report.interval(lo, hi, 3)} {report.p_value(nat['p'])}")
report.show("true jump in the density (simulator), natural baskets, log ratio", report.fixed(0.0, 3))
