"""The observational methods against a randomised benchmark, on the discount offer. The point the prose draws from it: the
observational estimates and the benchmark target the same ATT among redeemers, and the benchmark's interval is the wider one."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import report, world
from lib.bootstrap import bootstrap_interval
from lib.doubly_robust import ratio_bootstrap, redeemer_comparison

sc = world.scenario("pass-discount-offer")
obs = sc.observed
c = redeemer_comparison(obs)                 # redeemers against every outside user, as each method sees them
t, terms = c["t"], c["terms"]
lo_aipw, hi_aipw = ratio_bootstrap(terms, t.astype(float), world.stream("analysis/lalonde-on-the-app/bootstrap-aipw"), B=500)

# the randomised benchmark: within the test only, offered against held out, over take-up
test_idx = np.flatnonzero(obs["group"] == "test")
off_t = obs["offered"].astype(bool)[test_idx]
y_t = obs["orders"].astype(float)[test_idx]
red_t = obs["redeemed"].astype(bool)[test_idx]
itt, take_up = y_t[off_t].mean() - y_t[~off_t].mean(), red_t[off_t].mean()
benchmark = itt / take_up

def benchmark_on(idx):
    """The benchmark re-computed on a resample of the test users (positions into test_idx)."""
    o, yy, rr = off_t[idx], y_t[idx], red_t[idx]
    return (yy[o].mean() - yy[~o].mean()) / rr[o].mean()

lo_b, hi_b = bootstrap_interval(benchmark_on, len(test_idx), world.stream("analysis/lalonde-on-the-app/bootstrap-benchmark"), B=500)

report.show("outside users (n)", report.count(int((~t).sum())))
report.show("test users offered (n)", report.count(int(off_t.sum())))
report.show("naive difference, redeemers minus outside users (not an ATT), orders per user", report.fixed(c["naive"], 3))
report.show("ATT among redeemers, regression, orders per user", report.fixed(c["regression"], 2))
report.show("ATT among redeemers, IPW, orders per user", report.fixed(c["ipw"], 2))
report.show("ATT among redeemers, AIPW (cross-fitted), orders per user",
            f"{report.fixed(c['aipw'], 2)} {report.interval(lo_aipw, hi_aipw, 2)}")
report.show("take-up among offered test users", report.percent(take_up))
report.show("randomised benchmark, ITT over take-up (ATT among redeemers), orders per user",
            f"{report.fixed(benchmark, 2)} {report.interval(lo_b, hi_b, 2)}")
report.show("benchmark interval width over AIPW interval width", report.fixed((hi_b - lo_b) / (hi_aipw - lo_aipw), 1))
report.show("true effect (simulator), ATT among redeemers, orders per user", report.fixed(sc.truth["ATT redeemers"], 3))
report.show("true effect (simulator), ITT of the offer over all offered users, orders per user",
            report.fixed(sc.truth["ITT offered (orders)"], 3))
report.show("interval method", "95% percentile bootstrap over users, B = 500; AIPW resamples cross-fitted scores; "
            "the benchmark resamples test users")
report.show("benchmark assumptions", "one-sided (no one redeems without an offer); the offer acts on orders only through "
            "redeeming")
