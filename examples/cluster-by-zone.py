"""The 2 by 2 for the first wave of dark stores, with three standard errors: HC1 treating zone-weeks as independent,
zone-clustered (CR1, from statsmodels and from pyfixest), and a bootstrap that resamples zones. The regression with zone
and week fixed effects gives the 2 by 2 exactly, which the example checks. pyfixest's default CRV1 leaves the zone fixed
effects out of its small-sample correction; counted, it matches statsmodels. The point the prose draws from it: the HC1
error is too small for this design, and clustering by zone matches how the store was assigned."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np
import statsmodels.api as sm
from scipy import stats

from lib import did, report, world
from lib import panels as P

fixed = report.fixed
panel = P.panel("dark-store-rollout")
y, t_zones, c_zones, pre, post, fr = did.first_wave_two_by_two(panel).values()   # wave-1 zones, never-treated, weeks 40 to 59
G = len(t_zones) + len(c_zones)                       # zones: the clusters

# the 2 by 2 by hand, then the same estimate from the regression with zone and week fixed effects
att = did.two_by_two(y, t_zones, c_zones, pre, post)
X, y_reg = did.fixed_effects_design(fr)             # constant, the DiD term in column 1, zone and week dummies
hc1 = sm.OLS(y_reg, X).fit(cov_type="HC1")
cl = sm.OLS(y_reg, X).fit(cov_type="cluster", cov_kwds={"groups": fr["zone"]})
b_pf, se_pf = did.pyfixest_crv1(fr)                   # pyfixest's default small-sample option
_, se_full = did.pyfixest_crv1(fr, "full")            # zone fixed effects counted, as statsmodels counts them
assert abs(hc1.params[1] - att) < 1e-6 and abs(b_pf - att) < 1e-6   # regressions equal the 2 by 2

crit = stats.t.ppf(0.975, G - 1)                      # zones as clusters: t with G - 1 degrees of freedom
lo_b, hi_b = did.zone_bootstrap(lambda t, c: did.two_by_two(y, t, c, pre, post),   # the 2 by 2 on resampled zones
                                t_zones, c_zones, world.stream("analysis/cluster-by-zone/bootstrap"), B=500)
true_att = float((panel["mu1"] - panel["mu0"])[np.ix_(t_zones, post)].mean())

report.show("zones (n)", report.count(G))
report.show("zone-weeks in the regression (n)", report.count(len(y_reg)))
report.show("2 by 2 DiD, ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week", fixed(att, 2))
report.show("true effect (simulator), ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week",
            fixed(true_att, 3))
report.show("standard error, HC1, zone-weeks as independent, statsmodels", fixed(hc1.bse[1], 2))
report.show("standard error, zone-clustered, statsmodels", fixed(cl.bse[1], 2))
report.show("standard error, zone-clustered, by hand (lib.did, CR1)",
            fixed(did.cr1_se(X, y_reg - X @ cl.params, fr["zone"])[1], 2))
report.show("standard error, zone-clustered, pyfixest CRV1, default (zone fixed effects not counted)", fixed(se_pf, 2))
report.show("standard error, zone-clustered, pyfixest CRV1, fixed effects counted", fixed(se_full, 2))
report.show("interval, zone-clustered, statsmodels", report.interval(att - crit * cl.bse[1], att + crit * cl.bse[1], 2))
report.show("interval, zone bootstrap, percentile", report.interval(lo_b, hi_b, 2))
report.show(f"interval, HC1, t with {G - 1} degrees of freedom",
            report.interval(att - crit * hc1.bse[1], att + crit * hc1.bse[1], 2))
report.show("method", f"zone-clustered CR1 standard errors ({G} zones; t with {G - 1} degrees of freedom), "
                       "bootstrap over zones B = 500 within arms; regression from statsmodels and pyfixest equals the 2 by 2")
