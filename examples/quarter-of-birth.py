"""Quarter of birth on the shipped census extract (1930 to 1939 cohorts): OLS, and two-stage least squares with one
instrument (the first quarter of birth) and with 30 instruments (quarter by year of birth, with year dummies as
controls). Each 2SLS estimate is printed with a heteroskedasticity-robust interval, and the one- and 30-instrument
estimates also with an interval and a first-stage statistic clustered by year and quarter of birth (40 clusters). It
prints the partial R-squared of quarter 1 beside its first-stage F. It checks the by-hand coefficients and robust and
clustered standard errors against linearmodels' IV2SLS. The extract has no simulator truth."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import numpy as np

from lib import iv, report
from lib.datasets import quarter_of_birth_arrays
from lib.ols import hc1_ols

y, educ, year, quarter, cell = quarter_of_birth_arrays()   # educ is the endogenous regressor; cell: birth year by quarter
one = np.ones(len(y))

# OLS: log weekly wage on years of schooling, HC1 errors (the naive regression, not an IV estimate)
b_ols, se_ols = hc1_ols(np.column_stack([one, educ]), y)
report.show("n", report.count(len(y)))
report.show("OLS, log weekly wage on years of schooling, HC1 (not the LATE)", iv.with_interval(b_ols[1], se_ols[1]))
report.show("interval method, OLS and robust 2SLS lines", "normal approximation, 1.96 x SE, heteroskedasticity-robust")

# one instrument: an indicator for the first quarter of birth, no controls
q1, exog, instruments = iv.quarter_designs(year, quarter)   # the first-quarter indicator, and quarter by year instruments
one_q = iv.clustered_fit(y, educ, q1, one[:, None], cell)
iv.check_sandwich_against_iv2sls(y, educ, q1, one[:, None], cell)     # asserts against IV2SLS
r2 = iv.partial_r2(educ, q1, one[:, None])
report.show("2SLS, effect of years of schooling, a weighted average (not a LATE (compliers)), one instrument (first quarter), no controls, by hand = IV2SLS",
            iv.with_interval(one_q["b"][1], one_q["s"][1]))
report.show("2SLS, one instrument, clustered by year and quarter of birth (40 clusters)",
            iv.with_interval(one_q["bc"][1], one_q["sc"][1]))
report.show("first-stage F, one instrument, homoskedastic", report.fixed(one_q["f"], 1))
report.show("first-stage F, one instrument, clustered by year and quarter of birth (40 clusters)", report.fixed(one_q["fc"], 1))
report.show("partial R-squared, quarter 1, one instrument", report.fixed(r2, 6))

# thirty instruments: quarter by year of birth, with year dummies as controls
thirty = iv.clustered_fit(y, educ, instruments, exog, cell)
report.show("2SLS, effect of years of schooling, a weighted average (not a LATE (compliers)), 30 instruments (quarter by year), year dummies as controls, robust, by hand",
            iv.with_interval(thirty["b"][-1], thirty["s"][-1]))
report.show("2SLS, 30 instruments, year dummies as controls, clustered by year and quarter of birth (40 clusters)",
            iv.with_interval(thirty["bc"][-1], thirty["sc"][-1]))
report.show("first-stage F, 30 instruments, joint, homoskedastic, " + str(thirty["q"]) + " excluded", report.fixed(thirty["f"], 1))
if thirty["conditioning"] > 1e-8:
    report.show("first-stage F, 30 instruments, clustered by year and quarter of birth (40 clusters)", report.fixed(thirty["fc"], 1))
else:
    report.show("first-stage F, 30 instruments, clustered by year and quarter of birth (40 clusters), not reported",
                "clustered covariance singular with 30 instruments and 40 clusters")

# the check on every eleventh row (about 30,000, covering every year and quarter): by hand against IV2SLS, homoskedastic,
# robust and clustered; IV2SLS with 30 instruments is slow on all rows
sub = slice(None, None, 11)
iv.check_sandwich_against_iv2sls(y[sub], educ[sub], instruments[sub], exog[sub], cell[sub])
