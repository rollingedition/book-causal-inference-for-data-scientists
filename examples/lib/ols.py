"""Ordinary least squares by hand, with HC1 (heteroskedasticity-robust) standard errors (plan section 9).

The book's own code in numpy: the normal equations, then the sandwich covariance with the HC1 correction n / (n - k).
Chapter 1's `adjust-for-history` checks it against statsmodels at the pin; later chapters reuse it.
"""
import numpy as np


def hc1_ols(X, y):
    """Fit y on the columns of X (include a column of ones for the intercept).

    Returns (beta, se): the coefficients and their HC1 standard errors, in the column order of X.
    """
    n, k = X.shape
    xtx = X.T @ X                      # the normal equations: (X'X) beta = X'y
    beta = np.linalg.solve(xtx, X.T @ y)
    resid = y - X @ beta
    bread = np.linalg.inv(xtx)         # (X'X)^-1, the bread of the sandwich
    meat = (X * (resid ** 2)[:, None]).T @ X   # X' diag(e^2) X, the meat
    cov = (n / (n - k)) * bread @ meat @ bread  # HC1 scales the HC0 sandwich by n / (n - k)
    return beta, np.sqrt(np.diag(cov))
