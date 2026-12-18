"""How numbers are written in this book's outputs, so the prose can bind the same text (plan section 9).

Orders per user print with 2 decimals, regression coefficients with 3, rates as a percentage with 1 decimal, counts
with commas. An interval prints with the decimals of the estimate it bounds, as `[lo, hi]`. A p-value prints as
`p = 0.042`, or `p < 0.001` below that. Outputs use ASCII only.
"""


def count(n):
    """A count with commas for thousands: 20000 -> '20,000'."""
    return f"{int(n):,}"


def fixed(x, decimals):
    """A number with a fixed number of decimals: fixed(0.2448, 2) -> '0.24'."""
    return f"{x:.{decimals}f}"


def interval(lo, hi, decimals):
    """An interval as `[lo, hi]` with the estimate's decimals: interval(0.6, 0.8, 2) -> '[0.60, 0.80]'."""
    return f"[{fixed(lo, decimals)}, {fixed(hi, decimals)}]"


def percent(share):
    """A rate or a relative effect as a percentage with one decimal: percent(0.2734) -> '27.3%'."""
    return f"{100 * share:.1f}%"


def p_value(p):
    """A p-value with three decimals, or 'p < 0.001' below that."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def show(label, value):
    """One labelled output line: show('buy rate', '27.3%') prints 'buy rate: 27.3%'."""
    print(f"{label}: {value}")
