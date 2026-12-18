"""DoubleML's sensitivity bound and its robustness values (RV and RVa) for the partially linear estimate, in the clean
world and the hidden-household world, under DoubleML's own names, with the partially linear coefficient's weighted target
printed beside them. The point the prose draws from it: DoubleML's RV is the confounding at which its bound reaches the
null, with rho fixed at 1; it is not Cinelli and Hazlett's robustness value, so this example prints no such value. Their
formula is not yet quoted from a source in the book's notes."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report
from lib.choice import fitted_pass_choice
from lib.dml import variance_weighted_effect
from lib.doubly_robust import book_folds, ml_design
from lib.sensitivity import doubleml_bound, fit_plr_on_folds

for label, name in (("clean world", "delivery-pass"), ("hidden-household world", "delivery-pass-hidden")):
    pc = fitted_pass_choice(name)
    X = ml_design(pc.logs)
    plr = fit_plr_on_folds(pc.outcome, pc.treated.astype(float), X, book_folds(len(pc.outcome)))
    # cf_y and cf_d at DoubleML's default 0.03 (the bounds below depend on them; the RVs do not); rho at 1.0
    bound = doubleml_bound(plr, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95)

    report.show(f"{label}, partially linear estimate, orders per user", report.fixed(bound["theta"], 3))
    report.show(f"{label}, true ATE (simulator), for reference, a different estimand",
                report.fixed(pc.scenario.truth["ATE"], 3))
    report.show(f"{label}, true effect (simulator), variance-weighted average of effects, orders per user",
                report.fixed(variance_weighted_effect(pc.scenario.planted), 3))
    report.show(f"{label}, DoubleML bound on the estimate at cf_y and cf_d 0.03, rho 1, lower",
                report.fixed(bound["bound_lower"], 3))
    report.show(f"{label}, DoubleML bound on the estimate at cf_y and cf_d 0.03, rho 1, upper",
                report.fixed(bound["bound_upper"], 3))
    report.show(f"{label}, DoubleML bound confidence interval, lower", report.fixed(bound["ci_lower"], 3))
    report.show(f"{label}, DoubleML bound confidence interval, upper", report.fixed(bound["ci_upper"], 3))
    report.show(f"{label}, DoubleML robustness value RV, percent, its own rule at rho 1",
                report.fixed(bound["rv_percent"], 2))
    report.show(f"{label}, DoubleML robustness value RVa, percent, its own rule at rho 1",
                report.fixed(bound["rva_percent"], 2))
