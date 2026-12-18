"""The causal readout for the delivery pass in the hidden-household world (causal-readout gives the clean world,
split off so each runs well inside the time limit): the estimand, the main estimate (chapter 4's AIPW ATE, with its
bootstrap interval), DoWhy's three refuters on the linear regression's pass coefficient, DoubleML's sensitivity bound on
the partially linear coefficient, and the simulator's truths, each on its own labelled line. The point the prose draws
from the pair: in both worlds the placebo goes to about zero and the other two refuters stay near the coefficient; the
main estimate's interval holds the truth in the clean world and not in the hidden world; and the bound is read against
the partially linear coefficient's own weighted target, not the ATE.
"""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report, world
from lib.choice import dowhy_model, fitted_pass_choice
from lib.dml import variance_weighted_effect
from lib.doubly_robust import book_folds
from lib.sensitivity import ate_readout, plr_bound, refute_coefficient

NUM_SIMULATIONS = 20   # refits per refuter, as in the refuters example
METHOD = "95 percent interval (bootstrap of scores over users)"
WORLDS = [("hidden-household world", "delivery-pass-hidden")]


def show(label, text, value):
    report.show(f"{label}, {text}", report.fixed(value, 3))


for label, name in WORLDS:
    pc = fitted_pass_choice(name)
    truth = pc.scenario.truth["ATE"]         # the simulator's truth, printed beside each estimate, not fed to a method
    model, estimand = dowhy_model(pc)        # the chapter 3 adjustment set
    report.show(f"{label}, estimand", "the ATE for the main estimate (average effect of the pass over all users, "
                "orders per user); the pass coefficient for the refuters; "
                "the partially linear coefficient for the bound")

    main = ate_readout(pc, book_folds(len(pc.outcome)), world.stream(f"analysis/causal-readout/{name}/bootstrap"))
    show(label, "main estimate, AIPW, ATE", main["estimate"])
    show(label, f"main estimate, AIPW, ATE, {METHOD}, lower", main["lower"])
    show(label, f"main estimate, AIPW, ATE, {METHOD}, upper", main["upper"])
    show(label, "true effect (simulator), ATE over all users", truth)

    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression", target_units="ate")
    show(label, "linear regression, pass coefficient, the estimate the refuters refit", estimate.value)
    refit = refute_coefficient(model, estimand, estimate, NUM_SIMULATIONS)
    show(label, "refuter, placebo treatment, new coefficient", refit["placebo"])
    show(label, "refuter, random common cause, new coefficient", refit["common cause"])
    show(label, "refuter, data subset 80 percent, new coefficient", refit["data subset"])

    bound = plr_bound(pc, book_folds(len(pc.outcome)))
    show(label, "partially linear estimate, DoubleML, orders per user", bound["theta"])
    show(label, "true effect (simulator), variance-weighted average of effects, orders per user",
         variance_weighted_effect(pc.scenario.planted))
    show(label, "sensitivity bound at cf_y and cf_d 0.03, rho 1, lower", bound["bound_lower"])
    show(label, "sensitivity bound at cf_y and cf_d 0.03, rho 1, upper", bound["bound_upper"])
    show(label, "sensitivity bound confidence interval, lower", bound["ci_lower"])
    show(label, "sensitivity bound confidence interval, upper", bound["ci_upper"])
