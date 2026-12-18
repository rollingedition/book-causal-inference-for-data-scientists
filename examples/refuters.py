"""DoWhy's three refuters on one cheap estimate, in the clean world and the hidden-household world, with the simulator's
true ATE printed beside. The point the prose draws from it: the refuters look at the estimate's stability, not at the
households nobody logged, so in the hidden world they can leave the estimate's bias untouched. The estimate is a linear
regression's coefficient on the pass, one least-squares fit per refit, not DML, because each refuter refits it many
times. That coefficient is a weighted average of the users' effects, not the ATE."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report
from lib.choice import dowhy_model, fitted_pass_choice
from lib.sensitivity import refuter_options

NUM_SIMULATIONS = 20   # refits per refuter; cheap refits keep each refuter well under the time limit

for label, name in (("clean world", "delivery-pass"), ("hidden-household world", "delivery-pass-hidden")):
    pc = fitted_pass_choice(name)
    model, estimand = dowhy_model(pc)       # the chapter 3 adjustment set; zones enter as codes in the linear fit
    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression", target_units="ate")
    report.show(f"{label}, linear regression, pass coefficient, estimate", report.fixed(estimate.value, 3))
    report.show(f"{label}, true ATE (simulator), for reference, not this coefficient's target",
                report.fixed(pc.scenario.truth["ATE"], 3))

    # each refuter is seeded with random_state, a new RandomState per call (refuter_options), not random_seed
    placebo = model.refute_estimate(estimand, estimate, method_name="placebo_treatment_refuter",
                                    **refuter_options(0, placebo_type="permute", num_simulations=NUM_SIMULATIONS))
    common = model.refute_estimate(estimand, estimate, method_name="random_common_cause",
                                   **refuter_options(0, num_simulations=NUM_SIMULATIONS))
    subset = model.refute_estimate(estimand, estimate, method_name="data_subset_refuter",
                                   **refuter_options(0, subset_fraction=0.8, num_simulations=NUM_SIMULATIONS))
    report.show(f"{label}, placebo treatment (permuted), new coefficient", report.fixed(placebo.new_effect, 3))
    report.show(f"{label}, random common cause, new coefficient", report.fixed(common.new_effect, 3))
    report.show(f"{label}, data subset (80 percent), new coefficient", report.fixed(subset.new_effect, 3))

    # the repeatability the prose states, checked on this data in this process: the same seed gives the same refit
    again = model.refute_estimate(estimand, estimate, method_name="placebo_treatment_refuter",
                                  **refuter_options(0, placebo_type="permute", num_simulations=NUM_SIMULATIONS))
    assert again.new_effect == placebo.new_effect, "the placebo refuter is not repeatable under random_state"
    report.show(f"{label}, placebo refuter repeated with the same seed, same result", "yes")
