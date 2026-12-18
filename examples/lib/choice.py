"""The delivery pass's choice model as chapter 3 fits it, shared by chapter 3's examples and by chapter 4's, so each
example reads the same users, design and scores. `fitted_pass_choice` reads a scenario's observed columns only (the
planted values are read by the examples that print truths). `dowhy_model` builds DoWhy's model over the same rows, with
the book's score in a column, so DoWhy's estimators use the book's score (DoWhy fits its own only when the column is
absent).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from dowhy import CausalModel

from lib import world
from lib.propensity import choice_design, propensity_scores

ADJUSTMENT = ["pre_orders", "log_basket", "new", "office", "platform", "zone"]   # city is in zone (zones nest in cities)


@dataclass(frozen=True)
class PassChoice:
    """The delivery pass's users and fitted choice model: the scenario, the observed logs, the design matrix and its
    column names, the treatment (bought the pass), the outcome (orders in weeks 0 to 7) and the fitted score."""

    scenario: object
    logs: dict
    X: np.ndarray
    names: list
    treated: np.ndarray
    outcome: np.ndarray
    score: np.ndarray


def fitted_pass_choice(name="delivery-pass"):
    """Return a PassChoice: the scenario's observed logs, the choice model's design, and the logit's fitted scores."""
    scenario = world.scenario(name)
    logs = scenario.observed
    X, names = choice_design(logs)
    treated = logs["pass"].astype(bool)
    score, _ = propensity_scores(X, treated)
    return PassChoice(scenario, logs, X, names, treated, logs["orders"].astype(float), score)


def dowhy_model(pc):
    """Return (model, estimand): DoWhy's CausalModel over the same users, the pass as treatment, orders as outcome, the
    adjustment set as common causes, and the book's score in the column "propensity_score"."""
    logs = pc.logs
    df = pd.DataFrame({
        "pass": pc.treated.astype(int), "orders": pc.outcome, "pre_orders": logs["pre_orders"],
        "log_basket": logs["log_basket"], "new": logs["new"].astype(int), "office": logs["office"].astype(int),
        "platform": logs["platform"], "zone": pd.factorize(logs["zone"])[0], "propensity_score": pc.score,
    })
    model = CausalModel(data=df, treatment="pass", outcome="orders", common_causes=ADJUSTMENT)
    return model, model.identify_effect(proceed_when_unidentifiable=True)   # the backdoor set is the common causes
