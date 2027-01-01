---
chapter_id: test-the-answer-against-what-could-break-it
---

# Test the answer against what could break it

By the end of this chapter you can test an estimate against what the logs could not record: say how far each estimator from chapters 1 to 4 moves when a household nobody logged is switched on, read a refuter and a sensitivity bound for what each one tests, and write the causal readout for the pass. With a household nobody logged switched on (the hidden-household world), every adjusted estimator from chapters 1 to 4 lands above the true ATT of {{out:hidden-confounder:hidden-household world, true effect (simulator), ATT over the buyers, orders per user}}, AIPW at {{out:hidden-confounder:hidden-household world, AIPW, cross-fitted learners, ATT, estimate, orders per user}}, and every refuter in this chapter still passes.

## A household nobody logged {#a-household-nobody-logged}

Every estimator in chapters 1 to 4 needs an assumption that no data can check: that the logged variables hold every common cause of buying the pass and ordering afterwards. [Chapter 2](#the-assumptions-behind-an-estimate) named it, and [its test of the data](#the-data-can-reject-a-graph) showed that no test on the logs can find a confounder that is not in them. The clean world meets the assumption by construction, since its simulator has no household to leave out. The hidden-household world breaks it. The household is a term that raises the chance of buying, and it raises each user's orders after week 0 in proportion, so it also raises what the pass adds for that user. No logged column records it. Pre-period orders do not carry it either, because the household acts only on the choice and on the orders after week 0. The household's strength was set high on purpose, so that its bias is large enough to see; a weaker one would move these estimates very little.

Before running anything, predict. The clean world meets the assumption, so its adjusted estimators should land near its truth. The hidden-household world does not, so they should all land above its truth. The run gives a partial yes. Four clean-world estimators land below the truth, with biases (estimate minus truth) from {{out:hidden-confounder:clean world, g-computation, cross-fitted learners, ATT, bias (estimate minus truth), orders per user}} to {{out:hidden-confounder:clean world, inverse propensity weighting, ATT, bias (estimate minus truth), orders per user}}. The matching estimate is further off, with a bias (estimate minus truth) of {{out:hidden-confounder:clean world, matching on the propensity score, ATT, bias (estimate minus truth), orders per user}}, and [chapter 3](#matching-for-the-att) explained why one sample cannot separate that miss from chance. The hidden-world half holds: every adjusted estimator lands above the truth.

Each estimate below names its estimand. The ATT is [chapter 1's](#the-naive-difference): what the pass added, on average, for the users who bought it. The row labelled G-computation, linear arms, ATT fits a straight line to the orders of buyers and another to the orders of the others, then averages the predicted difference over the buyers. That is [g-computation](#g-computation-by-hand) with linear arms. It estimates the ATT only if those lines are right, and here they are not, because orders bend multiplicatively, as chapter 4 showed. The cross-fitted rows use chapter 4's folds and learners ([decisions on the outcome model](#decisions-on-the-outcome-model)), so their splits match chapter 4's. Only point estimates are printed, so the table has no intervals.

| Estimator | Clean world | Hidden-household world |
| --- | --- | --- |
| Naive difference in means | {{out:hidden-confounder:clean world, naive difference in means, estimate, orders per user}} | {{out:hidden-confounder:hidden-household world, naive difference in means, estimate, orders per user}} |
| G-computation, linear arms, ATT | {{out:hidden-confounder:clean world, g-computation, linear arms, ATT, estimate, orders per user}} | {{out:hidden-confounder:hidden-household world, g-computation, linear arms, ATT, estimate, orders per user}} |
| Inverse propensity weighting, ATT | {{out:hidden-confounder:clean world, inverse propensity weighting, ATT, estimate, orders per user}} | {{out:hidden-confounder:hidden-household world, inverse propensity weighting, ATT, estimate, orders per user}} |
| Matching on the propensity score, ATT | {{out:hidden-confounder:clean world, matching on the propensity score, ATT, estimate, orders per user}} | {{out:hidden-confounder:hidden-household world, matching on the propensity score, ATT, estimate, orders per user}} |
| G-computation, cross-fitted learners, ATT | {{out:hidden-confounder:clean world, g-computation, cross-fitted learners, ATT, estimate, orders per user}} | {{out:hidden-confounder:hidden-household world, g-computation, cross-fitted learners, ATT, estimate, orders per user}} |
| AIPW, cross-fitted learners | {{out:hidden-confounder:clean world, AIPW, cross-fitted learners, ATT, estimate, orders per user}} | {{out:hidden-confounder:hidden-household world, AIPW, cross-fitted learners, ATT, estimate, orders per user}} |
| True ATT (simulator) | {{out:hidden-confounder:clean world, true effect (simulator), ATT over the buyers, orders per user}} | {{out:hidden-confounder:hidden-household world, true effect (simulator), ATT over the buyers, orders per user}} |

The truth moves between the worlds too, and the reason is the scaling. The household lifts each user's orders after week 0 in proportion, and the pass's lift is a proportion too, so a bigger household gains more from the pass. That raises the hidden world's true ATT by {{out:hidden-confounder:hidden world truth minus clean world truth, ATT, orders per user}} over the clean world's. The ATE, its counterpart over every user, moves from {{out:causal-readout:clean world, true effect (simulator), ATE over all users}} to {{out:causal-readout-hidden:hidden-household world, true effect (simulator), ATE over all users}}. Each world is judged against its own truth.

[Example: hidden-confounder](../examples/hidden-confounder.py)

{{fig:bias-from-the-household}} puts each estimate beside its own world's truth. In the hidden world every dot sits above the line, and the clean world's matching dot is the one far below it.

![Two panels, one for the clean world and one for the hidden-household world. Each has one row per estimator: the naive difference, g-computation with linear arms, inverse propensity weighting, matching, g-computation with cross-fitted learners and AIPW. Each row has a dot at its estimate, on a horizontal axis of orders per user. A dashed vertical line marks that world's true ATT.](../examples/figures/bias-from-the-household.svg "Each estimator's estimate in both worlds, against that world's true ATT (simulator).")

The adjusted estimators in the hidden world sit above the truth, with biases (estimate minus truth) from {{out:hidden-confounder:hidden-household world, matching on the propensity score, ATT, bias (estimate minus truth), orders per user}} for matching to {{out:hidden-confounder:hidden-household world, AIPW, cross-fitted learners, ATT, bias (estimate minus truth), orders per user}} for AIPW. The AIPW estimate's bias is {{out:hidden-confounder:hidden-household world, AIPW, ATT, share of its estimate that is bias}} of the estimate, the largest share of any adjusted estimator here. The naive difference is higher again, and no adjustment in this set moves far enough to remove the gap.

The household is a case no adjustment on the logged columns reaches. The rest of this chapter shows what the checks can and cannot see.

## Refuters, and what they miss {#refuters-and-what-they-miss}

A **refuter** is a check on a causal estimate: it reruns the analysis with one thing changed, such as swapping the treatment for random values, and compares the results. An estimate that doesn't react as it should is suspect, but one that does can still be wrong. DoWhy {{version:dowhy}} ships several refuters, and the example runs three. The refuter aimed at this chapter's gap, `add_unobserved_common_cause`, is not among them: it is a sensitivity analysis that needs a confounder strength the analyst supplies, like DoubleML's bound below, and not a detector. The example runs all three on the linear regression's pass coefficient, which is a weighted average of the users' effects. It is the ATE only if every user's effect is the same, as [chapter 1](#one-adjustment-for-history) warned of its own coefficient. The placebo treatment swaps the pass for a permuted copy, so no real pass remains and the new coefficient should sit near zero. The random common cause adds a random covariate that should not move the answer. The data subset refits on 80 percent of users, and the answer should barely change.

[Example: refuters](../examples/refuters.py)

The results are below. The true ATE is shown as a reference, because the coefficient targets a different estimand: in the clean world the coefficient lands close to the clean world's true ATE, and in the hidden-household world it lands well above that ATE, far more than the gap between the two estimands could explain.

| Check | Clean world | Hidden-household world |
| --- | --- | --- |
| Linear regression, pass coefficient | {{out:refuters:clean world, linear regression, pass coefficient, estimate}} | {{out:refuters:hidden-household world, linear regression, pass coefficient, estimate}} |
| True ATE (reference only) | {{out:refuters:clean world, true ATE (simulator), for reference, not this coefficient's target}} | {{out:refuters:hidden-household world, true ATE (simulator), for reference, not this coefficient's target}} |
| Placebo treatment (permuted), new coefficient | {{out:refuters:clean world, placebo treatment (permuted), new coefficient}} | {{out:refuters:hidden-household world, placebo treatment (permuted), new coefficient}} |
| Random common cause, new coefficient | {{out:refuters:clean world, random common cause, new coefficient}} | {{out:refuters:hidden-household world, random common cause, new coefficient}} |
| Data subset (80 percent), new coefficient | {{out:refuters:clean world, data subset (80 percent), new coefficient}} | {{out:refuters:hidden-household world, data subset (80 percent), new coefficient}} |

All three refuters pass in both worlds: the placebo goes to about zero, and the other two stay near the coefficient, which is what passing means for each. In the hidden-household world, where [a household nobody logged](#a-household-nobody-logged) is switched on, the coefficient sits far above the ATE, and the refuters do not register that. A passed refuter shows that the estimator is stable under this change, and nothing more. These three refuters test the estimator's stability, not a confounder missing from the data, so an unlogged household passes every one of them.

Each refuter call passes a new generator, `np.random.RandomState(0)`, as `random_state`, and DoWhy {{version:dowhy}} draws the refuter's permutations, covariates and subsets from it. Given a plain integer, the data-subset refuter reuses that integer in every simulation, so every one of its refits would be the same subset fitted again. A generator gives a new subset each time. The other keyword, `random_seed`, reseeds NumPy's global generator, which changes every draw that runs after it, so the book doesn't use it. The placebo refuter run again from the same seed gives the same value, which the example prints as "yes" in both worlds.

The regression fit is the cheap one from [chapter 1](#one-adjustment-for-history), not the cross-fitted learners of [chapter 4](#double-machine-learning). Each refuter refits the estimate, so a learner would multiply the cost. [Chapter 10](#placebo-zones-and-rank) uses placebo zones for one treated zone, and they share this limit.

## Negative controls {#negative-controls}

A **negative control outcome** is an outcome that a treatment can't affect but that shares, as nearly as possible, the hidden causes that could distort the main result. If the same analysis finds an effect on it, beyond chance, that's a warning that the main estimate may be biased too. [Lipsitch, Tchetgen Tchetgen and Cohen (2010)](https://doi.org/10.1097/EDE.0b013e3181d61eeb), in *Epidemiology*, use it this way: an association between the exposure and the negative control that should not exist points to confounding. Their paper adds that such an association "does not prove unequivocally" that the exposure's association with the main outcome is biased. A negative control gives a warning, not a measurement.

These logs hold no such outcome, and the book shows none. The obvious candidate is pre-period orders, the gap that [chapter 1](#the-gap-before-the-pass) started from. The pass cannot cause them, since they were placed before week 0, and they are a logged cause of buying, already in the adjustment set. The household ([a household nobody logged](#a-household-nobody-logged), switched on only in the hidden-household world) does not touch them, because it acts only on the choice and on the orders after week 0. So pre-period orders are the same in both worlds and cannot signal the household. Every logged outcome that the pass can move is a post-week-0 order, and the household moves those too, so no logged outcome is both one the pass cannot cause and one that shares the household's causes.

## Bound the bias from what was not logged {#bound-the-bias-from-what-was-not-logged}

A **robustness value** is the smallest strength that an unmeasured confounder would need, in its links with both the treatment and the outcome, to change a study's conclusion. A high value means that only a strong confounder could overturn the result, not that there isn't one. It comes from [Cinelli and Hazlett (2020)](https://doi.org/10.1111/rssb.12348), in the *Journal of the Royal Statistical Society Series B*, and the definition follows their abstract. How strong a missed confounder would have to be is the question that the earlier checks could not answer.

The book does not compute Cinelli and Hazlett's value. It runs DoubleML's sensitivity analysis on the partially linear estimate instead.

[Example: robustness-value](../examples/robustness-value.py)

The example's output gives a sensitivity bound and DoubleML's value for each world, the clean world and the hidden-household world, where [a household nobody logged](#a-household-nobody-logged) is switched on. A **sensitivity bound** is the range that a causal estimate could move across if an unmeasured common cause of the treatment and the outcome had a given strength. If the range stays away from zero, a cause of that strength couldn't by itself account for the whole estimate. Here the **bound** is that range for the partially linear estimate, and DoubleML puts a confidence interval around it. [Chapter 4](#double-machine-learning) explained that this estimate is a weighted average of the users' effects, not the ATE, so its bound is a bound on that average. The bound takes three inputs: the confounder's share of the outcome's residual variation (`cf_y`), the percentage gain in the variation of the Riesz representer that the confounder generates (`cf_d`), and a correlation `rho` between the confounding in the outcome regression and in the Riesz representer, whose size sets how adversarial the confounding is. DoubleML's defaults for the first two, 0.03 each, are kept. `rho` is set to 1, which is DoubleML's default and its worst case, not a value the book changed. Those inputs are a choice, and the bound moves with them.

DoubleML reports its own robustness value: the value of `cf_y` and `cf_d`, set equal, at which the bound reaches zero, with `rho` at 1. The output labels it "its own rule", because it is not Cinelli and Hazlett's value. Only DoubleML's value is printed:

- clean world: a robustness value of {{out:robustness-value:clean world, DoubleML robustness value RV, percent, its own rule at rho 1}} percent, and a bound from {{out:robustness-value:clean world, DoubleML bound on the estimate at cf_y and cf_d 0.03, rho 1, lower}} to {{out:robustness-value:clean world, DoubleML bound on the estimate at cf_y and cf_d 0.03, rho 1, upper}};
- hidden-household world: a robustness value of {{out:robustness-value:hidden-household world, DoubleML robustness value RV, percent, its own rule at rho 1}} percent, and a bound from {{out:robustness-value:hidden-household world, DoubleML bound on the estimate at cf_y and cf_d 0.03, rho 1, lower}} to {{out:robustness-value:hidden-household world, DoubleML bound on the estimate at cf_y and cf_d 0.03, rho 1, upper}}.

The confidence intervals on those bounds say what each result means:

- clean world: from {{out:robustness-value:clean world, DoubleML bound confidence interval, lower}} to {{out:robustness-value:clean world, DoubleML bound confidence interval, upper}}, which includes zero. A confounder as weak as `cf_y = cf_d = 0.03` could make the estimate indistinguishable from zero, and that strength, the robustness value (RVa), is {{out:robustness-value:clean world, DoubleML robustness value RVa, percent, its own rule at rho 1}} percent;
- hidden-household world: from {{out:robustness-value:hidden-household world, DoubleML bound confidence interval, lower}} to {{out:robustness-value:hidden-household world, DoubleML bound confidence interval, upper}}, which excludes zero. A confounder that weak could not, and its RVa is {{out:robustness-value:hidden-household world, DoubleML robustness value RVa, percent, its own rule at rho 1}} percent.

The bound covers the truth only if the analyst's `cf_y` and `cf_d` are at least the real confounder's strengths. Here the household was set stronger than the defaults, on purpose, so that its bias is large enough to see. Read against its own weighted target, the clean bound covers {{out:causal-readout:clean world, true effect (simulator), variance-weighted average of effects, orders per user}}, and the hidden bound lies wholly above its target of {{out:causal-readout-hidden:hidden-household world, true effect (simulator), variance-weighted average of effects, orders per user}}.

The hidden world's robustness value is larger, and that does not make its answer sturdier. Its partially linear estimate sits further from zero, at {{out:robustness-value:hidden-household world, partially linear estimate, orders per user}} against {{out:robustness-value:clean world, partially linear estimate, orders per user}}, and the rule needs more confounding to push that bound to zero. The value reflects the bound's inputs and the estimate, not the size of the household.

An **E-value**, in causal inference, is the smallest risk ratio that unmeasured confounders would need with both a treatment and an outcome to explain away the whole association seen between them, after allowing for the measured covariates. The larger it is, the stronger the confounding would have to be. The definition is from the EValue R package's manual, which cites [VanderWeele and Ding (2017)](https://doi.org/10.7326/M16-2607). The book does not compute it, because the source the book could open gives the definition and no formula. So no E-value appears in the examples under that name.

## The causal readout {#the-causal-readout}

The readout puts the pass's main estimate, its checks and its bound on one page, for both worlds: the clean world, and the hidden-household world, where [a household nobody logged](#a-household-nobody-logged) is switched on.

[Example: causal-readout](../examples/causal-readout.py)

[Example: causal-readout-hidden](../examples/causal-readout-hidden.py)

Its estimand is the ATE for the main estimate, the pass coefficient for the refuters and the partially linear coefficient for the bound, and every line names the world it belongs to. The main estimate is chapter 4's AIPW ATE, from [doubly robust by hand](#doubly-robust-by-hand). Its interval is a percentile bootstrap of the AIPW scores over users, with the nuisance predictions held fixed, as in [double machine learning](#double-machine-learning).

| Line (ATE, orders per user) | Clean world | Hidden-household world |
| --- | --- | --- |
| Main estimate, AIPW, ATE | {{out:causal-readout:clean world, main estimate, AIPW, ATE}} | {{out:causal-readout-hidden:hidden-household world, main estimate, AIPW, ATE}} |
| 95 percent interval, lower | {{out:causal-readout:clean world, main estimate, AIPW, ATE, 95 percent interval (bootstrap of scores over users), lower}} | {{out:causal-readout-hidden:hidden-household world, main estimate, AIPW, ATE, 95 percent interval (bootstrap of scores over users), lower}} |
| 95 percent interval, upper | {{out:causal-readout:clean world, main estimate, AIPW, ATE, 95 percent interval (bootstrap of scores over users), upper}} | {{out:causal-readout-hidden:hidden-household world, main estimate, AIPW, ATE, 95 percent interval (bootstrap of scores over users), upper}} |
| True ATE (simulator) | {{out:causal-readout:clean world, true effect (simulator), ATE over all users}} | {{out:causal-readout-hidden:hidden-household world, true effect (simulator), ATE over all users}} |

In the clean world the true ATE lies inside the interval. In the hidden-household world it lies outside, so that interval does not hold the truth there.

The refuters refit the pass coefficient, which is printed on its own line in each world. In each world the placebo goes to about zero and the other two stay near the coefficient. The checks pass while the answer is wrong, which is what the [refuter section](#refuters-and-what-they-miss) showed.

In the clean world the coefficient is {{out:causal-readout:clean world, linear regression, pass coefficient, the estimate the refuters refit}}, and the placebo, random common cause and data subset give {{out:causal-readout:clean world, refuter, placebo treatment, new coefficient}}, {{out:causal-readout:clean world, refuter, random common cause, new coefficient}} and {{out:causal-readout:clean world, refuter, data subset 80 percent, new coefficient}}.

In the hidden-household world the coefficient is {{out:causal-readout-hidden:hidden-household world, linear regression, pass coefficient, the estimate the refuters refit}}, and the same three lines give {{out:causal-readout-hidden:hidden-household world, refuter, placebo treatment, new coefficient}}, {{out:causal-readout-hidden:hidden-household world, refuter, random common cause, new coefficient}} and {{out:causal-readout-hidden:hidden-household world, refuter, data subset 80 percent, new coefficient}}.

The DoubleML line belongs to a different estimand. Its partially linear coefficient is {{out:causal-readout:clean world, partially linear estimate, DoubleML, orders per user}} in the clean world and {{out:causal-readout-hidden:hidden-household world, partially linear estimate, DoubleML, orders per user}} in the hidden world. It estimates a weighted average of effects, not the ATE, so the bound is read against that average: {{out:causal-readout:clean world, true effect (simulator), variance-weighted average of effects, orders per user}} in the clean world and {{out:causal-readout-hidden:hidden-household world, true effect (simulator), variance-weighted average of effects, orders per user}} in the hidden world.

The clean world's bound runs from {{out:causal-readout:clean world, sensitivity bound at cf_y and cf_d 0.03, rho 1, lower}} to {{out:causal-readout:clean world, sensitivity bound at cf_y and cf_d 0.03, rho 1, upper}}, and it covers its target.

The hidden world's bound runs from {{out:causal-readout-hidden:hidden-household world, sensitivity bound at cf_y and cf_d 0.03, rho 1, lower}} to {{out:causal-readout-hidden:hidden-household world, sensitivity bound at cf_y and cf_d 0.03, rho 1, upper}}. Its confidence interval, from {{out:causal-readout-hidden:hidden-household world, sensitivity bound confidence interval, lower}} to {{out:causal-readout-hidden:hidden-household world, sensitivity bound confidence interval, upper}}, lies wholly above its target. The readout labels each line because they are different estimands, not because they disagree.

The readout ends with what would change the answer. Something about each household raises both buying and orders, no logged column records it, and so no adjustment on the logged columns reaches it. Every check here is built on the logged columns, so none can rule that confounder out. [Chapter 7](#use-a-randomised-nudge-as-an-instrument) starts from that limit with a randomised trial of its own. Its trial has a household of its own, so its world is not this one.

## Decisions on the checks {#decisions-on-the-checks}

- **The household is the book's, and it is in the hidden world only.** Its strength was set high on purpose, so that its bias is large enough to see. The clean world's truths are {{out:hidden-confounder:clean world, true effect (simulator), ATT over the buyers, orders per user}} for the ATT and {{out:causal-readout:clean world, true effect (simulator), ATE over all users}} for the ATE; the hidden world's are the ones quoted above.
- **Every refuter call passes a new random generator**, on the pass coefficient, and the refuters are not a test of unobserved confounding.
- **DoubleML's robustness value is named by DoubleML's rule.** The book does not compute Cinelli and Hazlett's value, because it has no sourced formula for it.
- **The E-value is defined and not computed**, for the reason given in its section.
- **No negative control is shown**, for the reason given in its section.
- **The readout's main estimate is chapter 4's AIPW ATE, its refuters refit the pass coefficient, and its bound is on the partially linear coefficient.** Each line says which.
