---
chapter_id: find-who-the-pass-helps-and-whom-to-offer-it
---

# Find who the pass helps and whom to offer it

By the end of this chapter you can estimate how much the pass helps each user, with several learners, and check those estimates without a truth. You can read a ranking by its gain at a budget and by its Qini curve, with the errors each carries. [Chapter 1](#what-is-still-rough) left one average standing, and this chapter splits it by user. The learners reuse the cross-fitting and folds of [chapter 4](#why-fitting-and-estimating-on-the-same-users-biases).

The pass adds {{out:five-learners:true effect (simulator), ATE over all users, orders per user}} orders per user on average, and that average says nothing about whom to offer the discount to. The decision is whom to give the discount to at a budget of a fifth of the users. Here is the whole result, in words. The learners recover each user's effect only in part, and the per-user errors are large. On this sample the test cannot separate any learner's ranking from offering the discount to a random fifth.

## Why one average hides the users who gain {#why-one-average-hides-who-gains}

This chapter uses two kinds of data, and each number says which. The first is the pass's effect in the observational logs of {{out:five-learners:users (n)}} users, from [chapter 1](#the-naive-difference). Its **average treatment effect** (ATE) is {{out:five-learners:true effect (simulator), ATE over all users, orders per user}} orders per user, and its **average treatment effect on the treated** (ATT), over the buyers, is {{out:five-learners:true effect (simulator), ATT over the buyers, orders per user}}. Both are simulator truths. The two averages are close, and close averages do not make the effect one number: the effect can differ from user to user while the averages over two groups agree. The bands below show why these two agree.

One average can be split by what the logs record about each user. A **conditional average treatment effect** (CATE) is a treatment's average effect among people who share the same measured characteristics, such as new customers in one city. Comparing several shows how the effect differs between groups, though not what it is for any one person. The companion's [section on effects in segments](https://rollingedition.com/experimentation-and-ab-testing/s/effects-in-segments) narrows the idea to segments chosen by hand. Here a model chooses the groups, from the covariates that the logs record. The simulator holds each user's planted effect, so we can check those groups against it. No learner can recover what the covariates do not show.

The bands of pre-period orders show the spread. Among users with no pre-period orders the true effect is {{out:five-learners:true effect (simulator), pre-period orders none, orders per user}} orders per user. For users with one to six pre-period orders it is {{out:five-learners:true effect (simulator), pre-period orders 1 to 6, orders per user}}, and for users with more than six it is {{out:five-learners:true effect (simulator), pre-period orders more than 6, orders per user}}. One average hides a difference of many times over.

Buying moves far less than the effect across the bands. The buy rate is {{out:five-learners:pre-period orders none, buy rate (share who bought the pass)}} for users with no pre-period orders and {{out:five-learners:pre-period orders more than 6, buy rate (share who bought the pass)}} for users with more than six. Because buying barely follows the effect, the ATT and the ATE sit close, as [chapter 3](#overlap-and-trimming) found.

If you work with real logs, there is no per-user effect column, and the rest of this chapter is about what can be read without one.

## Meta-learners by hand {#meta-learners-by-hand}

A **meta-learner**, in causal inference, is a recipe for using ordinary prediction models to estimate how a treatment's effect differs between people. The recipe is fixed, and any prediction model can be put into it, such as a linear regression or boosted trees. What the recipe estimates is the CATE, and this chapter puts boosted trees into it. Five meta-learners appear here, and each turns predictions into a per-user effect in a different way.

The first two read the effect off outcome predictions alone. The **S-learner** is a way to estimate, with a single prediction model, how a treatment's effect varies between people. The treatment is one of the model's inputs, and a person's estimated effect is the model's prediction with the treatment switched on minus its prediction with it switched off. Here the model is fitted to all users, with the pass as an ordinary feature. [Künzel and colleagues (2019)](https://doi.org/10.1073/pnas.1804597116) describe this construction and the two that follow.

The **T-learner** fits two prediction models, one to the treated and one to the untreated, to estimate how a treatment's effect varies between people. A person's estimated effect is the difference between the two models' predictions for them. Here the two groups are the buyers and the others.

The other three go on to fit a model to the effect itself. The **X-learner** estimates how a treatment's effect varies between people by filling in the outcomes that nobody observed. It predicts what each group would have had under the other treatment, fits a model to the resulting effects in each group, and combines the two models. It suits groups of unequal size. Here the buyers are the smaller group, and the filled-in effects are called imputed effects below.

The **R-learner** is a method for estimating how a treatment's effect varies from person to person. It first predicts the outcome and the treatment from each person's traits, then fits the effect to what those predictions leave unexplained. The two steps are from [Nie and Wager (2021)](https://doi.org/10.1093/biomet/asaa076), and the treatment that the first one predicts is the pass choice, as in [chapter 3](#the-choice-model-by-hand).

The **DR-learner**, short for doubly robust learner, is a method for estimating how a treatment's effect varies between people. It models both the outcome and the chance of treatment, combines them into an effect score for each person, then fits a model to those scores. The score applies the idea of [chapter 4](#doubly-robust-by-hand) to each user. [Kennedy (2020, revised 2023)](https://arxiv.org/abs/2004.14497), a preprint, gives this two-stage estimator a model-free error bound.

Two of the formulas are short enough to write out. The DR-learner's pseudo-outcome for a user is (T − e)(Y − μ_T)/(e(1 − e)) + μ1 − μ0, where T is the pass, Y the orders, e the pass probability and μ_T the outcome model for the arm the user is in. It is chapter 4's AIPW score for that user, and the DR-learner regresses it on the covariates. The X-learner combines its two arm effects as τ = e·τ0 + (1 − e)·τ1, where τ0 and τ1 are the models fitted to the imputed effects in each arm. The functions `dr_scores` and `two_stage_learners` in `examples/lib/metalearners.py` compute them.

The five learners read the same covariates: pre-period orders, log basket, new, office, platform and zone. That is the adjustment set that [chapter 2](#the-backdoor-criterion) names and chapters 3 to 5 use. Their [nuisance models](#doubly-robust-by-hand) are fitted on the same folds as [chapter 4](#why-fitting-and-estimating-on-the-same-users-biases), `book_folds`. The two-stage learners (X, DR and R) fit their first-step models inside each fold's training users, so no user's outcome reaches its own score, which is the independence that Kennedy's bound assumes. Their inner folds number three, not five, to keep the run short.

These learners rest on the assumptions of [chapter 2](#the-assumptions-behind-an-estimate): the covariates block every backdoor path, and no interference holds. No data can check those assumptions. The simulator meets them by design, and it keeps each user's true effect, which is the only reason the per-user errors below can be printed.

[Example: five-learners](../examples/five-learners.py)

Each learner's mean estimate lies within about a third of the ATE, which is {{out:five-learners:true effect (simulator), ATE over all users, orders per user}}. The S-learner's mean, {{out:five-learners:S-learner, mean estimated effect, orders per user}}, and the R-learner's, {{out:five-learners:R-learner, mean estimated effect, orders per user}}, run lowest.

In this book, the **error per user** is how far a model's estimates of each person's treatment effect are from the true effects, summarised as a root mean squared error. It needs simulated data, because real data never shows both outcomes for one person. Here the simulator supplies each user's true effect. The square of this error, taken over a whole population and not a sample, is what [Shalit, Johansson and Sontag (2017)](https://arxiv.org/abs/1606.03976) call the expected precision in estimation of heterogeneous effect (PEHE), after Hill (2011).

The DR-learner's error per user is {{out:five-learners:DR-learner, error per user (RMSE against the true effect, simulator), orders}} orders, more than ten times the ATE it averages to. The S-learner's is {{out:five-learners:S-learner, error per user (RMSE against the true effect, simulator), orders}} orders.

The correlation with each user's true effect orders the learners in the same way the error does. The S-learner's is {{out:five-learners:S-learner, correlation with each user's true effect (simulator)}}, the highest of the five, and the DR-learner's is {{out:five-learners:DR-learner, correlation with each user's true effect (simulator)}}, the lowest. The S-learner has both the lowest error per user and the highest correlation on this sample. This is one sample from one simulated world, so we do not rank the learners on it. The lesson is that a learner can match the average and still get each user wrong.

## Causal forests {#causal-forests}

A **causal forest** is a random forest adapted to estimate treatment effects. Its trees split people into groups whose effects differ, and together they estimate how the effect varies with a person's characteristics. The estimator here is `CausalForestDML` from EconML, which cross-fits its nuisance models as [chapter 4](#double-machine-learning) does and grows its trees honestly. [Wager and Athey (2018)](https://doi.org/10.1080/01621459.2017.1319839) write that "an example of an honest tree is one where the tree is grown using one subsample, while the predictions at the leaves of the tree are estimated using a different subsample." That is an **honest split**. It removes one source of bias from the leaf values.

[Example: causal-forest](../examples/causal-forest.py)

The forest's main result is its doubly robust ATE: {{out:causal-forest:causal forest, doubly robust ATE, orders per user}} orders per user, with a standard error of {{out:causal-forest:causal forest, doubly robust ATE, standard error, orders per user}}. Its 95% interval is {{out:causal-forest:causal forest, doubly robust ATE, interval (95%), orders per user}}. The simulator's ATE lies inside that interval, and the interval excludes zero, so on this sample the forest finds a positive average effect.

The forest's API also prints a conservative bound, {{out:causal-forest:causal forest, conservative bound from the per-user standard errors, not the ATE's interval, orders per user}}, which is built from the per-user standard errors, is wider than the ATE's interval, and does not shrink as users are added.

The forest's per-user numbers are better than any of the five learners: its error per user is {{out:causal-forest:causal forest, error per user (RMSE against the true effect, simulator), orders}} orders, and its correlation with each user's true effect is {{out:causal-forest:causal forest, correlation with each user's true effect (simulator)}}.

## Checking effects without the truth {#checking-effects-without-the-truth}

Without a truth, you can still group users by a model's predicted effect and estimate each group's effect from the data. The model here is the [causal forest](#causal-forests) above.

[Example: quintile-effects](../examples/quintile-effects.py)

The example fits a forest on one random half of the sample, ranks the other half's {{out:quintile-effects:users ranked (n), the other half of the sample}} users, and splits them into quintiles of {{out:quintile-effects:quintile 1, users (n)}} users. In each quintile it takes a doubly robust mean of the effect, with its standard error. [Chernozhukov and colleagues (2017)](https://arxiv.org/abs/1712.04802) call such groups "sorted group average treatment effects." Their setting is a randomised experiment, and the pass's logs are not one, so these estimates rest on the assumptions of [chapter 2](#the-assumptions-behind-an-estimate): the covariates block every backdoor path, and no interference holds.

The table sets the three spreads side by side, in orders per user.

| Quintile | Predicted effect | Estimated effect (doubly robust) | True effect (simulator) |
| --- | --- | --- | --- |
| 1 (bottom) | {{out:quintile-effects:quintile 1, predicted effect (mean), orders per user}} | {{out:quintile-effects:quintile 1, estimated effect (doubly robust mean), orders per user}} | {{out:quintile-effects:quintile 1, true effect (simulator), orders per user}} |
| 2 | {{out:quintile-effects:quintile 2, predicted effect (mean), orders per user}} | {{out:quintile-effects:quintile 2, estimated effect (doubly robust mean), orders per user}} | {{out:quintile-effects:quintile 2, true effect (simulator), orders per user}} |
| 3 | {{out:quintile-effects:quintile 3, predicted effect (mean), orders per user}} | {{out:quintile-effects:quintile 3, estimated effect (doubly robust mean), orders per user}} | {{out:quintile-effects:quintile 3, true effect (simulator), orders per user}} |
| 4 | {{out:quintile-effects:quintile 4, predicted effect (mean), orders per user}} | {{out:quintile-effects:quintile 4, estimated effect (doubly robust mean), orders per user}} | {{out:quintile-effects:quintile 4, true effect (simulator), orders per user}} |
| 5 (top) | {{out:quintile-effects:quintile 5, predicted effect (mean), orders per user}} | {{out:quintile-effects:quintile 5, estimated effect (doubly robust mean), orders per user}} | {{out:quintile-effects:quintile 5, true effect (simulator), orders per user}} |

The predictions spread far wider than the estimates. The estimates spread least, and not because the forest overshoots: each quintile's estimate is noisy, as its standard error in the table shows.

The estimated gap between the top and bottom quintiles is {{out:quintile-effects:top minus bottom quintile, estimated effect, orders per user}} orders per user, against a true gap of {{out:quintile-effects:top minus bottom quintile, true effect (simulator), orders per user}}. On these numbers the gap is not distinguishable from zero: the estimate is about half its standard error from zero, yet the true gap sits about one standard error above the estimate.

The quintiles do not track the truth one by one. The second quintile's estimate is negative, and its standard error is larger than its size. You can read the sign and rough size of a gap from errors like these, but not its exact size, which needs more than {{out:quintile-effects:quintile 1, users (n)}} users per quintile.

## Uplift on the discount offer {#uplift-on-the-discount-offer}

The discount offer is the randomised test of [chapter 4](#hold-the-methods-to-a-randomised-benchmark), so its arms can be compared without a model. Here the five learners are refitted on its users, from four covariates: pre-period orders, new, platform and city. None of the pass's learners is reused, so the X-learner in this section is a different model from the one above.

The mean effect of being offered, over all {{out:offer-budget:users in the test (n)}} test users, is the offer's true ITT, the [intention-to-treat effect](#hold-the-methods-to-a-randomised-benchmark) that chapter 4 defines. It is {{out:offer-budget:true effect (simulator), ATE of the offer over all test users, orders per user}} orders per user. That is the offer's truth, not the pass's, whose ATE is {{out:five-learners:true effect (simulator), ATE over all users, orders per user}} in the logs above.

**Uplift** is the change in an outcome that a treatment causes, usually estimated for people with the same characteristics, such as the extra orders that a discount brings. Ranking people by their predicted uplift is a way to choose whom to treat when the budget can't cover everyone. The learners estimate it, and a ranking orders users by its score, highest first.

A **Qini curve** is a chart for judging uplift models, which rank people by how much a treatment is predicted to change their outcome. It plots the extra outcomes gained against the share of people treated, highest predicted effect first; a better ranking's curve tends to climb faster at the start. Here the outcome is orders, and the treatment is the offer. The value at share k is the orders gained if the top k of the test users were offered, counted over all test users: the offered-minus-held-out difference in means among those users, times their number. So the curve ends at the gain from offering everyone, and the gain at a budget is its value at that budget's share. The figure, the table and the budget section all use this one scale.

One number can sum up a whole curve. The **Qini area** is a score for how well a model ranks people by how much a treatment will change their outcome. It's the area between the Qini curve, which plots the extra outcomes gained by treating people in that order, and the line for treating them in random order. We use the raw area, in orders, not the normalised ratio that scikit-uplift returns.

That library, at version {{version:scikit-uplift}}, takes a binary outcome and returns the ratio of the areas. Its normaliser is an unattainable oracle, so the ratio is small for any real ranking. The check uses the library's own scale, on a binary outcome: a user ordered at least once in the 8 weeks, which holds for a share of {{out:qini-by-hand:binary outcome, ordered at least once in the 8 weeks, share of users}} of users. On that outcome the hand version matches the library to six decimals.

![Each ranking's curve starts at zero and climbs with the share of test users offered, highest score first. The true-effect curve is dashed. A dotted line from zero shows a random order. Every curve ends at the same total, the gain from offering everyone.](../examples/figures/qini-curves.svg "Orders gained against the share of all test users offered, highest score first, one curve per ranking")

[Example: qini-by-hand](../examples/qini-by-hand.py)

{{fig:qini-curves}} draws the curves, one line style per ranking, with the true-effect curve dashed as the reference. The value at 20% on each curve is that ranking's [gain at the budget](#offering-to-twenty-percent), which the budget section below computes. On the test's outcomes, the true-effect ranking reaches {{out:qini-by-hand:ranking by the true effect (simulator), Qini curve at the budget, orders gained on the test's outcomes}} orders at 20%. The simulator's noiseless value for the same ranking is {{out:offer-budget:true effect (simulator), orders gained at the budget under the truth}} orders, in the budget section. The Qini areas, in orders, are in the table below.

| Ranking | Qini area (orders) |
| --- | --- |
| X-learner | {{out:qini-by-hand:Qini area, X-learner, orders}} |
| R-learner | {{out:qini-by-hand:Qini area, R-learner, orders}} |
| S-learner | {{out:qini-by-hand:Qini area, S-learner, orders}} |
| DR-learner | {{out:qini-by-hand:Qini area, DR-learner, orders}} |
| T-learner | {{out:qini-by-hand:Qini area, T-learner, orders}} |
| Pre-period orders | {{out:qini-by-hand:Qini area, pre-period orders, orders}} |
| True effect (simulator) | {{out:qini-by-hand:Qini area, true effect (simulator), orders}} |

Every ranking's area is above the random line's, which is zero by definition. The true-effect ranking's area falls among the learners' areas, so the figure does not separate them. No ranking chosen independently of the test's outcomes can, in expectation, have a larger area than the true-effect ranking. Three learners' areas exceed the truth's: S, X and DR. The output prints no sampling error for an area, so this sample cannot say how much of each excess is noise. The normalised ratio on the binary outcome is near zero for the DR-learner, at {{out:qini-by-hand:binary Qini ratio by hand, DR-learner}}, and for the pre-period rule, at {{out:qini-by-hand:binary Qini ratio by hand, pre-period orders}}. Neither is a measure of quality, and we do not quote them as one.

## Offering to twenty percent {#offering-to-twenty-percent}

The Qini curve of [the uplift section](#uplift-on-the-discount-offer) gives each ranking a value at every share. This section turns one of those values into a decision.

A budget turns a ranking into a decision. The budget here is the top 20% of the test users, {{out:offer-budget:users the budget offers to (n)}} users. In this book, the **gain at the budget** is the total extra outcome from treating only as many people as the budget allows, those that a ranking puts first, compared with treating none of them. The test estimates it as the budget times the difference in mean orders between the offered and held-out users among the users that the ranking picks, and that estimate is the curve's value at 20% on the scale above. Its standard error comes from the two groups' sample variances. Its estimand is the mean effect among the users the ranking offers to, scaled by the budget. The gap between that mean and the offer's ITT is what a targeting rule can gain over offering to everyone, so the tables below set the two side by side.

[Example: offer-budget](../examples/offer-budget.py)

The simulator gives the gain at the budget under the truth as {{out:offer-budget:true effect (simulator), orders gained at the budget under the truth}} orders. The table sets each ranking's estimated gain beside its true gain, and its paired difference from the baseline. The baseline is a random 20% of the test users, whose gain the test estimates with no model. A paired difference is the ranking's gain minus the baseline's, with both recomputed on each resample of the test users, so the users they share cancel out of the error.

| Ranking | Estimated gain (SE) | True gain at the budget | Over random 20% (paired SE) |
| --- | --- | --- | --- |
| Random 20% (baseline) | {{out:offer-budget:offering to a random 20%, orders gained at the budget, estimated}} | {{out:offer-budget:offering to a random 20%, orders gained at the budget, true effect (simulator)}} | — |
| S-learner | {{out:offer-budget:S-learner, orders gained at the budget under this ranking, estimated}} | {{out:offer-budget:S-learner, true effect (simulator), orders gained at the budget under this ranking}} | {{out:offer-budget:S-learner, estimated gain minus random 20%'s, orders}} |
| T-learner | {{out:offer-budget:T-learner, orders gained at the budget under this ranking, estimated}} | {{out:offer-budget:T-learner, true effect (simulator), orders gained at the budget under this ranking}} | {{out:offer-budget:T-learner, estimated gain minus random 20%'s, orders}} |
| X-learner | {{out:offer-budget:X-learner, orders gained at the budget under this ranking, estimated}} | {{out:offer-budget:X-learner, true effect (simulator), orders gained at the budget under this ranking}} | {{out:offer-budget:X-learner, estimated gain minus random 20%'s, orders}} |
| DR-learner | {{out:offer-budget:DR-learner, orders gained at the budget under this ranking, estimated}} | {{out:offer-budget:DR-learner, true effect (simulator), orders gained at the budget under this ranking}} | {{out:offer-budget:DR-learner, estimated gain minus random 20%'s, orders}} |
| R-learner | {{out:offer-budget:R-learner, orders gained at the budget under this ranking, estimated}} | {{out:offer-budget:R-learner, true effect (simulator), orders gained at the budget under this ranking}} | {{out:offer-budget:R-learner, estimated gain minus random 20%'s, orders}} |
| Pre-period orders | {{out:offer-budget:pre-period orders, orders gained at the budget under this ranking, estimated}} | {{out:offer-budget:pre-period orders, true effect (simulator), orders gained at the budget under this ranking}} | {{out:offer-budget:pre-period orders, estimated gain minus random 20%'s, orders}} |
| True effect (simulator) | — | {{out:offer-budget:true effect (simulator), orders gained at the budget under the truth}} | — |

No learner beats the baseline by two paired standard errors. The largest differences, for the DR-learner and the R-learner, fall short of that. The pre-period rule's difference is smaller still. Each estimate also lies within about a standard error of its own true gain, the largest deviations for the DR- and R-learners. That is what an unbiased but noisy test looks like on one sample.

The learners' picks have a true mean effect between {{out:offer-budget:X-learner, true effect (simulator) among the users it offers to, orders per user}} and {{out:offer-budget:S-learner, true effect (simulator) among the users it offers to, orders per user}} orders per user, a little above the offer's ITT of {{out:offer-budget:true effect (simulator), ATE of the offer over all test users, orders per user}}. The pre-period picks sit at {{out:offer-budget:pre-period orders, true effect (simulator) among the users it offers to, orders per user}}, which is no better than offering at random. On this sample the gap between the picks and the ITT is narrow.

On the truth, the learners' picks gain between {{out:offer-budget:R-learner, true effect (simulator), orders gained at the budget under this ranking}} and {{out:offer-budget:S-learner, true effect (simulator), orders gained at the budget under this ranking}} orders, against {{out:offer-budget:true effect (simulator), orders gained at the budget under the truth}} for the truth's own picks. So the learners capture under half of what the truth could.

Every ranking overlaps the truth's picks more than chance would give, and chance is 20%. The S-learner's picks overlap by {{out:offer-budget:S-learner, overlap with the users the truth offers to (share of the budget)}}, the DR-learner's by {{out:offer-budget:DR-learner, overlap with the users the truth offers to (share of the budget)}}, and the pre-period rule's by {{out:offer-budget:pre-period orders, overlap with the users the truth offers to (share of the budget)}}.

## Decisions on who gets it {#decisions-on-who-gets-it}

Without a truth, you can do three things with [the gains at 20%](#offering-to-twenty-percent). First, read each ranking's gain with its standard error, and never rank learners on one estimate. Second, compare each ranking with the baseline, a random fifth, using the paired difference, and ask whether that difference is larger than its error. Third, check a ranking on a fresh randomised group before acting on it, because each gain is only an estimate.

The baseline is a random fifth, because the test estimates its gain with no model. The pre-period rule is one more candidate, and it is not a safe default. Its picks' true mean sits at the offer's ITT, so in the simulator, history targets no better than random.

A test sized for the average effect is rarely sized to rank learners. The DR-learner's gain over random is {{out:offer-budget:DR-learner, estimated gain minus random 20%'s, orders}}, a difference the test cannot separate from zero, while the simulator puts the five learners' true gains between {{out:offer-budget:R-learner, true effect (simulator), orders gained at the budget under this ranking}} and {{out:offer-budget:S-learner, true effect (simulator), orders gained at the budget under this ranking}} orders. A planner who wants a ranking should size the test for the gain at the budget, and for the difference between two rankings, not for the average.

We recommend a random fifth as the baseline, and treating each learner's ranking, and the pre-period rule, as a candidate. The offer should switch only when a fresh randomised test, sized for the difference, shows a gain above the baseline's by more than its error. This test does not show that for any candidate, so it does not justify switching the offer to any of them. What else could change the answer is the question for [chapter 6](#a-household-nobody-logged).
