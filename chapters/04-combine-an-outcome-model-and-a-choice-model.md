---
chapter_id: combine-an-outcome-model-and-a-choice-model
---

# Combine an outcome model and a choice model

By the end of this chapter you can predict each user's orders with and without the pass, turn those predictions into an average treatment effect on the treated (ATT) and an average treatment effect (ATE), and cross-fit the machine-learning nuisance models so that no user's prediction comes from a model that saw that user. [Chapter 1](#one-adjustment-for-history) ended on a straight-line model of orders, and chapter 3 weighted users by the choice model's [propensity score](#the-choice-model-by-hand). Each of those rests on one model, and the book has already seen a single model land far from the truth ([matching](#matching-for-the-att)). This chapter combines the two models, so that one wrong model does not have to be fatal, and then tests the combination against a randomised benchmark.

## g-computation by hand {#g-computation-by-hand}

**g-computation** estimates an effect by predicting each user's outcome under each treatment, then averaging the difference over the users that the estimand is about. Here the outcome model is a regression fitted separately to the buyers and to the other users, so each arm has its own line of orders against the covariates. Every user is then predicted twice: once on the buyers' line, which gives the outcome with the pass, and once on the others' line, which gives the outcome without it. The mean of the difference over the buyers is the ATT. The mean over all users is the ATE.

This is the regression of [chapter 1](#one-adjustment-for-history) with one change. Chapter 1 fitted one line with a shared slope for the pass, so the pass's effect was the same for every user. Two lines let the pass's effect differ between users, through the covariates. Each line is still straight in the covariates, so the straight-line assumption is loosened, not removed. [Cross-fitting](#why-fitting-and-estimating-on-the-same-users-biases) and [double machine learning](#double-machine-learning) are the sections that let the outcome model bend.

The estimates rest on the assumptions that [chapter 2](#the-assumptions-behind-an-estimate) sets out, exchangeability given covariates and positivity, and on the linear form of each arm's model, which the data cannot check. The simulator meets the first two: its graph is the one chapter 2 drew, and every user has some chance of buying. The linear form is false in this simulator: orders bend multiplicatively, so each arm's straight line is only an approximation, which is the gap that the [cross-fitted learners](#why-fitting-and-estimating-on-the-same-users-biases) close.

The script fits both lines and prints the two estimates, their bootstrap intervals and the simulator's truths.

[Example: g-computation](../examples/g-computation.py)

On {{out:g-computation:users (n)}} users, {{out:g-computation:buyers (n)}} bought the pass. The ATT over the buyers is {{out:g-computation:ATT, g-computation, interval}} orders per user, with a 95% percentile bootstrap interval over users. The true effect (simulator) over the buyers is {{out:g-computation:true effect (simulator), ATT over the buyers, orders per user}} orders per user, and the interval contains it.

The ATE over all users is {{out:g-computation:ATE, g-computation, interval}} orders per user, and the true effect (simulator) over all users is {{out:g-computation:true effect (simulator), ATE over all users, orders per user}}, which the interval also contains.

Every number in this section comes from one simulated sample, so each interval is for that sample. Two things in the output need care. The ATT and the ATE are different estimands over different groups, so the printed difference of {{out:g-computation:difference of unrounded estimates, ATE minus ATT, orders per user}} orders per user does not measure how much the effect varies across users. The estimated gap also points the other way from the truths: the true ATT is slightly above the true ATE, but the estimated ATE is above the estimated ATT. Both gaps are small against the intervals, so the direction of the gap is not settled here.

The interval is a percentile bootstrap that refits both arm models in each draw. That refit is cheap for an ordinary regression. It is not cheap for the machine-learning models that the later sections need, which is why those sections resample instead.

## Doubly robust estimation by hand {#doubly-robust-by-hand}

g-computation needs the outcome model to be right. The other route needs the choice model to be right: [chapter 3](#weights-for-the-ate) weighted each user by the inverse of the probability of the arm that the user was in, and inverse probability weighting (IPW) estimates the ATE from those weights alone. A **nuisance model** is a fitted model that an estimate needs but that is not itself the target. The outcome model and the choice model are both nuisance models here. An estimator that uses both can draw on each.

The estimator is **augmented inverse probability weighting**, written AIPW. For one user, take the outcome model's predicted orders with the pass minus its predicted orders without it, then add the user's residual from the outcome model of the user's own arm, divided by the probability of the arm that the user was in, with the sign that matches that arm. The mean over all users estimates the ATE.

An estimator that stays consistent when either of its nuisance models is right is a **doubly robust estimator**, provided the identifying assumptions hold and the propensity stays away from 0 and 1 ([positivity](#the-assumptions-behind-an-estimate) and [overlap](#overlap-and-trimming)). [Imbens and Xu (2025)](https://doi.org/10.1257/jep.20251440) state that the AIPW estimator is consistent if either the propensity score model or the outcome model is correctly specified, and that when both are right it reaches the semiparametric efficiency bound, citing Bang and Robins (2005) for that claim. Doubly robust does not mean robust to anything. If both nuisance models are wrong, AIPW is biased like the others.

The run puts regression, IPW and AIPW on the same data, first with both models including pre-period orders, and then with each model leaving them out in turn. Pre-period orders are the confounder the book has been adjusting for since [chapter 1](#one-adjustment-for-history): they drive both who buys the pass and how many orders a user places. Leaving them out of one model is the planted omission. Neither model is exactly right in this world, since the outcome is a straight line where orders bend multiplicatively, and the choice logit has no term for the corner of new users with the fewest orders. So the run shows AIPW absorbing one planted omission, not the textbook case of one exactly right model.

[Example: aipw-one-model-wrong](../examples/aipw-one-model-wrong.py)

With both models including pre-period orders, the three estimates of the ATE are {{out:aipw-one-model-wrong:ATE, regression, both models include pre-period orders, orders per user}} orders per user for regression, {{out:aipw-one-model-wrong:ATE, IPW, both models include pre-period orders, orders per user}} for IPW and {{out:aipw-one-model-wrong:ATE, AIPW, both models include pre-period orders, orders per user}} for AIPW.

The true effect (simulator) over all users is {{out:aipw-one-model-wrong:true effect (simulator), ATE over all users, orders per user}} orders per user. The three agree to within a few hundredths, and the example prints no intervals.

With the outcome model leaving pre-period orders out, regression gives {{out:aipw-one-model-wrong:ATE, regression, outcome model leaves out pre-period orders, orders per user}}, far above the truth. IPW does not use the outcome model, so it is unaffected, and it gives {{out:aipw-one-model-wrong:ATE, IPW, outcome model leaves out pre-period orders, orders per user}}. AIPW gives {{out:aipw-one-model-wrong:ATE, AIPW, outcome model leaves out pre-period orders, orders per user}}. The choice model still includes pre-period orders, and its correction removes most of the outcome model's error.

With the choice model leaving pre-period orders out, the pattern reverses. Regression, which does not use the choice model, gives {{out:aipw-one-model-wrong:ATE, regression, choice model leaves out pre-period orders, orders per user}}. IPW gives {{out:aipw-one-model-wrong:ATE, IPW, choice model leaves out pre-period orders, orders per user}}, far above the truth. AIPW gives {{out:aipw-one-model-wrong:ATE, AIPW, choice model leaves out pre-period orders, orders per user}}.

![Two panels, one for each omission. In each, the three estimators are rows, each with a dot at its estimate and a line from the dot to a dashed vertical line at the true effect. With the outcome model leaving pre-period orders out, the regression dot lies far from the line and the IPW and AIPW dots lie near it. With the choice model leaving them out, the IPW dot lies far from the line and the regression and AIPW dots lie near it.](../examples/figures/one-model-wrong.svg "Regression, IPW and AIPW for the ATE, one panel leaves pre-period orders out of the outcome model, the other out of the choice model")

{{fig:one-model-wrong}} shows the chapter's one idea. Each single-model estimator misses when its own model leaves out the confounder, and AIPW stays close to the truth when either model does. The protection is an argument about consistency, and the numbers illustrate it without proving it.

## Why fitting and estimating on the same users gives a biased answer {#why-fitting-and-estimating-on-the-same-users-biases}

The nuisance models in [doubly robust estimation](#doubly-robust-by-hand) were linear, so the example could fit them on every user and predict for every user. A machine-learning nuisance model is more flexible, and that is where the trouble starts. A model fitted on some users predicts those same users better than it predicts new ones, because its fit includes some of each user's own outcome. The AIPW estimate averages over those predictions, so the in-sample advantage can reach the estimate. An outcome model that fits its own users closely leaves small residuals, so the AIPW correction shrinks toward the plug-in estimate.

**Cross-fitting** removes that advantage. It splits the users into folds, fits the nuisance models on all folds but one, and predicts the fold left out. Each user's prediction then comes from a model that never saw that user's outcome. [Cross-validation](https://rollingedition.com/concepts/model-evaluation/cross-validation) scores a model on held-out data; cross-fitting uses the held-out predictions as the inputs to the estimate. The book's cross-fitting examples share one set of folds, so the chapters that follow compare like with like.

The cross-fitting comparison fits the outcome models and the choice model twice, with a gradient-boosted tree learner: once on every user, and once cross-fitted. It then compares the two AIPW estimates.

[Example: cross-fitting-matters](../examples/cross-fitting-matters.py)

Cross-fitting moved the AIPW estimate from {{out:cross-fitting-matters:ATE, AIPW, nuisances fitted on the users they score, orders per user}} to {{out:cross-fitting-matters:ATE, AIPW, cross-fitted (5 folds), orders per user}} orders per user, further from the true {{out:cross-fitting-matters:true effect (simulator), ATE over all users, orders per user}}, and the R-squared shows why it is still the right default.

The outcome model's R-squared on its own users is {{out:cross-fitting-matters:outcome model among the others, R-squared on its own users, fitted in-sample}} in-sample and {{out:cross-fitting-matters:outcome model among the others, R-squared on those users, cross-fitted}} cross-fitted, and the in-sample fit beats the cross-fitted fit on its own users.

That is the result to read. Cross-fitting takes out the in-sample advantage on the predictions. It does not guarantee that the estimate moves toward the truth. Here it moved the estimate by {{out:cross-fitting-matters:difference, orders per user (3 decimals)}} orders per user, away from the truth. The R-squared gap is the evidence the example can give: the in-sample model fits its own users more closely than it fits new ones. Whether that gap moves a particular estimate depends on the data, which is why the chapter prints both. The move is under one standard error: the cross-fitted interval in [double machine learning](#double-machine-learning) puts the standard error at about 0.07.

The learner is `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier` in scikit-learn, with a fixed random seed and early stopping off, so every run fits the same trees. The code reads platform and zone as categories, not as numbers. A tree that reads zone as a number splits the zones in the order of their codes, an order with no meaning, and reading zone as a category removes that dependence. It is still a choice. A different encoding gives different trees and different estimates, and the outputs here do not show by how much.

## Double machine learning {#double-machine-learning}

**Double machine learning** (DML) is cross-fitted estimation built on an **orthogonal score**: a score whose expected value does not move to first order when the nuisance predictions are slightly wrong. A small nuisance error therefore leaves only a product of errors, and the estimate stays close to the truth when both errors are small. DML's interval needs both nuisance models learned well enough that the product of their errors shrinks faster than one over the square root of n, and it needs overlap. [Chernozhukov and colleagues (2018)](https://doi.org/10.1111/ectj.12097) give the method and its theory, and call the cross-fitted combination double or debiased machine learning. This section uses two models from that paper.

The first is the **partially linear model**. The outcome is a linear function of the treatment, with coefficient θ, plus an unknown function g of the covariates. The estimator predicts the outcome and the treatment from the covariates, cross-fitted, subtracts those predictions to get residuals, and regresses the outcome residual on the treatment residual. The coefficient is a weighted average of users' effects. It weights each user's effect by the variance of the pass given the covariates, e(1 − e), where e is the propensity, so users whose chance of buying is near one half count most. It equals the ATE only when effects are constant or do not vary with that variance, so it is not the ATE in general. That is the point [chapter 1](#one-adjustment-for-history) made about the regression's pass coefficient.

The second is the **interactive model**, which models the outcome separately for each arm, as the [AIPW estimator](#doubly-robust-by-hand) does. Its ATE is the AIPW estimate computed on cross-fitted nuisance predictions. It targets the ATE.

The hand computation covers both, on [the book's shared folds](#why-fitting-and-estimating-on-the-same-users-biases), with intervals from the per-user scores.

[Example: dml-by-hand](../examples/dml-by-hand.py)

By hand, with a bootstrap interval, the partially linear coefficient is {{out:dml-by-hand:partially linear coefficient (a weighted average of effects, not the ATE), orders per user}} orders per user, a weighted average of effects and not an ATE. Weighted the same way, the simulator's truth is {{out:dml-by-hand:true effect (simulator), variance-weighted average of effects, orders per user}} orders per user, so the coefficient has its own truth.

The interactive estimate of the ATE is {{out:dml-by-hand:interactive estimate of the ATE, cross-fitted, orders per user}} orders per user. The true effect (simulator) is {{out:dml-by-hand:true effect (simulator), ATE over all users, orders per user}} orders per user for the ATE and {{out:dml-by-hand:true effect (simulator), ATT over the buyers, orders per user}} orders per user for the ATT, and the interactive interval contains the true ATE. It is the wider of the two intervals, and the interactive score divides by the propensity: the clipped users sit in [chapter 3's overlap corner](#overlap-and-trimming), and the partially linear coefficient gives them almost no weight, which is the usual reason the interactive interval is the wider.

The interval is a [percentile bootstrap](#intervals-by-bootstrap) that resamples each user's cross-fitted scores and holds the nuisance predictions fixed. It does not refit the learners in each draw, which would take far longer. With an orthogonal score and cross-fitting, the variance of the per-user scores is the estimator's first-order variance, which is why the bootstrap matches DoubleML's analytic interval. It leaves out the one random fold split and the finite-sample error in the nuisance models, so it is an approximation.

Two libraries fit the same partially linear model. EconML's `LinearDML` and DoubleML's `DoubleMLPLR` are run on the book's folds and learners, and the example checks that they match each other.

[Example: dml-libraries-agree](../examples/dml-libraries-agree.py)

`LinearDML` gives {{out:dml-libraries-agree:partially linear coefficient, LinearDML (EconML), orders per user}} orders per user, and `DoubleMLPLR` gives {{out:dml-libraries-agree:partially linear coefficient, DoubleMLPLR (DoubleML), orders per user}}, with analytic intervals from each library's own standard error, so its upper end can differ a little from the bootstrap interval by hand. The code asserts that the two coefficients agree to within a millionth. That checks the code, since the models, folds and learners are the same. It says nothing about whether the model is right.

The interactive model is run in its own example, with DoubleML's `DoubleMLIRM`.

[Example: interactive-ate-from-doubleml](../examples/interactive-ate-from-doubleml.py)

`DoubleMLIRM` gives an interactive ATE of {{out:interactive-ate-from-doubleml:interactive ATE, DoubleMLIRM (DoubleML), orders per user}} orders per user, against the hand computation in [double machine learning](#double-machine-learning), which gave {{out:dml-by-hand:interactive estimate of the ATE, cross-fitted, orders per user}}. The point estimates agree to two decimals. The intervals differ at the upper end, because the two methods compute them differently: DoubleML's is analytic, and the hand computation's is a bootstrap. The difference is in the interval, not in the estimate.

## Hold the methods to a randomised benchmark {#hold-the-methods-to-a-randomised-benchmark}

Regression, IPW and AIPW are checked against the truth, which only a simulator has. A real analysis has no truth, so this section uses the nearest check that a real analysis can get: a randomised experiment on the same product. The design follows LaLonde (1986), as Dehejia and Wahba (1999) describe it. The discount offer in the app was tested at random. {{out:lalonde-on-the-app:test users offered (n)}} test users were offered it, and the rest of the test users were held out. A second group, {{out:lalonde-on-the-app:outside users (n)}} users, never entered the test: they signed up after it began, so they are newer than the test users and are not a random comparison. The observational methods compare the offer's redeemers with those outside users, as a real analysis must. The randomised comparison uses the test users only.

A randomised test gives two clean numbers, and the benchmark is their ratio. The **intention-to-treat effect** (ITT) is the difference in mean outcome between everyone assigned to the offer and everyone not assigned, whether or not they took it up. For the offer, that average runs over all test users, offered and held out, and it is estimated by the mean orders among offered test users minus the mean among held-out ones. **Take-up** is the share of the users offered the treatment who take it.

The ITT is diluted by the offered users who did not redeem, so it is not the effect on those who did. Dividing it by take-up gives the effect on the redeemers, the ATT among redeemers, under two assumptions. The first is **one-sided non-compliance**: users not offered the treatment cannot take it, so the only users who can take the treatment are the offered ones. The second is the [exclusion restriction](#compliers-always-takers-and-never-takers), the assumption that the offer acts on orders only through redeeming; [chapter 7](#the-four-assumptions) takes it up. Under both assumptions, and given random assignment and take-up above zero, the ITT divided by take-up estimates the ATT among redeemers. The randomised benchmark is therefore an estimate of that ATT, with its own interval, and so is each observational estimate. This section does not generalise the ratio beyond one-sided non-compliance. [Chapter 7](#wald-and-the-late) does that.

The chapter's observational estimates target the same ATT among redeemers, so the comparison is between estimates of one estimand. The comparison that would be wrong is the whole offer arm against the outside users, which would target that ITT and, against the outside users, would be confounded as well. The simulator's truth for the offer's effect over the offered users is {{out:lalonde-on-the-app:true effect (simulator), ITT of the offer over all offered users, orders per user}} orders per user, far smaller than the effect on the redeemers. Because the offer went to a random half of the test, that mean over the offered users is, in expectation, the ITT over all test users.

The output sets each observational estimate beside the benchmark and the true ATT among redeemers.

[Example: lalonde-on-the-app](../examples/lalonde-on-the-app.py)

Against the outside users, the naive difference is {{out:lalonde-on-the-app:naive difference, redeemers minus outside users (not an ATT), orders per user}} orders per user, which is not an ATT, against a true ATT among redeemers of {{out:lalonde-on-the-app:true effect (simulator), ATT among redeemers, orders per user}} orders per user.

Adjusted for the covariates, regression gives {{out:lalonde-on-the-app:ATT among redeemers, regression, orders per user}} orders per user and IPW gives {{out:lalonde-on-the-app:ATT among redeemers, IPW, orders per user}}. Cross-fitted AIPW gives {{out:lalonde-on-the-app:ATT among redeemers, AIPW (cross-fitted), orders per user}} orders per user, and its interval contains the truth.

The randomised benchmark, the ITT over take-up, is {{out:lalonde-on-the-app:randomised benchmark, ITT over take-up (ATT among redeemers), orders per user}} orders per user, and its interval also contains the truth.

The benchmark lands above the truth and the AIPW estimate near it, but the benchmark's interval is far wider, so one sample cannot rank them. Take-up is {{out:lalonde-on-the-app:take-up among offered test users}} of the offered users, so the benchmark divides the ITT by that share, and any sampling error in the ITT is scaled up by the same factor. The benchmark's interval is {{out:lalonde-on-the-app:benchmark interval width over AIPW interval width}} times as wide as the AIPW interval, and the two overlap.

The benchmark does not confirm the AIPW estimate. It is a different estimate of the same estimand, under assumptions that the observational comparison does not share. [Dehejia and Wahba (1999)](https://doi.org/10.1080/01621459.1999.10473858) describe the same kind of design: they pair the experimental treated with non-experimental comparison units, and compare the result with the experimental benchmark. [Imbens and Xu (2025)](https://doi.org/10.1257/jep.20251440) conclude that nonexperimental methods sometimes replicate experimental benchmarks, and that better tools now help assess when they are likely to succeed. Both conclusions are the authors' own. On this product, the benchmark and one observational estimate both contain the truth, and that is all this comparison shows.

## Decisions on the outcome model {#decisions-on-the-outcome-model}

This chapter fixed several choices that the next chapters inherit. Each is a working rule, and each is a choice a reader could make differently.

**Every estimate names its estimand on its line.** The ATT is over the buyers or the redeemers, and the ATE over all users. The partially linear coefficient is a weighted average of effects, and it is labelled as one. An ATE with an ATT's label, or the reverse, is an error.

**The folds and the learners are fixed here.** The cross-fitting examples print their folds and settings: {{out:dml-by-hand:folds}}. The learner is gradient-boosted trees with a fixed seed, early stopping off, and platform and zone read as categories. [Chapter 5](#meta-learners-by-hand) and [chapter 6](#a-household-nobody-logged) use the same folds and learners, so their results are comparable with these.

**The propensity is clipped, not trimmed.** The cross-fitted estimators keep the fitted propensity inside the band [0.01, 0.99], which DoubleML calls its `trimming_threshold`. Clipping trades a bias for a smaller variance: it changes the weights on the {{out:dml-by-hand:users with propensity clipped (n)}} users whose fitted propensity falls outside the band, and it drops none. Without clipping, the interactive estimate is {{out:dml-by-hand:interactive estimate of the ATE, propensity not clipped, orders per user}} orders per user, against {{out:dml-by-hand:interactive estimate of the ATE, cross-fitted, orders per user}} with it. This is not the trimming of [chapter 3](#overlap-and-trimming), which changes the population an estimate describes.

**Intervals hold the learners fixed.** The bootstrap for the cross-fitted estimators resamples the scores and leaves the nuisance predictions as they are. The g-computation interval refits its linear models, because refitting is cheap for them. Neither interval carries the variation of fitting the learners, and neither is a full uncertainty.

**No data can check the assumptions.** Exchangeability given covariates, positivity, the form of each nuisance model and, for the benchmark, one-sided non-compliance and exclusion are all assumed. The first two are built into the simulator, as [g-computation](#g-computation-by-hand) says, and in this simulator the linear form is false. The randomised benchmark is the closest thing to a check, and it checks one product and one test.

**What is still open.** The chapter does not establish how much the encoding of zone and platform matters, and it does not establish that cross-fitting moves an estimate toward the truth; on this sample it did not. The next chapters take up what these nuisance models are for. [Chapter 5](#why-one-average-hides-who-gains) is about who gains from the pass, and [chapter 6](#bound-the-bias-from-what-was-not-logged) measures how much a missed confounder would have to change the answer.
