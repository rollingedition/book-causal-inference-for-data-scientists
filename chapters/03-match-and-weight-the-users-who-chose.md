---
chapter_id: match-and-weight-the-users-who-chose
---

# Match and weight the users who chose

By the end of this chapter you can check whether buyers and other users overlap, and whether weighting makes them alike, then estimate the average treatment effect on the treated (ATT) and the average treatment effect (ATE) by matching or weighting, each with a bootstrap interval. The problem is the one the [naive difference](#the-naive-difference) showed, and that [the gap before the pass](#the-gap-before-the-pass) measured: the buyers were not like the rest before week 0. So this chapter does not compare the buyers with everyone. It compares each buyer with users who had a similar chance of buying the pass.

## The choice model by hand {#the-choice-model-by-hand}

A **propensity score** is the probability that a person gets the treatment, given what's known about them beforehand. Matching or weighting people by it can balance the treated and untreated groups on those known characteristics, though not on anything unmeasured. Here it is the probability that a user buys the pass, given the covariates. [Matching](#matching-for-the-att) pairs each buyer with the non-buyer whose score is nearest, and weighting counts each user by a function of the score. So the score comes first, and this section fits it by hand.

The choice model uses all seven covariates of the adjustment set that [chapter 2](#the-backdoor-criterion) sets out: pre-period orders, log basket, new, office, the two platform indicators, and zone. City is in the set too, but it enters through the zones, since each zone lies in one city and city indicators would be collinear with the zone indicators. [Chapter 1](#one-adjustment-for-history) adjusted for three of them, pre-period orders, city and platform, and left four out. The model holds one indicator for each zone except a reference zone. The zone terms are fixed effects, one coefficient per zone, not a random effect with a fitted variance.

Reading the score as a probability of choice relies on exchangeability given covariates, as [chapter 2](#the-assumptions-behind-an-estimate) sets out.

The model is logistic regression, and the example fits it by Newton's method: a few steps of an update that moves the coefficients toward the maximum of the likelihood, stopping when the change is negligible. It converges in {{out:propensity-by-hand:Newton steps to converge}} steps. The same model fitted by scikit-learn {{version:scikit-learn}}, with `solver="newton-cholesky"` and no penalty, gives the same coefficients. The largest difference between the two sets of coefficients is {{out:propensity-by-hand:largest absolute difference, all coefficients}}, so the score is one thing that two fits agree on, not a property of one library.

[Example: propensity-by-hand](../examples/propensity-by-hand.py)

The score is a probability. A weight built from it needs a calibrated score: among users given a score of p, about a share p should buy. [Machine Learning with Tabular Data](https://rollingedition.com/concepts/model-evaluation/calibrated) defines that property. Calibration is needed but not enough: a constant score at the buyers' share is calibrated and useless as a weight. If the score is miscalibrated, each weight is one over the wrong probability, and the weighted groups stand for the wrong population. This chapter's examples do not print a calibration table, so the checks below test the weights through balance, not through calibration.

## Overlap and trimming {#overlap-and-trimming}

**Overlap**, in causal inference, is the presence of both treated and untreated units with the same measured characteristics. Where it's missing there is no one comparable, so an estimate of the effect there has to extrapolate from units that differ. Here it is measured as the range of scores where buyers and other users both occur. The check takes that range over the scores, because the score summarises the covariates, and it is coarse: a gap inside the range does not show. Positivity, which [chapter 2](#the-assumptions-behind-an-estimate) sets out, is an assumption that this section checks on the scores. The data hold only the choices that were made, so positivity cannot be proved from them.

The two groups overlap between {{out:overlap:overlap of the scores, both groups}}. Outside that range, {{out:overlap:buyers above the overlap (no control with a score that high)}} buyers have a score higher than any non-buyer's, and {{out:overlap:others below the overlap (no buyer with a score that low)}} non-buyers have a score lower than any buyer's. A buyer above the overlap has no comparable non-buyer, and a non-buyer below it has no comparable buyer. Every buyer inside the range has non-buyers with similar scores. The estimates still keep every buyer: the buyers above the overlap are matched to the highest-scoring non-buyer, and so lean on it.

The ATE needs more. It needs a buyer like each user, including the users with low scores, and no buyer is like some of them. The ATT needs a non-buyer like each buyer; the ATE needs a buyer like each user. So the corner of low-score users hurts the ATE and barely touches the ATT. In this simulated world that corner is new users with few orders before week 0. The usual remedy is trimming: drop the users whose scores fall outside a range. [Imbens and Xu (2025)](https://doi.org/10.1257/jep.20251440) describe the rule that Crump, Hotz, Imbens and Mitnik (2009) proposed. It selects the subsample that minimises the variance of the average effect over the users kept, and it trims the users with scores outside 0.1 to 0.9. The chapter uses that rule.

[Example: overlap](../examples/overlap.py)

Trimming changes the population that the estimate describes, and the estimand has to say so. The ATE over the users kept is a new estimand, which this chapter calls the trimmed ATE. Its simulator truth is {{out:overlap:true effect (simulator), ATE over the users kept after trimming, orders per user}} orders per user, against {{out:overlap:true effect (simulator), ATE over all users, orders per user}} for every user. The trimmed ATT, over the buyers kept, is a different question again, and it needs its own truth.

In this world the two untrimmed truths are close: the ATT over the buyers is {{out:overlap:true effect (simulator), ATT over all buyers, orders per user}}, and the ATE over every user is {{out:overlap:true effect (simulator), ATE over all users, orders per user}}. The closeness is the simulator's design: buying barely follows each user's effect, although the effect varies a great deal across users. A gap that small is smaller than any interval that this chapter prints, so no estimate here can order the two reliably. The two averages still differ in principle, because they cover different groups of users, and the simulator gives those groups different effects.

![Two overlaid histograms of the propensity score, one for users who bought the pass and one for those who did not, with dashed vertical lines at 0.1 and 0.9 marking the trimming bounds](../examples/figures/overlap-of-scores.svg "The propensity score for buyers and other users, with the trimming bounds at 0.1 and 0.9")

{{fig:overlap-of-scores}} overlays the two groups' score histograms, buyers in the accent colour and other users in grey. The dashed lines mark the trimming bounds at 0.1 and 0.9, and the users outside them are the ones the trim drops. Almost all of the low-score users are non-buyers: {{out:overlap:others with a score below 0.1}} non-buyers have a score below 0.1, against {{out:overlap:buyers with a score below 0.1}} buyers. The trim drops {{out:overlap:others dropped by the trim}} non-buyers and {{out:overlap:buyers dropped by the trim}} buyers, so nearly all of the dropped users are non-buyers in the low-score corner.

## Balance before and after {#balance-before-and-after}

Overlap says whether comparable users exist. Balance says whether, once weighted, the groups are alike on each covariate. Two sets of weights are checked here: the ATT weights make the non-buyers look like the buyers, and the ATE weights make both groups look like all users. [The weights section](#weights-for-the-ate) defines both.

The check gives each covariate one number before weighting and one after. The **standardised mean difference** is the gap between two groups' averages on a variable, divided by the variable's standard deviation, pooled over the two groups. Having no units, it can be compared across variables, and it's used to check whether groups are alike. After weighting, the averages are weighted ones, but the standard deviation stays the one without weights, so the values before and after share one scale. A difference of zero means the groups have the same mean. No threshold is agreed, but a standardised difference below 0.1 has been taken to indicate a negligible difference (Austin 2011, [in the *Multivariate Behavioral Research* paper](https://doi.org/10.1080/00273171.2011.568786), citing Normand et al. 2001). This chapter prints the values and does not judge them against that line.

Weighting removes the covariate gaps, but the ATE weights leave the zones less balanced than the ATT weights do. Before weighting, the log basket is furthest from balance, at {{out:balance-table:log basket, standardised difference before weighting}}. After the ATT weights, the largest difference over the zone indicators is {{out:balance-table:largest absolute difference over zone indicators, after ATT weights}}; after the ATE weights it is {{out:balance-table:largest absolute difference over zone indicators, after ATE weights}}. The ATE weights give large weight to the users with low scores, which the ATT weights give little, so they can leave a zone less balanced.

[Example: balance-table](../examples/balance-table.py)

The example counts the covariates and zone indicators under 0.1 after the ATT weights: {{out:balance-table:covariates and zone indicators with an absolute difference under 0.1, after ATT weights}}, and it asserts that every one is under 0.1.

**Working rule:** Before you read a weighted estimate, print the standardised difference of each covariate and each zone indicator, before and after weighting. A value above 0.1 after weighting is a reason to look at the weights. A value under 0.1 is not a pass.

## Matching for the ATT {#matching-for-the-att}

Nearest-neighbour matching is a way to estimate a treatment's effect without an experiment. Each treated person is paired with the most similar untreated one, often by propensity score (the estimated chance of being treated), and their outcomes are compared. Differences between them that weren't measured can still bias the result. Here each buyer is paired with the non-buyer whose score is closest. The estimate of the ATT is the mean of the buyers' orders minus the mean of their matched non-buyers' orders. Matching can be done with replacement, so a non-buyer can serve more than one buyer, or without it, so each non-buyer is used once. Without replacement, the buyers are matched in the order in which they are listed, and each takes the nearest non-buyer still free. The two give different answers on the same sample, and the example prints both.

Before you run it, predict: if each buyer is matched to the nearest non-buyer on the score, will the matched ATT land near the true ATT?

[Example: match-for-att](../examples/match-for-att.py)

On this sample it does not. The matched ATT with replacement is {{out:match-for-att:matched ATT, nearest neighbour with replacement, orders per user}} orders per user, against a truth of {{out:match-for-att:true effect (simulator), ATT over the buyers, orders per user}} over the {{out:match-for-att:buyers (n)}} buyers: a difference of {{out:match-for-att:distance from the true ATT, orders per user}} orders per user. One sample cannot say whether a miss of that size is bias or chance, because an estimator can land that far off and still be unbiased.

Without replacement, the matched ATT is {{out:match-for-att:matched ATT, nearest neighbour without replacement, orders per user}}, which sits {{out:match-for-att:distance from the true ATT without replacement, orders per user}} above the truth on this sample. The next paragraph shows where the matches go wrong.

Without replacement, the matches are poor where non-buyers are scarce. The buyers are matched in list order, and each takes the nearest non-buyer still free, so the buyers with the highest scores, which have few non-buyers near them, end up with matches far away. {{out:match-for-att:buyers matched more than 0.05 away in score, without replacement}} of buyers are matched more than 0.05 away in score, against {{out:match-for-att:buyers matched more than 0.05 away in score, with replacement}} with replacement. For the highest-scoring tenth of buyers the mean gap is {{out:match-for-att:mean score gap, highest tenth of buyers, without replacement}}, against {{out:match-for-att:mean score gap, highest tenth of buyers, with replacement}}.

The matching leans on few non-buyers. {{out:match-for-att:controls used as a match}} non-buyers were used as a match, and the most-used one serves {{out:match-for-att:most buyers matched to one control}} buyers. An estimate that depends on so few matches moves a lot from sample to sample.

The matched ATT with replacement comes with a 95% percentile bootstrap over users, as [intervals by bootstrap](#intervals-by-bootstrap) sets out: {{out:match-for-att:matched ATT, with replacement, interval}} orders per user. That interval contains the truth on this sample, and the example prints that too. But it is not a guarantee. The bootstrap is not valid for nearest-neighbour matching with a fixed number of matches, as [Abadie and Imbens (2008)](https://doi.org/10.3982/ECTA6474), on the failure of the bootstrap for matching estimators, show: the bootstrap variance diverges from the true variance. So this interval has no guaranteed coverage, and that it contains the truth here is one sample's result.

The weights below answer the same ATT question without matching, and on this sample they do not agree with the matches.

## Weights for the ATE {#weights-for-the-ate}

Inverse probability weighting (IPW) is a way to estimate a treatment's effect without an experiment. Each person is weighted by one over the probability of the treatment they got, given their measured characteristics, so that the treated and untreated groups become comparable on those characteristics. Here the probability comes from the score. For the ATE, a buyer gets the weight one over the score, and a non-buyer gets one over one minus the score, so each group stands for the whole population. For the ATT, buyers keep weight one, and non-buyers get the score over one minus the score, so the non-buyers stand for the buyers.

The code applies one refinement and one rescaling from [Hernán and Robins](https://miguelhernan.org/whatifbook), in their book *Causal Inference: What If*. The refinement is stabilisation, in section 12.3: the numerator of each weight is the overall share of the group, so the weights have mean one and a narrower range. The rescaling is normalisation, the Hájek form: the estimate divides the weighted sum of outcomes by the sum of the weights. Stabilisation changes the weights but not this estimate. The Hájek form divides by each group's weight sum, so a factor that is constant within a group cancels. Stabilisation still matters for an unnormalised estimator, and for reading the size of the weights.

[Example: weight-for-ate](../examples/weight-for-ate.py)

The stabilised, normalised IPW estimate of the ATE is {{out:weight-for-ate:IPW ATE, stabilised and normalised, orders per user}} orders per user, with its interval, against a truth of {{out:weight-for-ate:true effect (simulator), ATE over all users, orders per user}}. The weights are large for a few users. The printed weights are stabilised: a buyer's ATE weight is the buyers' share of users over its score, not one over its score. So the buyers with the lowest scores carry the largest weights. They must stand for the low-score users, and few buyers have such scores. The largest ATE weight is {{out:weight-for-ate:largest ATE weight (a buyer)}}. The largest ATT weight, on a non-buyer, is {{out:weight-for-ate:largest ATT weight (a control)}}.

The ATT by IPW is {{out:weight-for-ate:IPW ATT, controls weighted by score / (1 - score), orders per user}} orders per user, against the ATT truth of {{out:weight-for-ate:true effect (simulator), ATT over the buyers, orders per user}}. Matching and weighting give different ATT estimates on this sample. We do not pick the closer one, since one sample cannot show which estimator is closer in general.

Clipping caps each score at 0.05 and 0.95 before the weights are formed. No user is dropped, and the largest weights are limited. But clipping changes the weights of the users it caps, so the estimate is no longer the IPW estimate with the unclipped weights. Its output shows the cost on this sample. The clipped ATE is {{out:weight-for-ate:IPW ATE with scores clipped to [0.05, 0.95], orders per user}} orders per user, a change of {{out:weight-for-ate:change from clipping, orders per user}} from the unclipped estimate. Against the ATE truth, the clipped estimate lies further away than the unclipped one, on this sample.

Trimming to 0.1 to 0.9 ([the rule](#overlap-and-trimming)) changes what is estimated. It keeps {{out:weight-for-ate:IPW ATE after trimming to [0.1, 0.9], users kept}} users, and the estimand it targets, the trimmed ATE, has the truth {{out:weight-for-ate:true effect (simulator), ATE over the users kept after trimming, orders per user}} orders per user, against {{out:weight-for-ate:true effect (simulator), ATE over all users, orders per user}} for the untrimmed ATE. The estimand moves only a little.

The estimate moves further than that. The IPW ATE over the users kept is {{out:weight-for-ate:IPW ATE after trimming, orders per user}} orders per user, and it sits further from its own truth than the untrimmed estimate sits from its truth. That is sampling, not the change of estimand. The largest ATE weight falls to {{out:weight-for-ate:largest ATE weight after trimming}}. Each estimate is read against the truth for the population that it targets.

Clipping and trimming move the ATE estimate by more than the two truths differ, so the choice between them matters as much as the estimator. The headline is the IPW ATE with no clipping and no trimming. The other two ATE estimates are the clipped and the trimmed ones, and each is read against its own truth.

## Intervals by bootstrap {#intervals-by-bootstrap}

Each interval in this chapter is a percentile bootstrap over users. Each draw takes users with replacement from a seeded generator, so each resample has as many users as the sample. It runs the estimator on the resample and records the estimate. It repeats this 500 times and takes the middle 95% of the 500 estimates as the interval. The seed is fixed, so the same sample gives the same interval on every run. The example prints the method on its own line, with the number of resamples and the note that the scores are not refitted.

The matching and weighting intervals hold the score fixed. Each draw re-matches or re-weights the resampled users, using the score fitted once on the full sample, so the interval treats the score as known. [Chapter 4](#double-machine-learning) reuses this bootstrap for its own estimates and says what that costs there.

We claim no coverage for the weighting intervals either, and the examples do not test coverage over repeated samples.

## Check the estimates with DoWhy {#check-the-estimates-with-dowhy}

DoWhy {{version:dowhy}} has its own propensity score matching and propensity score weighting estimators. This check puts the book's score in DoWhy's `propensity_score` column, so DoWhy estimates the same quantities with its own code. It asserts agreement to 1e-9 for the four estimates that the two share.

[Example: dowhy-agrees](../examples/dowhy-agrees.py)

The four estimates agree to 1e-9, and the example asserts it.

Two details matter when the estimates are compared. DoWhy's matching also returns an ATE, which it builds from two averages. It matches each buyer to a non-buyer, for the ATT, and each non-buyer to a buyer, for the ATC. The **ATC**, the average treatment effect on the untreated (the controls), is the mean effect that a treatment would have had on the units that didn't get it. It helps answer whether to extend the treatment to them. Here those units are the non-buyers. DoWhy then averages the two, weighted by group size. So its ATE is a nearest-neighbour matching estimate of the ATE. Set beside the ATE truth of {{out:dowhy-agrees:true effect (simulator), ATE over all users, orders per user}}, it gives {{out:dowhy-agrees:matching, DoWhy's ATE (the size-weighted ATT and ATC matches)}}. It differs from the book's IPW ATE of {{out:weight-for-ate:IPW ATE, stabilised and normalised, orders per user}} because the estimator differs, not because the libraries disagree. The second detail is the target. DoWhy takes the target as the `target_units` argument of `estimate_effect`, not as a key of `method_params`. Given inside `method_params`, the argument is ignored, and matching returns DoWhy's default ATE, which looks like a disagreement with the book and is not one. Check the target before you read a mismatch.

## Decisions on overlap {#decisions-on-overlap}

- **Each estimand has its headline.** The ATE's headline is the stabilised, normalised IPW estimate. For the ATT the chapter prints a matched estimate and a weighted one, and it names neither as the headline.
- **The score is the choice model fitted to the adjustment set,** with zones as fixed effects, fitted by Newton's method and checked against scikit-learn.
- **Trimming uses 0.1 to 0.9,** the rule Imbens and Xu (2025) describe. The estimand after trimming is named the trimmed ATE or the trimmed ATT, with its own truth.
- **Clipping is reported, not used as the headline.** The ATE here is the stabilised, normalised IPW estimate with no clipping, and the clipped number sits beside it.
- **Every interval is a percentile bootstrap over users with 500 resamples, and the score is not refitted in each draw.**

Overlap settles which estimates can be made at all. Balance shows whether a weighted comparison has earned its estimate. The weights and the trim set the population that an estimate describes, and the printed truth for that population is the only fair reference.
