---
chapter_id: estimate-what-the-delivery-pass-did
---

# Estimate what the delivery pass did

By the end of this chapter you can make a rough estimate of what the delivery pass did to users' orders, with an interval around it, and say what makes the estimate rough. It won't be a good estimate yet. It is a whole one: a question, a comparison, an adjustment, a figure, and a list of what makes it rough, which the rest of the book takes in turn.

The app is the grocery-delivery app from the companion book, *Experimentation and A/B Testing*, a year on. It runs in three cities, North, Harbour and Hill, and it sells a monthly delivery pass. At week 0, {{out:load-the-pass-logs:buy rate}} of users bought it, and the buyers then placed {{out:naive-difference:naive difference, buyers minus others, orders per user, weeks 0 to 7}} more orders per user than everyone else in weeks 0 to 7. Nobody randomised the pass, so the users who bought it may differ from those who didn't, in ways that also change how often they order. So how much of that did the pass cause, and for whom? This chapter gives a rough first answer from the logs.

The logs come from the book's simulator, which was built to behave like the app. So each estimate can be held against the truth, the mean over these users of the effect the simulator gave each one. The book never claims that truth for the app's real data.

## The pass logs {#the-pass-logs}

The logs have one row per user. A column `pass` is true for buyers, and the rest of the row holds the user's orders in two windows, the eight weeks before week 0 (weeks -8 to -1) and the eight weeks after it (weeks 0 to 7), along with the covariates the book uses later. Loading them shows who bought the pass and how often each group ordered.

[Example: load-the-pass-logs](../examples/load-the-pass-logs.py)

Buyers ordered more in both windows, before the pass existed as well as after. Before week 0 they placed {{out:load-the-pass-logs:buyers, orders per user before (weeks -8 to -1)}} orders per user against {{out:load-the-pass-logs:others, orders per user before (weeks -8 to -1)}} for everyone else; after week 0, {{out:load-the-pass-logs:buyers, orders per user after (weeks 0 to 7)}} against {{out:load-the-pass-logs:others, orders per user after (weeks 0 to 7)}}. The output counts the users in each group.

## The naive difference {#the-naive-difference}

To say what the pass did for a buyer, you need what that buyer would have ordered without it, and the logs never show it. Each user has two **potential outcomes**: the orders the user would place with the pass, and the orders that the user would place without it. The companion book's [section on the app and the question](https://rollingedition.com/experimentation-and-ab-testing/s/the-app-and-the-question) defines this for the app's button. Here the definition stands alone: a unit's potential outcomes are the values its outcome would take under each treatment it could receive, and only one of them is ever seen. The framework goes back to Neyman's 1923 essay, in its 1990 translation in *Statistical Science* 5(4) ([the Berkeley copy](https://digitalassets.lib.berkeley.edu/sdtr/ucb/text/235.pdf)), and [Hernán and Robins](https://miguelhernan.org/whatifbook) credit Rubin (1974) with extending it to observational studies.

An **estimand** is the exact quantity that a study sets out to learn, such as a drug's average effect on the people who took it. It's named before any data are read, and it isn't the estimate, which is the number that the data give for it. This question is about the people who bought the pass, so its estimand is an average over them. The **average treatment effect on the treated (ATT)** is the average effect of a treatment on those who received it: their average outcome minus what that average would have been without the treatment. It can differ from the average effect on everyone. Here it is the mean, over the buyers, of the difference between each buyer's two potential outcomes.

The average over everyone has a name of its own. The **average treatment effect (ATE)** is the mean, over everyone in a population, of the difference between the outcome each would have with the treatment and the outcome they would have without it. In this chapter the population is every user in the logs. The two averages differ when the difference between potential outcomes varies between treated and untreated users. Here the ATE is {{out:adjust-for-history:true effect (simulator), ATE for all users, orders per user}} and the ATT is {{out:adjust-for-history:true effect (simulator), ATT for buyers, orders per user}}, close enough that the choice of target barely moves the truth in this world (chapter 3 shows what it changes).

The naive estimate is the buyers' orders minus the others', after week 0.

[Example: naive-difference](../examples/naive-difference.py)

The naive difference lands at {{out:naive-difference:naive difference as a multiple of the true ATT}} times the true ATT, and its interval does not contain it. The naive difference itself is {{out:naive-difference:naive difference, buyers minus others, orders per user, weeks 0 to 7}} orders per user. The interval is a percentile bootstrap over users: the example draws 500 resamples of users, and the interval is the middle 95% of the estimates from those resamples. That number describes who buys the pass, not what the pass does.

## The gap before the pass {#the-gap-before-the-pass}

A **confounder** is a variable that affects both who gets a treatment and the outcome, such as how ill people were to begin with. Unless the comparison allows for it, its effect gets mixed up with the treatment's. Pre-period orders belong in the adjustment for a reason of their own: in the simulator they cause nothing after week 0, but each user's choice to buy reads them, and the same underlying order rate that produced them also drives later orders. The buyers' higher ordering before week 0 is a sign of confounding, because whatever made users buy the pass may also have made them order more. Part of the gap runs the other way, though. A user's own ordering before week 0 moved the choice, since new users who had ordered least almost never bought, so the gap is partly selection on a noisy count, which does not carry into weeks 0 to 7. The gap before week 0 shows confounding and selection on the noisy count together, before the pass could act. The same buyers-minus-others difference, computed on weeks -8 to -1, when the pass had not started, is the pre-period gap.

The simulator's truth for that window is {{out:gap-before-the-pass:true effect before week 0 (simulator), orders per user}}, because the pass starts at week 0.

[Example: gap-before-the-pass](../examples/gap-before-the-pass.py)

The pre-period gap is {{out:gap-before-the-pass:pre-period gap, buyers minus others, orders per user, weeks -8 to -1}}, and the [naive difference](#the-naive-difference) is {{out:naive-difference:naive difference, buyers minus others, orders per user, weeks 0 to 7}}. The two are close in size, which is arithmetic on two numbers and not a measure of the bias. It is tempting to take the pre-period gap away from the naive difference, which leaves almost nothing. That subtraction would estimate the ATT only if both groups would have moved in parallel without the pass. Here they would not, because buyers were picked partly on a noisy pre-period count, which drifts back after week 0, so this chapter does not use the subtraction. A before-and-after comparison needs its own assumptions about how both groups would have moved without the pass, and these logs do not check them.

**Working rule:** Before you read a difference between treated and untreated users after a change, compute the same difference on a window before the change. If it is large, don't read the after-period difference as the change's effect, and don't subtract the gap either, unless both groups would have moved in parallel without the change; adjust for what made the groups differ first.

## Adjust for history {#one-adjustment-for-history}

**Regression adjustment** is a way to estimate a treatment's effect: fit a regression of the outcome on the treatment and on characteristics measured before it. The treatment's coefficient then compares like with like on those characteristics, which can reduce bias in observational data and noise in experiments. Here the characteristics are covariates from the logs, and the coefficient on the pass compares buyers and others as if they shared those covariates, through the fitted line. The companion book uses [regression adjustment](https://rollingedition.com/experimentation-and-ab-testing/s/regression-adjustment) for the second purpose, to reduce variance in a randomised test. This book adds that without randomisation the adjustment carries the identification too, not only the precision. It removes the gap only if the covariates are the right ones.

This chapter adjusts for three covariates: pre-period orders, city and platform. That is the set that the book's proposal named, and it is a rough choice. Zones are not in the adjustment yet, and [chapter 3](#the-choice-model-by-hand) adds them.

Writing the regression out by hand shows where the coefficient comes from: it solves the normal equations and computes HC1 standard errors, which multiply the robust sandwich variance by n/(n-k), a small-sample factor. Then the example checks the result against the fit from statsmodels, and the two must agree to within `1e-8`. Before you run it, predict: will adjusting for history move the naive difference onto the true ATT, short of it or past it?

[Example: adjust-for-history](../examples/adjust-for-history.py)

The regression's pass coefficient is {{out:adjust-for-history:OLS pass coefficient, by hand (not the ATT or the ATE)}}. If the three covariates blocked every backdoor [path](#confounders-colliders-and-mediators) and orders were a straight line in them, it would be a weighted average of users' effects, which is neither the ATT nor the ATE. In this world they don't ([the assumed graph](#the-assumed-graph-and-figure)), so it is that average plus a bias. The pre-period orders coefficient is {{out:adjust-for-history:pre-period orders coefficient}}: holding the pass and the other covariates fixed, each order that a user placed before week 0 goes with that many more orders in weeks 0 to 7. The adjusted estimate is far below the naive difference, and below the truth as well.

## What the adjustment assumes, and where it lands {#the-assumed-graph-and-figure}

An adjustment is only as good as the graph behind it. The regression's pass coefficient reads as a causal quantity under, among others, two assumptions. The first is the backdoor condition: every path between the pass and orders that begins with an arrow into the pass must be blocked by the three covariates, and none of them may be caused by the pass. Pearl (1995), in [*Causal diagrams for empirical research*](https://doi.org/10.1093/biomet/82.4.669), *Biometrika* 82(4), states that condition as a rule on a graph. The second is that the mean of orders must be a straight line in those covariates. No data can check the first assumption, because a test on the logs cannot find a confounder that the logs do not hold. The second is checkable in principle, and this chapter does not check it. The rest are in plain words: every kind of user could have bought the pass or not, the pass is one thing, and one user's pass doesn't change another's orders. [Chapter 2](#the-assumptions-behind-an-estimate) sets them out.

The simulator is the book's own world, and its graph shows what the first assumption requires.

It has four more covariates that move the pass and the orders, which this regression does not adjust for. `new` and `zone` move both the pass and the orders. `office` moves orders through the fee, and `log_basket` stands for the basket that sets the fee. In that world the first assumption is false for this set of covariates, so the regression's pass coefficient is biased, and the readout that follows is read with that in mind.

The pre-period orders coefficient, {{out:adjust-for-history:pre-period orders coefficient}}, shows why fit is not cause. It predicts orders after week 0 well, yet in the simulator pre-period orders cause nothing after week 0: they stand in for each user's order rate. So a coefficient that explains orders well need not be a cause, as [Machine Learning with Tabular Data](https://rollingedition.com/machine-learning-with-tabular-data/s/explain-what-goes-wrong) puts it for model explanations.

[Example: first-causal-readout](../examples/first-causal-readout.py)

Adjustment moves the estimate past the true ATT, because the set leaves out `new`, `zone`, `office` and `log_basket`: from {{out:first-causal-readout:naive difference, distance from the true ATT, orders per user}} above it to {{out:first-causal-readout:adjusted OLS pass coefficient, below the true ATT, orders per user}} below it, {{out:first-causal-readout:adjusted OLS pass coefficient, distance from the true ATT, relative}} relative.

![The naive difference sits far above the dashed line of the true ATT; the regression's pass coefficient sits below the line, and neither interval reaches it](../examples/figures/naive-adjusted-true.svg "The naive difference, the regression's pass coefficient and the true ATT (simulator), each with a 95% interval")

{{fig:naive-adjusted-true}} draws those three numbers, with the true ATT as a dashed line. What the figure adds is the two intervals on either side of that line: the naive interval lies above it, and the adjusted interval lies below it.

## What is still rough {#what-is-still-rough}

The chapter has an estimate and an interval, and neither can be trusted yet, because the adjustment lands below the truth the simulator was built with. Six things make it rough, and the rest of the book takes them in turn:

- **Which variables belong in the regression.** The set leaves out `new`, `zone`, `office` and `log_basket`, and each of them moves both the pass and orders. [Chapter 2](#the-backdoor-criterion) draws the graph that says which ones do.
- **Buyers with no comparable non-buyers.** Some users had almost no chance of buying, so no buyer is like them, and no adjustment can compare them. This matters most for the ATE. [Chapter 3](#overlap-and-trimming) checks where the two groups overlap.
- **The straight-line model of orders.** The regression assumes orders move in a straight line. [Chapter 4](#why-fitting-and-estimating-on-the-same-users-biases) fits an outcome model that can bend.
- **One average.** The ATT is one number, and it hides who gains. [Chapter 5](#why-one-average-hides-who-gains) finds who gains.
- **How wrong the answer could be, and what the logs missed.** Some household effects that the logs don't record could move every estimate in this chapter together. In this chapter's world there is none; [chapter 6](#a-household-nobody-logged) switches one on, and shows how wrong that could be.
- **Questions about zones and rules.** Zones that were chosen, and a rule that assigns free delivery, need other designs. [Chapter 8](#two-groups-and-two-periods) starts with zones that waited.

## Decisions for the first estimate {#decisions-for-the-first-estimate}

- **The target is the ATT for buyers.** The question is what the pass did for the users who bought it. The ATE is printed beside it, because it answers another question.
- **Both differences carry a 95% percentile bootstrap over users, with 500 resamples.** The regression's pass coefficient uses its analytic HC1 standard error and a normal approximation instead.
- **The figure reuses the naive difference's bootstrap draws,** so the interval it shows is the one that the naive-difference example printed.
- **The adjustment uses pre-period orders, city and platform.** These are the rough choice that the book's proposal named. [The list](#what-is-still-rough) says what they leave out.

Before you read a difference after a change, read the same difference before it. Name the estimand before the number, and read a regression's pass coefficient as an effect only when its covariates block every backdoor path.
