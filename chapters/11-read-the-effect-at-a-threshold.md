---
chapter_id: read-the-effect-at-a-threshold
---

# Read the effect at a threshold

By the end of this chapter you can read what a rule does at its own line, using only the users near it. You'll fit a straight line on each side of the line and read the gap between the two fits where they meet it. You'll correct that gap for the curve that the straight lines miss, and see what such a correction cannot reach. You'll test whether users have moved across the line, and drop the users nearest it to see how much of the estimate they carried.

The app's delivery rule has one line in it. A basket of 4,000 cents or more ships with free delivery, and a smaller basket pays the fee. Nobody picks which side a user lands on, since the rule places each basket by its total. A user with a 3,990-cent basket and one with a 4,010-cent basket differ by 20 cents of basket, and only the second gets free delivery. So comparing users on the two sides can say what the rule does, without randomising anyone, if nothing else changes at the line. The catch is that the rule is visible to the users it sorts. A user with 3,700 cents can add an item and reach the line, and some of them do.

This kind of comparison has a name. A **regression discontinuity** (RD) is a way to estimate a treatment's effect when a cutoff on some score determines who gets it. If nothing else changes at the cutoff, the jump in the outcome between the cases closest to it on each side estimates the effect there. The score is called the running variable. Here it is the basket, in cents, and the cutoff, or threshold, is the line. The quantity this chapter estimates is the effect at the line. In this book, the **effect at the line** is the average effect of a treatment on cases right at the cutoff that determines who gets it, which is what a regression discontinuity design estimates. Here it is how much free delivery changes the share of users who return, for baskets at the line, in the free-delivery scenario only. It is not the effect for every user, and the last section says why that matters.

The scenario has {{out:rd-by-hand:users, all baskets (n)}} users, each with one basket. The simulator has a known effect at the line, and the examples print it beside every estimate: {{out:rd-by-hand:true effect (simulator), effect at the line, in percentage points}}. No estimate from the data ever sees that number, so it is the only check on how far an estimate is off.

## Fit each side of the line at 4,000 cents {#a-sharp-line-at-4000-cents}

The rule has no exceptions, so the line is **sharp**. A **sharp regression discontinuity** is a study design for a treatment that a cutoff on some score decides alone: everyone on one side gets it and no one on the other does. Comparing cases on the two sides, right at the cutoff, estimates the effect there. In a fuzzy design, crossing the cutoff only changes the chance of treatment. Here every user at or above the line gets free delivery, and no user under it does. With a sharp line, the estimate is the gap between the two sides where they meet the line, so the outcome on each side has to be read at the line itself.

The first choice is which users count as near the line. In a regression discontinuity study, the **bandwidth** is how far from the cutoff, on each side, an observation may lie and still be used. A narrow one compares more similar cases, and a wide one uses more data. Here it is a distance in cents.

Take the users within the bandwidth, and fit a straight line to the return indicator on each side. A **local linear fit** is a straight line fitted only to the data near a point of interest, often with more weight on the closer points. Regression discontinuity designs fit one on each side of a cutoff and compare them there. Here each fit's value at the line is its intercept, and the difference between the two intercepts is the estimate at the line. The window weights users by distance, so the users nearest the line count most.

Cattaneo, Idrobo and Titiunik, in their monograph, [*A Practical Introduction to Regression Discontinuity Designs: Foundations*](https://arxiv.org/abs/1911.09511) (2019), treat the local linear fit as the default point estimator in most applications. They warn that higher-order polynomials overfit and give unreliable results near the boundary, and at the line the boundary of each fit is the line itself. They also recommend choosing the bandwidth in a data-driven, automatic way, so that the choice is not a specification search. This chapter does not implement a data-driven choice. It uses three fixed bandwidths, 200, 400 and 600 cents, and asks how far the estimate moves across them.

[Example: rd-by-hand](../examples/rd-by-hand.py)

Every bandwidth puts the estimate above the true effect of {{out:rd-by-hand:true effect (simulator), effect at the line, in percentage points}}, the value the simulator set. At 200 cents the estimate is {{out:rd-by-hand:local linear effect at the line, bandwidth 200 cents, in percentage points}}, at 400 cents it is {{out:rd-by-hand:local linear effect at the line, bandwidth 400 cents, in percentage points}}, and at 600 cents it is {{out:rd-by-hand:local linear effect at the line, bandwidth 600 cents, in percentage points}}. The 600-cent interval starts above the truth.

Users who top up to the line return more whatever the line does, and the fit at the line counts those extra returns as the line's. On the simulator's expected returns, the 400-cent fit gives {{out:rd-by-hand:expected local linear effect at the line (simulator), bandwidth 400 cents, in percentage points}}. With the top-up users' extra returns taken out, it gives {{out:rd-by-hand:expected local linear effect at the line, top-up users' extra returns taken out (simulator), bandwidth 400 cents, in percentage points}}, the true effect, so the whole gap belongs to the top-up users. Every user who tops up lands between 4,000 and 4,149 cents, inside all three windows, so the bandwidth changes how much weight they carry, not whether they are in. The interval narrows because the window holds more users, from {{out:rd-by-hand:users within 200 cents of the line (n)}} within 200 cents of the line to {{out:rd-by-hand:users within 600 cents of the line (n)}} within 600 cents. This breaks the first assumption, which [what the estimate covers](#what-an-rd-estimates) states.

{{fig:binned-outcomes}} draws the binned shares of users who returned, in 100-cent bins of basket, with the 400-cent fit on each side and a dotted line at the free-delivery line. The gap between the two fitted lines at the dotted line is the 400-cent estimate.

![The two fitted lines meet the free-delivery line at different heights, and the gap between them at the line is larger than the simulator's true effect](../examples/figures/binned-outcomes.svg "The share of users who returned, binned by 100 cents of basket, with a local linear fit on each side of the line")

**Working rule:** Report the estimate at the line at more than one bandwidth. When it moves a lot across them, say that the answer depends on the bandwidth, and do not report the one that looks best. A stable estimate across bandwidths is not evidence that the assumption holds: a bias from who sits at the line moves every bandwidth together, as here.

## Correct the bias and write the interval by hand {#bias-corrected-estimate}

The [local linear fit](#a-sharp-line-at-4000-cents) is a straight line, and a line cannot bend to follow a curve, so the estimate carries a bias at the line that depends on how the curve bends there. That is the bias the correction below is built for. Cattaneo, Idrobo and Titiunik show that the leading bias of a local linear estimator depends on the second derivatives of the regression functions. A conventional interval treats the estimate as if that bias were negligible. They warn that such an interval gives incorrect inferences unless the bias is negligible, and recommend a robust bias correction instead (section 4.3).

A **bias correction** is a step that removes an estimated systematic error from a result: work out how far off the method tends to be, then subtract that. The error's estimate is uncertain too, so the corrected result usually needs a wider interval. Here an estimate of the straight line's bias is subtracted from the conventional estimate. The correction used is the construction of Calonico, Cattaneo and Farrell, set out in the supplemental appendix to their paper on optimal bandwidth choice, sections S.2.2 and S.2.3 of [arXiv 1809.00236](https://arxiv.org/abs/1809.00236), which credits Calonico, Cattaneo and Titiunik (2014) with the robust correction.

The bias estimate comes from a second fit. In this book, a **pilot fit** is an extra curve fitted near the cutoff of a regression discontinuity study, one degree more flexible than the main line. It estimates how far that line is off at the cutoff, so that the result can be corrected. Here the **pilot** is a quadratic, fitted on each side with its own bandwidth. The pilot's curvature gives the bias, and the corrected estimate is the conventional one less that bias. The pilot bandwidth in this chapter equals the bandwidth, so the ratio between them is one. The monograph's practical recipe sets the pilot equal to the bandwidth and picks that bandwidth to minimise mean squared error. This chapter keeps the first half and fixes the bandwidths.

The robust interval adds the variability of the bias estimate to the variance. The standard correction leaves that variability out, which is why it performs poorly in applications, Cattaneo, Idrobo and Titiunik report (section 4.3). The robust interval is therefore wider. The bandwidths here are fixed and chosen from no data, so this chapter claims no coverage for its intervals. In one sample, an interval either contains the true effect or does not, and that is all these examples can say.

[Example: rd-bias-corrected](../examples/rd-bias-corrected.py)

Fitted both ways, the window within 400 cents of the line, with {{out:rd-bias-corrected:users within 400 cents of the line (n)}} users, gives a conventional estimate of {{out:rd-bias-corrected:conventional local linear effect, bandwidth 400 cents, in percentage points}}. The correction that the pilot's curvature gives is {{out:rd-bias-corrected:estimated bias correction, pilot 400 cents, in percentage points}}.

With a pilot at 400 cents, the bias-corrected estimate is {{out:rd-bias-corrected:bias-corrected effect, bandwidth 400 cents, pilot 400 cents, in percentage points}}. Its robust interval is wider than the conventional one by {{out:rd-bias-corrected:robust interval width less conventional width, in percentage points}}.

The correction does move this sample's estimate, but not because the return curve bends. The simulator's expected returns are close to straight near the line, so there is almost no smoothing bias to remove. On them the correction takes the 400-cent estimate only from {{out:rd-by-hand:expected local linear effect at the line (simulator), bandwidth 400 cents, in percentage points}} to {{out:rd-bias-corrected:expected bias-corrected effect (simulator), bandwidth 400 cents, pilot 400 cents, in percentage points}}.

In this sample the move to {{out:rd-bias-corrected:bias-corrected effect, bandwidth 400 cents, pilot 400 cents, in percentage points}} is mostly noise in the pilot's curvature. With a pilot of 300 cents the same correction gives {{out:rd-bias-corrected:bias-corrected effect, bandwidth 400 cents, pilot 300 cents, in percentage points}}, and with 600 cents {{out:rd-bias-corrected:bias-corrected effect, bandwidth 400 cents, pilot 600 cents, in percentage points}}. What keeps every estimate above the true effect is the users who top up, a bias that comes from who sits at the line, and no correction for curvature can remove it. The [density test](#bunching-at-the-line) in the next section shows them.

The robust interval's lower end is below zero, so in this sample it does not show a positive effect where the conventional one did. It is the honest interval here, and it does not make the estimate correct.

**Working rule:** When a bias-corrected estimate and a conventional one differ, quote the bias-corrected estimate with its robust interval. Run the correction at a second pilot too. When the estimate swings with the pilot, read the correction as noise in the curvature, not as a bias found. The correction removes curvature bias only, and the conventional interval leaves out the variability of the correction, so it understates the uncertainty.

## Test whether users pile up at the line {#bunching-at-the-line}

The estimate at the line assumes users cannot move across it, and here they can. In this book, a **buncher** is someone who changes their behaviour to land barely on one side of a cutoff, such as adding an item to reach free delivery. Bunchers make the people on the two sides harder to compare. Here they are the users who top up to reach the line, and their top-ups leave fewer baskets under the line and more over it. The word for that pile-up, bunching, comes from Saez (2010), who uses it for people at a kink in a budget set. A kink is a change of slope, and this line makes a jump, so the book uses the word for the pile-up at the line as its own term.

A **density test**, in a regression discontinuity study, checks whether unusually many units sit right on one side of the cutoff that determines treatment. A jump in the count there suggests that people moved themselves across it, so the two sides may not be comparable. Here it looks for the bunchers' pile-up as a jump in the density of the running variable at the line. McCrary's test, cited by the title of its 2006 working paper, *Manipulation of the Running Variable in the Regression Discontinuity Design: A Density Test*, is a Wald test that the log density jumps by zero at the line. The book's version reports McCrary's log ratio, with each side's density estimated from a local quadratic of the empirical distribution, the kind of smoothing Cattaneo, Jansson and Ma use, without binning the data first. Cattaneo, Idrobo and Titiunik date the test to McCrary's 2008 article and state the concern behind it: if units can systematically raise their score, the density above the cutoff is higher, and an RD with an abrupt change in counts at the cutoff is less credible (section 5.2).

The book's version takes its standard error from a bootstrap over users rather than from the analytic variance. The quadratic is the natural choice Cattaneo, Jansson and Ma name, and the default in their software. The chapter has a second reason for it: a line is least reliable at exactly the boundary the test looks across.

[Example: bunching](../examples/bunching.py)

The band over the line, from 4,000 to 4,149 cents, holds {{out:bunching:observed baskets from 4,000 to 4,149 cents (n)}} baskets, where the simulator's natural baskets, before any top-up, put {{out:bunching:true natural baskets from 4,000 to 4,149 cents (simulator, before top-ups)}}. Under the line, from 3,400 to 3,999 cents, there are {{out:bunching:observed baskets from 3,400 to 3,999 cents (n)}} baskets.

The density test on the observed baskets gives a log density ratio at the line of {{out:bunching:density test with the bunchers, log density ratio at 4,000 cents, bandwidth 400 cents}}. On the natural baskets, with the bunchers taken out, it gives {{out:bunching:density test without the bunchers (simulator), log density ratio at 4,000 cents}}. The true jump in the density (simulator) for the natural baskets is {{out:bunching:true jump in the density (simulator), natural baskets, log ratio}}, which is zero by construction, because the simulator puts no jump there.

A log ratio is read through its exponential: the exponential of the value is the density on the right of the line over the density on the left of it. In this sample, the test is quiet when nothing bunches and loud when the bunchers are in the data. It measures the pile-up, not who formed it. It also looks only for a jump in the density at the line, so a test that finds none shows that the counts are smooth there, not that no user moved.

**Working rule:** Run the density test on the running variable before reading any estimate at the line. If it jumps, the users above the line are a mix of those the rule placed there and those who moved, and the estimate at the line answers a question about that mix. Report the [donut](#the-donut-design) estimate beside the full one, as the next section does.

## Drop the users near the line {#the-donut-design}

If the [bunchers](#bunching-at-the-line) are the trouble, the direct check is to drop the users nearest the line and fit again. A **donut design** is a check on a regression discontinuity, which compares units on either side of a cutoff. It drops the units closest to the cutoff, where people may have manipulated their position, and estimates again to see whether the result holds. Cattaneo, Idrobo and Titiunik call it the donut hole approach, and use it as a sensitivity check even when no manipulation is suspected (section 5.4). Here the **donut** is a band of chosen width around the line. The check costs two things: precision, because the fit runs on fewer users, and the extrapolation across the 150 cents on each side, which leans harder on the second assumption.

[Example: donut](../examples/donut.py)

Dropping every user within 150 cents of the line on both sides removes {{out:donut:users dropped inside the donut, 150 cents each side (n)}} users, and the fit at 400 cents runs on the rest. The 150-cent width comes from the scenario's design: the top-ups land in the first 150 cents above the line, as the counts in the bunching section suggest, and the 150 cents below is a symmetric choice. On real data, read the width off a histogram of the basket near the line, and report the estimate at more than one width.

Its fit at 400 cents, on {{out:donut:users within 400 cents of the line, donut (n)}} users, is {{out:donut:donut effect at the line, bandwidth 400 cents, in percentage points}}. Without the donut, the same bandwidth, on {{out:donut:users within 400 cents of the line, no donut (n)}} users, gives {{out:donut:no donut effect at the line, bandwidth 400 cents, in percentage points}}.

On the simulator's expected returns, the donut removes the whole push of the top-up users: the fit without it gives {{out:donut:expected no donut effect at the line (simulator), bandwidth 400 cents, in percentage points}}, and the fit with it gives {{out:donut:expected donut effect at the line (simulator), bandwidth 400 cents, in percentage points}}. In this sample the donut estimate lands further from the true effect than the full fit does, and its interval is wide enough to hold both the true effect and zero.

**Working rule:** When the density test jumps, report the donut estimate beside the full-sample estimate, and say how many users the donut dropped. Read the wider interval as the price of dropping them, not as a failure of the donut.

## What the estimate covers {#what-an-rd-estimates}

Every estimate in this chapter is the effect at the line. It uses the users whose baskets fall inside the bandwidth. It says nothing directly about a user with a basket far from the line, or about a user who would never come near it. [Chapter 7](#late-is-not-ate) makes the same point about compliers: the local average treatment effect (LATE) is not the average treatment effect (ATE). The parallel has a limit. This line is sharp, so every user takes what the line assigns, chapter 7's split into compliers, always-takers and never-takers does not arise, and the group the estimate covers is the users at the line, including those who topped up to reach it.

The word *effect* is safe only once the assumptions are stated, and two carry the estimate. First, without free delivery, the share who return would change smoothly through the line: nothing about the users at the line would change there except through the rule. Second, a straight line within the bandwidth is close enough to the curve. The data cannot confirm either. Each user is seen with one basket, so no user is observed on both sides of the line with the same basket, and the density test checks only for a jump in the count of baskets at the line.

The simulator breaks the first assumption on purpose. Its natural baskets and its return curve are smooth through the line, but the users who top up return more whatever the line does, and all of them land above it, so the users at the line differ across it in more than the rule. That is the pile-up the density test finds and the push the [donut](#the-donut-design) removes. On a real line nothing says either way, which is why the density test and the donut come first. Under the assumptions, the difference free delivery makes at the line is the effect at the line, and the estimate answers that question for the users near the line. To read the estimate for everyone, an analysis would need another design, or a model that extends the fit away from the line on assumptions of its own. This book does not do either.

A close-election design, which compares the narrow winners and narrow losers of a vote, is another use of the same idea on real data, and this chapter runs none of it. The reference implementations for these methods are rdrobust and rddensity. Both are licensed under the GNU General Public License version 3 (GPL-3.0-only), so this book names them and neither runs nor copies them.

## Decisions on the threshold {#decisions-on-the-threshold}

The chapter made these decisions. Each one can be checked against an output.

- Name the estimand as the effect at the line, for the free-delivery scenario, and say which users it covers.
- Fit local lines at more than one fixed bandwidth, report every one, and read the spread as a sensitivity result.
- Quote the bias-corrected estimate with its robust interval, with the pilot equal to the bandwidth, and report how far it moves with the pilot.
- Run the density test before reading any estimate at the line. A jump means users moved across it.
- When the density jumps, show the donut estimate beside the full sample, and say how many users it dropped.

The book leaves two things open: choosing a bandwidth from the data, which this chapter does not do, and checking a live line for a pile-up, where the simulator planted its bunchers for the test to find.
