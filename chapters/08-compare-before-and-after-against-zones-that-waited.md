---
chapter_id: compare-before-and-after-against-zones-that-waited
---

# Compare before and after against zones that waited

By the end of this chapter you can estimate what the first wave of dark stores did to a zone's orders, by comparing that wave's zones before and after the opening with zones that never got a store. You can read an event study's leads as evidence about trends before the opening, and you can see a design break when the first wave is chosen by its trend. A dark store, in this book, is a stocking site that fills only delivery orders. The company chose which zones opened first, so the zones that opened are not like the zones that did not, which is where [chapter 1 ends](#what-is-still-rough). [Chapter 1](#the-gap-before-the-pass) left the gap before the pass unsubtracted, because nothing showed that the buyers' starting level matched anyone else's. This chapter subtracts each zone's own starting level, and what makes that subtraction an estimate is a comparison group.

## Two groups and two periods {#two-groups-and-two-periods}

The comparison has two groups and two periods. The treated group is the twelve zones of wave 1, which got a dark store in week 52. The comparison group is the twelve never-treated zones, which never get a store in the data. The periods are the weeks before the opening, weeks 40 to 51, and the weeks after it, weeks 52 to 59. The window ends in week 59, the week before wave 2 opens, and the comparison group holds no wave-2 zone. [Chapter 4](#hold-the-methods-to-a-randomised-benchmark) checked its methods against a randomised benchmark; this chapter has none, because the company chose the first wave.

**Difference in differences (DiD)** is a way to estimate an effect without a randomised test: take the change over time in the treated group and subtract the change in an untreated group. It assumes that both would have changed alike without the treatment. This two-group, two-period form of it is the **2 by 2**: the change in the treated zones' orders, less the change in the comparison zones' orders. Each change is taken over the same two periods, so anything that moves all zones alike in those weeks cancels out. The formula takes the four cell means as its inputs:

```text
DiD = (treated after - treated before) - (control after - control before)
```

The estimand is the **average treatment effect on the treated (ATT)**, from [chapter 1](#the-naive-difference). Here it is the mean, over wave-1 zone-weeks in weeks 52 to 59, of the orders that the zones placed less the orders they would have placed without the store.

The DiD's expected value equals that ATT if two things hold. It is the expected value that does, not any one estimate.

**Parallel trends** is the assumption that, without the treatment, the treated and comparison groups' outcomes would have changed by the same amount on average. Difference in differences relies on it to read the extra change as the effect. Here it says that, without the store, the treated zones' orders would have moved by the same amount as the comparison zones' orders. Nothing in the logs can check it, because the treated zones' orders in weeks 52 to 59 without a store are never recorded.

**No anticipation** is the assumption, in before-and-after comparisons, that a treatment changes nothing before it starts. If people react early, for example to an announcement, the earlier period is no longer a clean baseline. Here it says that no store moved its zone's orders before it opened.

The other assumptions from [chapter 2](#the-assumptions-behind-an-estimate), one version of the store and no spillover between zones, are the ones the simulator builds in as well. For the clean rollout it builds in all of them, so parallel trends and no anticipation hold by construction. This is the chapter's one caveat about the simulator. The one place it breaks parallel trends on purpose is the [chosen first wave](#the-chosen-first-wave).

The formula takes four cell means, which the example prints: each group's average orders in each period. What matters is the two changes. The treated zones' orders rose by {{out:two-by-two:treated change, after less before, orders per zone-week}} orders per zone-week from weeks 40 to 51 to weeks 52 to 59, and the comparison zones' rose by {{out:two-by-two:control change, after less before, orders per zone-week}}. Each group holds the twelve zones that the design sets out, and the printed counts confirm them.

[Example: two-by-two](../examples/two-by-two.py)

The 2 by 2 lands below the truth, at a relative distance of {{out:two-by-two:DiD minus the true ATT, relative to the true ATT}}. The DiD comes to {{out:two-by-two:2 by 2 DiD, ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week}} orders per zone-week, against a true ATT of {{out:two-by-two:true effect (simulator), ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week}} from the simulator. This example prints no interval, so the interval for this estimate is in the [standard errors section](#standard-errors-by-zone).

Notice that this is one sample, and one sample shows how far an estimate landed on that sample. It cannot separate a biased method from a noisy one. On this sample the 2 by 2 lands below the truth by less than one standard error, which noise alone explains, so the run gives no reason to blame the method either.

## Parallel trends cannot be tested {#parallel-trends-cannot-be-tested}

The obvious check on parallel trends is to look before the opening: if the treated and comparison zones moved together in weeks 40 to 51, the trends look parallel. The practitioner's guide by Baker, Callaway, Cunningham, Goodman-Bacon and Sant'Anna ([the 2026 review in the *Journal of Economic Literature*](https://doi.org/10.1257/jel.20251650); this chapter read its 2025 working copy) explains why that check is weaker than it looks. The parallel trends assumption for an [event study](#the-event-study) restricts the untreated orders after the opening, which the treated zones never show. A check on the weeks before the opening measures differences in trend, but in the wrong periods.

A pre-period check can still be useful. The guide notes that a difference in trends that is not rejected is often read as evidence that parallel trends holds, and that such a result can be uninformative, for instance when the pre-period is measured too far before the treatment starts. So the pre-period is evidence to read, not a gate to pass. A clean pre-period therefore does not prove parallel trends. It rules out only the trends that the pre-period can show. The next section does that reading, and the [chosen wave](#the-chosen-first-wave) shows what it can miss.

## The event study {#the-event-study}

An **event study**, in causal inference, estimates the gap between treated and untreated units separately for each period before and after a treatment starts, measured from one baseline period. Gaps near zero before the start support the comparison without proving it, and the gaps after it trace the effect over time. Here it repeats the [2 by 2](#two-groups-and-two-periods) for each week relative to the opening, against the same comparison zones. Event time counts weeks from the opening: event time 0 is week 52, the first week with a store.

**Leads**, in an event study, are the periods before a treatment starts, each with its own estimate of how the gap between the treated and comparison groups differs from a baseline period. Those estimates should be near zero; if they aren't, the groups may already have been moving apart before the treatment. Here the leads are the event times before the opening, and each one estimates a pre-trend.

A **pre-trend** is a difference in how the treated and comparison groups were already changing before the treatment began. Finding one casts doubt on a difference-in-differences estimate, which assumes the two would have moved together without the treatment. For a lead here, that difference is how far the treated zones' orders moved from week 43 to that week, less how far the comparison zones' orders moved.

In an event study, **lags** are the periods from the moment a treatment starts onward, each with its own estimated effect. They show how the effect grows or fades, while the leads, the periods before, check for earlier differences. Here they are event time 0 and the event times after it, and each one estimates the store's effect in that week, measured against week 43.

```text
orders[i,t] = zone[i] + week[t] + sum over k other than -9 of beta[k] * (wave1[i] * [week t is event time k]) + error[i,t]
```

The formula has zone and week fixed effects, which absorb each zone's level and each week's shared movement, plus one term per event time for the wave-1 zones. Week 43, event time -9, is left out, so each beta[k] is measured against it.

Week 43 is the baseline. The usual choice is the week before the opening, event time -1, which is week 51 here. This chapter uses week 43 because it is the first week of the window. Each lead then reads as how far the gap between the groups has drifted since the window opened, so a pre-trend shows as a line that climbs from zero, as the chosen run's does. The cost is that every lead and every lag is measured from week 43, so a noisy week 43 moves them all together.

This script runs the event study for wave 1 over weeks 43 to 59, with each estimate's interval from zone-clustered standard errors, [explained below](#standard-errors-by-zone). The sample is {{out:event-study:weeks in the event study}}, which gives eight leads, the baseline and eight lags. Each line prints the estimate beside the simulator's true effect in the same week.

[Example: event-study](../examples/event-study.py)

No lead's interval excludes zero, and the joint test does not reject. The count of leads whose interval excludes zero is {{out:event-study:leads whose interval excludes zero (of 8)}}, out of eight, and the joint test of all eight leads gives F = {{out:event-study:joint test, all 8 leads zero, F (CR1, 8 and 23 degrees of freedom)}} with p = {{out:event-study:joint test, all 8 leads zero, p (CR1, 8 and 23 degrees of freedom)}}. Eight separate 95% intervals flag at least one lead more often than one time in twenty when nothing is wrong, so the joint test is the fairer read of the eight together. The leads share week 43, so their common sign is one draw. The data holds no pre-opening trend that the intervals can see. That is consistent with parallel trends, and [what a clean pre-period can and cannot show](#parallel-trends-cannot-be-tested) is set out there.

![Points with vertical intervals by weeks since opening: eight leads sit below zero, each interval spanning it, before the opening, and the lags after it sit mostly below a dashed line of the true effect that climbs week by week. A hollow point at zero marks the week-43 baseline.](../examples/figures/event-study-with-truth.svg "Wave 1's event study, with the true effect, by weeks since opening")

Look at {{fig:event-study-with-truth}} from left to right. The points left of the vertical line are the leads, and they sit below zero, each interval spanning it. The hollow point at zero is the week-43 baseline, which is not estimated. The points to the right are the lags, and the dashed line of the true effect climbs through them as the simulator's effect rises. Most lag estimates sit below that dashed line.

The eight lags average {{out:event-study:mean of the 8 lags, orders per zone-week}} orders per zone-week, against a mean true effect of {{out:event-study:mean true effect over the 8 lags (simulator), orders per zone-week}} over the same weeks. The eight leads average {{out:event-study:mean of the 8 leads, orders per zone-week}}. The lags sit below their truths by about as much as the leads sit below zero, because both are measured from the same week-43 baseline. A low baseline pulls the lags down along with the leads.

At week 59, the last lag, the estimate is {{out:event-study:lag, event time 7, week 59, effect in that week against week 43, wave-1 zones, orders per zone-week}}, against a truth of {{out:event-study:true effect (simulator), wave-1 zones, week 59}}, and the truth lies inside that interval.

The week-55 lag is the one that misses: {{out:event-study:lag, event time 3, week 55, effect in that week against week 43, wave-1 zones, orders per zone-week}} against a truth of {{out:event-study:true effect (simulator), wave-1 zones, week 55}}, and that interval lies entirely below its truth. A 95% interval misses its truth in about one run in twenty. But this miss is not an independent draw from that one-in-twenty: the lags move together through the shared baseline. The sample's noise is the point made in [the first section](#two-groups-and-two-periods). The other lags' intervals contain their truths.

## The chosen first wave {#the-chosen-first-wave}

The company chose the first wave, and the choice can break the design. Suppose the zones whose orders rose most steeply in weeks 40 to 51 got the store first. Wave 1 is twelve of the zones that the rollout later treats, picked on that rise. In the simulator a zone's untreated orders are flat, so the rise the choice picks up is pure noise. The script then adds an extra weekly trend of {{out:chosen-wave-leads:planted trend, wave-1 zones, relative per week (simulator)}} a week to those zones, starting in week {{out:chosen-wave-leads:planted trend starts, week}}. Parallel trends fails on purpose here, so this is a case where the answer is known.

Before you run it: will the 2 by 2 on the chosen wave land above the truth, below it, or on it, and will the leads show anything?

[Example: chosen-wave-leads](../examples/chosen-wave-leads.py)

The 2 by 2 on the chosen wave lands above the truth, at a relative distance of {{out:chosen-wave-leads:2 by 2 minus the true ATT, relative to the true ATT}}. It comes to {{out:chosen-wave-leads:2 by 2 DiD, ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week}} orders per zone-week, against a true ATT of {{out:chosen-wave-leads:true effect (simulator), ATT for wave-1 zone-weeks, weeks 52 to 59, orders per zone-week}}. The four cell means cannot separate the trend that the choice put in from the effect, so the 2 by 2 by itself gives no warning.

The leads give the warning, and the joint test backs it. Six of the eight leads have intervals that exclude zero, and every lead is positive. The joint test of all eight rejects, at F = {{out:chosen-wave-leads:joint test, all 8 leads zero, F (CR1, 8 and 23 degrees of freedom)}} with p = {{out:chosen-wave-leads:joint test, all 8 leads zero, p (CR1, 8 and 23 degrees of freedom)}}. The week-48 lead is {{out:chosen-wave-leads:lead (pre-trend), event time -4, week 48, treated minus control change from week 43, orders per zone-week}}, an interval well above zero.

The leads flag this run for two reasons, and the logs cannot separate them. Only the simulator can. The planted trend carries into weeks 52 to 59, and that is what biases the 2 by 2. The choice was made on weeks 40 to 51, the same weeks that the leads measure, so the leads show the steep run that got the zones chosen, whether or not it continues. That inflates them. A lead can show only the weeks that it covers. A trend that began after week 51 would leave the leads flat, and the 2 by 2 would also be wrong. A flat lead does not clear the design, for the reason in [parallel trends cannot be tested](#parallel-trends-cannot-be-tested).

The lags in this run sit far above their truths. The week-59 lag is {{out:chosen-wave-leads:lag, event time 7, week 59, effect in that week against week 43, wave-1 zones, orders per zone-week}} against a truth of {{out:chosen-wave-leads:true effect (simulator), wave-1 zones, week 59}}. The trend continues after the opening, and the lags measure it.

A way to keep the design rather than drop it comes from [Rambachan and Roth](https://doi.org/10.1093/restud/rdad018) (2023). Instead of requiring parallel trends to hold exactly, one of their restrictions bounds how far the violation after the opening can be, relative to the differences in trend seen before it, and reports intervals that cover the effect under that restriction. This chapter names their approach and does not run it. The design question returns in [chapter 9](#no-estimator-repairs-the-trend), where the staggered estimators meet this same chosen trend.

## Standard errors by zone {#standard-errors-by-zone}

How wide the 2 by 2's interval is depends on which orders count as independent evidence. Three versions are printed. A **cluster-robust standard error** is a standard error that allows for observations in the same group, such as customers in one city, moving together. An ordinary one treats every row as independent, so it's usually too small when whole groups are treated. Here the group is the zone: each zone counts as one unit of noise, because the store is assigned to whole zones. HC1, the robust standard error for a regression, treats each zone-week as independent. The regression in the script runs on {{out:cluster-by-zone:zone-weeks in the regression (n)}} zone-weeks, and it recovers the [2 by 2](#two-groups-and-two-periods) estimate. The example also runs a zone bootstrap, the [bootstrap from chapter 3](#intervals-by-bootstrap) with zones in place of users, which resamples zones within each arm, with 500 resamples. Its method line states that the regression with zone and week fixed effects gives the 2 by 2, and that the statsmodels and pyfixest regressions agree on it.

[Example: cluster-by-zone](../examples/cluster-by-zone.py)

The clustering follows the assignment. The store went to whole zones, so the unit of noise is the zone. In this simulator a zone's noise is independent from week to week, so the gap between HC1 and the clustered error comes from effects that differ by zone: the store's effect scales with each zone's level, so a zone's weeks after the opening err in the same direction. In a real panel a zone's weeks can be correlated as well, which this simulator does not do. HC1 counts each zone-week as separate evidence, while the store was assigned to whole zones, so it is too small here. The HC1 standard error is {{out:cluster-by-zone:standard error, HC1, zone-weeks as independent, statsmodels}}, and the zone-clustered one is {{out:cluster-by-zone:standard error, zone-clustered, statsmodels}}.

The intervals follow the same pattern. The clustered interval is {{out:cluster-by-zone:interval, zone-clustered, statsmodels}}, and the zone bootstrap is {{out:cluster-by-zone:interval, zone bootstrap, percentile}}. HC1 gives {{out:cluster-by-zone:interval, HC1, t with 23 degrees of freedom}}, with the same t as the clustered interval, so the two widths differ only by their standard errors. All three contain the true ATT, and the HC1 interval is still the narrowest, which in this sample means it understates the uncertainty most.

With 24 zones, even the clustered error is rough. The clustered interval is a t interval with 23 degrees of freedom, and the bootstrap resamples only twelve zones in each arm, so few clusters make every clustered number less stable than the sample size suggests. The run also prints pyfixest's clustered standard error. Its default is {{out:cluster-by-zone:standard error, zone-clustered, pyfixest CRV1, default (zone fixed effects not counted)}}, against the statsmodels value of {{out:cluster-by-zone:standard error, zone-clustered, statsmodels}}, and the two libraries' coefficients agree. The gap comes from the small-sample correction. By default pyfixest leaves the zone fixed effects, which sit inside the clusters, out of that correction. Counted in full, its error is {{out:cluster-by-zone:standard error, zone-clustered, pyfixest CRV1, fixed effects counted}}, the statsmodels value, and this chapter quotes that as the clustered error. With twelve zones in each arm, we would run a wild cluster bootstrap rather than the zone bootstrap here, since the zone bootstrap can give intervals that are too narrow with so few zones. This book doesn't run the wild bootstrap, because its package isn't pinned.

## Decisions on the first wave {#decisions-on-the-first-wave}

- **The comparison is the never-treated zones**, as [the two groups](#two-groups-and-two-periods) set out. Wave 2 opens in week 60, so through week 59 its zones would be valid not-yet-treated comparisons, unless they anticipated the store. The chapter keeps a group that never opens, so no anticipation of week 60 can enter, and it leaves not-yet-treated comparisons to [chapter 9](#group-time-effects-by-hand).
- **The event study omits week 43 and reports every lead with its interval**, as [the event study](#the-event-study) explains. The leads are not used to choose the design. They are read as evidence and reported beside the 2 by 2.
- **Errors cluster by zone, and the bootstrap resamples zones within each arm**, as [standard errors by zone](#standard-errors-by-zone) explains. The HC1 interval is printed for comparison and is not the one the chapter quotes.

**Working rule:** When a rollout's first wave was picked from the data, report the 2 by 2 beside its event study, with the joint test of the leads, and name the weeks that the leads cover. If the wave was chosen on those same weeks, expect the leads to be inflated by the choice. If the leads reject, don't quote the 2 by 2 as the effect: bound it, as [Rambachan and Roth](https://doi.org/10.1093/restud/rdad018) do, or move to a design that needs no parallel group, as in [chapter 10](#why-an-average-of-donors-fails).
