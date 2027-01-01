---
chapter_id: build-a-synthetic-control-for-one-zone
---

# Build a synthetic control for one zone

By the end of this chapter you can build a synthetic control for one zone: fit non-negative weights on untreated zones so that their weighted average tracks the treated zone before the treatment, check that fit before you read any gap, rank the treated zone among placebo zones, and apply the same outcome-only design to California's tobacco sales. In a separate panel of 48 zones over 52 weeks, not the rollout's, a pilot [dark store](#two-groups-and-two-periods) opened in one Harbour zone in week 40. [Chapter 8](#parallel-trends-cannot-be-tested) compared zones that waited with zones that got a store, and that comparison rests on parallel trends across a group of zones. One zone is not a group, so the comparison here has to be built from the other zones, weighted so that they track the pilot before the store opens.

## Why an average of donors fails {#why-an-average-of-donors-fails}

A synthetic control is a counterfactual built from untreated units over the same weeks, not a [forecast of the pilot's own future](https://rollingedition.com/time-series-forecasting/s/the-case-and-its-data). The pilot's counterfactual is what its orders would have been from week 40 with no store. The simplest guess is the average of the other zones, and that guess has a flaw that the chapter can state before running anything. An average of many zones has one level and one week-to-week movement, and nothing forces either to match the pilot's. An equal-weight average also gives every zone the same say, whether it resembles the pilot or not. The first example, in the next section, prints how far that average misses.

A **synthetic control** is a stand-in for one treated unit, such as a region with a new policy, built as a weighted average of untreated ones. Its weights are chosen to track the treated unit before the treatment, so that it can estimate what would have happened without it. Here the treated unit is the pilot zone, and the weights are non-negative and sum to one.

Those untreated units come from a list drawn up before any weight is fitted. A **donor pool** is the set of untreated units, such as regions without a new policy, that the synthetic control method can combine into a comparison for the treated one. Units that the treatment also touched have to be left out. Here the pool is the zones of North and Hill, and [a later section](#leaving-out-harbour) says why the other Harbour zones are not in it.

The weights are fitted on the **pre-period**, the weeks before the store, and the result is read from the gap. A **synthetic control gap** is the difference, in each period, between a treated unit's outcome and that of its synthetic control, a weighted mix of untreated units. If the two moved together before the treatment, the gap after it starts is the estimate of the effect. Here the **gap** is the pilot's orders less its synthetic control's orders. The estimand is the average treatment effect on the treated (ATT) for the pilot over weeks 40 to 51: the mean, over those weeks, of the orders the pilot placed less the orders it would have placed with no store. Here the [naive difference](#the-naive-difference) of chapter 1 has been replaced by a counterfactual built from other zones. The estimate is the mean of the gap over the same weeks, in orders per zone-week.

```text
gap[t] = pilot[t] - sum over donors j of w[j] * donor[j, t]
w[j] >= 0 for every donor, and the w[j] sum to 1
w is chosen to make the sum of the squared gaps over weeks 0 to 39 as small as it can be
```

The formula says that each week's gap is the pilot's orders less a weighted sum of the donors' orders. The weights are non-negative, they sum to one, and they are chosen on the weeks before the store.

The gap estimates the effect only if the weighted donors would have kept tracking the pilot after week 40 had the store not opened. No data can check that, because the pilot's orders without a store are never recorded after the opening. If the weights cannot track the pilot before the store, nothing suggests they will track it after. This is the design that [chapter 8's working rule for a rejected lead](#decisions-on-the-first-wave) points to, when a group's parallel trends fail and a design needs no parallel group.

## Weights by hand {#weights-by-hand}

The first example fits the weights by hand. It takes the North and Hill zones as the donor pool, {{out:synthetic-by-hand:donors (n)}} of them, fits their weights to weeks 0 to 39 only, and builds the synthetic control for every week from those same weights. The solver is sequential least squares programming (SLSQP), started from equal weights. The module's tests check its answer against a projected-gradient solver on the pilot's panel and on the Proposition 99 table.

[Example: synthetic-by-hand](../examples/synthetic-by-hand.py)

Of the donors, {{out:synthetic-by-hand:donors with weight above 0.001 (n)}} take weight above 0.001, and a few zones carry most of the weight, as the table shows.

| Zone | Weight |
| --- | --- |
| z-north-02 | {{out:synthetic-by-hand:weight on z-north-02}} |
| z-hill-06 | {{out:synthetic-by-hand:weight on z-hill-06}} |
| z-north-13 | {{out:synthetic-by-hand:weight on z-north-13}} |
| z-hill-09 | {{out:synthetic-by-hand:weight on z-hill-09}} |
| z-north-04 | {{out:synthetic-by-hand:weight on z-north-04}} |

The fit is close: the pilot averages {{out:synthetic-by-hand:pilot, mean orders per zone-week, weeks 0 to 39}} orders per zone-week over weeks 0 to 39, and its synthetic control misses by {{out:synthetic-by-hand:pre-period RMSPE, orders per zone-week}} orders per zone-week, or {{out:synthetic-by-hand:pre-period RMSPE, percent of the pilot's level}} of that level. That miss is the pre-period root mean squared prediction error (RMSPE), the typical size of the synthetic control's error over those weeks. The control is the weighted average of these zones.

An equal-weight average of the same donors does worse. Its pre-period error is {{out:synthetic-by-hand:equal-weight average of the donors, pre-period RMSPE, orders per zone-week}} orders per zone-week, and it puts the effect at {{out:synthetic-by-hand:equal-weight average of the donors, estimate, gap over weeks 40 to 51, orders per zone-week}} orders per zone-week, the wrong sign, because the donors run above the pilot's level.

The estimate, the mean gap over weeks 40 to 51, is {{out:synthetic-by-hand:estimate, gap over weeks 40 to 51, orders per zone-week}} orders per zone-week, {{out:synthetic-by-hand:estimate, relative to the synthetic control}} of the synthetic control's level.

The simulator's expected effect on the pilot over the same weeks is {{out:synthetic-by-hand:expected effect (simulator), ATT for the pilot, weeks 40 to 51, orders per zone-week}} orders per zone-week, or {{out:synthetic-by-hand:expected effect (simulator), relative, weeks 40 to 51}}. The estimate falls short of it because of this draw's noise: the same fit on the simulator's noise-free panel returns {{out:harbour-as-donors:estimate on the simulator's noise-free panel, orders per zone-week}} orders per zone-week, the expected effect itself, so the shortfall is not the design's.

Here the truth is known, because the simulator gives the pilot a no-store path that the donors can track, so the assumption above holds by construction. The inference in this chapter comes from the [placebo test](#placebo-zones-and-rank), in its own section.

{{fig:pilot-against-synthetic}} draws the pilot and its synthetic control over all 52 weeks. Before week 40 the pilot runs close to its synthetic control, and after it the pilot's line sits above.

![Before the vertical line at week 40, the pilot's orders run close to the dashed synthetic control. After it, the pilot's line sits above the dashed line.](../examples/figures/pilot-against-synthetic.svg "The pilot against its synthetic control")

## Check the weights with pysyncon {#check-the-weights-with-pysyncon}

A second implementation checks [the fit by hand](#weights-by-hand) without sharing its code. The check uses pysyncon, version {{version:pysyncon}}, and its `Synth` class, with the predictor weights fixed to ones through `custom_V`, so only the donor weights are fitted, as in the book. With `custom_V` set, `Synth` skips its outer search over predictor weights, so `optim_method`, which defaults to Nelder-Mead, is never used. The donor weights come from pysyncon's inner solver, SLSQP as in the book, run at SciPy's default tolerance with numerical gradients.

[Example: pysyncon-agrees](../examples/pysyncon-agrees.py)

pysyncon gives the same pre-period RMSPE as the book, {{out:pysyncon-agrees:pysyncon, inner SLSQP at default tolerance, pre-period RMSPE, orders per zone-week}} orders per zone-week. Its estimate is {{out:pysyncon-agrees:pysyncon, inner SLSQP at default tolerance, estimate, gap over weeks 40 to 51, orders per zone-week}} orders per zone-week, against the book's {{out:pysyncon-agrees:book, estimate, gap over weeks 40 to 51, orders per zone-week}} orders per zone-week.

That is a difference of {{out:pysyncon-agrees:estimate difference, pysyncon at default tolerance less book, orders per zone-week}} orders per zone-week, or {{out:pysyncon-agrees:estimate difference, percent of the book's estimate}} of the book's estimate. The weights are not the same, though: the largest weight difference between pysyncon's solver at default tolerance and the book's is {{out:pysyncon-agrees:largest weight difference, pysyncon at default tolerance against the book}}. So agreement is judged on the pre-period error and the estimate, and the chapter does not claim the weights match.

The difference comes from where pysyncon's solver stops, not from the optimiser and not from the rescaling. pysyncon divides each predictor row by its standard deviation, but the largest is only {{out:pysyncon-agrees:predictor rows, largest standard deviation over smallest}} times the smallest, so the rescaled problem is almost the book's. Run with `ftol` set to 1e-14, pysyncon's own inner solver gives {{out:pysyncon-agrees:pysyncon, inner SLSQP with ftol 1e-14, estimate, gap over weeks 40 to 51, orders per zone-week}} orders per zone-week, the book's estimate to the printed digit. The loss is flat near its minimum, so weights that differ by up to {{out:pysyncon-agrees:largest weight difference, pysyncon at default tolerance against the book}} fit almost equally well, and a solver that stops early moves the estimate in its last digits.

**Working rule:** When two implementations disagree in the third significant digit, first tighten each solver's tolerance and refit, to check that each solved its own problem. Only if the difference survives, compare what each does to the inputs, including every rescaling it applies by default.

## The pre-period fit {#the-pre-period-fit}

A poor fit means the synthetic control cannot track the pilot in the weeks where its weights were chosen. Its size is the pre-period RMSPE, the root mean squared prediction error over weeks 0 to 39. The pilot's is {{out:synthetic-by-hand:pre-period RMSPE, orders per zone-week}} orders per zone-week, and the gap that it has to be read against is {{out:synthetic-by-hand:estimate, gap over weeks 40 to 51, orders per zone-week}}. That comparison is what makes the gap readable. If the pre-period error were as large as the gap, the gap could be the weights failing to match the pilot, and nothing after week 40 could tell that apart from the store.

The fit says nothing about the post-period, because the weights never saw weeks 40 to 51. A tight pre-period fit shows that the donors can track the pilot, and it does not show that they keep tracking it. The pysyncon check and the California section print the same measure, so one yardstick applies to each fit.

**Working rule:** Report the pre-period RMSPE beside every gap, in the same units, and as a share of the level where the level is printed. Read the gap only when the error is small against it. When the error is not small, the gap is not an estimate, and a placebo rank will not rescue it.

## Placebo zones and rank {#placebo-zones-and-rank}

One gap has no spread a reader can see, so the comparison has to come from somewhere else. A **placebo test** is a check that repeats a causal analysis where no effect should exist, such as on places or dates that had no treatment. If it finds effects as large as the real one, the real result may come from chance or from the method, not the treatment. Here it treats each donor in turn as if it had opened in week 40, builds that donor's synthetic control from the other units, and divides the donor's post-period RMSPE by its pre-period RMSPE. That ratio says how far the series moved away from its own pre-period fit. The pilot's ratio is then ranked among the placebo ratios, largest first. A placebo donor's control leaves out the pilot, because the pilot is treated from week 40 and would otherwise sit inside it.

[Example: placebo-ranks](../examples/placebo-ranks.py)

The pilot's post/pre ratio is {{out:placebo-ranks:pilot post/pre RMSPE ratio}}, and its rank among the {{out:placebo-ranks:units ranked (pilot and placebo donors, n)}} units is {{out:placebo-ranks:pilot rank among 33 units (1 is largest)}}, where 1 is the largest.

The largest placebo ratio is {{out:placebo-ranks:largest placebo ratio, z-hill-05}}, for z-hill-05. The smallest permutation p this design can give is {{out:placebo-ranks:smallest permutation p this design can give, 1 over the units}}, one over the number of units, so the pilot sits at the best place the test allows.

A first place among {{out:placebo-ranks:units ranked (pilot and placebo donors, n)}} units says that, under this design, no placebo zone moved away from its own pre-period fit as far as the pilot did. It does not say the effect is {{out:placebo-ranks:estimate, gap over weeks 40 to 51, orders per zone-week}} orders per zone-week with a band around it, and this chapter's estimate has none. The rank compares ratios, not effects. With that many units the test cannot report a p-value below {{out:placebo-ranks:smallest permutation p this design can give, 1 over the units}}, so it cannot be more precise than that. And a permutation test is only as good as its assumption that any zone could have been the treated one. The pilot was chosen, and the placebo zones were not chosen to resemble it, so the rank describes this design rather than a random assignment. [Chapter 6](#refuters-and-what-they-miss) showed that a placebo can pass while the answer is wrong, and the rank here has the same limit.

## Leaving out Harbour {#leaving-out-harbour}

The pilot is in Harbour, so the donor pool leaves out the other Harbour zones and draws its donors, {{out:synthetic-by-hand:donors (n)}} of them, from North and Hill. The reason is spillover: the other Harbour zones share the city's couriers with the pilot, so a store in the pilot zone could move their orders too. Then their paths no longer show what the pilot would have done without its store, and the weights would be fitted to a series that the store had touched. The companion book, *Experimentation and A/B Testing*, sets out how one user's treatment can reach another through shared couriers in its [section on users who share couriers](https://rollingedition.com/experimentation-and-ab-testing/s/users-who-share-couriers).

This is the no-interference assumption from [chapter 2](#the-assumptions-behind-an-estimate), applied to a donor pool. The exclusion is decided before any weight is fitted, and no fit can detect it. The simulator plants the spillover: from week 40, every other Harbour zone's orders rise by {{out:harbour-as-donors:planted spillover on the other Harbour zones from week 40}}. So here the exclusion is known to be needed, where real data would give only a reason to suspect it. The example below lets those zones in as donors, to show what they do.

[Example: harbour-as-donors](../examples/harbour-as-donors.py)

Let the Harbour zones in and the fit gets better while the estimate gets worse. The {{out:harbour-as-donors:other Harbour zones among them (n)}} other Harbour zones take {{out:harbour-as-donors:weight on the other Harbour zones, total}} of the total weight, and the pre-period RMSPE falls from {{out:harbour-as-donors:pre-period RMSPE without them, orders per zone-week}} to {{out:harbour-as-donors:pre-period RMSPE with Harbour donors, orders per zone-week}} orders per zone-week.

The estimate drops from {{out:harbour-as-donors:estimate without them, gap over weeks 40 to 51, orders per zone-week}} to {{out:harbour-as-donors:estimate with Harbour donors, gap over weeks 40 to 51, orders per zone-week}} orders per zone-week, away from the expected effect of {{out:harbour-as-donors:expected effect (simulator), ATT for the pilot, weeks 40 to 51, orders per zone-week}}.

The cost is that any shock that hits only Harbour is absent from the donors. The chapter accepts that cost, because a donor that spills over would bias the gap directly.

## A synthetic California {#a-synthetic-california}

The same design runs on a dataset where nobody ran a store. The Centers for Disease Control and Prevention's (CDC) *Tax Burden on Tobacco* table records cigarette sales in packs per capita for each state and the District of Columbia, from 1970 to 2019. The book's copy is a derived table from the CDC's dataset 7nwe-3aj9, released under the Open Data Commons Attribution License 1.0, and the attribution is the CDC's Office on Smoking and Health for "The Tax Burden on Tobacco, 1970-2019". The question comes from Abadie, Diamond and Hainmueller (2010), who estimated the effect of California's tobacco control programme with this method ([doi:10.1198/jasa.2009.ap08746](https://doi.org/10.1198/jasa.2009.ap08746)).

The donor rule comes before any weight. Abadie, Diamond and Hainmueller drop from the donor pool the states that adopted another large-scale tobacco control programme in 1989 to 2000, and the states that raised cigarette taxes by 50 cents or more over 1989 to 2000. They also drop the District of Columbia. The excluded units are Massachusetts, Arizona, Oregon and Florida for the programmes; Alaska, Hawaii, Maryland, Michigan, New Jersey, New York and Washington for the taxes; and the District of Columbia. The pool that remains has {{out:proposition-99:donors (n)}} states, and the example uses that pool.

The design is outcome-only. Its weights use pre-period cigarette sales alone, 1970 to 1988, with no covariates. Abadie, Diamond and Hainmueller also match on retail price, income, the share of the population aged 15 to 24, beer consumption and lagged sales. This example drops those predictors, so its weights are not theirs, and its estimate is not theirs either. The book reports its own design.

[Example: proposition-99](../examples/proposition-99.py)

The pre-period RMSPE is {{out:proposition-99:pre-period RMSPE, packs per capita}} packs per capita, from {{out:proposition-99:donors (n)}} donors. Against that error, the gap is large: it averages {{out:proposition-99:gap, 1989 to 2000, mean, packs per capita}} packs per capita over 1989 to 2000 and {{out:proposition-99:gap, 2001 to 2019, mean, packs per capita}} over 2001 to 2019, as the table shows, with each range also as a percent of the mean synthetic control.

| Years | Mean gap, packs per capita | Mean gap, % of synthetic control |
| --- | --- | --- |
| 1989 to 2000 | {{out:proposition-99:gap, 1989 to 2000, mean, packs per capita}} | {{out:proposition-99:mean gap as a percent of the mean synthetic control, 1989 to 2000}} |
| 2001 to 2019 | {{out:proposition-99:gap, 2001 to 2019, mean, packs per capita}} | {{out:proposition-99:mean gap as a percent of the mean synthetic control, 2001 to 2019}} |

The estimand is the same as for the pilot: the ATT for California, the mean over each range of the sales California would have had without the programme less the sales it did have. The gap estimates it only under the assumption that [the pilot section](#why-an-average-of-donors-fails) already named, and the data cannot check that assumption. The donor screen covers 1989 to 2000 only, so the 2001 to 2019 gap, and any test over the long window, rest on donors that were not screened for later programmes or tax rises. No true effect exists for these data, so none is printed.

The placebo test is less kind to this design, and it runs as the paper runs it: each placebo state's control is built from the other donors and California. The 1989 to 2000 window leads, because the donor screen covers those years, and that choice comes from the screen, not from the result.

Over 1989 to 2000 California ranks {{out:proposition-99:California rank among 39 units, 1989 to 2000 (1 is largest)}} among the units (1 is largest), with {{out:proposition-99:permutation p, 1989 to 2000}}, and over the longer 1989 to 2019 window it ranks {{out:proposition-99:California rank among 39 units, 1989 to 2019 (1 is largest)}}, with {{out:proposition-99:permutation p, 1989 to 2019}}.

Its post/pre ratio is {{out:proposition-99:California post/pre RMSPE ratio, 1989 to 2000}} over the first window and {{out:proposition-99:California post/pre RMSPE ratio, 1989 to 2019}} over the second, and the largest placebo ratio, for Missouri, is {{out:proposition-99:largest placebo ratio, 1989 to 2019, Missouri}} over the longer window. Both windows were computed.

The smallest p this design can give is {{out:proposition-99:smallest permutation p this design can give, 1 over 39}}, one over the number of units. Over the longer window the placebo ranking does not single California out: Missouri's ratio is the largest, and several placebo states sit above California's. The weights and the pre-period RMSPE are the same in both windows, so the fall in rank from the short window to the long one comes from the post-period. Over the longer span, more placebo states drift from their own synthetic controls than over the shorter one. Nothing here shows California fitting better than most placebos, because no example prints placebo fits. The gap is large, but the inference attached to it is weak. Its p-value is the design's own, not the published study's, and it should not be quoted as one.

## Synthetic DiD, named {#synthetic-did-named}

Synthetic difference in differences, from Arkhangelsky, Athey, Hirshberg, Imbens and Wager (2021), re-weights donor units and pre-period weeks, then fits difference in differences with unit and time effects on the weighted data. That combines the synthetic control's weights with the unit fixed effects of [difference in differences](#two-groups-and-two-periods), and its unit weights allow an intercept, so they are not the synthetic control's weights. The authors say it is invariant to additive unit-level shifts, as difference in differences is, and that it allows for valid large-panel inference. They also say it is meant to weaken the reliance on parallel-trend assumptions by matching pre-exposure trends, as the synthetic control does ([Arkhangelsky et al., 2021](https://doi.org/10.1257/aer.20190159), *American Economic Review* 111(12): 4088–4118). The text read for this section was the arXiv working copy, 1812.09970. This book does not fit the estimator, and no example runs it.

## Decisions on the synthetic control {#decisions-on-the-synthetic-control}

- Write the donor rule before any weight is fitted. The pilot's pool leaves out the other Harbour zones for spillover. Proposition 99's pool is the states that Abadie, Diamond and Hainmueller keep, after their exclusions.
- Fit the weights on the pre-period only, non-negative and summing to one. Use SLSQP from equal weights, as the book does, and say which solver gave which weights. Before reading a difference between two implementations, tighten each solver's tolerance; compare their setups only if the difference survives.
- Report the pre-period RMSPE beside every gap, and read the gap only when the error is small against it.
- Rank the treated unit among placebo units, and state that a first place sets the smallest p the design can give, one over the number of units. Never read a rank as the size of the effect.
- For Proposition 99, say that the weights and the estimate are the book's own outcome-only design, not those of the published study, and do not quote the published study's inference for it. State the donor screen's period, and read any gap after it as resting on unscreened donors.
- For the California placebo test, lead with 1989 to 2000, the window the donor screen covers, and give 1989 to 2019 beside it with its own rank and p. That order comes from the screen, not from the result.
