---
chapter_id: draw-the-graph-before-the-data
---

# Draw the graph before the data

By the end of this chapter you can draw a [causal graph](#confounders-colliders-and-mediators) for the delivery pass, read off the set of variables it marks for adjustment, and check some of the graph's claims against the logs. Chapter 1 adjusted for three covariates and called that choice rough. Here the choice comes from a picture of how the app works, and the picture is then tested against the data.

The logs also record each user's in-app rating and the fee they paid for each order. Adding those to the regression looks like more care, and it changes the answer. The question for this chapter is which variables belong in the adjustment, and which must stay out even though they are in the logs.

## What fills in the missing outcome {#what-the-potential-outcomes-are}

Each user has two potential outcomes, and the logs hold exactly one of them. A **counterfactual** is the outcome that a person, or any other unit, would have had under a treatment they didn't get, such as how a patient would have done without the drug they took. It's never observed, so estimating it takes assumptions. Here a buyer's orders with the pass are in the logs. The orders that the same buyer would have placed without it are the counterfactual, and they are not in the logs, because that buyer bought the pass. [Chapter 1](#the-naive-difference) defined the two outcomes and the two averages, and this chapter does not repeat them. What it adds is what an estimate needs beyond the definitions.

A missing potential outcome has to be filled in from somewhere. The usual source is the users who did not buy. To use them, you have to believe that, once the users are compared on the right variables, a non-buyer's orders stand in for what a buyer's orders would have been. That belief is an assumption.

Every estimate needs two things. The first is the estimand, the average the question is about, such as the ATT, the average over the buyers; [chapter 1](#the-naive-difference) defined it, and this chapter does not define it again. The second is the set of assumptions that connects the comparison that the logs allow to the missing outcomes. The estimand says what question is asked, and the assumptions say when the data can answer it. The next section sets out the assumptions.

## The assumptions behind an estimate {#the-assumptions-behind-an-estimate}

Four assumptions carry every estimate in this book. Each one is stated in plain words first.

In causal inference, **consistency** is the assumption that someone's observed outcome is the one they would have had if assigned the treatment that they in fact received. It can fail when one name covers versions of a treatment that work differently. Hernán and Robins write it as an equality, between the observed outcome and the potential outcome under the treatment received, in [*Causal Inference: What If*](https://miguelhernan.org/whatifbook). It is a statement about how the logs are made: a buyer's recorded orders must be the orders under the pass, and a non-buyer's must be the orders without it.

**SUTVA**, the stable-unit-treatment-value assumption, states that no person's outcome depends on anyone else's treatment, and that the treatment is the same for everyone who gets it. It fails when people affect one another, as when one person's vaccine also protects their neighbours. The first half is what the companion book calls *interference*, and it treats the topic in its [section on users who share couriers](https://rollingedition.com/experimentation-and-ab-testing/s/users-who-share-couriers). The second half is assumed here, not shown. A buyer who gets a discount through a friend may hold a different version of the pass from anyone else, and the logs cannot tell the two apart. [Chapter 10](#leaving-out-harbour) comes back to the first half when it leaves the Harbour zones out of the [donor pool](#why-an-average-of-donors-fails).

**Exchangeability given covariates** is the assumption that, among people with the same measured characteristics, those who got a treatment and those who didn't would have had the same distribution of outcomes if treated alike. Without it, the difference between them may come from who got the treatment, not from what it did. Here it says that, among users who share the logged covariates, buyers and non-buyers have the same distribution of potential outcomes. Hernán and Robins call this conditional exchangeability. It is the assumption the adjustment carries, and it fails when the logged covariates leave a confounding [path](#confounders-colliders-and-mediators) open.

**Positivity** is the assumption that people of every kind, as described by their measured characteristics, have some chance of getting each treatment. Where one kind always gets a treatment, or never does, the data hold nobody like them to compare them with. Here, if every user of some kind bought the pass, nobody could stand in for those buyers' missing outcomes. Unlike the others, positivity can be checked on the data, and [chapter 3](#overlap-and-trimming) checks it.

No data can check exchangeability, and no data can check consistency or SUTVA, because all three are about outcomes that the logs never record. What the logs can check is partly the graph's claims, which [the data can reject a graph](#the-data-can-reject-a-graph) takes up. The simulator satisfies all four, because the book built it so: it gives every user some chance of buying the pass, even if a small one, and it gives every user one version of the pass. The app's real data carries no such guarantee, and nothing in this book claims that it does.

From here on, the chapter says "effect" and "caused" only for estimates whose assumptions this section has stated.

## Confounders, colliders and mediators {#confounders-colliders-and-mediators}

Exchangeability holds given the *right* covariates, and the logs hold variables that must stay out. This section sorts one from the other, starting with the words it needs.

A **causal graph** is a diagram of what causes what: each variable is a node, and an arrow runs from each direct cause to its effect. It states an analyst's assumptions, and shows which variables to adjust for when estimating an effect.

A **path**, in a causal graph, is a chain of arrows that connects two variables, whichever way each arrow points. A path that runs forward from cause to effect carries some or all of that effect, and any other can carry an association that isn't an effect. The first kind, with every arrow pointing forward, is a *directed* path.

A **descendant** of a variable, in a causal graph, is any variable reached by following the arrows forward from it, directly or through others. It's something that the variable may affect, so controlling for a treatment's descendants can bias the estimated effect.

Three kinds of variable can stand between the pass and orders, and each one needs a different treatment. The first is the confounder that [chapter 1](#the-gap-before-the-pass) held fixed, and it must be held fixed before the groups are compared.

The second sits between the treatment and the outcome, on a directed path. A **mediator** is a variable through which a treatment has some or all of its effect: the treatment changes it, and it changes the outcome. Adjusting for it as if it were a confounder can take that part out of the estimate and add bias.

The third kind works the other way round. A **collider** is a variable caused by two others, so that on a path through a causal graph two arrows point into it. Controlling for it, or selecting cases by it, can make its causes look related when they aren't, or distort how they are related. In the graph's terms, conditioning on it opens that path, so it stays out of the adjustment unless another variable in the set blocks the opened path. pre_orders is a collider on paths such as city → pre_orders ← U_rate, where two arrowheads meet at it, and it is in the set because city, platform, zone and new, which are in it too, block the paths it opens.

The logs hold one collider and one mediator. The pass causes a user's **rating**, and so do the user's orders, so the rating is a collider. The pass also sets the **fee** to zero for every buyer, and the fee affects how many orders a user places, so the fee is a mediator.

In a randomised test, the companion book's [section on what must never be a covariate](https://rollingedition.com/experimentation-and-ab-testing/s/what-must-never-be-a-covariate) makes the same point about variables measured after treatment.

Start with the rating. The simulator makes the rating a rounded number on a five-point scale. Its average rises with the pass and with the orders placed after week 0. Before running anything, predict: will adding the rating to the seven covariates that [the backdoor section](#the-backdoor-criterion) justifies move the pass coefficient toward the true ATT, away from it, or nowhere? Then run the regression, which shows what a collider does.

[Example: collider-bias](../examples/collider-bias.py)

Adding the rating pulls the coefficient away from the truth. The regression on the seven covariates gives {{out:collider-bias:regression's pass coefficient, minimal set (orders per user)}} orders per user, and adding the rating moves it to {{out:collider-bias:regression's pass coefficient, minimal set plus rating (collider, orders per user)}}. The simulator's true ATT for buyers is {{out:collider-bias:true effect (simulator), ATT for buyers, orders per user}}. The first interval contains that truth, and the second does not. The intervals are 95% percentile bootstraps over users, with 500 resamples.

The reason is the two arrows into the rating. Among users with the same rating, a buyer tends to have placed fewer orders than a non-buyer, because the pass raised the rating, so the buyer needs fewer orders to reach the same score. The comparison that the regression makes at each rating therefore runs against the pass. The rating is a collider, and conditioning on it manufactures a difference that the pass did not cause.

The fee is the opposite case: the pass causes it, and it causes orders. The pass sets the fee to zero for holders, so if you hold the fee fixed, you are asking what the pass did while the fee stayed where it was, which is a different question from what the pass did through every route.

[Example: mediator-bias](../examples/mediator-bias.py)

The total regression, which does not adjust for the fee, is the seven-covariate regression of [the collider example](#confounders-colliders-and-mediators), and it gives {{out:mediator-bias:total, regression's pass coefficient, fee not adjusted for (orders per user)}} orders per user. Its interval differs in the second decimal from the collider example's, because each example draws its own bootstrap. Holding the fee fixed gives {{out:mediator-bias:direct, regression's pass coefficient, fee adjusted for (orders per user)}} orders per user, a shift of {{out:mediator-bias:shift from adjusting for the fee (orders per user)}}. That is the controlled direct effect at zero fee, the pass's effect with the fee held at zero. Its interval runs from below zero to above it, so the estimate is too noisy to read as a result.

The reason is in the design. Every buyer pays no fee, so holding the fee fixed has to extrapolate. Only {{out:mediator-bias:non-holders who pay no fee}} non-buyers pay no fee, and all of them are office accounts, whose fee is zero because of the office, not the pass. The regression draws a line through the non-buyers' fee slope and reads it down to zero.

In the simulator, the fee channel carries {{out:mediator-bias:true fee channel share of the ATT (simulator)}} of the ATT, and the rest, {{out:mediator-bias:true direct share of the ATT (simulator)}}, is direct. Of the {{out:mediator-bias:true effect (simulator), ATT for buyers, orders per user}} orders per user that buyers gain, the direct part is {{out:mediator-bias:true direct part of the ATT (simulator), orders per user}}, and the direct interval contains it. It also contains zero and the total estimate, so the example cannot tell the direct effect from either. The point of the example is that adjusting for a mediator changes what the regression estimates, and that the change can be too noisy to read.

Both variables are descendants of the pass, which is why they stay out of the adjustment. The [paths section](#paths-and-d-separation) and [the backdoor criterion](#the-backdoor-criterion) give the rule behind that.

## Paths and d-separation {#paths-and-d-separation}

An **open path** is a [route along the arrows](#confounders-colliders-and-mediators) of a causal graph, whichever way they point, through which two variables can be statistically related; a **blocked path** carries no such link. To read their relation as the effect of one on the other, every open path that isn't part of that effect has to be blocked.

**Blocking** a path in a causal graph means stopping it from carrying association between its two ends. Adjusting for a variable on the path blocks it, except at a collider, where two arrows meet: there the path is already blocked, and adjusting can open it. Pearl (2009), in [*Causal inference in statistics: An overview*, *Statistics Surveys* 3: 96–146](https://doi.org/10.1214/09-SS057), gives the rule in full. A set of variables blocks a path if it contains a non-collider on the path, or if the path contains a collider that is outside the set and has no descendant in it. The collider half of the rule is the one that the [rating result](#confounders-colliders-and-mediators) showed. It reaches past the collider itself: conditioning on one of the collider's descendants opens the path too.

**d-separation** is a property of two variables in a causal graph: a given set of other variables blocks every path between them. If the graph is right, the two are then independent once that set is held fixed. Such a pair is called **d-separated** given the set.

[Example: d-separation-by-hand](../examples/d-separation-by-hand.py)

Four small graphs, each checked by hand, show the rule at work. In the first two, a chain and a fork, conditioning on the middle variable closes the path. With nothing in the set, the two ends are d-connected, which in any data faithful to the graph means dependent (see [faithfulness](#why-discovery-is-not-here) below). Once the middle variable is in the set, they are independent. The collider reverses this. Its two causes are independent with nothing in the set, and dependent once the collider is in it. A descendant of the collider opens the path too, so conditioning on the descendant alone is enough to make the causes dependent. The example asserts each of these answers in code, so the claims here are checked, not only stated.

Adding the rating opens the path from the pass through the rating to the orders, which is why [the rating result](#confounders-colliders-and-mediators) moved.

Two variables joined by an arrow are never d-separated, whatever the set, because a direct arrow has no node to block it. So the rule bites only on paths that run the long way round, and the backdoor check in the next section looks at the indirect paths that start with an arrow into the pass.

## The backdoor criterion {#the-backdoor-criterion}

The **backdoor criterion** is a test, on a causal graph, for choosing what to control for: the variables must [block](#paths-and-d-separation) every path from the treatment to the outcome that starts with an arrow into the treatment, and include nothing that the treatment affects. If the graph is right, adjusting for them removes the confounding. A set that passes is an **adjustment set**. [Chapter 1](#the-assumed-graph-and-figure) cited this condition from Pearl's paper, [*Causal diagrams for empirical research*, *Biometrika* 82(4): 669–688](https://doi.org/10.1093/biomet/82.4.669). Pearl (1995) states it as a condition on a directed acyclic graph. The first half requires the set to block the confounding paths. The second half requires it to leave out every [descendant](#confounders-colliders-and-mediators) of the treatment. Under both halves, the rating and the fee are out. In any data that the graph describes, a set that meets this criterion makes exchangeability given that set hold.

The pass graph has seven observed variables that point into the pass: city, platform, zone, new, office, log_basket and pre_orders. Each one is also linked to orders by a path that goes around the pass, so each starts an open backdoor path. The one that needs explaining is pre_orders. The logs hold each user's count of orders before week 0, but not the user's underlying order rate. The graph has that rate as a latent node, U_rate, which the logs do not hold, and it moves both the pre-period count and the orders after week 0. So the path from the pass back through pre_orders to U_rate and then to orders is open unless pre_orders is in the set. Putting pre_orders in the set blocks that path, because the pass choice depends on the count itself, not on the rate: in the graph, the path runs pass ← pre_orders ← U_rate → orders, and pre_orders is a non-collider on it. A noisy proxy for a confounder that acts on the treatment directly reduces the bias but does not remove it, and this one works because the choice reads the count. log_basket works the same way. Pre-period orders are not a cause of later orders: in the simulator they cause none of them.

Chapter 1's three covariates, pre_orders, city and platform, leave out four of the seven. Code settles the claim.

[Example: adjustment-sets](../examples/adjustment-sets.py)

Chapter 1's set does not block every backdoor path: the example prints {{out:adjustment-sets:chapter 1's set blocks every backdoor path}}. Nor does the empty set, which prints {{out:adjustment-sets:the empty set blocks every backdoor path}}. Only one minimal set exists among the observed pre-treatment covariates, and it is all seven: {{out:adjustment-sets:minimal backdoor set, by hand}}. Drop any one of them and a backdoor path opens.

DoWhy, {{version:dowhy}}, receives the same graph and identifies the same effect from it and the data columns. DoWhy's three backdoor keys each print the same seven covariates, sorted, and the example asserts that they equal the hand-built set. The sets are sorted before printing because DoWhy's order depends on the hash seed of the Python process, and an unsorted list would change between runs.

{{fig:pass-graph}} draws the same graph with the seven shaded. The shaded boxes are the adjustment set: city, platform, zone, new, office, log_basket and pre_orders. The three latent nodes are the dashed boxes in grey text: `U_rate`, `U_signup` and `U_basket`. The rating and the fee are the unshaded nodes on the right, and the arrows from the pass to them show why they stay out.

![The pass graph, drawn left to right: six of the seven shaded covariates sit in a column on the left, and pre-period orders sit nearer the pass. Arrows run from them to the pass and on to orders on the right, which has the rating above it and the fee below. The three latent nodes are dashed boxes between the covariates and the outcome.](../examples/figures/pass-graph.svg "The pass graph, with the adjustment set shaded and the latent nodes dashed")

The set is the one that [chapter 3](#the-choice-model-by-hand) fits the choice model on, and chapters 4 and 5 use the same seven. The rough choice of chapter 1 is replaced by this one, and its reasons are the graph's.

## The front-door criterion {#the-front-door-criterion}

The **front-door criterion** is a set of conditions on a causal graph for estimating an effect whose confounders can't be measured. The treatment must act only through a measured variable that has no hidden confounders of its own, and its effect is then pieced together by way of that variable. That takes two steps: the treatment's effect on the variable, and the variable's effect on the outcome. Pearl (1995) gives the conditions. The variable must intercept every [directed path](#confounders-colliders-and-mediators) from the treatment to the outcome. No [backdoor path](#the-backdoor-criterion) may run from the treatment to the variable. And the treatment must [block](#paths-and-d-separation) every backdoor path from the variable to the outcome. Under those conditions the effect is identified without measuring the confounders.

No example in this chapter uses it, and the reason is in the graph. The fee is the only candidate, since the pass acts on orders through the fee, and the front door fails for three reasons. The simulator draws a direct arrow from the pass to orders that skips the fee, so the fee does not intercept every directed path: the first condition fails. The path pass ← office → fee is open, because office also sets the choice to buy, so the treatment does not block it: the second condition fails. And fee ← office → orders is a backdoor path from the fee to orders that the pass does not block: the third condition fails. The direct arrow is a feature of the simulator, and the app might not have one. Pearl's 2009 overview does not state the front-door criterion, so the sources for it stay with the 1995 paper.

## The data can reject a graph {#the-data-can-reject-a-graph}

A graph implies independences, and the logs can test some of them. If the pass graph is right, `office` and `zone` should be unrelated, since neither causes the other and every path between them runs through a [collider that is closed](#paths-and-d-separation). The R package dagitty lists the independences that a graph implies, in its [manual](https://cran.r-project.org/web/packages/dagitty/dagitty.pdf). The book's example takes the independences that the corrected graph implies and tests each one.

[Example: graph-check](../examples/graph-check.py)

Each test regresses one variable on the other and reads a Wald test on the coefficient. This test is the book's choice; it is a check on the graph, not a proof of anything. Every printed test has nothing in its conditioning set. Pairs of two categorical variables are left out, and for the corrected graph there are {{out:graph-check:corrected graph, pairs not tested because both nodes are categorical (city, platform, zone)}}.

The verdict uses Holm's step-down rule at 5% within each block of tests, a stricter form of [Bonferroni](https://rollingedition.com/concepts/experimentation/bonferroni) correction that keeps the [family-wise error rate](https://rollingedition.com/concepts/experimentation/family-wise-error-rate) at 5%. Its first step is Bonferroni's: the smallest p-value must fall below 0.05 divided by the number of tests. For the corrected graph, that threshold is {{out:graph-check:corrected graph, Holm threshold for the smallest p-value (5% over the tests)}}, for {{out:graph-check:corrected graph, independences tested}} tests.

The lowest p-value that the example prints, for office and zone, is {{out:graph-check:corrected graph, office and zone independent given nothing}}, above that threshold. So under the rule the corrected graph has {{out:graph-check:corrected graph, rejections under Holm at 5%}} rejections. The simulator draws office and zone independently, so this low p-value is chance, and it is the pair that opened this section.

The logs reject the earlier graph on all {{out:graph-check:old graph, independences the corrected graph does not imply, tested}} of its extra independences. The earlier graph is a simpler one that someone could plausibly draw: it has no arrows from city, platform and zone to orders, no latent order rate, and an arrow from pre_orders to orders. Its implied independences that the corrected graph does not imply are tested the same way, and under the rule {{out:graph-check:old graph, rejections under Holm at 5%}} of them are rejected.

The five p-values are, for log_basket and office, {{out:graph-check:old graph, log_basket and office independent given nothing}}; for new and pre_orders, {{out:graph-check:old graph, new and pre_orders independent given nothing}}; and for platform and pre_orders, {{out:graph-check:old graph, platform and pre_orders independent given nothing}}.

For pre_orders and zone, it is {{out:graph-check:old graph, pre_orders and zone independent given nothing}}, and for city and pre_orders, {{out:graph-check:old graph, city and pre_orders independent given nothing}}. The first four are below 0.001. The fifth is the largest, and Holm's last step tests it against the full 5%, which it passes. The data reject the earlier graph, and the corrected graph survives the same rule.

The checks reach only the covariates' part of the graph. Every tested independence is between two pre-treatment covariates, and none involves pass, orders, fee or rating. So a non-rejection reads as "not contradicted," never as support for the arrows into orders that the adjustment rests on, and the test detects only dependence in the mean that is linear in a numeric regressor. A test that passes is not proof. [Chapter 6](#a-household-nobody-logged) takes up what an unlogged confounder would do.

## Why discovery is not here {#why-discovery-is-not-here}

**Causal discovery** is the use of algorithms to infer from data which variables cause which, with the result usually drawn as a graph of arrows between them. It rests on assumptions, often that no common cause is missing from the data, and it can leave some arrows' directions undecided. The alternative is to draw that graph from expert knowledge. This chapter did that, and drew its graph from knowledge of the app. The methods for discovery test independences in the data and search for graphs that fit them. A review of these methods by Glymour, Zhang and Spirtes (2019), in [*Frontiers in Genetics*](https://doi.org/10.3389/fgene.2019.00524), shows that the PC algorithm recovers the right graph in large samples under three conditions: the Causal Markov and faithfulness assumptions, independent and identically distributed samples, and no unmeasured confounders.

The pass graph breaks the third condition on purpose. Two of its latent nodes, the order rate and the basket, are common causes of observed variables; the signup week has one child. Discovery would have to infer those two hidden common causes from the observed variables alone. The faithfulness assumption cannot be checked from the logs either. The review names methods that tolerate latent common causes, such as FCI. The book names them and does not teach them. A graph that discovery returns still needs a person to justify it against what the app does, and this chapter's checks are the book's way of doing that. The graph in this chapter is therefore a stated model that the data can contradict, not a structure the data found.

## Decisions on the graph {#decisions-on-the-graph}

The chapter made five decisions, and each one shapes what later chapters estimate.

- **The adjustment set is all seven pre-treatment covariates,** `city`, `log_basket`, `new`, `office`, `platform`, `pre_orders` and `zone`. Chapter 1's three are not a set that blocks every backdoor path.
- **The rating and the fee stay out.** The rating is a collider, and the fee is a mediator, and both are descendants of the pass. Adding either one moves the estimate, as the two examples show.
- **Pre-period orders is in the adjustment for the unlogged order rate.** The pass choice reads the count itself, and that blocks the path through the rate. It belongs there for that reason, not because it causes later orders.
- **The graph is the book's model of how the app works, and the checks test part of it.** The checks cover the independences among pre-treatment covariates that the logs can test, and nothing about the arrows into orders.
- **The target is still the ATT for buyers,** as [chapter 1](#the-naive-difference) set it. The adjustment is chosen for that target. The [ATE](#the-naive-difference) is a different question, and it needs the users kept by overlap, which chapter 3 takes up.

**Working rule:** Before you pick covariates for a regression, draw the graph of the treatment, the outcome and the variables that touch them. List the treatment's parents and the common causes that the logs hold. Mark each variable that the treatment affects as a descendant, and keep it out. Then check the graph's independences against the data, and say which confounders the logs cannot see.
