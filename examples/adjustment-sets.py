"""The example finds the adjustment sets for the pass graph by hand and with DoWhy, and draws the graph with the set
shaded. The prose rests on the `minimal backdoor set, by hand` line, which DoWhy's sets must agree with."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

import warnings

import pandas as pd
from dowhy import CausalModel

from lib import report, world
from lib.graphs import draw, is_backdoor_set, minimal_backdoor_sets, plan_graph

PRE_TREATMENT = ("city", "log_basket", "new", "office", "platform", "pre_orders", "zone")
CHAPTER_ONE = ("city", "platform", "pre_orders")

graph = plan_graph("delivery-pass")
report.show("graph", f"{len(graph.nodes)} nodes, {len(graph.edges)} edges, latent: " + ", ".join(sorted(graph.latent)))

# by hand: the minimal backdoor sets among the observed pre-treatment covariates
found = minimal_backdoor_sets(graph, "pass", "orders", PRE_TREATMENT)
assert len(found) == 1, found                  # one minimal set, and it is all seven
book_set = found[0]
report.show("minimal backdoor set, by hand", ", ".join(book_set))
report.show("chapter 1's set blocks every backdoor path", "yes" if is_backdoor_set(graph, "pass", "orders", CHAPTER_ONE) else "no")
report.show("the empty set blocks every backdoor path", "yes" if is_backdoor_set(graph, "pass", "orders", ()) else "no")

# by DoWhy: the graph as GML; the fee column is named fee_per_order in the logs and fee in the graph
logs = world.scenario("delivery-pass").observed
frame = pd.DataFrame({
    "city": logs["city"], "platform": logs["platform"], "new": logs["new"].astype(int),
    "office": logs["office"].astype(int), "zone": pd.Categorical(logs["zone"]).codes,
    "pre_orders": logs["pre_orders"], "log_basket": logs["log_basket"], "pass": logs["pass"].astype(int),
    "fee": logs["fee_per_order"], "orders": logs["orders"], "rating": logs["rating"],
})
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)  # DoWhy notes that the latent nodes are not in the data: expected
    model = CausalModel(data=frame, treatment="pass", outcome="orders", graph=graph.gml())
    identified = model.identify_effect(proceed_when_unidentifiable=True)

for key in sorted(identified.backdoor_variables):
    names = sorted(identified.backdoor_variables[key])
    report.show(f"DoWhy {key}, sorted", ", ".join(names))
    assert tuple(names) == book_set, (key, names)   # DoWhy's sets are the book's set
report.show("DoWhy estimands found, sorted", ", ".join(sorted(k for k, v in identified.estimands.items() if v)))

# the figure: the same graph, drawn by hand, the adjustment set shaded and the latent nodes dashed
POSITION = {   # laid out so no arrow runs through a label (checked by a geometric test, not by eye)
    "city": (0.9, 4.7), "platform": (0.0, 4.0), "zone": (0.7, 3.0), "new": (1.2, 2.3), "office": (0.1, 1.0),
    "log_basket": (0.0, 0.1), "U_rate": (3.8, 4.4), "pre_orders": (2.7, 4.6), "U_signup": (3.6, 0.1),
    "U_basket": (1.8, 0.1), "pass": (4.9, 1.8), "fee": (5.8, 1.4), "orders": (5.6, 3.0), "rating": (4.8, 4.9),
}
draw(graph, POSITION, book_set, "pass-graph")
report.show("figure pass-graph shades", ", ".join(book_set))
