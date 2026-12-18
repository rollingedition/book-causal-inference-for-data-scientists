"""The hand-written graph checks agree with the known answers on small graphs and with DoWhy's own graph utilities at
the pin (d-separation by `check_dseparation`, the backdoor criterion by `check_valid_backdoor_set` on backdoor paths).
The pass graph is the corrected one from the delivery-pass plan."""
import lib  # noqa: F401
from itertools import combinations

import numpy as np
import pytest
from dowhy.causal_graph import CausalGraph

from lib import world
from lib.graphs import (Graph, adjustment_design, d_separated, implied_independences, is_backdoor_set,
                        minimal_backdoor_sets, plan_graph)


def dowhy_graph(graph, treatment, outcome):
    """DoWhy's view of the same graph: GML, with the observed nodes named as the graph names them."""
    return CausalGraph(treatment_name=[treatment], outcome_name=[outcome], graph=graph.gml(),
                       observed_node_names=list(graph.observed()))


def test_collider_blocks_until_conditioned_on():
    g = Graph([("x", "k"), ("y", "k")])
    assert d_separated(g, {"x"}, {"y"}, ())
    assert not d_separated(g, {"x"}, {"y"}, {"k"})


def test_fork_and_chain_block_when_the_middle_is_conditioned_on():
    fork = Graph([("c", "x"), ("c", "y")])
    chain = Graph([("x", "m"), ("m", "y")])
    assert not d_separated(fork, {"x"}, {"y"}, ())
    assert d_separated(fork, {"x"}, {"y"}, {"c"})
    assert not d_separated(chain, {"x"}, {"y"}, ())
    assert d_separated(chain, {"x"}, {"y"}, {"m"})


def test_a_descendant_of_a_collider_opens_it():
    g = Graph([("x", "k"), ("y", "k"), ("k", "d")])
    assert d_separated(g, {"x"}, {"y"}, ())
    assert not d_separated(g, {"x"}, {"y"}, {"d"})


def test_confounder_is_a_backdoor_set_and_the_empty_set_is_not():
    g = Graph([("c", "x"), ("c", "y"), ("x", "y")])
    assert is_backdoor_set(g, "x", "y", ("c",))
    assert not is_backdoor_set(g, "x", "y", ())


def test_a_mediator_is_never_an_adjustment_for_the_total_effect():
    g = Graph([("x", "m"), ("m", "y")])
    assert not is_backdoor_set(g, "x", "y", ("m",))   # m is a descendant of x
    assert is_backdoor_set(g, "x", "y", ())            # no backdoor path, so nothing needs adjusting


def test_implied_independences_list_the_collider_pair_with_the_empty_set():
    g = Graph([("x", "k"), ("y", "k")])
    assert implied_independences(g, ("x", "y", "k")) == [("x", "y", ())]


def test_pass_graph_minimal_set_is_all_seven_and_matches_dowhy():
    g = plan_graph("delivery-pass")
    pre = ("city", "log_basket", "new", "office", "platform", "pre_orders", "zone")
    assert minimal_backdoor_sets(g, "pass", "orders", pre) == [pre]
    cg = dowhy_graph(g, "pass", "orders")
    for size in range(len(pre) + 1):
        for Z in combinations(pre, size):
            ours = is_backdoor_set(g, "pass", "orders", Z)
            theirs = cg.check_valid_backdoor_set(["pass"], ["orders"], list(Z), dseparation_algo="naive")["is_dseparated"]
            assert ours == theirs, Z


def test_dseparation_agrees_with_dowhy_on_pass_graph_pairs():
    g = plan_graph("delivery-pass")
    cg = dowhy_graph(g, "pass", "orders")
    nodes = [n for n in g.observed() if n not in ("orders", "rating", "fee")]
    for a, b in combinations(nodes, 2):
        others = [n for n in nodes if n not in (a, b)]
        for size in range(3):
            for Z in combinations(others, size):
                assert d_separated(g, {a}, {b}, Z) == cg.check_dseparation([a], [b], list(Z)), (a, b, Z)


def test_dowhy_and_hand_agree_on_a_small_collider():
    g = Graph([("x", "k"), ("y", "k")])
    cg = dowhy_graph(g, "x", "y")
    assert cg.check_dseparation(["x"], ["y"], []) is True
    assert cg.check_dseparation(["x"], ["y"], ["k"]) is False


def test_d_separation_rejects_a_conditioning_set_that_overlaps_the_pair():
    with pytest.raises(AssertionError):
        d_separated(Graph([("x", "y")]), {"x"}, {"y"}, {"x"})


def test_adjustment_design_has_full_rank_with_zone_and_city():
    logs = world.scenario("delivery-pass").observed
    X, names = adjustment_design(logs, ("city", "log_basket", "new", "office", "platform", "pre_orders", "zone"))
    assert np.linalg.matrix_rank(X) == X.shape[1]
    assert names[1] == "pass" and not any(name == "city Harbour" for name in names)
