"""Four small graphs, each checked by hand: which pairs are independent given which sets. The point the prose rests on
is the collider line: x and y are independent given nothing, and dependent once the collider is conditioned on."""
import lib  # first, so threads and seeds are fixed before any numeric import
import lib.settings  # noqa: F401  (thread limits for numba and joblib)

from lib import report
from lib.graphs import Graph, d_separated

# the four shapes every later check reduces to; x and y are the pair checked in each
SHAPES = {
    "chain": Graph([("x", "m"), ("m", "y")]),                              # x -> m -> y
    "fork": Graph([("c", "x"), ("c", "y")]),                               # x <- c -> y
    "collider": Graph([("x", "k"), ("y", "k")]),                           # x -> k <- y
    "collider with a descendant": Graph([("x", "k"), ("y", "k"), ("k", "d")]),  # k -> d: d stands for a descendant
}

# the conditioning sets checked for each shape, the empty set first
SETS = {
    "chain": [(), ("m",)],
    "fork": [(), ("c",)],
    "collider": [(), ("k",)],
    "collider with a descendant": [(), ("k",), ("d",)],
}

# the answers a reader can work out by hand; the code must agree, or the example fails
EXPECTED = {
    ("chain", ()): "dependent", ("chain", ("m",)): "independent",
    ("fork", ()): "dependent", ("fork", ("c",)): "independent",
    ("collider", ()): "independent", ("collider", ("k",)): "dependent",
    ("collider with a descendant", ()): "independent",
    ("collider with a descendant", ("k",)): "dependent",
    ("collider with a descendant", ("d",)): "dependent",
}

for shape, graph in SHAPES.items():
    for Z in SETS[shape]:
        answer = "independent" if d_separated(graph, {"x"}, {"y"}, Z) else "dependent"
        assert answer == EXPECTED[(shape, Z)], (shape, Z, answer)
        given = ", ".join(Z) if Z else "nothing"
        report.show(f"{shape}, x and y given {given}", answer)

# the collider's one path, listed and then blocked or opened, so the reader can see why the answer changes
collider = SHAPES["collider"]
for Z in ((), ("k",)):
    state = "blocked" if d_separated(collider, {"x"}, {"y"}, Z) else "open"
    report.show(f"collider, the path from x to y given {', '.join(Z) or 'nothing'}",
                f"{len(collider.simple_paths('x', 'y'))} path, {state}")
