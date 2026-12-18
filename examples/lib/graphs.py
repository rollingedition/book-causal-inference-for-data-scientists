"""Causal graphs for chapter 2: edges, paths, d-separation and the backdoor criterion, written by hand for small graphs.

A graph is a set of directed edges over named nodes; a node may be latent (unlogged). Every check here follows the
definition in the text: d-separation (Pearl 2009, Definition 1) by listing the paths between two nodes, and the
backdoor criterion (Pearl 1995, Definition 3) on the same paths. `tests/test_graphs.py` checks both against DoWhy's
own graph utilities at the pin. `adjustment_design` builds the regression design for a set of covariates; it reuses
chapter 1's `pass_design` for the three columns that module already builds, and adds the rest here.
"""
from itertools import combinations

import numpy as np
import statsmodels.api as sm

from lib.estimates import pass_design
from lib.figures import ACCENT, INK, MUTED, RULE, new_figure, save
from lib.plans import load_plan


class Graph:
    """Directed edges over named nodes, some latent. Nodes and edges are kept sorted, so every listing is stable."""

    def __init__(self, edges, latent=()):
        self.edges = tuple(sorted({(a, b) for a, b in edges}))
        self.latent = frozenset(latent)
        self.nodes = tuple(sorted({n for e in self.edges for n in e} | self.latent))
        self._parents = {n: frozenset(a for a, b in self.edges if b == n) for n in self.nodes}
        self._children = {n: frozenset(b for a, b in self.edges if a == n) for n in self.nodes}

    def parents(self, node):
        """The nodes with an arrow into `node`."""
        return self._parents[node]

    def children(self, node):
        """The nodes `node` has an arrow into."""
        return self._children[node]

    def neighbours(self, node):
        """Adjacent nodes, whichever way the arrow points."""
        return self._parents[node] | self._children[node]

    def adjacent(self, a, b):
        return b in self.neighbours(a)

    def observed(self):
        """The nodes that are logged (not latent), sorted."""
        return tuple(n for n in self.nodes if n not in self.latent)

    def ancestors(self, nodes):
        """The given nodes and all their ancestors: a collider is open exactly when it is in this set."""
        seen, stack = set(nodes), list(nodes)
        while stack:
            for parent in self._parents[stack.pop()]:
                if parent not in seen:
                    seen.add(parent)
                    stack.append(parent)
        return frozenset(seen)

    def descendants(self, node):
        """Every node reached from `node` along arrows, not counting `node` itself."""
        seen, stack = set(), [node]
        while stack:
            for child in self._children[stack.pop()]:
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        return frozenset(seen)

    def simple_paths(self, a, b):
        """Every path from `a` to `b` that visits each node once, ignoring the arrows' directions."""
        found = []

        def walk(path):
            if path[-1] == b:
                found.append(tuple(path))
                return
            for node in sorted(self.neighbours(path[-1])):
                if node not in path:
                    path.append(node)
                    walk(path)
                    path.pop()

        walk([a])
        return found

    def gml(self):
        """The graph in GML, the form DoWhy reads without pyparsing warnings (DOT raises them at the pin)."""
        index = {node: i for i, node in enumerate(self.nodes)}
        lines = ["graph [", "  directed 1"]
        lines += [f'  node [ id {index[n]} label "{n}" ]' for n in self.nodes]
        lines += [f"  edge [ source {index[a]} target {index[b]} ]" for a, b in self.edges]
        return "\n".join(lines + ["]"]) + "\n"


def plan_graph(name):
    """The graph a scenario's plan.toml draws: its `assumed_graph` lines ("a -> b") and its `latent` nodes."""
    plan = load_plan(name)
    edges = []
    for line in plan["assumed_graph"]:
        left, right = (part.strip() for part in line.split("->"))
        edges.append((left, right))
    return Graph(edges, latent=plan["latent"])


def blocks(graph, path, Z):
    """True if the set Z blocks the path (Pearl 2009, Definition 1). A non-collider on the path blocks it when it is
    in Z. A collider blocks it unless it is in Z or has a descendant in Z, which is the same as being an ancestor of
    something in Z."""
    open_colliders = graph.ancestors(Z)
    for prev, node, nxt in zip(path, path[1:], path[2:]):
        collider = node in graph.children(prev) and node in graph.children(nxt)
        if collider:
            if node not in open_colliders:
                return True
        elif node in Z:
            return True
    return False


def d_separated(graph, X, Y, Z):
    """True if Z d-separates the sets X and Y: every path from an x to a y is blocked by Z."""
    X, Y, Z = set(X), set(Y), frozenset(Z)
    assert not (X | Y) & Z, "the conditioning set must not contain the nodes it separates"
    for x in sorted(X):
        for y in sorted(Y):
            for path in graph.simple_paths(x, y):
                if not blocks(graph, path, Z):
                    return False
    return True


def is_backdoor_set(graph, x, y, Z):
    """True if Z satisfies the backdoor criterion for (x, y) (Pearl 1995, Definition 3): no node of Z is a descendant
    of x, and Z blocks every path from x to y that starts with an arrow into x. Z must hold logged nodes only."""
    Z = frozenset(Z)
    assert Z <= set(graph.observed()), "an adjustment set holds logged nodes only"
    if x in Z or y in Z or Z & graph.descendants(x):
        return False
    for path in graph.simple_paths(x, y):
        if path[1] in graph.parents(x) and not blocks(graph, path, Z):
            return False
    return True


def minimal_backdoor_sets(graph, x, y, candidates):
    """Every minimal backdoor set for (x, y) drawn from `candidates`, smallest first, each a sorted tuple. A set is
    minimal when no proper subset of it is also a backdoor set; a superset of a valid set is never listed."""
    found = []
    for size in range(len(candidates) + 1):
        for Z in combinations(sorted(candidates), size):
            Zs = frozenset(Z)
            if any(f <= Zs for f in found):
                continue
            if is_backdoor_set(graph, x, y, Zs):
                found.append(Zs)
    return [tuple(sorted(f)) for f in found]


def implied_independences(graph, nodes, max_cond=2):
    """The independences the graph implies among `nodes` (logged nodes), each with its smallest separating set of at
    most `max_cond` nodes from `nodes`: a list of (a, b, Z) sorted by pair. A pair no set of that size separates is not
    listed; the book tests only the independences it can name this way."""
    listed = []
    for a, b in combinations(sorted(nodes), 2):
        if graph.adjacent(a, b):
            continue
        others = [n for n in sorted(nodes) if n not in (a, b)]
        for size in range(max_cond + 1):
            sep = next((Z for Z in combinations(others, size) if d_separated(graph, {a}, {b}, Z)), None)
            if sep is not None:
                listed.append((a, b, tuple(sep)))
                break
    return listed


def adjustment_design(logs, adjustment):
    """The regression design for the pass on a set of covariates: an intercept, the pass, then each covariate's
    columns in sorted name order. Pre-period orders, platform and city use chapter 1's `pass_design` columns;
    new, office and log_basket are one column each; zone is one column per zone, the first zone being the base.
    Each zone lies in one city, so with zone in the set the city columns are already spanned by the zone columns and
    are left out (they would make the design singular). Returns (X, names)."""
    adjustment = sorted(adjustment)
    chapter1 = tuple(v for v in adjustment if v in ("pre_orders", "platform") or (v == "city" and "zone" not in adjustment))
    X, names = pass_design(logs, chapter1)
    columns = [X[:, i] for i in range(X.shape[1])]
    for variable in adjustment:
        if variable in chapter1 or variable == "city":   # city is spanned by the zone columns when zone is in the set
            continue
        if variable in ("new", "office", "log_basket"):
            columns.append(logs[variable].astype(float))
            names.append(variable)
        elif variable == "zone":
            for zone in np.unique(logs["zone"])[1:]:
                columns.append((logs["zone"] == zone).astype(float))
                names.append(f"zone {zone}")
        else:
            raise KeyError(f"no columns for adjustment variable {variable!r}")
    return np.column_stack(columns), names


def implied_p_value(logs, a, b, Z, categorical):
    """The p-value for a independent of b given Z, from a linear regression of a on b and Z (with an intercept) and a
    Wald test that b's columns are zero. Classic standard errors: HC1 is singular for office, a rare 0/1 node whose
    zone shares run from 0 to 1.4%, and the Wald test on the zone columns needs a full-rank covariance. `categorical`
    names the nodes given as dummies (the first level is the base); a categorical a is swapped with a numeric b."""
    def columns(v):
        if v in categorical:
            return [(logs[v] == level).astype(float) for level in np.unique(logs[v])[1:]]
        return [logs[v].astype(float)]

    if a in categorical:
        a, b = b, a
    columns_b = columns(b)
    X = np.column_stack([np.ones(len(logs[a]))] + columns_b + [c for z in sorted(Z) for c in columns(z)])
    fit = sm.OLS(logs[a].astype(float), X).fit()
    k = len(columns_b)
    R = np.zeros((k, X.shape[1]))
    R[:, 1:1 + k] = np.eye(k)   # column 0 is the intercept; b's columns come next
    return float(fit.wald_test(R, scalar=True).pvalue)


def implied_tests(logs, graph, nodes, categorical, skip_if=None, max_cond=2):
    """The tests of the independences `graph` implies among `nodes`, each a (a, b, Z, p) with p from `implied_p_value`,
    in order; and how many pairs of two categorical nodes were left out. An independence that `skip_if` also implies
    is not tested: a rejection would test nothing new."""
    tests, left_out = [], 0
    for a, b, Z in implied_independences(graph, nodes, max_cond=max_cond):
        if skip_if is not None and d_separated(skip_if, {a}, {b}, Z):
            continue
        if a in categorical and b in categorical:
            left_out += 1
            continue
        tests.append((a, b, Z, implied_p_value(logs, a, b, Z, categorical)))
    return tests, left_out


def holm_rejections(pvalues, alpha=0.05):
    """Holm's step-down rule over one block of tests: the k-th smallest p-value (k from 1) must be at most
    alpha / (m - k + 1), and rejection stops at the first that fails. Returns how many of the smallest are rejected."""
    m = len(pvalues)
    rejected = 0
    for k, p in enumerate(sorted(pvalues), start=1):
        if p > alpha / (m - k + 1):
            break
        rejected += 1
    return rejected


def draw(graph, positions, shaded, name):
    """Draw the graph at the given positions (x, y per node), with the shaded nodes filled and the latent nodes dashed,
    and save it as examples/figures/NAME.svg. Returns nothing; `save` prints the line that names the figure."""
    fig, ax = new_figure(height=3.6)
    for a, b in graph.edges:
        (xa, ya), (xb, yb) = positions[a], positions[b]
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, shrinkA=14, shrinkB=14))
    for node in graph.nodes:
        x, y = positions[node]
        on = node in shaded
        latent = node in graph.latent
        ax.text(x, y, node, ha="center", va="center", fontsize=7, color=MUTED if latent else INK,
                bbox=dict(boxstyle="round,pad=0.3", fc=RULE if on else "none", ec=ACCENT if on else MUTED,
                          lw=0.8, ls="--" if latent else "-"))
    ax.set_xlim(-0.6, 6.4)
    ax.set_ylim(-0.4, 5.1)
    ax.set_axis_off()
    save(fig, name)


def resampled_coefficient(X, y, idx, column=1):
    """The OLS coefficient on `column` for the bootstrap resample `idx` (user positions, with repeats). The resample is
    run as weights: each user's weight is how often the resample draws them, which gives the same coefficient as
    fitting the resampled rows, without copying them. `bootstrap_interval` calls this once per resample."""
    w = np.bincount(idx, minlength=len(y)).astype(float)
    Xw = X.T * w                                  # k by n: each row scaled by the user's weight
    beta = np.linalg.solve(Xw @ X, Xw @ y)
    return beta[column]
