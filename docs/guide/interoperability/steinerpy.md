# SteinerPy

SteinerPy is a dedicated solver for Steiner trees and related network design
problems. Use it from CORNETO when you want to connect a set of required
vertices at minimum total edge cost.
SteinerPy offers specialized graph reductions, exact solving with HiGHS, and a
heuristic mode. Explore its
[project repository](https://github.com/berendmarkhorst/SteinerPy),
[documentation](https://steinerpy.readthedocs.io/en/latest/),
and [benchmarks](https://steinerpy.readthedocs.io/en/latest/guide/benchmarks.html).

Berend Markhorst maintains SteinerPy. The package credits him alongside Joost
Berkhout, Alessandro Zocca, Jeroen Pruyn, and Rob van der Mei.
[SteinerPy package credits](https://pypi.org/project/steinerpy/).

## Install and solve a weighted tree

SteinerPy is an optional dependency. Install the extra and select
`engine="steinerpy"` in {func}`corneto.methods.solve_steiner_tree`. CORNETO
remains the default engine for the helper. SteinerPy uses HiGHS by default.

```bash
pip install 'corneto[steinerpy]'
```

```python
import corneto as cn
from corneto.methods import solve_steiner_tree

graph = cn.Graph()
edge_ab = graph.add_edge("A", "B", type=cn.EdgeType.UNDIRECTED)
edge_bc = graph.add_edge("B", "C", type=cn.EdgeType.UNDIRECTED)
edge_ac = graph.add_edge("A", "C", type=cn.EdgeType.UNDIRECTED)

edge_indices, result = solve_steiner_tree(
    graph,
    terminals=["A", "C"],
    edge_costs={edge_ab: 1, edge_bc: 1, edge_ac: 4},
    engine="steinerpy",
)

tree = graph.edge_subgraph(edge_indices)
print(edge_indices.tolist())  # [0, 1]
print(result.objective)      # 2.0
print(result.gap)            # 0.0
```

The tree connects `A` to `C` through `B`, which is available as an intermediate
vertex. Supply costs by original edge index in `edge_costs`. Costs must be
finite and nonnegative. Every unspecified edge costs 1, regardless of its graph
attributes.

## Solve a directed tree

For directed graphs, pass `root_vertex` and choose terminals that can be reached
from the root by following edge directions.

```python
directed = cn.Graph()
directed.add_edge("A", "B")
directed.add_edge("B", "C")

edge_indices, result = solve_steiner_tree(
    directed,
    terminals=["C"],
    root_vertex="A",
    engine="steinerpy",
)
```

## Read the result and set solver options

The helper returns sorted CORNETO edge indices and a SteinerPy result.
`result.edges` uses the original CORNETO vertex labels. The returned indices
select a tree spanning the required vertices. The native result can include
additional edges, for example when some edges have zero cost.

SteinerPy runs in exact mode by default. To set a solver time limit, pass
`solver_kwargs={"time_limit": 30}`. To run the heuristic, pass
`solver_kwargs={"exact": False}`. Inspect `result.gap` when you need an optimality
certificate. A zero gap certifies optimality. A positive or infinite gap can
occur with a heuristic or time-limited solve. See the [SteinerPy guide to solver
results](https://steinerpy.readthedocs.io/en/latest/guide/solvers.html).

## How CORNETO uses SteinerPy

CORNETO validates costs, terminals, and reachability before solving. Its
NetworkX adapter builds a temporary weighted graph with integer vertex IDs.
SteinerPy solves that graph, and CORNETO maps the solver's edges back to the
original labels and indices. The input CORNETO graph is preserved.

The helper handles ordinary, single-condition trees on simple directed or
undirected graphs. It rejects mixed edge types, hyperedges, boundary edges,
parallel edges, and self-loops. For prize-collecting or multi-condition CORNETO
models, see the [network methods guide](../networks/index.md). For other
SteinerPy models, see its [problem variants](https://steinerpy.readthedocs.io/en/latest/guide/variants.html).

## Citing SteinerPy

If you use SteinerPy in your research, cite the paper that introduced the package.

Markhorst B, Berkhout J, Zocca A, Pruyn J, and van der Mei R (2025).
Future-proof ship pipe routing: Navigating the energy transition.
*Ocean Engineering*, 319, article 120113.
[DOI 10.1016/j.oceaneng.2024.120113](https://doi.org/10.1016/j.oceaneng.2024.120113).

The [SteinerPy citation guide](https://steinerpy.readthedocs.io/en/latest/setup/citing.html)
also provides a BibTeX entry.
