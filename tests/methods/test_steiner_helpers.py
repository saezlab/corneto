import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from corneto.backend import CvxpyBackend
from corneto.graph import EdgeType, Graph
from corneto.methods.steiner import solve_steiner_tree


@pytest.fixture(params=["corneto", "steinerpy"])
def engine_options(request):
    if request.param == "steinerpy":
        pytest.importorskip("steinerpy")
        return {"engine": "steinerpy", "solver": "highs"}
    return {"engine": "corneto", "solver": "SCIPY", "backend": CvxpyBackend()}


def _graph(edge_type):
    graph = Graph()
    edges = [("A", "B"), ("A", "C"), ("C", "B"), ("B", "D"), ("A", "D")]
    for index, (source, target) in enumerate(edges):
        if edge_type == EdgeType.UNDIRECTED and index == 2:
            source, target = target, source
        graph.add_edge(source, target, type=edge_type, weight=100 if index == 4 else 1)
    if edge_type == EdgeType.DIRECTED:
        graph.add_edge("D", "A", type=edge_type)
    return graph


@pytest.mark.parametrize("edge_type", [EdgeType.UNDIRECTED, EdgeType.DIRECTED])
@pytest.mark.parametrize("cheap_cost", [0, 1])
def test_steiner_helper_preserves_costs_direction_and_original_indices(engine_options, edge_type, cheap_cost):
    graph = _graph(edge_type)
    original = graph.to_dict()
    costs = {0: 7, 1: cheap_cost, 2: cheap_cost, 3: cheap_cost, 4: 10}
    if edge_type == EdgeType.DIRECTED:
        costs[5] = 0.01  # This cheap reverse arc cannot connect A to D.

    indices, result = solve_steiner_tree(
        graph, terminals=["B", "D"], root_vertex="A", edge_costs=costs, **engine_options
    )

    assert isinstance(indices, np.ndarray)
    np.testing.assert_array_equal(indices, [1, 2, 3])
    assert sum(costs[index] for index in indices) == 3 * cheap_cost
    assert {"A", "B", "D"} <= set(graph.edge_subgraph(indices).bfs(["A"]))
    assert result is not None
    objective = result.objectives[0].value if engine_options["engine"] == "corneto" else result.objective
    assert float(np.asarray(objective).item()) == pytest.approx(3 * cheap_cost)
    assert graph.to_dict() == original


def test_steiner_helper_defaults_to_unit_costs_and_ignores_weight_attributes(engine_options):
    graph = _graph(EdgeType.UNDIRECTED)
    indices, _ = solve_steiner_tree(graph, terminals=["A", "D"], **engine_options)
    np.testing.assert_array_equal(indices, [4])


def test_steiner_helper_returns_a_tree_when_zero_cost_edges_form_a_cycle(engine_options):
    graph = Graph()
    for source, target in [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]:
        graph.add_edge(source, target, type=EdgeType.UNDIRECTED)
    terminals = ["A", "B", "C", "D"]

    indices, _ = solve_steiner_tree(graph, terminals=terminals, edge_costs=dict.fromkeys(range(4), 0), **engine_options)

    assert len(indices) == len(terminals) - 1
    assert set(graph.edge_subgraph(indices).bfs(["A"])) == set(terminals)


@pytest.mark.parametrize("edge_type", [EdgeType.UNDIRECTED, EdgeType.DIRECTED])
def test_corneto_steiner_model_forbids_two_parents(edge_type):
    graph = Graph()
    first_edge_into_d = ("D", "B") if edge_type == EdgeType.UNDIRECTED else ("B", "D")
    for source, target in [("A", "B"), ("A", "C"), first_edge_into_d, ("C", "D")]:
        graph.add_edge(source, target, type=edge_type)

    indices, result = solve_steiner_tree(
        graph,
        terminals=["B", "C", "D"],
        root_vertex="A",
        edge_costs=dict.fromkeys(range(4), 0),
        solver="SCIPY",
        backend=CvxpyBackend(),
    )

    support = result.expr.with_flow
    np.testing.assert_array_equal(np.flatnonzero(support.value > 0.5), indices)
    assert len(indices) == 3

    # Force both paths into D to test the model independently of solver tie-breaking.
    result += support == np.ones(support.shape)
    assert result.solve(solver="SCIPY").status == "infeasible"


@pytest.mark.parametrize("edge_type", [EdgeType.UNDIRECTED, EdgeType.DIRECTED])
def test_steiner_helper_single_terminal_still_connects_a_distinct_root(engine_options, edge_type):
    graph = _graph(edge_type)
    indices, result = solve_steiner_tree(graph, terminals=["D"], root_vertex="A", **engine_options)
    np.testing.assert_array_equal(indices, [4])
    assert result is not None


def test_steiner_helper_accepts_tuple_vertex_labels(engine_options):
    graph = Graph()
    root, terminal = ("A", 1), ("B", 2)
    graph.add_edge([root], [terminal], type=EdgeType.DIRECTED)

    indices, _ = solve_steiner_tree(graph, terminals=[terminal], root_vertex=root, **engine_options)

    np.testing.assert_array_equal(indices, [0])


@pytest.mark.parametrize("edge_type", [EdgeType.UNDIRECTED, EdgeType.DIRECTED])
@pytest.mark.parametrize("none_on_path", [False, True], ids=["isolate", "intermediate"])
def test_steinerpy_restores_corneto_labels_after_indexed_export(edge_type, none_on_path):
    pytest.importorskip("steinerpy")
    graph = Graph()
    graph.add_vertex(None)
    root, terminal = ("source", 1), ("target", 2)
    intermediate = None if none_on_path else "middle"
    graph.add_edge([root], [intermediate], type=edge_type)
    graph.add_edge([intermediate], [terminal], type=edge_type)
    graph.add_edge([root], [terminal], type=edge_type)

    indices, result = solve_steiner_tree(
        graph, terminals=[terminal], root_vertex=root, edge_costs={2: 8}, engine="steinerpy"
    )

    np.testing.assert_array_equal(indices, [0, 1])
    assert result.objective == pytest.approx(2)
    expected_edges = {(root, intermediate), (intermediate, terminal)}
    assert {frozenset(edge) for edge in result.edges} == {frozenset(edge) for edge in expected_edges}
    assert all(vertex in graph.V for edge in result.selected_edges for vertex in edge)
    if edge_type == EdgeType.DIRECTED:
        assert set(result.edges) == expected_edges
        assert set(result.selected_edges) == set(result.edges)


@pytest.mark.parametrize("engine", ["corneto", "steinerpy"])
def test_steiner_helper_single_vertex_needs_no_solver(engine, monkeypatch):
    monkeypatch.setitem(sys.modules, "steinerpy", None)
    graph = Graph()
    graph.add_vertex("A")
    indices, result = solve_steiner_tree(graph, terminals=["A", "A"], engine=engine)
    assert isinstance(indices, np.ndarray)
    assert indices.size == 0
    assert result is None


@pytest.mark.parametrize("engine", ["corneto", "steinerpy"])
def test_steiner_helper_rejects_disconnected_terminals_before_import(engine, monkeypatch):
    monkeypatch.setitem(sys.modules, "steinerpy", None)
    graph = _graph(EdgeType.UNDIRECTED)
    graph.add_vertex("isolated")
    with pytest.raises(ValueError, match=r"[Uu]nreachable|[Dd]isconnected|[Rr]each"):
        solve_steiner_tree(graph, terminals=["A", "isolated"], engine=engine)


@pytest.mark.parametrize(
    "edges",
    [
        pytest.param([(["A", "C"], "B", EdgeType.DIRECTED)], id="hyperedge"),
        pytest.param([([], "A", EdgeType.DIRECTED)], id="boundary"),
        pytest.param([("A", "A", EdgeType.DIRECTED)], id="self-loop"),
        pytest.param([("A", "B", EdgeType.DIRECTED), ("A", "B", EdgeType.DIRECTED)], id="parallel-directed"),
        pytest.param([("A", "B", EdgeType.UNDIRECTED), ("B", "A", EdgeType.UNDIRECTED)], id="parallel-undirected"),
        pytest.param([("A", "B", EdgeType.DIRECTED), ("B", "C", EdgeType.UNDIRECTED)], id="mixed"),
    ],
)
def test_steiner_helper_rejects_unsupported_graphs_before_import(edges, monkeypatch):
    monkeypatch.setitem(sys.modules, "steinerpy", None)
    graph = Graph()
    for vertex in ["A", "B", "C"]:
        graph.add_vertex(vertex)
    for source, target, edge_type in edges:
        graph.add_edge(source, target, type=edge_type)
    with pytest.raises(ValueError):
        solve_steiner_tree(graph, terminals=["A", "B"], root_vertex="A", engine="steinerpy")


@pytest.mark.parametrize(
    "arguments",
    [
        {"terminals": []},
        {"terminals": "A"},
        {"terminals": {"A": 1, "D": 2}},
        {"terminals": ["missing"]},
        {"root_vertex": "missing"},
        {"edge_costs": {0: -1}},
        {"edge_costs": {0: np.inf}},
        {"edge_costs": {0: np.nan}},
        {"edge_costs": {0: True}},
        {"edge_costs": {-1: 1}},
        {"edge_costs": {5: 1}},
        {"edge_costs": [1, 2, 3, 4, 5]},
    ],
)
def test_steiner_helper_validates_inputs_before_import(arguments, monkeypatch):
    monkeypatch.setitem(sys.modules, "steinerpy", None)
    graph = _graph(EdgeType.UNDIRECTED)
    kwargs = {"terminals": ["A", "D"], "engine": "steinerpy", **arguments}
    with pytest.raises((TypeError, ValueError)):
        solve_steiner_tree(graph, **kwargs)


def test_steiner_helper_directed_graph_requires_explicit_root():
    with pytest.raises(ValueError, match="root"):
        solve_steiner_tree(_graph(EdgeType.DIRECTED), terminals=["A", "D"])


def test_steiner_helper_optional_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "steinerpy", None)
    with pytest.raises(ImportError, match=r"corneto\[steinerpy\]"):
        solve_steiner_tree(_graph(EdgeType.UNDIRECTED), terminals=["A", "D"], engine="steinerpy")


@pytest.mark.parametrize("arguments", [{"engine": "auto"}, {"engine": "steinerpy", "backend": CvxpyBackend()}])
def test_steiner_helper_rejects_invalid_engine_configuration(arguments):
    with pytest.raises((TypeError, ValueError)):
        solve_steiner_tree(_graph(EdgeType.UNDIRECTED), terminals=["A", "D"], **arguments)


def test_steinerpy_helper_forwards_heuristic_option():
    pytest.importorskip("steinerpy")
    graph = _graph(EdgeType.UNDIRECTED)
    indices, result = solve_steiner_tree(
        graph,
        terminals=["A", "D"],
        edge_costs={0: 7, 1: 1, 2: 1, 3: 1, 4: 10},
        engine="steinerpy",
        solver_kwargs={"exact": False},
    )
    np.testing.assert_array_equal(indices, [1, 2, 3])
    assert result.objective == pytest.approx(3)


@pytest.mark.parametrize(
    ("objective", "edges"),
    [(np.inf, [(0, 3)]), (1, [(0, 1)])],
    ids=["no-incumbent", "disconnected-incumbent"],
)
def test_steinerpy_helper_rejects_unusable_solution(monkeypatch, objective, edges):
    pytest.importorskip("networkx")
    problem = Mock()
    problem.get_solution.return_value = SimpleNamespace(objective=objective, edges=edges, selected_edges=edges)
    monkeypatch.setitem(sys.modules, "steinerpy", SimpleNamespace(Problem=Mock(return_value=problem)))
    with pytest.raises(ValueError, match="No solution"):
        solve_steiner_tree(_graph(EdgeType.UNDIRECTED), terminals=["A", "D"], engine="steinerpy")


def test_corneto_helper_rejects_missing_solver_values(monkeypatch):
    problem = Mock()
    problem.expr.with_flow.value = None
    method = Mock()
    method.build.return_value = problem
    monkeypatch.setattr("corneto.methods.steiner.SteinerTreeFlow", Mock(return_value=method))
    with pytest.raises(ValueError, match="No solution"):
        solve_steiner_tree(_graph(EdgeType.UNDIRECTED), terminals=["A", "D"])
