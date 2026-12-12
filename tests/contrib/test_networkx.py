import pytest

from corneto.contrib.networkx import corneto_graph_to_networkx, networkx, networkx_to_corneto_graph
from corneto.graph import Attr, EdgeType, Graph

nx = pytest.importorskip("networkx")


def test_export_preserves_graph_nodes_and_attributes():
    graph = Graph(name="original")
    vertex = ("a", 1)
    graph.add_vertex(vertex, color="blue")
    graph.add_vertex("isolate", visible=True)
    index = graph.add_edge([vertex], ["b"])
    graph.get_attr_edge(index).update({"u_of_edge": "metadata", 1: "numeric attribute key"})

    converted = corneto_graph_to_networkx(graph)

    assert type(converted) is nx.DiGraph
    assert list(converted) == [vertex, "isolate", "b"]
    assert converted.graph == {"name": "original"}
    assert converted.nodes[vertex] == {"color": "blue"}
    assert converted.nodes["isolate"] == {"visible": True}
    assert converted.edges[vertex, "b"]["u_of_edge"] == "metadata"
    assert converted.edges[vertex, "b"][1] == "numeric attribute key"
    converted.edges[vertex, "b"]["u_of_edge"] = "changed"
    assert graph.get_attr_edge(index)["u_of_edge"] == "metadata"

    without_attributes = corneto_graph_to_networkx(graph, copy_attributes=False)
    assert list(without_attributes) == list(converted)
    assert not without_attributes.graph
    assert not without_attributes.nodes[vertex]
    assert not without_attributes.edges[vertex, "b"]


@pytest.mark.parametrize("edge_type", [EdgeType.DIRECTED, EdgeType.UNDIRECTED])
def test_export_preserves_parallel_edges_with_original_indices(edge_type):
    graph = Graph()
    graph.add_edge("b", "c", type=edge_type)
    first = graph.add_edge("a", "b", type=edge_type, weight=2, key="metadata")
    second = graph.add_edge("a", "b", type=edge_type, weight=9, key="metadata")

    converted = corneto_graph_to_networkx(graph)

    expected_class = nx.MultiDiGraph if edge_type == EdgeType.DIRECTED else nx.MultiGraph
    assert type(converted) is expected_class
    assert list(converted["a"]["b"]) == [first, second]
    assert converted["a"]["b"][first]["weight"] == 2
    assert converted["a"]["b"][second]["weight"] == 9
    assert converted["a"]["b"][second]["key"] == "metadata"
    simple_class = nx.DiGraph if edge_type == EdgeType.DIRECTED else nx.Graph
    with pytest.raises(ValueError, match="merge parallel edges"):
        corneto_graph_to_networkx(graph, graph_class=simple_class)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (["a"], ["b", "c"]),
        (["a", "b"], ["c"]),
        ([], ["a"]),
        (["a"], []),
    ],
)
def test_export_rejects_or_skips_whole_unsupported_edges(source, target):
    graph = Graph()
    graph.add_edge(source, target, type=EdgeType.UNDIRECTED)
    graph.add_edge("x", "y")

    with pytest.raises(ValueError, match="Edge 0"):
        corneto_graph_to_networkx(graph)

    converted = corneto_graph_to_networkx(graph, skip_unsupported_edges=True)
    assert set(converted) == set(graph.V)
    assert list(converted.edges) == [("x", "y")]
    assert converted.is_directed()


def test_export_requires_explicit_direction_projection_for_mixed_edges():
    graph = Graph()
    graph.add_edge("a", "b")
    graph.add_edge("b", "c", type=EdgeType.UNDIRECTED)
    with pytest.raises(ValueError, match="Mixed edge directions"):
        corneto_graph_to_networkx(graph)

    projected = corneto_graph_to_networkx(graph, graph_class=nx.Graph)
    assert nx.shortest_path(projected, "c", "a") == ["c", "b", "a"]

    graph.add_edge("b", "a")
    with pytest.raises(ValueError, match="merge parallel edges"):
        corneto_graph_to_networkx(graph, graph_class=nx.Graph)


def test_export_rejects_none_in_label_preserving_mode():
    graph = Graph()
    graph.add_edge(["a"], [None])
    with pytest.raises(ValueError, match="None as a node label"):
        corneto_graph_to_networkx(graph)


@pytest.mark.parametrize("importer", [networkx_to_corneto_graph, Graph.from_networkx])
@pytest.mark.parametrize("graph_class", [nx.MultiGraph, nx.MultiDiGraph])
def test_import_preserves_multiedges_and_tuple_nodes_without_mutating_source(importer, graph_class):
    source, target = ("a", 1), ("b", 2)
    graph = graph_class(name="original")
    graph.add_node("isolate", visible=True)
    graph.add_node(source, v="metadata")
    graph.add_edge(source, target, key="weighted", weight=2)
    graph.add_edge(source, target, key=7, weight=9)
    graph.add_edge(target, target, key=0, weight=1)
    graph.edges[source, target, 7].update({"source": "metadata", 1: "numeric attribute key"})
    before = [(u, v, k, dict(attributes)) for u, v, k, attributes in graph.edges(data=True, keys=True)]

    converted = importer(graph)

    assert converted.V == tuple(graph)
    assert converted.num_edges == 3
    assert converted.get_graph_attributes() == {"name": "original"}
    assert converted.get_attr_vertex("isolate") == {"visible": True}
    assert converted.get_attr_vertex(source) == {"v": "metadata"}
    assert converted.get_edge(0) == ({source}, {target})
    assert converted.get_edge(1) == ({source}, {target})
    assert converted.get_edge(2) == ({target}, {target})
    assert [converted.get_attr_edge(i)["weight"] for i in range(3)] == [2, 9, 1]
    assert converted.get_attr_edge(1)["source"] == "metadata"
    assert converted.get_attr_edge(1)[1] == "numeric attribute key"
    edge_type = EdgeType.DIRECTED if graph.is_directed() else EdgeType.UNDIRECTED
    assert all(attributes.has_attr(Attr.EDGE_TYPE, edge_type) for attributes in converted.get_attr_edges())
    converted.get_attr_edge(1)["weight"] = 3
    assert list(graph.edges(data=True, keys=True)) == before


def test_undirected_round_trip_preserves_endpoint_attributes():
    graph = Graph()
    graph.add_vertex("b")
    graph.add_edge({"a": 2}, {"b": 3}, type=EdgeType.UNDIRECTED)
    exported = corneto_graph_to_networkx(graph)
    assert list(exported.edges) == [("b", "a")]

    converted = networkx_to_corneto_graph(exported)

    assert converted.to_dict() == graph.to_dict()


def test_failed_import_leaves_source_edge_data_untouched(monkeypatch):
    graph = nx.DiGraph()
    graph.add_edge("a", "b", weight=2)

    def fail_add_edge(self, *args, **kwargs):
        raise RuntimeError("could not add edge")

    monkeypatch.setattr(Graph, "add_edge", fail_add_edge)
    with pytest.raises(RuntimeError, match="could not add edge"):
        networkx_to_corneto_graph(graph)

    assert graph.edges["a", "b"] == {"weight": 2}


def test_wrapper_converts_positional_and_keyword_arguments_on_a_snapshot():
    graph = Graph()
    graph.add_edge("a", "b")
    graph.add_vertex("isolate")

    assert networkx.shortest_path(graph, source="a", target="b") == ["a", "b"]
    assert networkx.shortest_path(G=graph, source="isolate", target="isolate") == ["isolate"]
    networkx.set_node_attributes(G=graph, values={"a": "red"}, name="color")
    assert "color" not in graph.get_attr_vertex("a")
