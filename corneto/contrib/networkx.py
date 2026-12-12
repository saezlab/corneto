"""Convert graphs between CORNETO and the optional NetworkX library."""

from collections.abc import Mapping
from functools import wraps
from typing import Callable, Optional, Union

from corneto._types import NxDiGraph, NxGraph
from corneto.graph import Attr, BaseGraph, EdgeType, Graph
from corneto.utils import import_optional_module


def corneto_graph_to_networkx(
    G: BaseGraph,
    skip_unsupported_edges: bool = False,
    graph_class: Optional[Callable] = None,
    copy_attributes: bool = True,
):
    """Convert a CORNETO graph to a NetworkX graph.

    By default the output matches the edge direction and uses a multigraph
    when edges share endpoints. Multigraph keys are original CORNETO edge
    indices. An explicit ``graph_class`` projects edges onto that class's
    direction, using stored endpoint order for a directed output. A simple
    output rejects parallel edges.

    Hyperedges and boundary edges are rejected unless
    ``skip_unsupported_edges`` is true, in which case they are omitted whole.
    Vertex labels must be valid NetworkX nodes. With ``copy_attributes``,
    graph, vertex and edge attribute dictionaries are shallow-copied.
    """
    return _export_networkx(G, skip_unsupported_edges, graph_class, copy_attributes)


def _export_networkx(
    graph: BaseGraph,
    skip_unsupported_edges: bool = False,
    graph_class: Optional[Callable] = None,
    copy_attributes: bool = True,
    *,
    vertex_ids: Optional[Mapping] = None,
    edge_weights: Optional[Mapping[int, float]] = None,
):
    """Export a snapshot, optionally using solver vertex IDs and edge weights."""
    nx = import_optional_module("networkx")
    edges = []
    edge_types = set()
    for index, (source, target) in graph.edges():
        if len(source) != 1 or len(target) != 1:
            if skip_unsupported_edges:
                continue
            raise ValueError(f"Edge {index} has {len(source)} source and {len(target)} target vertices.")
        edges.append((index, next(iter(source)), next(iter(target))))
        if graph_class is None:
            edge_types.add(graph.get_attr_edge(index).get_attr(Attr.EDGE_TYPE))

    if graph_class is not None:
        Gx = graph_class()
    else:
        if len(edge_types) > 1:
            raise ValueError("Mixed edge directions require an explicit NetworkX graph_class projection.")
        edge_type = next(iter(edge_types), graph._default_edge_type)
        Gx = nx.DiGraph() if edge_type == EdgeType.DIRECTED else nx.Graph()

    directed = Gx.is_directed()
    endpoints = {(source, target) if directed else frozenset((source, target)) for _, source, target in edges}
    if len(endpoints) != len(edges) and not Gx.is_multigraph():
        if graph_class is not None:
            raise ValueError("The requested NetworkX graph class would merge parallel edges. Use a multigraph.")
        Gx = nx.MultiDiGraph() if directed else nx.MultiGraph()

    if copy_attributes:
        Gx.graph.update(graph.get_graph_attributes())
    for vertex in graph.V:
        node = vertex if vertex_ids is None else vertex_ids[vertex]
        if node is None:
            raise ValueError("NetworkX does not support None as a node label.")
        Gx.add_node(node)
        if copy_attributes:
            Gx.nodes[node].update(graph.get_attr_vertex(vertex))

    multigraph = Gx.is_multigraph()
    for index, source, target in edges:
        if vertex_ids is not None:
            source, target = vertex_ids[source], vertex_ids[target]
        if multigraph:
            Gx.add_edge(source, target, key=index)
            edge_key = (source, target, index)
        else:
            Gx.add_edge(source, target)
            edge_key = (source, target)
        attributes = Gx.edges[edge_key]
        if copy_attributes:
            attributes.update(graph.get_attr_edge(index))
        if edge_weights is not None:
            attributes["weight"] = edge_weights.get(index, 1.0)
    return Gx


def networkx_to_corneto_graph(G: Union[NxGraph, NxDiGraph]):
    """Convert a NetworkX graph, shallow-copying its attribute dictionaries."""
    directed = G.is_directed()
    edge_type = EdgeType.DIRECTED if directed else EdgeType.UNDIRECTED
    Gc = Graph(default_edge_type=edge_type)
    Gc.get_graph_attributes().update(G.graph)
    for vertex, attributes in G.nodes(data=True):
        Gc.add_vertex(vertex)
        Gc.get_attr_vertex(vertex).update(attributes)
    for source, target, attributes in G.edges(data=True):
        source_attributes = attributes.get(Attr.SOURCE_ATTR)
        target_attributes = attributes.get(Attr.TARGET_ATTR)
        if (
            not directed
            and isinstance(source_attributes, Mapping)
            and isinstance(target_attributes, Mapping)
            and target in source_attributes
            and source in target_attributes
        ):
            # NetworkX can iterate an undirected edge in reverse vertex order.
            source, target = target, source
        index = Gc.add_edge([source], [target], type=edge_type)
        edge_attributes = Gc.get_attr_edge(index)
        edge_attributes.update(attributes)
        edge_attributes.set_attr(Attr.EDGE_TYPE, edge_type)
    return Gc


class NetworkXWrapper:
    """Call NetworkX functions on converted snapshots of CORNETO graphs."""

    def __init__(self):
        self.networkx = None

    def __getattr__(self, name):
        """Load a NetworkX attribute and adapt direct graph arguments for callables."""
        if self.networkx is None:
            self.networkx = import_optional_module("networkx")
        original_attr = getattr(self.networkx, name)
        if callable(original_attr):

            @wraps(original_attr)
            def wrapped(*args, **kwargs):
                new_args = [(corneto_graph_to_networkx(arg) if isinstance(arg, BaseGraph) else arg) for arg in args]
                new_kwargs = {
                    key: corneto_graph_to_networkx(value) if isinstance(value, BaseGraph) else value
                    for key, value in kwargs.items()
                }
                return original_attr(*new_args, **new_kwargs)

            return wrapped
        return original_attr


networkx = NetworkXWrapper()
