"""Convert graphs between CORNETO and the optional NetworkX library."""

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
    nx = import_optional_module("networkx")
    edges = []
    edge_types = set()
    for index, (source, target) in G.edges():
        if len(source) != 1 or len(target) != 1:
            if skip_unsupported_edges:
                continue
            raise ValueError(f"Edge {index} has {len(source)} source and {len(target)} target vertices.")
        edges.append((index, next(iter(source)), next(iter(target))))
        if graph_class is None:
            edge_types.add(G.get_attr_edge(index).get_attr(Attr.EDGE_TYPE))

    if graph_class is not None:
        Gx = graph_class()
    else:
        if len(edge_types) > 1:
            raise ValueError("Mixed edge directions require an explicit NetworkX graph_class projection.")
        edge_type = next(iter(edge_types), G._default_edge_type)
        Gx = nx.DiGraph() if edge_type == EdgeType.DIRECTED else nx.Graph()

    directed = Gx.is_directed()
    endpoints = {(source, target) if directed else frozenset((source, target)) for _, source, target in edges}
    if len(endpoints) != len(edges) and not Gx.is_multigraph():
        if graph_class is not None:
            raise ValueError("The requested NetworkX graph class would merge parallel edges. Use a multigraph.")
        Gx = nx.MultiDiGraph() if directed else nx.MultiGraph()

    vertices = G.V
    if None in vertices:
        raise ValueError("NetworkX does not support None as a node label.")
    Gx.add_nodes_from(vertices)
    if copy_attributes:
        Gx.graph.update(G.get_graph_attributes())
        for vertex in vertices:
            Gx.nodes[vertex].update(G.get_attr_vertex(vertex))

    multigraph = Gx.is_multigraph()
    for index, source, target in edges:
        if multigraph:
            Gx.add_edge(source, target, key=index)
            edge_key = (source, target, index)
        else:
            Gx.add_edge(source, target)
            edge_key = (source, target)
        if copy_attributes:
            Gx.edges[edge_key].update(G.get_attr_edge(index))
    return Gx


def networkx_to_corneto_graph(G: Union[NxGraph, NxDiGraph]):
    """Convert a NetworkX graph, shallow-copying its attribute dictionaries."""
    edge_type = EdgeType.DIRECTED if G.is_directed() else EdgeType.UNDIRECTED
    Gc = Graph(default_edge_type=edge_type)
    Gc.get_graph_attributes().update(G.graph)
    for vertex, attributes in G.nodes(data=True):
        Gc.add_vertex(vertex)
        Gc.get_attr_vertex(vertex).update(attributes)
    for source, target, attributes in G.edges(data=True):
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
