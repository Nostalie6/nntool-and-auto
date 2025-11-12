
from nntool.graph.types import (ConstantInputNode,
                                FusionInputNode, FusionOutputNode, NNEdge)
from nntool.graph.types.base import CanFuseToExpressionMixin
from nntool.utils.graph import Edge, EdgeExistsError, GraphView, Node


def add_edge(edge_set, edge):
    key = (edge.from_node, edge.from_idx)
    con_group = edge_set.get(key)
    if not con_group:
        con_group = set()
        edge_set[key] = con_group
    con_group.add(edge)


def external_edges(G, sub_g):
    """ return the external nodes (in and out) of sub_g in G """
    nodes = sub_g.nodes()
    in_edges = {}
    out_edges = {}
    for node in nodes:
        for in_edge in G.in_edges(node.name):
            if in_edge.from_node not in nodes:
                add_edge(in_edges, in_edge)
        for out_edge in G.out_edges(node.name):
            if out_edge.to_node not in nodes:
                add_edge(out_edges, out_edge)
    return in_edges, out_edges


def walk_nodes(G, node, candidates, visited_nodes=None):
    """ find directly or indirectly connected nodes in candidates from node """
    if visited_nodes is None:
        visited_nodes = set()
    visited_nodes.add(node)
    # find nodes that we have not visited and are in the candidate set (don't use sets so the order does not change)
    connected_nodes = [cnode for cnode in G.connected_nodes(node.name) if cnode not in visited_nodes and cnode in candidates]
    results = [node]
    for next_node in connected_nodes:
        results.extend(walk_nodes(G, next_node, candidates,
                                  visited_nodes=visited_nodes))
    return results


def construct_subgraph(G, nodes):
    """ construct a subgraph from nodes """
    sub_g = GraphView()
    nodes = list(nodes)
    while nodes:
        node = nodes.pop(0)
        if node not in sub_g.nodes():
            sub_g.add_node(node)
        for edge in G.out_edges(node.name):
            if edge.to_node in nodes:
                try:
                    sub_g.add_edge(edge.clone())
                except EdgeExistsError: # @IgnoreException
                    continue
        for edge in G.in_edges(node.name):
            if edge.from_node in nodes:
                try:
                    sub_g.add_edge(edge.clone())
                except EdgeExistsError: # @IgnoreException
                    continue
    return sub_g


def find_node_down_via(G, edges, targets, visited_edges=None):
    """ find target nodes in targets connected from edges """
    if visited_edges is None:
        visited_edges = set()
    for edge in edges:
        if edge in visited_edges:
            continue
        visited_edges.add(edge)
        if edge.to_node in targets:
            return edge.to_node
        out_edges = G.out_edges(edge.to_node.name)
        if not out_edges:
            continue
        node = find_node_down_via(
            G, out_edges, targets, visited_edges=visited_edges)
        if node:
            return node
    return None


def validate_node(G, sub_g, node):
    """ find any node in sub_g connected to node via an edge that is not in sub_g but is in G """
    excluded_edges = set(G.out_edges(node.name)) - \
        set(sub_g.out_edges(node.name))
    if not excluded_edges:
        return None
    return find_node_down_via(G, excluded_edges, sub_g.nodes())


def split_down_from(cur_g, node, res_g=None, del_nodes=None):
    """ split cur_g into 2 graphs. Everything from node down and the rest """
    if res_g is None:
        res_g = GraphView()
        del_nodes = []
        split_down_from(cur_g, node, res_g=res_g, del_nodes=del_nodes)
        for node in del_nodes:
            if node.name in cur_g:
                cur_g.remove(node)
        return res_g
    del_nodes.append(node)
    if node not in res_g.nodes():
        res_g.add_node(node)
    for edge in cur_g.out_edges(node.name):
        res_g.add_edge(edge.clone())
        split_down_from(cur_g, edge.to_node, res_g=res_g, del_nodes=del_nodes)


def validate_subgraph(G, sub_g):
    """ find edges that connect nodes in sub_g via nodes that are not in sub_g and
    split the graph on the nodes found """
    validate_nodes = []
    validated_graphs = []
    unvalidated_graphs = [sub_g]
    while unvalidated_graphs:
        cur_g = unvalidated_graphs.pop(0)
        for node in cur_g.nodes():
            connected_node = validate_node(G, cur_g, node)
            if connected_node:
                new_g = split_down_from(cur_g, connected_node)
                unvalidated_graphs.append(cur_g)
                unvalidated_graphs.append(new_g)
                break
            else:
                validate_nodes.append(node)
        else:
            validated_graphs.append(cur_g)
    return validated_graphs


def walk_down(subgraph, node):
    """ return all the nodes below node including node """
    res = [node]
    for edge in subgraph.out_edges(node.name):
        res.extend(walk_down(subgraph, edge.to_node))
    return res


def split_excluding(subgraph, node):
    """ splits a subgraph into 2 graphs at node excluding node """
    res = []
    nodes_to_include = set([node for edge in subgraph.out_edges(
        node.name) for node in walk_down(subgraph, edge.to_node)])
    subgraph.remove(node)
    while nodes_to_include:
        node = nodes_to_include.pop()
        subgroup = set(walk_nodes(subgraph, node, nodes_to_include))
        nodes_to_include -= subgroup
        res.append(construct_subgraph(subgraph, subgroup))
        for node in subgroup:
            subgraph.remove(node)
    if subgraph.nodes():
        res.append(subgraph)
    return res


def check_all_nodes_happy(G, subgraph, happy_function):
    """ check that all nodes want to stay in suggraph. If one doesn't split the subgraph excluding it """
    for node in subgraph.nodes():
        split_node = happy_function(subgraph, node)
        if split_node:
            return split_excluding(subgraph, split_node)
    return [subgraph]


def add_constants(G, sub_g):
    """ adds scalar constants to the subgraphs. If a constant is used in more than one place then
    it is duplicated """
    for node in sub_g.nodes():
        for edge in G.in_edges(node.name):
            if not isinstance(edge.from_node, ConstantInputNode) or edge.from_node.out_dims[0].size() > 1:
                continue
            const_node = edge.from_node
            out_edges = G.out_edges(const_node.name)
            # if constant is connected to more than one node then duplicate it
            if len(out_edges) > 1:
                new_const = ConstantInputNode(
                    G.unique_name(f'{const_node}_dup'),
                    value=const_node.value.copy(),
                    dims=const_node.dims.clone())
                G.remove_edge(edge)
                G.add_edge(NNEdge(from_node=new_const,
                                  to_node=edge.to_node, to_idx=edge.to_idx))
                sub_g.add_edge(NNEdge(from_node=new_const,
                                      to_node=edge.to_node, to_idx=edge.to_idx))
            else:
                sub_g.add_edge(NNEdge(from_node=const_node,
                                      to_node=edge.to_node, to_idx=edge.to_idx))


def deterministic_order(graph_list):
    """ sorts the graph list by the sorted nodes in each graph """
    graph_list = list(graph_list)
    graph_list = sorted([(graph, "".join(sorted([node.name for node in graph.nodes()])))
                         for graph in graph_list], key=lambda x: x[1])
    return [graph_tuple[0] for graph_tuple in graph_list]


def find_connected_groups(G, classes, happy_function=None, merge_constants=False, attach_inouts=False):
    """ first find all the subgraphs of connected nodes in candidates
        then split subgraphs where a node depends on a set of nodes not in the subgraph
        whose input is the result of a node in the graph
        finally verify that all the nodes want to stay in each subgraph
    """
    candidates = list(G.nodes(node_classes=classes, sort=True))
    subgraphs = []
    seen = []
    while candidates:
        node = candidates.pop(0)
        if node in seen:
            continue
        subgroup = walk_nodes(G, node, candidates)
        seen.extend(subgroup)
        subgraph = construct_subgraph(G, subgroup)
        valid_subgraphs = validate_subgraph(G, subgraph)
        while valid_subgraphs:
            subgraph = valid_subgraphs.pop(0)
            if happy_function:
                final_subgraphs = check_all_nodes_happy(G, subgraph, happy_function)
            else:
                final_subgraphs = [subgraph]
            if not final_subgraphs:
                continue
            if len(final_subgraphs) > 1:
                valid_subgraphs.extend(final_subgraphs)
                continue
            if merge_constants:
                add_constants(G, final_subgraphs[0])
            subgraphs.append(final_subgraphs[0])

    if attach_inouts:
        for subgraph in subgraphs:
            mapping = {}
            for inp_node in subgraph.inputs():
                for edge in G.in_edges(inp_node):
                    mapping.setdefault((edge.from_node, edge.from_idx), []).append(edge)
            node_no = 1
            for edge_set in mapping.values():
                inp_node = FusionInputNode(
                    f'input_{node_no}',
                    dims=edge_set[0].to_node.in_dims[edge_set[0].to_idx]
                )
                node_no+=1
                for edge in edge_set:
                    subgraph.add_edge(
                        Edge(
                            from_node=inp_node,
                            to_node=edge.to_node,
                            to_idx=edge.to_idx))
            node_no = 1
            for out_node in subgraph.outputs():
                for edge_set in G.indexed_out_edges(out_node):
                    out_node = FusionOutputNode(f'output_{node_no}')
                    subgraph.add_edge(
                        Edge(
                            from_node=edge_set[0].from_node,
                            from_idx=edge_set[0].from_idx,
                            to_node=out_node))
                    node_no+=1

    # graphs must always be returned in the same order
    return deterministic_order(subgraphs)

def find_connected_groups_inc_mayinc(G, classes, may_classes, merge_constants=False):
    def happy_function(subgraph, node):
        if any(isinstance(n, classes) for n in subgraph.nodes()):
            return None
        return node

    all_classes = []
    for class_set in [classes, may_classes]:
        if isinstance(class_set, Node):
            all_classes.append(class_set)
        else:
            all_classes.extend(class_set)
    all_classes = tuple(all_classes)
    return find_connected_groups(
        G, all_classes,
        happy_function=happy_function,
        attach_inouts=True,
        merge_constants=merge_constants)


def find_connected_groups_expressions(G):
    def happy_function(subgraph, node):
        nid = node.name
        qrec = G.quantization[nid] if G.quantization and nid in G.quantization else None
        if not node.should_fuse(subgraph.nodes(), qrec=qrec):
            return node
        return None

    return find_connected_groups(
        G, CanFuseToExpressionMixin,
        happy_function=happy_function,
        merge_constants=True)
