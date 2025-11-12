# Copyright (C) 2020  GreenWaves Technologies, SAS

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# pylint: disable=wildcard-import,unused-wildcard-import

import logging
from collections import Counter
from itertools import chain
from graphviz import Digraph, nohtml
from nntool.graph.matches.matcher import (Matcher, MatchGroup, description,
                                          match_name, MatchOrderError)
from nntool.utils.subclasses import get_all_subclasses

from .matchers import *

LOG = logging.getLogger(__name__)

ALL_MATCHERS = {}


def select_matchers(group=None):
    return [match_class for match_class in ALL_MATCHERS.values()
            if ('*' in match_class.GROUPS or group in match_class.GROUPS)]


def dfs_matchers(links, visited, elem):
    if elem in visited:
        index = visited.index(elem)
        raise MatchOrderError(
            f"cycle in matchers {'->'.join(visited[index:] + [elem])}")
    visited.append(elem)
    for link in links.get(elem, []):
        dfs_matchers(links, visited, link)
    visited.pop(-1)


def check_cycles(links, starts):
    for elem in starts:
        dfs_matchers(links, [], elem)


def toposort(links, starts, link_counts):
    order = []
    names = starts.copy()
    while names:
        order.extend(names)
        old_names = names
        names = []
        for name in old_names:
            for linked_name in links.get(name, []):
                if linked_name in order:
                    raise NotImplementedError("Internal error in matches")
                link_counts[linked_name] -= 1
                if not link_counts[linked_name]:
                    names.append(linked_name)
    return order

def append_if_not(lst, name):
    if name not in lst:
        lst.append(name)

def create_links(matches_before, matches_middle, matches_after):
    links_after = {}
    for name, match in matches_after.items():
        links_after.setdefault(name, [])
        for aname in sorted(match.RUN_BEFORE):
            append_if_not(links_after[name], aname)
    links_middle = {}
    for name, match in matches_middle.items():
        links_middle.setdefault(name, [])
        for aname in sorted(match.RUN_BEFORE):
            append_if_not(links_middle[name], aname)
        for aname in sorted(match.RUN_AFTER):
            append_if_not(links_middle.setdefault(aname, []), name)
    links_before = {}
    for name, match in matches_before.items():
        links_before.setdefault(name, [])
        for aname in sorted(match.RUN_AFTER):
            append_if_not(links_before.setdefault(aname, []), name)
    return {
        'before': links_before,
        'middle': links_middle,
        'after': links_after
    }


def find_starts_and_counts(links):
    counts = Counter(chain.from_iterable(links.values()))
    return set(links.keys()) - set(counts.keys()), counts


def draw_subgraph(graph, links):
    for from_name, edges in links.items():
        graph.node(from_name, nohtml(from_name),
                     shape='plaintext', fontsize='10.0')
        for to_name in edges:
            assert isinstance(from_name, str) and isinstance(to_name, str)
            graph.edge(from_name, to_name)


def draw_graph(**kwargs):
    graph = Digraph(
        name="matches",
        body=[
            # These stop endless layout hangs but may result in bad layout
            'maxiter=5000\n',
            'nslimit=2\n',
            'nslimit1=2\n'
        ],
        node_attr={'height': '.1'},
        format='PDF')

    previous = None
    for subname, sublinks in kwargs.items():
        with graph.subgraph(
            name=subname,
            graph_attr={
                'style': 'dashed',
                'label': subname,
                'labelloc': 't',
                'labeljust': 'l'
            }) as subgraph:
            subgraph.attr(color='black')
            draw_subgraph(subgraph, sublinks)
        first = next(iter(sublinks.keys()))
        if previous:
            graph.edge(previous[1], first, lhead=previous[0], ltail=subname)
        previous = (subname, first)
    graph.view()


def order_matchers(matches):
    matches_before = {}
    matches_after = {}
    matches_middle = {}
    allmatches = {}

    for match in matches:
        allmatches[match.NAME] = match
        if '*' in match.RUN_BEFORE:
            matches_before[match.NAME] = match
        elif '*' in match.RUN_AFTER:
            matches_after[match.NAME] = match
        else:
            matches_middle[match.NAME] = match
    links = create_links(matches_before, matches_middle, matches_after)
    match_names = []
    for sublinks in links.values():
        starts, counts = find_starts_and_counts(sublinks)
        check_cycles(sublinks, starts)
        match_names.extend(toposort(sublinks, starts, counts))
    return [allmatches[name] for name in match_names if name in allmatches]


def select_sorted_matchers(group=None):
    return order_matchers(select_matchers(group=group))


def select_sorted_matcher_instances(group=None):
    return [matcher() for matcher in select_sorted_matchers(group=group)]


def get_fusions():
    return sorted(
        [(match_class.NAME, match_class.DESCRIPTION)
         for match_class in ALL_MATCHERS.values()],
        key=lambda x: x[0])


@ match_name("pow2_match_group")
@ description("a selection of matches that are relevant for POW2 quantized graphs")
class POW2MatchGroup(MatchGroup):
    def __init__(self):
        super().__init__(*select_sorted_matcher_instances(group='symmetric'),
                         identity='pow2_match_group')


@ match_name("scaled_match_group")
@ description("a selection of matches that are relevant for scaled quantized graphs")
class ScaledMatchGroup(MatchGroup):
    def __init__(self):
        super().__init__(*select_sorted_matcher_instances(group='scaled'),
                         identity='scaled_match_group')


@ match_name("float_match_group")
@ description("a selection of matches that are relevant for scaled quantized graphs")
class FloatMatchGroup(MatchGroup):
    def __init__(self):
        super().__init__(*select_sorted_matcher_instances(group='scaled'),
                         identity='float_match_group')


def get_pow2_match_group():
    return POW2MatchGroup()


def get_scale8_match_group():
    return ScaledMatchGroup()


def get_matches(*match_names, identity="custom", opts=None, debug_func=None):
    not_found = set(match_names) - set(ALL_MATCHERS)
    if not_found:
        raise ValueError(f'matches {" ".join(not_found)} not found')
    return MatchGroup(*[ALL_MATCHERS[name]() for name in match_names], identity=identity, opts=opts, debug_func=debug_func)


def get_fusion(name):
    if name in ["pow2_match_group"]:
        return get_pow2_match_group()
    if name in ["std_match_group", "scale8_match_group"]:
        return get_scale8_match_group()
    if name in ALL_MATCHERS:
        return ALL_MATCHERS[name]()
    return None


ALL_MATCHERS.update({match_class.NAME: match_class for match_class in get_all_subclasses(Matcher)
                     if match_class.NAME is not None})
