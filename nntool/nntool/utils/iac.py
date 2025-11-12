# Implementation of incremental 2-allocation construction (IAC) Dynamic storage allocation algorithm
# in https://dl.acm.org/doi/pdf/10.5555/314500.315082

from itertools import count, filterfalse
from operator import itemgetter
from typing import Mapping, MutableSet, Sequence, Tuple
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import random

Double = Tuple[int, int]
Tripple = Tuple[int, int, int]

def plot(allocs: Sequence[Tripple], starts: Mapping[Tripple, int], coloring: Mapping[Tripple, int]):

    max_x = max(x[2] for x in allocs)
    max_y = max(starts[x] + x[0] for x in allocs)

    fig, ax = plt.subplots()
    ax.set_axisbelow(True)
    ax.xaxis.grid() # vertical lines
    # legend_patches = [
    #     patches.Patch(color="red",  label='promoted'),
    #     patches.Patch(color="yellow", label='not promoted'),
    #     patches.Patch(color="lime", label='free')
    # ]
    edgecolor="black" # grey
    cmap = plt.colormaps["tab10"](range(max(coloring.values()) + 1))
    # hatch="/" if chunk.frozen else None
    # hatch="...."
    for i, alloc in enumerate(allocs):
        rect = patches.Rectangle(
            (alloc[1], starts[alloc]), alloc[2]-alloc[1], alloc[0],
            linewidth=1,
            edgecolor=edgecolor,
            facecolor=cmap[coloring[alloc]],
            label=str(alloc),
            # hatch=hatch
        )
        ax.add_patch(rect)

    plt.xticks(rotation=90, ha="left") 
    plt.xlim(-0.5, max_x+0.5)
    plt.ylim(-0.05*max_y, 1.05*max_y)
    return plt

class Graph():
    def __init__(self) -> None:
        self._vertexes = {}
        self._vertex_order = []

    def add_node(self, vertex):
        self._vertex_order.append(vertex)

    def add_edge(self, vertex1, vertex2):
        self._vertexes.setdefault(vertex1, set()).add(vertex2)
        self._vertexes.setdefault(vertex2, set()).add(vertex1)

    def edges(self, vertex) -> Sequence:
        return tuple(self._vertexes.get(vertex, set()))

    def color_first_fit(self) -> Mapping[Tripple, int]:
        colors = {}
        for vertex1 in self._vertex_order:
            cur_colors = set([colors[vertex2] for vertex2 in self.edges(vertex1) if vertex2 in colors])
            first_free = next(filterfalse(set(cur_colors).__contains__, count(0)))
            colors[vertex1] = first_free
        return colors

def overlap2(x: Double, y: Double) -> bool: # assumes 0->1 and 1->2 do not overlap
    return x[0] < y[1] and y[0] < x[1]

def overlap_or_touch3(x: Tripple, y: Tripple) -> bool: # assumes 0->1 and 1->2 overlap
    return x[1] <= y[2] and y[1] <= x[2]

def has_overlap(x, dsa: MutableSet[Tripple]) -> bool:
    return any(overlap_or_touch3(x, y) for y in dsa)

def pick_min_w(h_dsa: MutableSet[Tripple]) -> Tuple[MutableSet[Tripple], Tripple]:
    if not h_dsa:
        return h_dsa, None
    res = min(h_dsa, key=itemgetter(0))
    h_dsa.remove(res)
    return h_dsa, res

def incremental_2_allocation_construction(input_dsa: Sequence[Tripple]):
    j_dsa = set(input_dsa)
    min_i_ri = min(inp[1] for inp in input_dsa)
    max_j_cj = max(inp[2] for inp in input_dsa)
    input_dsa = []
    h_dsa = {(0, min_i_ri, max_j_cj)}
    alpha_bar = {}
    while j_dsa:
        h_dsa, w_xl_xr = pick_min_w(h_dsa) # get meinimum sized free slot
        s_r_c = next((y for y in j_dsa if overlap_or_touch3(w_xl_xr, y) and not has_overlap(y, h_dsa)), None)
        if s_r_c:
            j_dsa.remove(s_r_c)
            input_dsa.append(s_r_c)
            alpha_bar[s_r_c] = w_xl_xr[0]
            h_dsa.add((w_xl_xr[0]+s_r_c[0], max(w_xl_xr[1], s_r_c[1]), min(s_r_c[2], w_xl_xr[2])))
            if w_xl_xr[1] < s_r_c[1]:
                h_dsa.add((w_xl_xr[0], w_xl_xr[1], s_r_c[1]))
            if s_r_c[2] < w_xl_xr[2]:
                h_dsa.add((w_xl_xr[0], s_r_c[2], w_xl_xr[2]))

    G = Graph()
    for i, vertex_i in enumerate(input_dsa):
        G.add_node(vertex_i)
        for j, vertex_j in enumerate(input_dsa):
            if i == j:
                continue
            if (overlap_or_touch3(vertex_i, vertex_j) and
                overlap2((alpha_bar[vertex_i], alpha_bar[vertex_i]+vertex_i[0]), (alpha_bar[vertex_j], alpha_bar[vertex_j] + vertex_j[0]))):
                G.add_edge(vertex_i, vertex_j)
    f_color = G.color_first_fit()
    num_colors = max(f_color.values()) + 1
    color_maxes = [0] * num_colors
    for vertex in input_dsa:
        y_max = alpha_bar[vertex] + vertex[0]
        if color_maxes[f_color[vertex]] < y_max:
            color_maxes[f_color[vertex]] = y_max
    color_maxes = [0] + color_maxes
    for i in range(1, num_colors + 1):
        color_maxes[i] += color_maxes[i-1]

    alpha = {}
    for vertex_i in input_dsa:
        alpha[vertex_i] = alpha_bar[vertex_i] + color_maxes[f_color[vertex_i]]
    plot(input_dsa, alpha, f_color).show()
    return alpha

if __name__ == '__main__':
    boxes = []
    for i in range(100):
        start, stop = random.randint(0, 100), random.randint(0, 100)
        if start > stop:
            start, stop = stop, start
        boxes.append((random.randint(1, 10), start, stop))
    print(incremental_2_allocation_construction(boxes))
