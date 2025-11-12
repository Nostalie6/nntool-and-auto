from multiprocessing.sharedctypes import Value
import re
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def get_color(type):
    if type == "Dynamic":
        return "red"
    if type in ["ConstantExec", "ConstantLoad", "ConstantLoadExec"]:
        return "lime"
    if type == "Buffer":
        return "blue"

def plot_boxes(nodes_names, boxes, max_x, max_y, max_grid_y=None):
    max_grid_y = max_grid_y if max_grid_y else max_y
    fig, ax = plt.subplots()
    ax.set_axisbelow(True)
    ax.xaxis.grid() # vertical lines
    legend_patches = [
        patches.Patch(color="red", label='Dynamic Tensors (I/Os)'),
        patches.Patch(color="lime", label='Constant Tensors'),
        patches.Patch(color="blue", label='Buffered Tensors'),
    ]


    for name, type, x, y, w, h in boxes:
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=1,
            edgecolor="black",
            facecolor=get_color(type)
        )
        norm_h, norm_w = h / max_y, w / max_x
        ax.add_patch(rect)
        if h < 5:
            continue
        if h > 0.02 * max_grid_y:
            if len(name) > 10:
                name = name[:10]
            if "Output" in name:
                name = name.split("_")[0] + "_Out"
            ax.text(x + w/2, y + h/2, name, fontweight="bold", horizontalalignment="center", verticalalignment="center", rotation=90 if norm_h > 5*norm_w else 0)

    x = [i for i in range(max_x)]
    #layers = [f"Layer {i}" for i in range(max_x)]
    layers = nodes_names
    plt.xticks(x, layers)
    plt.xticks(rotation=90, ha="left")
    plt.xlim(-0.5, max_x+0.5)
    plt.ylim(-0.05*max_grid_y, 1.05*max_grid_y)
    plt.legend(handles=legend_patches)
    plt.ylabel("Memory Usage (kB)", fontweight="bold")
    return fig, ax

def plot_autotiler_model_disp(log, mem_type="L2"):
    if not mem_type in ["L1", "L2", "L3", "L3Constant"]:
        raise ValueError(f"mem_type must be one of ['L1', 'L2', 'L3', 'L3Constant'], {mem_type} not supported")
    matcher_box_string = re.compile(r' ---DumpBox---\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)')
    nodes_names_matcher = re.compile(r'Node.*UKer ([\S]+), Operations: (\d+)')

    boxes = []
    nodes_names = ["Input"]
    max_y = max_x = 0
    for line in log:
        node_name_match = nodes_names_matcher.search(line)
        if node_name_match:
            nodes_names.append(node_name_match.group(1))

        match = matcher_box_string.search(line)
        if match:
            loc = match.group(1)
            name = match.group(2)
            type = match.group(3)
            x = int(match.group(4))
            y = int(match.group(5)) / 1024
            w = int(match.group(6))
            h = int(match.group(7)) / 1024

            if loc == mem_type:
                boxes.append([name, type, x, y, w, h])
                max_x = max(max_x, x + w)
                max_y = max(max_y, y + h)
    nodes_names.append("Output")

    fig, ax = plot_boxes(nodes_names, boxes, max_x, max_y)
    ax.set_title(f"{mem_type} Memory Usage")
    plt.show()
    return fig, ax
