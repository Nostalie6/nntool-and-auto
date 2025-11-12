
from collections import OrderedDict
from typing import Union

from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import norm

from nntool.graph.types.base import NNNodeBase


class StatsDict(OrderedDict):
    """Object containing statistics information obtained by the ActivationRangesCollector
    execution. It enhances the base OrderedDict class with few extra features to inspect
    statistics information.
    NOTE: the statistics saved in the StatsDict are limited, e.g. only the average of
    std/mean is stored in the StatsDict entries, so the plots will show the normal distribution
    derived from these std/mean, not the real tensors distribution.

    Examples:
    ---------
        You can plot layer-wise or channel-wise output distribution of each layer.
        This allow you to inspect if there are outliers and if there are better
        Post-Training Quantization techniques to mitigate those:

        >>> G = NNGraph.load_graph("path/to/graph.onnx")
        >>> stats = G.collect_statistics(calibration_dataset())
        >>> # plot the output distribution of layer 10
        >>> fig = stats.plot_node_stats(G[10])
        >>> fig.show()

        You can also plot channel-wise specifing which axis you want to inspect,
        for instance, for a [10, 2, 4] you can inspect the axis=0 and you will get
        10 plots, one per each axis showing the statistics of the [2, 4] elements 
        of each:

        >>> fig = stats.plot_node_stats(G[10], axis=0)
        >>> fig.show()

    """

    @staticmethod
    def add_axs_distrib(plt_ax, min, max, std, mean, num_bins=25):
        x_axis = np.linspace(min, max, num_bins)
        plt_ax.plot(x_axis, norm.pdf(x_axis, mean, std), label="sim distribution")
        plt_ax.axvline(x=   min, color = 'r', label='min-max')
        plt_ax.axvline(x=   max, color = 'r', label='min-max')
        plt_ax.axvline(x= 3*std, color = 'g', label='+-3 std')
        plt_ax.axvline(x=-3*std, color = 'g', label='+-3 std')
        plt_ax.axvline(x= 5*std, color = 'y', label='+-5 std')
        plt_ax.axvline(x=-5*std, color = 'y', label='+-5 std')

    def get_stat(self, node, out_idx=0, axis=None, range_name="out"):
        if not range_name in ["in", "out"]:
            raise NotImplementedError(f"Specified range {range_name} not in StatsDict")
        range_name = f"range_{range_name}"
        key = node.name if isinstance(node, NNNodeBase) else node
        stat = self[key][range_name][out_idx]
        if axis is not None:
            stat = stat["per_axis"][axis]

        min_val = np.atleast_1d(stat["min"])
        max_val = np.atleast_1d(stat["max"])
        std = np.atleast_1d(stat.get("std"))
        mean = np.atleast_1d(stat.get("mean"))
        return min_val, max_val, std, mean

    def plot_node_stats(
            self,
            node: Union[NNNodeBase, str],
            out_idx: int = 0,
            axis: int = None,
            range_name: str = "out",
            num_bins: int = 25
        ):
        """Plot the StatsDict distribution for the specified layer.
        When axis is specified, you can access the specific axis graph by clicking on it,
        it will open a new matplotlib figure where you can see better.

        Parameters
        ----------
            node (Union[NNNodeBase, str]):
                specified node to plot statistic from
            out_idx (int):
                output index of the node (if the node has multiple outputs) default: 0
            axis (int):
                if provided, it will plot the distribution for each tensor on the
                specified axes
            range_name (str):
                either "in" or "out", for the input or output range (default: "out")
            num_bins (int):
                number of bins for the hist plot (default: 25)

        Examples:
        ---------
            You can also plot channel-wise specifing which axis you want to inspect,
            for instance, for a [10, 2, 4] you can inspect the axis=0 and you will get
            10 plots, one per each axis showing the statistics of the [2, 4] elements 
            of each:

            >>> stats = G.collect_statistics(calibration_dataset())
            >>> fig = stats.plot_node_stats(G[10], axis=0)
            >>> fig.show()
        """
        min_val, max_val, std, mean = self.get_stat(node, out_idx, axis, range_name)
        global_min, global_max, _, _ = self.get_stat(node, out_idx, None, range_name)

        nw_axis = int(np.sqrt(len(min_val)))
        nh_axis = int(np.ceil(len(min_val) / nw_axis))
        fig, axs = plt.subplots(nh_axis, nw_axis, figsize=(10, 10))
        plots_stats = []
        for ax in range(len(min_val)):
            plt_ax = axs[int(ax / nw_axis)][ax % nw_axis] if nh_axis > 1 else axs
            self.add_axs_distrib(plt_ax, min_val[ax], max_val[ax], std[ax], mean[ax], num_bins=num_bins)
            
            if axis is not None:
                plots_stats.append([min_val[ax], max_val[ax], std[ax], mean[ax]])
                plt_ax.axvline(x=global_min, color='purple', label='global min-max')
                plt_ax.axvline(x=global_max, color='purple', label='global min-max')
                plt_ax.set_title(f"idx: {ax}")

            handles, labels = plt_ax.get_legend_handles_labels()

        if axis is not None:
            def create_fig(evt):
                if evt.inaxes:
                    newfig, newax = plt.subplots()
                    num = fig.axes.index(evt.inaxes)
                    self.add_axs_distrib(newax, *plots_stats[num], num_bins=num_bins)
                    newax.axvline(x=global_min, color='purple', label='global min-max')
                    newax.axvline(x=global_max, color='purple', label='global min-max')
                    newfig.legend()
                    newfig.suptitle(f"idx: {num}")
                    newfig.show()

            fig.canvas.mpl_connect("button_press_event", create_fig)

        fig.legend(handles, labels, loc='lower right')
        fig.suptitle(f"Node: {node.name if isinstance(node, NNNodeBase) else node} Axis {axis}")
        fig.tight_layout()
        return fig

    def plot_all_stats(
            self,
            range_name: str = "out",
            num_bins: int = 25
        ):
        """Plot the StatsDict distribution for each layer.
        You can access the specific node statistic graph by clicking on it,
        it will open a new matplotlib figure where you can see better.
        Use the plot_node_stats for a more detailed view.

        Parameters
        ----------
            range_name (str):
                either "in" or "out", for the input or output range (default: "out")
            num_bins (int):
                number of bins for the hist plot (default: 25)

        Examples:
        ---------

            >>> stats = G.collect_statistics(calibration_dataset())
            >>> fig = stats.plot_all_stats()
            >>> fig.show()
        """
        nw_axis = int(np.sqrt(len(self.keys())))
        nh_axis = int(np.ceil(len(self.keys()) / nw_axis))
        fig, axs = plt.subplots(nh_axis, nw_axis, figsize=(10, 10))
        plots_stats = []
        for ax, node_name in enumerate(self.keys()):
            plt_ax = axs[int(ax / nw_axis)][ax % nw_axis] if nh_axis > 1 else axs
            min_val, max_val, std, mean = self.get_stat(node_name, 0, None, range_name)
            plots_stats.append([node_name, min_val, max_val, std, mean])
            self.add_axs_distrib(plt_ax, min_val[0], max_val[0], std[0], mean[0], num_bins=num_bins)
            plt_ax.set_title(node_name)
            handles, labels = plt_ax.get_legend_handles_labels()
        
        def create_fig(evt):
            if evt.inaxes:
                newfig, newax = plt.subplots()
                num = fig.axes.index(evt.inaxes)
                self.add_axs_distrib(newax, *plots_stats[num][1:], num_bins=num_bins)
                newfig.legend()
                newfig.suptitle(plots_stats[num][0])
                newfig.show()

        fig.canvas.mpl_connect("button_press_event", create_fig)

        fig.legend(handles, labels, loc='lower right')
        fig.tight_layout()
        return fig
