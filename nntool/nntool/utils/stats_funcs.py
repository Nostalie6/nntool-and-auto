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

import math
import re
from typing import Mapping, Sequence, Tuple, Union
import numpy as np
import scipy.spatial.distance as dis
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import norm

STATS_BITS = [8, 16, 32]

def range_twos_complement(bits):
    return (math.pow(-2, bits - 1), math.pow(2, bits - 1) - 1)

def calc_bits(*args, signed=True):
    assert signed or all(arg >= 0 for arg in args), "numeric error"
    if len(args) == 2:
        num = np.floor(np.maximum(np.abs(args[0]), np.abs(args[1])))
    else:
        num = np.floor(np.abs(args[0]))
    if num == 0:
        return (1 if signed else 0)
    return int(np.floor(np.log2(num)) + 1 + (1 if signed else 0))

def count_bits(n):
    # ensure that number is an array and in maximal container
    n = np.array(n).astype(np.int64)
    n[n == 0] = 1
    return np.ceil(np.log2(np.abs(n)))

def do_stat(npa, do_bits=True, channel_dim=None, all_channel_range=None):
    mean = float(np.mean(npa))
    std = float(np.std(npa))
    amax = float(np.amax(npa))
    amin = float(np.amin(npa))
    quant1_3 = np.quantile(npa, [0.25, 0.75])
    iqr = quant1_3[1] - quant1_3[0]
    weak_min = (npa < quant1_3[0] - 1.5 * iqr)
    weak_max = (npa > quant1_3[1] + 1.5 * iqr)
    strong_min = (npa < quant1_3[0] - 3 * iqr)
    strong_max = (npa > quant1_3[1] + 3 * iqr)
    weak_count = int((weak_min | weak_max).sum())
    strong_count = int((strong_min|strong_max).sum())
    if weak_count:
        min_out = float(np.min(np.abs(npa[weak_min|weak_max])))
        if strong_count:
            max_out = float(np.max(np.abs(npa[strong_min|strong_max])))
        else:
            max_out = float(np.max(np.abs(npa[weak_min|weak_max])))
    else:
        min_out = max_out = 0

    ret = {
        'mean': mean,
        'std': std,
        'min': amin,
        'max': amax,
        'size': npa.size,
        'wols': weak_count,
        'sols': strong_count,
        'min_out' : min_out,
        'max_out' : max_out,
    }
    if do_bits:
        ret['ibits'] = calc_bits(amax, amin)
    # all_channel_range must not be 0
    if all_channel_range and npa.size > 1:
        if channel_dim is not None:
            # there is no point to this if there is only one item per channel
            if not all(npa.shape[axis] == 1 if axis != channel_dim else True for axis in range(len(npa.shape))):
                dims = tuple(dim for dim in range(len(npa.shape)) if dim != channel_dim)
                ret['avg_prec'] = np.average(np.ptp(npa, axis=dims)/all_channel_range)
        else:
            ret['avg_prec'] = np.ptp(npa)/all_channel_range

    return ret

def astats(npa, do_bits=True, channel_dim=None, channel_details=None):
    """Extracts statistics from a tensor
    """
    all_channel_range = np.ptp(npa)
    ret = do_stat(npa, do_bits=do_bits, channel_dim=channel_dim, all_channel_range=all_channel_range)
    if channel_details and channel_dim is not None:
        idx = [slice(None) for dim in npa.shape]
        channel_data = []
        for channel in range(npa.shape[channel_dim]):
            idx[channel_dim] = slice(channel, channel + 1)
            channel_data.append(do_stat(npa[tuple(idx)], do_bits=True, all_channel_range=all_channel_range))
        ret['channel_stats'] = channel_data
    return ret

def max_error(orig, quant):
    qerr = orig - quant
    return np.max(np.abs(qerr))

def qsnr(orig, quant, axis=None):
    """Calculate the QSNR between two tensors
    """
    orig = orig.astype(np.float64)
    quant = quant.astype(np.float64)
    try:
        qerr = orig - quant
    except ValueError as exc:
        return f"{exc}"
    if axis is not None:
        axis = tuple(i for i in range(len(qerr.shape)) if i != axis)
    asum_err = np.sum(qerr * qerr, axis=axis)
    asum_orig = np.sum(orig * orig, axis=axis)
    res = []
    if axis is not None:
        for sum_err, sum_orig in zip(asum_err, asum_orig): 
            if sum_err > 0:
                if sum_orig < sum_err:
                    if sum_orig == 0:
                        res.append(-math.inf)
                    else:
                        # Means error is larger than signal
                        res.append(-int(round(10 * math.log10(sum_err/sum_orig), 0)))
                else:
                    # Error portion of signal
                    res.append(int(round(10 * math.log10(sum_orig/sum_err), 0)))
            else:
                # Means no error
                res.append(math.inf)
        return np.array(res)
    else:
        if asum_err > 0:
            if asum_orig < asum_err:
                if asum_orig == 0 or math.log10(asum_err/asum_orig) == np.inf:
                    return -math.inf
                else:
                    # Means error is larger than signal
                    return -int(round(10 * math.log10(asum_err/asum_orig), 0))
            # Error portion of signal
            return int(round(10 * math.log10(asum_orig/asum_err), 0))
        # Means no error
        return math.inf


def cos_similarity(x, y):
    x = x.copy().flatten().astype(np.float64)
    y = y.copy().flatten().astype(np.float64)
    if len(x) != len(y):
        return None
    if np.sum(np.abs(x)) == 0 or np.sum(np.abs(y)) == 0:
        x = np.add(x, 1e-5)
        y = np.add(y, 1e-5)
    return 1 - dis.cosine(x, y)

def calculate_qsnr(npa, bit_size, frac_bits):
    """Calculate the QSNR when a tensor is quantized
    """
    qnpa = np.floor((npa * 2.0 ** frac_bits) + 0.5)
    max_value = 2**(bit_size - 1) - 1
    min_value = -max_value - 1
    qnpa = np.clip(qnpa, min_value, max_value)
    qnpa = (qnpa / 2.0 ** frac_bits)
    return qsnr(npa, qnpa)

def calculate_qsnrs(npa, ideal_ibits, force_ideal=False):
    """"Walk away from the ideal whole bit representation to see if
        there is something better around it.
    """
    store = {}
    def get_qsnr(npa, bit_size, frac_bits):
        """ Don't recalculate values we already have
        """
        nonlocal store

        if frac_bits < 0 or frac_bits >= bit_size:
            return -math.inf
        if frac_bits not in store:
            store[frac_bits] = calculate_qsnr(npa, bit_size, frac_bits)
        return store[frac_bits]

    qstats = {}

    # Already quantized
    if not np.issubdtype(npa.dtype, np.floating):
        return qstats

    for bit_size in STATS_BITS:

        frac_bits = min(max(bit_size - ideal_ibits, 0), bit_size -  1)

        if force_ideal:
            get_qsnr(npa, bit_size, frac_bits)
        else:
            while True:
                t_low = get_qsnr(npa, bit_size, frac_bits - 1)
                t_mid = get_qsnr(npa, bit_size, frac_bits)
                t_high = -100 if frac_bits + 1 >= bit_size\
                    else get_qsnr(npa, bit_size, frac_bits + 1)
                if t_low > t_mid:
                    frac_bits -= 1
                elif t_high > t_mid:
                    frac_bits += 1
                else:
                    break

        qstats[bit_size] = {'q': frac_bits, 'qsnr': store[frac_bits]}
        store.clear()

    return qstats

def closest_greater(v):
    for i in STATS_BITS:
        if v <= i:
            return i
    return STATS_BITS[-1]

# def get_quantization(stats, min_qsnr, force_width):
#     qstats = stats['qstats']
#     if force_width is not None:
#         return QType(bits=force_width, q=qstats[force_width]['q'], signed=True)
#     for width in STATS_BITS:
#         if qstats[width]['qsnr'] > min_qsnr:
#             return QType(bits=width, q=qstats[width]['q'], signed=True)
#     raise ValueError("no solution for this QSNR could be found")

def get_current_qsnr(stats, width):
    return stats['qstats'][width]['qsnr']

def hist_compare_tensors(tensors1, tensors2):
    n = int(np.sqrt(len(tensors1)) + 1)
    fig, axs = plt.subplots(n, n, figsize=(20, 20))

    for o, do, i in zip(tensors1, tensors2, np.arange(len(tensors1))):
        minn = min(o[0].min(), do[0].min())
        maxx = min(o[0].max(), do[0].max())
        bins = np.linspace(minn, maxx, 20)

        axs[int(i / n)][i % n].hist(o[0].flatten(), bins, label="out", alpha=0.5)
        axs[int(i / n)][i % n].hist(do[0].flatten(), bins, label="dout", alpha=0.5)
        axs[int(i / n)][i % n].set_title(i)

    handles, labels = axs.flatten()[-2].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center')
    fig.tight_layout()
    fig.show()

def plot_compare_tensors(tensor1: np.ndarray, tensor2: np.ndarray):
    fig, axs = plt.subplots()

    axs.plot(tensor1.flatten(), label="tensor1", alpha=0.9)
    axs.plot(tensor2.flatten(), label="tensor2", alpha=0.9)

    handles, labels = axs.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center')
    fig.tight_layout()
    fig.show()

def plot_compare_tensors_per_axis(tensor1: np.ndarray, tensor2: np.ndarray, axis=0, plot_error=True):
    """Plot comparison between two tensors for each 1d array in the specified axis (other axes are flattened)

    Args:
        tensor1 (np.ndarray):
            First tensor of arbitrary shape
        tensor2 (np.ndarray):
            Second tensor of arbitrary shape
        axis (int):
            Which axis to plot the comparisons
        plot_error (bool):
            if True it plots the error between the tensors, otherwise it plots the two tensors one over the other
    """
    n = int(np.sqrt(tensor1.shape[axis]) + 1)
    fig, axs = plt.subplots(n, n)

    for ax in range(tensor1.shape[axis]):
        idx = tuple(slice(0, s, 1) if i != axis else slice(ax, ax+1, 1) for i, s in enumerate(tensor1.shape))
        if plot_error:
            err = tensor1[idx].flatten() - tensor2[idx].flatten()
            axs[int(ax / n)][ax % n].plot(err, label="error", alpha=0.9)
        else:
            axs[int(ax / n)][ax % n].plot(tensor1[idx].flatten(), label="tensor1", alpha=0.7)
            axs[int(ax / n)][ax % n].plot(tensor2[idx].flatten(), "--", label="tensor2", alpha=0.7)
        axs[int(ax / n)][ax % n].set_title(f"Slice {ax}: QSNR={qsnr(tensor1[idx].flatten(), tensor2[idx].flatten())}")

    handles, labels = axs.flatten()[-2].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right')
    fig.suptitle(f"Comparison between tensors of shape {tensor1.shape} in axis={axis}\n(Click on a plot to see it better)", fontweight="bold", fontsize=16)
    # fig.tight_layout()
    fig.show()

    def create_fig(evt):
        if evt.inaxes:
            newfig, newax = plt.subplots()
            ax = fig.axes.index(evt.inaxes)
            idx = tuple(slice(0, s, 1) if i != axis else slice(ax, ax+1, 1) for i, s in enumerate(tensor1.shape))
            if plot_error:
                err = tensor1[idx].flatten() - tensor2[idx].flatten()
                newax.plot(err, label="error", alpha=0.9)
            else:
                newax.plot(tensor1[idx].flatten(), label=f"tensor1 {ax}", alpha=0.7)
                newax.plot(tensor2[idx].flatten(), "--", label=f"tensor2 {ax}", alpha=0.7)
            newax.legend()
            tit = re.sub(r'(\d+), ', r'\1:', str(idx)).replace("slice", "").replace("(", "[").replace(")", "]")
            newfig.suptitle(f"{tit}: QSNR={qsnr(tensor1[idx].flatten(), tensor2[idx].flatten())}", fontsize=16, fontweight="bold")
            newfig.show()
    fig.canvas.mpl_connect("button_press_event", create_fig)

def plot_stats_const_nodes(const_nodes):
    fig, axs = plt.subplots(len(const_nodes), figsize=(50,50))
    xmax = max([max(np.abs(np.min(w.dqvalue.flatten())), np.abs(np.max(w.dqvalue.flatten()))) for w in const_nodes]) * 1.2
    for i, const_node in enumerate(const_nodes):
        name = const_node.name
        org_val = const_node.dqvalue.flatten()

        mean = np.mean(org_val)
        std = np.std(org_val)

        counts, bins = np.histogram(org_val, bins=300)
        y_org, _, _ = axs[i].hist(bins[:-1], bins, density=True, weights=counts, alpha=0.5, range=(-xmax, xmax))
        axs[i].axvline(org_val.min(), 0, 1)
        axs[i].axvline(org_val.max(), 0, 1)
        axs[i].set_title(name)
        axs[i].legend()

        # Plot the PDF.
        x = np.linspace(-xmax, xmax, 100)
        p = norm.pdf(x, mean, std)
        axs[i].plot(x, p, linewidth=2)

    plt.tight_layout(pad=30)
    plt.show()

def plot_distribution(values: np.ndarray, fig_name: str = '', hist_bins=500):
    fig, ax = plt.subplots()
    n_values = values.size
    max_val = np.abs(values).max()
    values_under_5_percent = np.sum(np.where(np.abs(values) < 0.05*max_val, 1, 0)) / n_values
    values_under_10_percent = np.sum(np.where(np.abs(values) < 0.10*max_val, 1, 0)) / n_values
    ax.set_title(f"{fig_name}: 5%: {100*values_under_5_percent:.2f}% - 10%: {100*values_under_10_percent:.2f}%")
    ax.hist(values, bins=hist_bins)
    ax.axvline(x=values.min(), color = 'r', label='min/max')
    ax.axvline(x=values.max(), color = 'r')
    ax.axvline(x=3*values.std(), color = 'g', label='+-3 std')
    ax.axvline(x=-3*values.std(), color = 'g')
    ax.axvline(x=5*values.std(), color = 'y', label='+-5 std')
    ax.axvline(x=-5*values.std(), color = 'y')
    return fig, ax

def tensor_plot(
        *tensors: Union[Sequence[np.ndarray], Mapping[str, np.ndarray]],
        overlap=False,
        what: str="hist",
        colors: Union[Sequence[str], Mapping[str, str]] = None,
        labels: Sequence[str]=None,
        min_maxes: Sequence[Tuple[float, float]]=None,
        num_bins: int=25):
    """ Plot interesting tensor information

    Args:
        tensors (Union[Sequence[np.ndarray], Mapping[str, np.ndarray]]):
            Either the tensors outputted from execute or the details results tensor map.
            All must have same length.
        overlap (bool, optional):
            Overlap plots with opaicity of colors instead of plotting side by side. Defaults to False.
        what (str, optional):
            Either "hist" or "". Hist plots histogram. Empty string plots tensor value. Defaults to "hist".
        colors (Union[Sequence[str], Mapping[str, str]], optional):
            Sequence of colors for each tensor. Or mapping from one of the color sets in matplotlib.colors.
            Must be equal or greater in length than \*args. Defaults to None.
        labels (Sequence[str], optional):
            Used for label of each layer i.e. len(args[0]). Defaults to None.
        min_maxes (Sequence[Tuple[float, float]], optional):
            Used as min max for each layer. i.e. len(args[0]). Defaults to None.
        num_bins (int, optional):
            Number of bins for "hist" mode. Defaults to 25.
    """
    if colors is None:
        if len(tensors) == 2:
            colors = ["red", "blue"]
        else:
            colors = mcolors.TABLEAU_COLORS
    if isinstance(colors, dict):
        colors = list(colors.values())
    if isinstance(tensors[0], dict):
        if labels is None:
            labels = sorted(set.intersection(*[set(t.keys()) for t in tensors]))
        tensors = [[tensor[label] for label in labels] for tensor in tensors]
    else:
        if labels is None:
            labels = [str(idx) for idx, _ in enumerate(tensors[0])]

    tensors = [np.stack(sub_tensors) for sub_tensors in zip(*tensors)]
    fig, axs = plt.subplots(len(tensors), 1 if overlap else len(tensors[0]), figsize=(20, 20))
    if len(tensors) == 1 and (len(tensors[0]) == 1 or overlap):
        axs = np.array([np.array([axs])])
    elif len(tensors[0]) == 1 or overlap:
        axs = np.array([np.array([ax]) for ax in axs])
    elif len(tensors) == 1:
        axs = np.array([axs])

    for i, sub_tensors in enumerate(tensors):
        try:
            if min_maxes is None:
                minn = np.min(sub_tensors)
                maxx = np.max(sub_tensors)
            else:
                minn, maxx = min_maxes[i]
            if what == "hist":
                bins = np.linspace(minn, maxx, num_bins)
            for j, sub_tensor in enumerate(sub_tensors):
                sub_ax = 0 if overlap else j
                if what == "hist":
                    axs[i][sub_ax].hist(sub_tensor.flatten(), bins, label=str(j), alpha=0.5 if overlap else 1, color=colors[j])
                    axs[i][sub_ax].axvline(x = minn, color = 'red')
                    axs[i][sub_ax].axvline(x = maxx, color = 'red')
                else:
                    axs[i][sub_ax].set_ylim(minn, maxx)
                    axs[i][sub_ax].plot(sub_tensor.flatten(), label=str(j), alpha=0.5 if overlap else 1, c=colors[j])
            axs[i][0].set_title(labels[i])
        except ValueError:
            axs[i][0].set_title("No data")


    handles, labels = axs.flatten()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center')
    fig.tight_layout()
    fig.show()
