import numpy as np

from nntool.quantization.qtype import DTYPES, QType

class BinFindingFailedError(Exception):
    pass

def discover_intervals(weights_name, axis: int, tensor: np.ndarray, dtype=np.int8):
    res = []
    max_bits = 0
    channels = tensor.shape[axis]
    for i in range(channels):
        val = tensor.take(i, axis=axis).flatten()
        unique = np.unique(val)
        if len(unique) == 1:
            if max_bits < 1:
                max_bits = 1
            res.append((unique[0] if unique[0] else 1.0, unique[0], unique[0], 1, 1))
            continue
        intervals = np.abs(unique[1::] - unique[0:-1])
        unique_intervals = np.unique(intervals)
        scale = unique_intervals.min()
        for j in range(1, 10):
            factored_scale = scale/j
            mults = unique_intervals/factored_scale
            if np.all(mults == np.floor(mults)):
                scale = factored_scale
                break
        else:
            raise BinFindingFailedError(f"{weights_name}: common factor not found")
        min_bin = np.abs(val.min())/scale
        max_bin = np.abs(val.max())/scale
        this_bits = int(np.ceil(np.log2(max_bin + min_bin - (1 if min_bin else 0))))
        max_bits = max(max_bits, this_bits)
        res.append((scale, val.min(), val.max(), min_bin, max_bin))
    available_bits, signed = DTYPES[dtype]
    if max_bits > available_bits:
        raise BinFindingFailedError(
            f"{weights_name}: max bits {max_bits} needed for bins exceeds datatype bits {available_bits}")

    scales, min_vals, max_vals, min_bins, max_bins = list(zip(*res))
    zero_point = np.array([0 if signed else pow(2, (available_bits-1))] * channels, dtype=dtype)
    qtype = QType(
        min_val=min_vals, max_val=max_vals,
        quantized_dimension=axis, scale=scales,
        zero_point=zero_point,
        dtype=dtype,
        keep_scales=True)
    return qtype
