# Copyright (C) 2021  GreenWaves Technologies, SAS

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
#
# author: martin.croome@greenwaves-technologies.com

from itertools import chain
from bfloat16 import bfloat16
import logging
import math

import numpy as np
from scipy.cluster.vq import vq
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from dataclasses import dataclass
from nntool.quantization.qtype import QType

from nntool.utils.stats_funcs import qsnr

USE_KMEANS_CUDA = False
if USE_KMEANS_CUDA:
    try:
        from libKMCUDA import kmeans_cuda
    except ImportError:
        kmeans_cuda = None

USE_KMEANS_1D = True
if USE_KMEANS_1D:
    try:
        import kmeans1d
    except ImportError:
        kmeans1d = None


LOG = logging.getLogger(__name__)

@dataclass
class CompressedVal():
    name: str
    value: np.ndarray
    uncompressed_bits: int
    bits: int
    codebook: np.ndarray
    uncompressed_size: int
    size: int
    sparse: bool
    sparse_idx: int
    threshold: float
    qtype: QType
    clustering_algo: str

    def __post_init__(self):
        last_idx = len(self.codebook) - 1
        if self.sparse and self.sparse_idx != last_idx:
            sparse_idx = int(self.sparse_idx)
            self.codebook = self.codebook[
                list(
                    chain(range(0, sparse_idx),
                    range(sparse_idx+1, len(self.codebook)),
                    [sparse_idx]))]
            self.sparse_idx = last_idx

    @property
    def codes(self):
        code_table = { code: idx for idx, code in enumerate(self.codebook) }
        code_values = np.empty_like(self.value, dtype=np.int32)
        for index in np.ndindex(self.value.shape):
            code_values[index] = code_table[self.value[index]]
        # doesn't work for bfloat16
        # code_values = np.vectorize(lambda x: np.where(x==self.codebook)[0])(self.value)
        if self.sparse:
            non_sparse = 1<<self.bits
            code_values = np.where(
                code_values==self.sparse_idx,
                0,
                np.where(
                    code_values>self.sparse_idx,
                    code_values-1,
                    code_values) + non_sparse)
        return code_values

    def __hash__(self) -> int:
        return hash(tuple(self.codebook))
class CompressionError(Exception):
    pass

def compress(name, orig_val, qtype=None, bits=None, min_qsnr=None,
             force_sparse=False, allow_sparse=True, threshold=None,
             force=True, qbits=None, algo="kmeans"):
    val = orig_val.copy()
    manual_bits = bits is not None and force
    if threshold:
        val[np.logical_and(val < threshold, val > 0)] = 0
        val[np.logical_and(val > np.negative(threshold), val < 0)] = 0

    if np.all(val == 0):
        raise CompressionError('value is all zeros')
    flattened_val = val.flatten()
    codes = None
    if val.size <= 4:
        raise CompressionError('value is too small to compress')
    if bits is not None:
        bins = int(math.pow(2, bits)) + (1 if force_sparse else 0)
        if bins > val.size:
            bits = max(int(math.floor(math.log2(val.size))), 2) - (1 if force_sparse else 0)
            bins = int(math.pow(2, bits)) + (1 if force_sparse else 0)
            LOG.info(f'more bins than values - reducing to {bits} bits')
        compressed_val, codes, codebook = cluster(
            bins, flattened_val, val, algo=algo)
    elif min_qsnr:
        cur_qsnr = -math.inf
        bits = 1
        while cur_qsnr < min_qsnr:
            if bits == 8 and not force_sparse:
                bins = int(math.pow(2, bits)) + 1
                force_sparse = True
            else:
                bits += 1
                if bits > 8:
                    raise CompressionError(f'value cannot meet {min_qsnr} QSNR at 8 bits or under')
                bins = int(math.pow(2, bits)) + (1 if force_sparse else 0)
            if bins > val.size:
                raise CompressionError('value cannot be reduced in size')
            compressed_val, codes, codebook = cluster(
                bins, flattened_val, val, algo=algo)
            cur_qsnr = qsnr(compressed_val.astype(
                np.float32), val.astype(np.float32))
    else:
        # automatic search of optimal k with inertia method
        silhouette = []
        inertia = []
        for bits in range(2, 8):
            bins = int(math.pow(2, bits))
            if bins > val.size - 1:
                break
            compressed_val, codes, codebook = cluster(
                bins, flattened_val, val, algo=algo, inertia=inertia)
            silhouette.append(silhouette_score(flattened_val.reshape(-1, 1),
                                               compressed_val.flatten()))
        if len(inertia) <= 1:
            compressed_val, codes, codebook = encode_shorter(
                flattened_val, val)
        else:
            # 2nd grade derivative to find the elbow
            if len(inertia) > 2:
                cinertia = np.array(inertia)
                # cinertia[cinertia>1] = 1
                elb_idx = np.argmax(np.diff(np.diff(cinertia))) + 1
            else:
                elb_idx = 1
            # take the three around the elbow and look at the silhouette
            bits = np.argmax(
                np.array(silhouette[elb_idx-1:elb_idx+1])) + elb_idx + 1
            bins = int(math.pow(2, bits))
            compressed_val, codes, codebook = cluster(
                bins, flattened_val, val, algo=algo)

    compressed_size, uncompressed_size, sparse, sparse_idx = get_compressed_sizes(
        val.size, codes, codebook, bits, qbits, allow_sparse, force_sparse)
    if not manual_bits and compressed_size >= uncompressed_size:
        raise CompressionError('value cannot be reduced in size')
    comp_val = CompressedVal(
        name,
        compressed_val,
        qbits,
        bits,
        codebook,
        uncompressed_size,
        compressed_size,
        sparse,
        sparse_idx,
        threshold,
        qtype,
        algo)
    return comp_val

def get_compressed_sizes(val_size, codes, codebook, bits, qbits, allow_sparse, force_sparse):
    # see if sparse representation is better
    unsparse_size = int(math.ceil(codes.size * bits / 8))
    qelem_codebook_size = math.ceil(codebook.size * qbits / 8)
    uncompressed_size = int(math.ceil(val_size * qbits / 8))
    if allow_sparse:
        sparse_idx, sparse_freq = compute_sparse(codes)
        sparse_size = int(
            math.ceil((val_size - sparse_freq) * (bits + 1) + sparse_freq)/8)
        if force_sparse or sparse_size < unsparse_size:
            sparse = True
            compressed_size = sparse_size
        else:
            sparse = False
            compressed_size = unsparse_size
    else:
        compressed_size = unsparse_size
        sparse = False
        sparse_idx = 0

    compressed_size += qelem_codebook_size
    return compressed_size, uncompressed_size, sparse, sparse_idx

def compute_sparse(codes):
    freqs = np.unique(codes, return_counts=True)
    sparse_idx = np.where(freqs[1] == freqs[1].max())[0][0]
    sparse_freq = freqs[1][sparse_idx]
    return sparse_idx, sparse_freq


def encode_shorter(flattened_val, val):
    freqs = np.unique(flattened_val, return_counts=True)
    codebook = np.concatenate(
        (freqs[0], np.array([0] * (4 - freqs[0].size))))
    compressed_val, codes = codes_and_compressed(
        flattened_val, codebook, val.shape)
    return compressed_val, codes, codebook


def cluster(bins, flattened_val, val, inertia=None, algo="kmeans"):
    if algo == "kmeans":
        if USE_KMEANS_CUDA and kmeans_cuda:
            invalids = None
            int_bins = bins
            while invalids is None or int_bins - invalids < bins:
                if invalids:
                    int_bins = bins + invalids
                codebook, _ = kmeans_cuda(
                    flattened_val.reshape((-1, 1)), int_bins, device=1)
                invalids = np.count_nonzero(np.isnan(codebook).any(axis=1)) + np.count_nonzero(
                    np.isneginf(codebook).any(axis=1)) + np.count_nonzero(np.isposinf(codebook).any(axis=1))
            # this is not a good solution since it will possibly end up with the wrong numer of bins
            # however kmeans cuda is not easy to install so probably not right anyway
            codebook = codebook[~np.isnan(codebook).any(axis=1)]
            codebook = codebook[~np.isneginf(codebook).any(axis=1)]
            codebook = codebook[~np.isposinf(codebook).any(axis=1)]
            last_inertia = None
        elif USE_KMEANS_1D and kmeans1d:
            clustered = kmeans1d.cluster(flattened_val, bins)
            codebook = np.array(clustered.centroids)
            encoded = codebook[clustered.clusters]
            last_inertia = np.sum(np.power(flattened_val, 2) - np.power(encoded, 2))
        else:
            # scipy is horribly slow
            kmeans = KMeans(n_clusters=bins)
            kmeans.fit(flattened_val.reshape((-1, 1)))
            codebook = kmeans.cluster_centers_
            last_inertia = kmeans.inertia_
    elif algo == "linear":
        min_val, max_val = flattened_val.min(), flattened_val.max()
        codebook = np.array([min_val + i * (max_val - min_val) / (bins - 1) for i in range(bins)])
        last_inertia = None

    codebook = codebook.astype(val.dtype).flatten()
    compressed_val, codes = codes_and_compressed(
        flattened_val, codebook, val.shape)
    if last_inertia is not None and inertia is not None:
        inertia.append(last_inertia)
    return compressed_val, codes, codebook


def codes_and_compressed(flattened_val, codebook, val_shape):
    codes = vq(flattened_val.astype(np.float32), codebook.astype(np.float32))[0]
    compressed_val = np.array(
        [codebook[code] for code in codes]).reshape(val_shape).astype(flattened_val.dtype)
    return compressed_val, codes
