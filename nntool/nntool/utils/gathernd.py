# Copyright (C) 2023  GreenWaves Technologies, SAS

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

import numpy as np

def eval_output_shape(x_shape, y_shape, batch_dims):
    y_shape_batch = y_shape[:batch_dims]
    y_shape_rest = y_shape[batch_dims:]
    x_shape_res = x_shape[batch_dims:]

    r_1 = y_shape_rest[-1]
    return y_shape_batch + y_shape_rest[:-1] + x_shape_res[r_1:]

def eval_gather_nd(data, indices, batch_dims):
    x_shape, y_shape = data.shape, indices.shape
    y_shape_batch = y_shape[:batch_dims]
    y_shape_rest = y_shape[batch_dims:]
    x_shape_res = x_shape[batch_dims:]

    r_1 = y_shape_rest[-1]

    output_shape = y_shape_batch + y_shape_rest[:-1] + x_shape_res[r_1:]

    batch_size = np.prod(x_shape[:batch_dims], initial=1, dtype=np.int64)

    # Flatten 'indices' to 2D array containing (1D batches, flattened 1D indexes)
    reshaped_indices = indices.reshape(batch_size, -1, r_1).transpose(2, 0, 1)
    reshaped_indices = np.ravel_multi_index(reshaped_indices, x_shape_res[:r_1])

    # Flatten 'data' to array of shape (1D batches, 1D indexed portion, rest)
    reshaped_data = data.reshape((batch_size, np.prod(x_shape_res[:r_1]), -1))

    # Compute over batch dimension
    return np.asarray([dd[ii] for dd, ii in zip(reshaped_data, reshaped_indices)]).reshape(output_shape)

def eval_gather_elements(data, indices, axis):
    indexes = np.asarray([ii[:axis]+ (indices[ii] + data.shape[axis] if indices[ii] < 0 else indices[ii],) + ii[axis + 1:] for ii in np.ndindex(indices.shape)]).transpose(1,0)
    flat_indexes = np.ravel_multi_index(indexes, data.shape)
    return np.take(data, flat_indexes).reshape(indices.shape)
