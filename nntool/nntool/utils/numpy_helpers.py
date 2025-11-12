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

from contextlib import contextmanager
import numpy as np
#pylint: disable=no-name-in-module
from bfloat16 import bfloat16


def interleave(*args):
    num_args = len(args)
    assert all(len(arg.shape) == 1 for arg in args)
    assert all(arg.shape[0] == args[0].shape[0] for arg in args[1::])
    res = np.empty(sum(arg.size for arg in args), dtype=args[0].dtype)
    for i in range(num_args):
        res[i::num_args] = args[i]
    return res


def packbits(value, bits):
    return np.packbits(
        np.unpackbits(
            value.flatten(),
            bitorder='little'
        ).reshape(
            value.size, 8
        )[:, 0:bits:].flatten(),
        bitorder='little'
    )

def np_asscalar(elem):
    if isinstance(elem, np.ndarray):
        return elem.item()
    return elem

def ensure_dtype_class(dtype):
    if isinstance(dtype, type):
        return dtype
    if dtype.name == "bfloat16":
        return bfloat16
    if hasattr(np, dtype.name):
        return getattr(np, dtype.name)
    raise NotImplementedError('cannot convert dtype to dtype class')

def compare_dtype_by_class(dtype1, dtype2):
    return ensure_dtype_class(dtype1) == ensure_dtype_class(dtype2)

#pylint: disable=redefined-builtin
@contextmanager
def np_set_err(all=None, divide=None, over=None, under=None, invalid=None):
    """
    Set how floating-point errors are handled.

    Note that operations on integer scalar types (such as `int16`) are
    handled like floating point, and are affected by these settings.

    Parameters
    ----------
    all : {'ignore', 'warn', 'raise', 'call', 'print', 'log'}, optional
        Set treatment for all types of floating-point errors at once:

        - ignore: Take no action when the exception occurs.
        - warn: Print a `RuntimeWarning` (via the Python `warnings` module).
        - raise: Raise a `FloatingPointError`.
        - call: Call a function specified using the `seterrcall` function.
        - print: Print a warning directly to ``stdout``.
        - log: Record error in a Log object specified by `seterrcall`.

        The default is not to change the current behavior.
    divide : {'ignore', 'warn', 'raise', 'call', 'print', 'log'}, optional
        Treatment for division by zero.
    over : {'ignore', 'warn', 'raise', 'call', 'print', 'log'}, optional
        Treatment for floating-point overflow.
    under : {'ignore', 'warn', 'raise', 'call', 'print', 'log'}, optional
        Treatment for floating-point underflow.
    invalid : {'ignore', 'warn', 'raise', 'call', 'print', 'log'}, optional
        Treatment for invalid floating-point operation.
    """

    err_state = np.seterr(all=all, divide=divide, over=over, under=under, invalid=invalid)
    try:
        yield
    finally:
        np.seterr(**err_state)
