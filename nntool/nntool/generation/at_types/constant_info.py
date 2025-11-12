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

import os

import numpy as np
from nntool.quantization.qtype import QType


class ConstantInfo():
    FMT_TYPES = {
        'float': 0,
        'fixed': 1,
    }

    def __init__(self, file_name: str, qtype: QType, numeric_format: str = "fixed",
                 is_binary: bool = True, contents: np.ndarray = None,
                 lut_filename: str = None,
                 lut_contents: np.ndarray = None,
                 lut_bits: int = 0,
                 lut_sparse_idx: int = None,
                 explicit_filesize: int = None):
        self._file_name = file_name
        self._qtype = qtype
        assert numeric_format in self.FMT_TYPES, "invalid numeric format"
        self._numeric_format = numeric_format
        self._is_binary = is_binary
        self._contents = contents
        self._lut_filename = lut_filename
        self._lut_contents = lut_contents
        self._lut_bits = lut_bits
        self._lut_sparse_idx = lut_sparse_idx
        self._explicit_filesize = explicit_filesize

    @property
    def contents(self):
        return self._contents

    @contents.setter
    def contents(self, val):
        self._contents = val

    @property
    def lut_contents(self):
        return self._lut_contents

    @lut_contents.setter
    def lut_contents(self, val):
        self._lut_contents = val

    @property
    def file_name(self):
        return self._file_name

    @property
    def lut_filename(self):
        return self._lut_filename

    @property
    def qtype(self):
        return self._qtype

    def write_constant(self, tensor_directory):
        if self.lut_filename:
            with open(os.path.join(tensor_directory, self.file_name), 'wb') as t_fp:
                self.contents.astype(np.int8, order='C', casting='unsafe', copy=True)\
                    .tofile(t_fp)
            with open(os.path.join(tensor_directory, self.lut_filename), 'wb') as t_fp:
                self.lut_contents.astype(self.qtype.dtype, order='C', casting='unsafe', copy=True)\
                    .tofile(t_fp)
        else:
            with open(os.path.join(tensor_directory, self.file_name), 'wb') as t_fp:
                self.contents.astype(self.qtype.dtype, order='C', casting='unsafe', copy=True)\
                    .tofile(t_fp)


    def __str__(self):
        if self._lut_filename:
            return (f'CompressedConstInfo("{self._file_name}", {self.FMT_TYPES[self._numeric_format]}'
                    f', 1, {self._qtype.bits}, {self._qtype.q}, "{self._lut_filename}",'
                    f' {self._lut_bits}, {1 if self._lut_sparse_idx is not None else 0})')
        if self._explicit_filesize:
            return (f'ConstInfoExpKerSize("{self._file_name}", {self.FMT_TYPES[self._numeric_format]}'
                    f', 1, {self._qtype.bits}, {self._qtype.q}, {self._explicit_filesize})')
        return (f'ConstInfo("{self._file_name}", {self.FMT_TYPES[self._numeric_format]}'
                f', 1, {self._qtype.bits}, {self._qtype.q})')
