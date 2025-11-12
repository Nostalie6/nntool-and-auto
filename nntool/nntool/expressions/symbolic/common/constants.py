# Copyright (C) 2022  GreenWaves Technologies, SAS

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

from nntool.utils.sigmoid_tanh_lut import sigmoid_table
from nntool.utils.pow_sqrt import RSQRT_TAB, sqrt_coeff_table, sqrt_2_powers_table, logn_coeff_table
from nntool.utils.exp_17_15 import INTEGER_EXP_LUT, FRACTION_EXP_LUT, EXP_COEFF_LUT

from ..symbol import ConstantBuffer


class SigmoidLUTTable(ConstantBuffer):
    @property
    def name(self):
        return "SigmoidLUTTable"

    @property
    def value(self) -> np.ndarray:
        return sigmoid_table.astype(np.uint16)

class SqrtCoeffTable(ConstantBuffer):
    @property
    def name(self):
        return "SqrtCoeffTable"

    @property
    def value(self) -> np.ndarray:
        return sqrt_coeff_table.astype(np.int32)

class Sqrt2PowersTable(ConstantBuffer):
    @property
    def name(self):
        return "Sqrt2PowersTable"

    @property
    def value(self) -> np.ndarray:
        return sqrt_2_powers_table.astype(np.int32)

class LognCoeffTable(ConstantBuffer):
    @property
    def name(self):
        return "LognCoeffTable"

    @property
    def value(self) -> np.ndarray:
        return logn_coeff_table.astype(np.int32)

class IntegerExpLUT(ConstantBuffer):
    @property
    def name(self):
        return "IntegerExpLUT"

    @property
    def value(self) -> np.ndarray:
        return INTEGER_EXP_LUT.astype(np.uint16)

class FractionExpLUT(ConstantBuffer):
    @property
    def name(self):
        return "FractionExpLUT"

    @property
    def value(self) -> np.ndarray:
        return FRACTION_EXP_LUT.astype(np.uint16)

class ExpCoeffLUT(ConstantBuffer):
    @property
    def name(self):
        return "ExpCoeffLUT"

    @property
    def value(self) -> np.ndarray:
        return EXP_COEFF_LUT.astype(np.uint16)

class RsqrtLUT(ConstantBuffer):
    @property
    def name(self):
        return "RsqrtLUT"

    @property
    def value(self) -> np.ndarray:
        return RSQRT_TAB.astype(np.uint32)
