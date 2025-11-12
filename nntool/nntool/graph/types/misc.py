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

import logging

import numpy as np
from nntool.generation.gen_utils import at_bits
from nntool.expressions.symbolic.basic import (NoOP)
from nntool.graph.dim import Dim
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.quantization.multiplicative.scaling_qtypes import MultMulBiasScaleQType
from nntool.quantization.qtype import QType

from .base import (CanFuseToExpressionMixin, ComparableNodeMixin,
                   InsensitiveToQuantizationMixin,
                   NoSizeChangeNodeBase, NNNodeBase, SensitiveToOrderMixin, SingleInputAndOutputMixin, cls_op_name, expression_op)

LOG = logging.getLogger(__name__)


@cls_op_name('copy')
class CopyNode(NNNodeBase, InsensitiveToQuantizationMixin):

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        return [in_dims[0].clone()]

    def __str__(self):
        return ""

class QuantizeMarkerNode(NNNodeBase):
    def __init__(self, *args, qtype=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.qtype = qtype

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        return [in_dims[0].clone()]

    def get_parameter_size(self):
        return 0

    def __str__(self):
        return f"{self.qtype} marker"

@cls_op_name('quantize')
@expression_op(NoOP)
class QuantizeNode(NNNodeBase, ComparableNodeMixin, CanFuseToExpressionMixin):

    def __init__(self, *args, from_qtype=None, to_qtype=None,
                 inserted_by_quantizer=False, **kwargs):
        super().__init__(*args, **kwargs)

        self._from_qtype = from_qtype
        self._to_qtype = to_qtype
        self.inserted_by_quantizer = inserted_by_quantizer
        self.zero_adjust = None
        self.scale_adjust = None
        self._update()

    def _update(self):
        self.zero_adjust = 0
        self.scale_adjust = 1
        if self.kernel_type == 'KOP_CONVERT_FP_FP_ZEROPOINT':
            bits = 8 if self._from_qtype.dtype in [np.int8, np.uint8] else 16
            if self._from_qtype.signed:
                self.zero_adjust = ((int(np.power(2, bits)) + self._from_qtype.zero_point[0] -
                          self._to_qtype.zero_point[0]) % int(np.power(2, bits))).astype(self._to_qtype.dtype)
            else:
                self.zero_adjust = (int(np.power(2, bits)) - self._from_qtype.zero_point[0] +
                          self._to_qtype.zero_point[0]).astype(self._to_qtype.dtype)
        elif self.kernel_type == 'KOP_CONVERT_FP_FP' or self.kernel_type == "KOP_CONVERT_FL_FL":
            # just changing the datatype - no need to adjust anything
            pass
        elif self.kernel_type == 'KOP_CONVERT_FP_FP_SCALE':
            scale = self._from_qtype.scale / self._to_qtype.scale
            in_abs_zp = self._from_qtype.zero_point.astype(np.int32)
            out_abs_zp = self._to_qtype.zero_point.astype(np.int32)
            if self._to_qtype.bits > self._from_qtype.bits:
                self.zero_adjust = (np.round(-in_abs_zp * scale) + out_abs_zp).astype(np.int32)
            else:
                self.zero_adjust = (-in_abs_zp + np.round(out_abs_zp * 1/scale)).astype(np.int32)

            if len(scale) > 1:
                raise NotImplementedError('multiscale conversion not supported')
            scale = scale[0]
            if self._from_qtype.dtype_bits == 8 and self._to_qtype.dtype_bits == 16:
                # scale Q16 * Q8 OK
                self.scale_adjust = MultMulBiasScaleQType(scale=scale, dtype=np.int16, available_bits=16)
            else:
                self.scale_adjust = MultMulBiasScaleQType(scale=scale, dtype=np.int8, available_bits=8)
        elif self.kernel_type == 'KOP_CONVERT_FL_FP':
            self.scale_adjust = (1/self._to_qtype.scale).astype(np.float32)
            self.zero_adjust = (self._to_qtype.zero_point.astype(np.int32) * self._to_qtype.scale).astype(np.float32)
        elif self.kernel_type == 'KOP_CONVERT_FP_FL':
            self.scale_adjust = (self._from_qtype.scale).astype(np.float32)
            self.zero_adjust = (-self._from_qtype.zero_point.astype(np.int32)).astype(np.float32)
        else:
            raise ValueError(f"strange dtype change in {self.name}")


    @property
    def in_at_size(self):
        return at_bits(self._from_qtype) if self._from_qtype else 32

    @property
    def out_at_size(self):
        return at_bits(self._to_qtype) if self._to_qtype else 32

    @property
    def to_qtype(self) -> QType:
        return self._to_qtype

    @to_qtype.setter
    def to_qtype(self, val: QType):
        if self._to_qtype != val:
            self._to_qtype = val
            self._update()

    @property
    def from_qtype(self):
        return self._from_qtype

    @from_qtype.setter
    def from_qtype(self, val: QType):
        if self._from_qtype != val:
            self._from_qtype = val
            self._update()

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "from_qtype", "to_qtype", "inserted_by_quantizer"
        ] if getattr(self, k)})
        return super_attrs

    @property
    def from_float(self):
        return self.from_qtype is None or self.from_qtype.is_floating

    @property
    def to_float(self):
        return self.to_qtype is None or self.to_qtype.is_floating

    @property
    def float_conversion(self):
        return self.to_float or self.from_float

    @property
    def bit_conversion(self):
        return self.from_qtype.bits != self.to_qtype.bits

    @property
    def same_scale_and_zp(self):
        if self.from_float or self.to_float:
            return None, None
        input_precision = np.float_power(2, -(self.from_qtype.bits - (1 if self.from_qtype.signed else 0)))
        if self.from_qtype.bits > self.to_qtype.bits:
            bit_diff = self.from_qtype.bits - self.to_qtype.bits
            same_scale = np.allclose(
                (self.from_qtype.scale * np.float_power(2, bit_diff)).astype(np.float32), self.to_qtype.scale.astype(np.float32), atol=input_precision)
            same_zeropoint = np.all(
                self.from_qtype.zero_point >> bit_diff == self.to_qtype.zero_point)
        elif self.to_qtype.bits > self.from_qtype.bits:
            bit_diff = self.to_qtype.bits - self.from_qtype.bits
            same_scale = np.allclose(
                (self.to_qtype.scale * np.float_power(2, bit_diff)).astype(np.float32), self.from_qtype.scale.astype(np.float32), atol=input_precision)
            same_zeropoint = np.all(
                self.from_qtype.zero_point == self.to_qtype.zero_point >> bit_diff)
        else:
            same_scale = np.allclose(self.to_qtype.scale.astype(np.float32), self.from_qtype.scale.astype(np.float32))
            same_zeropoint = np.all(self.from_qtype.zero_point == self.to_qtype.zero_point)
        return same_scale, same_zeropoint

    @property
    def same_scale(self):
        return self.same_scale_and_zp[0]

    @property
    def same_zeropoint(self):
        return self.same_scale_and_zp[1]

    @property
    def same_sign(self):
        return self.from_qtype.signed == self.to_qtype.signed

    @property
    def kernel_type(self):
        if self.from_float and self.to_float:
            return "KOP_CONVERT_FL_FL"
        if self.from_float:
            return "KOP_CONVERT_FL_FP"
        if self.to_float:
            return "KOP_CONVERT_FP_FL"
        if self.same_scale and self.same_sign and self.bit_conversion and self.same_zeropoint:
            return 'KOP_CONVERT_FP_FP'
        elif self.same_scale and not self.bit_conversion:
            return 'KOP_CONVERT_FP_FP_ZEROPOINT'
        else:
            return 'KOP_CONVERT_FP_FP_SCALE'

    def get_parameter_size(self):
        return 0

    def is_same_operation_as(self, G, other, allow_reshape_insertion=False):
        return (isinstance(other, QuantizeNode) and
                self.from_qtype == other.from_qtype and
                self.to_qtype == other.to_qtype)

    def get_receptive_field(self, out_dim, **kwargs):
        return out_dim

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        return [in_dims[0].clone()]

    def should_fuse(self, node_set, qrec=None):
        return super().should_fuse(node_set, qrec=qrec) and len(node_set) > 1

    def __str__(self):
        return f"{self.from_qtype} --> {self.to_qtype}"


@cls_op_name('attn_norm')
class AttentionNormNode(NNNodeBase, SingleInputAndOutputMixin):
    def __init__(self, *args, axes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.axes = axes

    def graph_label(self):
        return super().graph_label() + [f'Axes {self.axes}']

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        return [in_dims[0].clone()]

    def get_parameter_size(self):
        return 0

    def __str__(self):
        return f"A {self.axes}"

@cls_op_name('layer_norm')
class LayerNormNode(NNNodeBase, SingleInputAndOutputMixin, SensitiveToOrderMixin):
    def __init__(self, *args, axes=None, complex=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.axes = axes
        self.complex = complex

    def graph_label(self):
        return super().graph_label() + [f'Axes {self.axes}']

    @property
    def can_equalize(self):
        return False

    def get_output_size(self, in_dims, **kwargs):
        return [in_dims[0].clone()]

    def get_parameter_size(self):
        return 0

    def __str__(self):
        return f"A {self.axes}{' complex' if self.complex else ''}"

@cls_op_name('pad')
class PadNode(NNNodeBase, SingleInputAndOutputMixin):

    def __init__(self, name, padding=None, pad_vals=None, mode=None, in_dims_hint=None, out_dims_hint=None):

        super().__init__(
            name,
            in_dims_hint=in_dims_hint,
            out_dims_hint=out_dims_hint)
        self.padding = padding
        self.pad_vals = pad_vals
        self.mode = 'constant' if mode is None else mode

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "padding", "pad_vals"
        ] if getattr(self, k)})
        return super_attrs

    def graph_label(self):
        return super().graph_label() + [f'Pad {self.padding}']

    @property
    def graph_anon_label(self):
        return ['Pad', f'{self.padding}']

    def get_parameter_size(self):
        return 0

    def get_output_size(self, in_dims, **kwargs):
        assert len(in_dims) == 1
        out_dim = in_dims[0].clone()
        for idx, vals in enumerate(self.padding):
            out_dim[idx] += sum(vals)
        return [out_dim]

    @property
    def can_equalize(self):
        return self.mode == 'constant'

    def __str__(self):
        return "PAD {}".format(self.padding)


# pylint: disable=abstract-method

@cls_op_name('noop')
class NoOPNode(NoSizeChangeNodeBase, SingleInputAndOutputMixin, InsensitiveToQuantizationMixin):

    def __init__(self, name, desc=""):
        super().__init__(name)
        self._desc = desc

    def get_parameter_size(self):
        return 0

    @property
    def can_equalize(self):
        return False

    @property
    def no_model_code(self) -> bool:
        return True

    def does_nothing(self, G) -> bool:
        return True

    def compute_load(self):
        return 0

    def __str__(self):
        return "NOOP {}".format(
            self._desc
        )


class UnexecutableNodeBase(NNNodeBase):
    pass


@cls_op_name('UNSUPPORTED')
class UnconvertedOpNode(UnexecutableNodeBase):

    def __init__(self, name, indicated_op_name=None, expected_inputs=None,
                 indicated_outputs=None, info=None, **kwargs):
        super().__init__(name, **kwargs)
        self.info = info
        self.expected_inputs = expected_inputs
        self.indicated_outputs = indicated_outputs
        self.indicated_op_name = indicated_op_name

    def get_output_size(self, in_dims, **kwargs):
        if self.indicated_outputs:
            return self.indicated_outputs
        if len(in_dims) == 1:
            return [in_dims[0]]
        return [Dim.unknown()]

    @property
    def can_equalize(self):
        return False

    def get_parameter_size(self):
        return 0

    def __str__(self):
        return "UNSUPPORTED OP: %s" % self.indicated_op_name


@cls_op_name('UNKNOWN')
class UnknownOpNode(UnexecutableNodeBase):

    def __init__(self, name, info):
        super().__init__(name)
        self.info = info

    def get_output_size(self, in_dims, **kwargs):
        if len(in_dims) == 1:
            return [in_dims[0]]
        return [Dim.unknown()]

    @property
    def can_equalize(self):
        return False

    def get_parameter_size(self):
        return 0

    def __str__(self):
        return "Unknown"

class CanCompressMixin():
    COMPRESSABLE_INPUTS=[1]

    @property
    def can_compress(self):
        return True

    def compress_constants(
            self,
            G,
            bits: int = None,
            min_qsnr: int = None,
            force_sparse=False,
            allow_sparse=True,
            clustering_algo: str = "kmeans"
        ):
        if not self.can_compress:
            raise ValueError(f"node {self.name} of type {self.op_type} cannot compress")
        in_edges =  G.indexed_in_edges(self)
        for node in [in_edges[idx].from_node for idx in self.COMPRESSABLE_INPUTS]:
            if not isinstance(node, ConstantInputNode):
                continue
            G.compress_constant(
                node,
                bits=bits,
                min_qsnr=min_qsnr,
                force_sparse=force_sparse,
                allow_sparse=allow_sparse,
                clustering_algo=clustering_algo
            )
            node.use_compressed = True
