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

import re
import traceback
from typing import Mapping, Tuple, Union

import numpy as np
import onnx
from onnx import defs, helper, numpy_helper, shape_inference
from onnx.helper import make_opsetid

from nntool.graph.dim import Dim
from nntool.graph.matches.matchers.duplicate_constants import \
    MatchDuplicateConstants
from nntool.graph.nngraph import NNGraph
from nntool.graph.types import ConstantInputNode
from nntool.graph.types.base import NNEdge
from nntool.importer.common.clean_dangling_nodes import clean_dangling_nodes
from nntool.importer.common.propagate_qrecs import propagate_qrecs
from nntool.quantization.new_qrec import QRec
from nntool.quantization.qtype import QType
from nntool.quantization.quantization_set import QuantizationSet

from ..common.provisional_dim import ProvisionalDim
from ..importer_base import ImporterBase
from .common import logger
from .common.handler_helper import get_all_backend_handlers
from .common.onnx_node import OnnxNode
from .common.sequence_container import SequenceContainer

# pylint: disable=E1101


class OnnxImporter(ImporterBase):
    def __init__(self, *args, **kwargs) -> None:
        super(OnnxImporter, self).__init__(*args, **kwargs)
        self._name_cache = None
        self._handlers = None

    def create_graph(self, model, filename, opts) -> NNGraph:
        opts = self.get_opts(opts)

        # onnx.checker.check_model(model)
        try:
            model = shape_inference.infer_shapes(model)
        except Exception as ex:
            msg = "\n".join(f">   {line}" for line in str(
                ex).split("\n") if line)
            logger.warning('shape inference failed on onnx graph. '
                           f'This may not affect import.\nONNX runtime error was:\n{msg}')

        self._name_cache = {}
        if model.ir_version < 3:
            opset_import = [make_opsetid(defs.ONNX_DOMAIN, 1)]
        else:
            opset_import = model.opset_import
        G = NNGraph(filename=filename,
                    name=opts.get('name', None),
                    old_dsp_lib=opts.get('old_dsp_lib', True))
        G, qrecs, qopts = self._import_onnx_model(
            G, model.graph, opset_import, opts)
        G.add_dimensions(quiet=True)
        if opts.get("fusions"):
            fusions = [opts.get("fusions")] if isinstance(opts.get("fusions"), str) else opts.get("fusions")
            for match in fusions:
                G.fusions(match)
        if qrecs:
            propagate_qrecs(G, qrecs)
            qset = QuantizationSet()
            qset.update(qrecs)
            qset.scheme_priority = ['SQ8']
            qset.schemes_present = {'scaled'}
            qset.node_options = qopts
            G.quantization = qset
            try:
                G.quantize(use_v3=opts.get('use_v3_quantizer'))
            except Exception as ex:
                logger.warning(
                    f'unable to import quantization from FakeQuantize nodes correctly - {ex}')

        clean_dangling_nodes(G)
        MatchDuplicateConstants().match(G)
        G.add_dimensions(quiet=True)
        return G

    def _update_qrecs(self, G, qrecs, all_nodes, ranges_dict, qopts):
        for val in all_nodes.values():
            if not val:
                continue
            node, idx, _, qtype = val
            if qtype is None and node.name not in ranges_dict.keys():
                continue
            if node.name not in G:
                continue
            nid = node.name
            qrec = qrecs.get(nid)
            if not qrec:
                in_qs = [None] * G.num_in_edges(node)
                out_qs = [None] * len(G.indexed_out_edges(node))
                qrec = QRec.scaled(in_qs=in_qs, out_qs=out_qs)
                qrecs[nid] = qrec

            if node.name in ranges_dict.keys():
                out_min, out_max = ranges_dict[node.name]["range"]
                dtype = ranges_dict[node.name].get("dtype", np.int8)
                bits = ranges_dict[node.name].get("bits", 8)
                channel = ranges_dict[node.name].get("per_channel", None)
                qopt = qopts.setdefault(
                    nid, {'output_size': [None] * len(G.indexed_out_edges(node))})
                qopt['output_size'][idx] = bits
                qtype = QType.from_min_max_sq(
                    out_min, out_max, dtype=dtype, bits=bits, quantized_dimension=channel)
            qrec.out_qs[idx] = qtype

    def _import_onnx_model(self, G, graph, opset, opts):
        self._handlers = self._get_handlers(opset)
        all_nodes = {}
        constants = self._get_initializers(G, graph.initializer)
        all_nodes.update(constants)

        substitutions={
            'batch': None,
            'N': None,
            'n': None,
            'batch_size': None
        }
        extra = opts.get('substitutions')
        if extra:
            substitutions.update(extra)

        inputs = self._get_input_nodes(G, graph.input, constants,
                                       batch_hint=opts.get('batch_hint', None),
                                       substitutions=substitutions,
                                       fixed_inputs=opts.get(
                                           'fixed_inputs', {}),
                                       input_shapes=opts.get('input_shapes', {}),
                                       set_name=opts.get('use_onnx_names'))
        all_nodes.update(inputs)
        qrecs = {}
        qopts = {}
        outputs = self._get_output_nodes(
            G, graph.output, substitutions=substitutions,
            set_name=opts.get('use_onnx_names'),
            extra_outputs=opts.get('extra_outputs'))
        shapes = {elem.name: elem.type for elem in graph.value_info}
        self._import_nodes(
            G, graph, self._handlers, all_nodes, outputs,
            opts=opts, qrecs=qrecs, shapes=shapes, qopts=qopts)
        self._update_qrecs(G, qrecs, all_nodes,
                           opts.get('ranges_dict', {}), qopts)
        return G, qrecs, qopts

    def import_subgraph(self, G, graph, opts, all_nodes=None, add_outputs=True, in_outs=None):
        if all_nodes is None:
            all_nodes = {}
        constants = self._get_initializers(G, graph.initializer)
        all_nodes.update(constants)
        substitutions={
            'batch': None,
            'N': None,
            'n': None,
            'batch_size': None
        } 
        substitutions.update(opts.get('substitutions', {}))
        inputs = self._get_input_nodes(G, graph.input, constants,
                                       batch_hint=opts.get('batch_hint', None),
                                       substitutions=substitutions,
                                       set_name=True,
                                       dont_overwrite=all_nodes)
        all_nodes.update(inputs)
        qrecs = {}
        if add_outputs:
            outputs = self._get_output_nodes(
                G,
                graph.output,
                substitutions=substitutions,
                set_name=True,
                in_outs=in_outs,
                all_nodes=all_nodes)
        else:
            outputs = {}
        self._import_nodes(
            G, graph, self._handlers, all_nodes, outputs,
            opts=opts, qrecs=qrecs)
        self._update_qrecs(G, qrecs, all_nodes, {}, {})
        return G, qrecs

    @staticmethod
    def _validate_name(name):
        return re.sub(r'\W|^(?=\d)', '_', name)

    @staticmethod
    def _get_dim_from_shape(onnx_shape):
        return Dim.unnamed([d.dim_value for d in onnx_shape.dim
                            if (d.dim_value > 0 and d.dim_param == "")])

    def _get_handlers(self, opset):
        opset = opset or [make_opsetid(
            defs.ONNX_DOMAIN, defs.onnx_opset_version())]
        opset_dict = dict([(o.domain, o.version) for o in opset])
        return get_all_backend_handlers(opset_dict)

    @staticmethod
    def _get_numpy_array(val):
        val = numpy_helper.to_array(val)
        if val.shape == ():
            val = val.reshape([1])
        return val

    def _get_initializers(self, _, initializer):
        return {
            init.name: (
                ConstantInputNode(
                    f'constant_{self._validate_name(init.name)}',
                    dims=Dim.unnamed(init.dims),
                    value=self._get_numpy_array(init),
                    imported_dtype=self.get_onnx_tensor_dtype(init)),
                0,
                ProvisionalDim(init.dims),
                None
            )
            for init in initializer}

    @staticmethod
    def get_onnx_tensor_dtype(onnx_tensor: Union[onnx.ValueInfoProto, onnx.TensorProto]) -> np.dtype:
        if isinstance(onnx_tensor, onnx.TensorProto):
            onnx_type = onnx_tensor.data_type
        else:
            onnx_type = onnx_tensor.type.tensor_type.elem_type
        try:
            return helper.tensor_dtype_to_np_dtype(onnx_type)
        except KeyError:
            return None

    @staticmethod
    def get_onnx_shape(
        onnx_tensor: Union[onnx.ValueInfoProto, onnx.TensorProto],
        substitutions: Mapping[str, int]) -> Tuple[int]:
        if isinstance(onnx_tensor, onnx.ValueInfoProto):
            onnx_tensor = onnx_tensor.type.tensor_type
        shape = []
        for dim in onnx_tensor.shape.dim:
            if dim.dim_value:
                shape.append(dim.dim_value)
            else:
                shape.append(substitutions.get(dim.dim_param, dim.dim_param))

        return shape

    def _get_input_nodes(self, G, inputs, constants, batch_hint=None,
                         substitutions=None, set_name=False, fixed_inputs=None, input_shapes=None,
                         dont_overwrite=None):
        if fixed_inputs is None:
            fixed_inputs = {}
        if input_shapes is None:
            input_shapes = {}
        if substitutions is None:
            substitutions = {}
        prov_dims = {}
        res = {}
        for inp_idx, inp in enumerate(inputs):
            if inp.name in fixed_inputs:
                val = fixed_inputs[inp.name]
                if not isinstance(val, np.ndarray):
                    val = np.atleast_1d(val)
                res[inp.name] = (
                    ConstantInputNode(
                        f'constant_{self._validate_name(inp.name)}',
                        dims=Dim.unnamed(val.shape),
                        value=val,
                        meta={
                            'onnx_name': inp.name,
                            'onnx_outputs': [inp.name],
                            'onnx_shape': self.get_onnx_shape(inp, substitutions)
                        },
                        imported_dtype=val.dtype),
                    0,
                    ProvisionalDim(val.shape),
                    None
                )
                continue

            if inp.name in constants:
                continue

            input_rank = len(inp.type.tensor_type.shape.dim)
            # set input_shapes are priority over all except batch_hint
            shape = input_shapes[inp.name].copy() if inp.name in input_shapes else [
                False] * input_rank
            input_shape = ", ".join([
                dim.dim_param
                if not dim.dim_value
                else str(dim.dim_value)
                for dim in inp.type.tensor_type.shape.dim])

            if len(shape) != input_rank:
                raise ValueError(f'attempt to override shape for {inp.name} failed. Input shape is [{input_shape}]. '
                                 f'Override shape is {input_shapes[inp.name]}')
            unknown_dimensions = []
            for idx, dim in enumerate(inp.type.tensor_type.shape.dim):
                # batch_hint wins
                if batch_hint == idx:
                    shape[idx] = None
                elif dim.dim_value:  # dim has real value
                    # nasty hack here to allow Nulling the batch dim
                    if shape[idx] is False or (idx != 0 and shape[idx] is None):  # if not set yet
                        shape[idx] = dim.dim_value
                elif dim.dim_param in substitutions:  # dim is a name that has a substitution
                    if shape[idx] is False:
                        shape[idx] = substitutions[dim.dim_param]
                elif not dim.dim_param:  # dim_value and dim_param are not set
                    if shape[idx] is False:
                        logger.info(f'{inp.name} dimension {idx} has neither value nor value name.'
                                    ' Assuming that this is batch dimension.')
                        shape[idx] = None
                elif shape[idx] is False:  # Dim will cause an error. Needs to be specified
                    unknown_dimensions.append((idx, dim.dim_param))
            if unknown_dimensions:
                if len(unknown_dimensions) == 1 and unknown_dimensions[0][0] == 0:
                    shape[0] = None
                    logger.info(f'{inp.name} dimension 0 has value name {unknown_dimensions[0][1]}.'
                                ' Assuming that this is batch dimension.')
                else:
                    plurals = ('this', '') if len(
                        unknown_dimensions) == 1 else ('these', 's')
                    unknown_dimensions = ", ".join(dim[1] for dim in unknown_dimensions)
                    raise ValueError(
                        f'{inp.name} has unknown dimension{plurals[1]} {unknown_dimensions}. '
                        f'Input shape is [{input_shape}]. '
                        f'Define {plurals[0]} dimension{plurals[1]} using the substitutions option.')
            # if input is n, c, h, w with c 1 or 3 assume image
            if (len(shape) == 4 and
                (shape[1] == 1 or shape[1] == 3) and
                    shape[0] == 1):
                shape[0] = None
            prov_dims[inp_idx] = ProvisionalDim(shape)

        hints = {
            idx: (['c', 'h', 'w'] if (len(dim.shape) == 4 and
                                      (dim.shape[1] == 1 or dim.shape[1] == 3) and
                                      dim.shape[0] is None)
                  else None)
            for idx, dim in prov_dims.items()
        }
        res.update({
            inp.name: (
                G.add_input(Dim.unnamed(prov_dims[idx].known_shape).apply_naming_hints(hints[idx]),
                            in_dims_hint=[hints[idx]] if hints[idx] else None,
                            out_dims_hint=[hints[idx]] if hints[idx] else None,
                            imported_dtype=self.get_onnx_tensor_dtype(inp),
                            meta={
                                'onnx_name': inp.name,
                                'onnx_outputs': [inp.name],
                                'onnx_shape': self.get_onnx_shape(inp, substitutions)
                            },
                            name=inp.name if set_name else None),
                0,
                prov_dims[idx],
                None
            )
            for idx, inp in enumerate(inputs) if inp.name not in constants and inp.name not in fixed_inputs and (not dont_overwrite or inp.name not in dont_overwrite)
        })
        return res

    def _get_output_nodes(self, G: "NNGraph", outputs, substitutions=None, set_name=False, in_outs=None, all_nodes=None, extra_outputs: Mapping=None):
        if in_outs is None:
            in_outs = set()
        names = [
            f'{output.name}_out' if output.name in in_outs else output.name for output in outputs
        ]
        outputs = {
            names[idx]: (
                G.add_output(
                    name=names[idx] if set_name else None,
                    meta={
                        'onnx_name': output.name,
                        'onnx_outputs': [output.name],
                    }
                ),
                0,
                ProvisionalDim.from_onnx_shape(
                    output.type.tensor_type.shape, substitutions=substitutions),
                None
            )
            for idx, output in enumerate(outputs)}
        if extra_outputs:
            outputs.update({
                onnx_name: (
                    G.add_output(
                        name=nntool_name,
                        meta={
                            'onnx_name': onnx_name,
                            'onnx_outputs': [onnx_name],
                        }
                    ),
                    0,
                    None,
                    None
                )
            for onnx_name, nntool_name in extra_outputs.items()})
        # connect in_outs - these are used in loop bodies.
        for name in in_outs:
            # The input may be aliased
            if name in all_nodes:
                input_rec = all_nodes[name]
            else:
                input_rec = (G[name], 0)
            G.add_edge(NNEdge(from_node=input_rec[0], from_idx=input_rec[1], to_node=G[f'{name}_out']))
        return outputs

    def _node_name(self, node):
        name = hasattr(node, 'name') and getattr(node, 'name')
        if name:
            return self._validate_name(name)
        if len(node.output) > 1:
            count = self._name_cache.get(node.op_type)
            count = count + 1 if count is not None else 0
            self._name_cache[node.op_type] = count
            return "%s_%s" % (node.op_type, count)
        return "%s_%s" % (node.op_type, self._validate_name(node.output[0]))

    # Non functional node sorting to work around networks with bad node order
    # Shouldn't be necessary
    # def _walk_nodes(self, in_name, nodes_by_input, seen):
    #     seen.add(in_name)
    #     nodes = []
    #     if in_name not in nodes_by_input:
    #         return nodes
    #     for node in nodes_by_input[in_name]:
    #         if not all(inp in seen for inp in node.input):
    #             continue
    #         nodes.append(node)
    #         for out_name in node.output:
    #             nodes.extend(self._walk_nodes(out_name, nodes_by_input, seen))
    #     return nodes

    # def _sort_nodes(self, nodes, used_tensors):
    #     nodes_by_output = {output: node for node in nodes for output in node.output}
    #     nodes_by_input = {}
    #     for node in nodes:
    #         for inpname in node.input:
    #             in_nodes = nodes_by_input.setdefault(inpname, [])
    #             in_nodes.append(node)
    #     out_names = set(nodes_by_output.keys())
    #     start_names = (used_tensors|set(nodes_by_input.keys())) - out_names
    #     nodes = []
    #     seen = set()
    #     for in_name in start_names:
    #         nodes.extend(self._walk_nodes(in_name, nodes_by_input, seen))
    #     return nodes

    def _import_nodes(self, G, graph, handlers, all_nodes, outputs, **kwargs):
        used_tensors = set(all_nodes.keys()) | set(outputs.keys()) | set.union(*(set(node.input)
                                                                                 for node in graph.node))
        used_tensors.discard('')
        vars_dict = {}
        name_cache = set()
        banned_inputs = set()
        opts = kwargs.get('opts', {})
        substitute_inputs = opts.get('substitute_inputs', {})
        substitute_outputs = opts.get('substitute_outputs', {})
        extra_outputs = set(opts.get('extra_outputs', {}))
        for node in graph.node:
            valid_name=self._node_name(node)
            if any(inp in banned_inputs|extra_outputs for inp in node.input):
                logger.warning(
                    f'{valid_name} has an input from a node that was not imported - skipping')
                banned_inputs.update(node.output)
                continue
            if valid_name in substitute_inputs:
                handler = handlers['__internal.gwt.ai'].get('DummyInput', None)
            elif valid_name in substitute_outputs:
                handler = handlers['__internal.gwt.ai'].get('DummyOutput', None)
            else:
                handler = handlers[node.domain].get(
                    node.op_type, None) if node.domain in handlers else None
            if (handler and handler.CONSTANT_ONLY and
                not all(isinstance(all_nodes[inp_name][0], ConstantInputNode)
                        for inp_name in node.input)):
                logger.warning(
                    f'{valid_name} uses ONNX operator "{node.op_type}" domain '
                    f'"{node.domain}" which is not currently supported in the Autotiler kernels. '
                    'It may be eliminated by graph optimisations')
            if not handler:
                handler = handlers['__extensions'].get(node.op_type, None)
                if not handler:
                    logger.warning(
                        f'{valid_name} uses ONNX operator "{node.op_type}" domain '
                        f'"{node.domain}" which is not currently supported')
                    logger.warning(
                        f"{valid_name} - creating outputs at this node's inputs")
                    self.truncate_graph(G, all_nodes, banned_inputs, node)
                    continue
            onode = OnnxNode(node, name_cache=name_cache)
            try:
                params = handler.handle(onode, all_nodes=all_nodes, vars_dict=vars_dict,
                                        G=G, valid_name=valid_name, onnx_graph=graph,
                                        onnx_graph_outputs=outputs,
                                        used_tensors=used_tensors, importer=self, **kwargs)
                if params:
                    params.meta['onnx_name'] = node.name
                    params.meta['onnx_outputs'] = tuple(node.output)
            except (NotImplementedError, ValueError) as ex:
                if kwargs['opts']['raise_import_errors']:
                    logger.warning("Import the model with raise_import_errors=False to ignore these errors \
                                   (the model will not be fully compatible with the original model)")
                    raise ex
                logger.warning(f'Error importing {valid_name} {ex}')
                traceback.print_exc()
                self.truncate_graph(G, all_nodes, banned_inputs, node)
                continue

            if params is None:
                continue

            for out_name in node.output:
                output = outputs.get(out_name)
                if not output:
                    continue
                # extra this from all nodes since some handlers add multiple nodes
                producer = all_nodes[out_name]
                G.add_edge(NNEdge(from_node=producer[0],
                                  to_node=output[0],
                                  from_idx=producer[1],
                                  to_idx=output[1]))
        banned_outputs = banned_inputs.intersection(set(outputs))
        for output_name in banned_outputs:
            output_node = outputs[output_name][0]
            logger.warning(f'removing unused output {output_node.name}')
            G.remove(output_node)

    def truncate_graph(self, G, all_nodes, banned_inputs, node):
        for inp_name in node.input:
            if inp_name not in all_nodes:
                continue
            producers = all_nodes[inp_name]
            if isinstance(producers[0], ConstantInputNode):
                continue
            if isinstance(producers, SequenceContainer):
                producers = producers.inputs
            else:
                producers = [producers]

            for producer in producers:
                output = G.add_output(name=G.unique_name(
                                f'Input_{self._validate_name(inp_name)}_to_{self._node_name(node)}'))
                G.add_edge(NNEdge(from_node=producer[0],
                                              to_node=output,
                                              from_idx=producer[1]))
        banned_inputs.update(node.output)
