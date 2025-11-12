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


from collections import Counter
from itertools import chain
from typing import Set

import numpy as np

from nntool.generation.code_block import CodeBlock
from nntool.utils.disjoint_reduction import disjoint_continuous_reduction
from nntool.utils.numpy_helpers import compare_dtype_by_class

from .symbol import Constant, ConstantBufferBase, Symbol, Variable, environment

def search_variables(elem):
    if isinstance(elem, Variable):
        return [elem]
#pylint: disable=unidiomatic-typecheck
    if type(elem) == int or type(elem) == float or isinstance(elem, np.ndarray):
        return []
    return chain(*[search_variables(sub_elem) for sub_elem in elem.contents])

@environment({'np': np})
class Function(Symbol):
    def __init__(self, *args, props=None, q=None, nperr=None, **kwargs):
        args = list(args)
        # if string variable names are provided match existing variables or create a new one
        # This must be done before calling the superclass constructor but remember that instance
        # properties such as contents are not valid here
        if any(isinstance(arg, str) for arg in args):
            all_vars = {var.name: var
                        for var in chain(*[search_variables(arg)
                                        for arg in args if not isinstance(arg, str)])}
            for idx, arg in enumerate(args):
                if isinstance(arg, str):
                    if arg in all_vars:
                        args[idx] = all_vars[arg]
                    else:
                        all_vars[arg] = Variable(arg)
                        args[idx] = all_vars[arg]

        # Args are clean. Call the constructor
        super().__init__(*args, **kwargs)

        # Now check - Variables with same name must be the same variable instance
        names = list(
            {object.__hash__(var): var.name for var in search_variables(self)}.values())
        if len(set(names)) != len(names):
            bad_vars = [item[0] for item in filter(
                lambda x: x[1] > 1, Counter(names).items())]
            raise ValueError(
                f'duplicate variable names detected: {" ".join(bad_vars)}')

        self._q = q
        if props is None:
            props = {}
        self._props = props
        self._nperr = nperr

    @property
    def tag(self):
        # _tag is None at construction
        if self._tag is None:
            self._tag = False
            # tag duplicate edges coming from the same node so that a temporary is
            # created for them
            for sym, count in Counter(self.contents).items():
                if count > 1:
                    sym.tag = True
        return self._tag

    @tag.setter
    def tag(self, val):
        self._tag = val

    def __hash__(self):
        return (super().__hash__(), tuple(self._props.items())).__hash__()

    def __eq__(self, other):
        return super().__eq__(other) and self.props == other.props

    @property
    def unbound_variables(self):
        return {var.name: var for var in search_variables(self)}

    @property
    def unbound_shapes(self):
        return (var.shape
                for var in self.unbound_variables.values())

    @property
    def extended_unbound_var_shapes(self):
        max_length = max(len(var.shape)
                         for var in self.unbound_variables.values())
        return {vname: tuple(([1] * (max_length - len(var.shape))) + list(var.shape))
                for vname, var in self.unbound_variables.items()}

    @staticmethod
    def adjust(axes, adjust):
        return tuple(tuple(dim+adjust for dim in axes_group) for axes_group in axes)

    @property
    def axes(self):
        var_shapes = Symbol.extend_shapes(*self.unbound_shapes)
        axes = disjoint_continuous_reduction(set(frozenset(idx for idx, dim in enumerate(
            shape) if dim != 1) for shape in var_shapes))
        return tuple(sorted([tuple(x) for x in axes]))

    def vars_to_axes(self, axes=None):
        if axes is None:
            axes = self.axes
        return {vname: tuple(axis for axis in axes if all(shape[dim] > 1 for dim in axis))
                for vname, shape in self.extended_unbound_var_shapes.items()}

    def axes_sizes(self, axes=None):
        if axes is None:
            axes = self.axes
        shape = Symbol.broadcast(*self.unbound_shapes)
        return {axis: int(np.prod([shape[x] for x in axis])) for axis in axes}

    @property
    def shape(self):
        if not self._shape:
            self._shape = tuple(self.calculate_shape())
        return self._shape

    @property
    def props(self):
        return self._props

    @property
    def q(self):
        return self._q

    @property
    def variable_quantization(self):
        qrecs = {}
        for sym in self._contents:
            if isinstance(sym, (Variable, Function)):
                qrecs.update(sym.variable_quantization)
        return qrecs

    @property
    def ops(self):
        ops = sum(sym.ops for sym in self._contents)
        return ops + 1

    @property
    def dtypes_in_use(self) -> Set[type]:
        if self.dtype is not None:
            res = {self.dtype}
        else:
            res = set()
        for elem in self.contents:
            if isinstance(elem, Function):
                res |= elem.dtypes_in_use
            elif elem.dtype is not None:
                res.add(elem.dtype)
        return res

    def _eval(self, *args, **kwargs):
        if all(isinstance(arg, Constant) for arg in args):
            if self._nperr:
                save_np_err = np.geterr()
                np.seterr(**self._nperr)
            val = self._impl(*[arg.value for arg in args], **kwargs)
            if self._nperr:
                np.seterr(**save_np_err)
            if not compare_dtype_by_class(val.dtype, self.dtype):
                raise ArithmeticError(
                    f"Expression {self.name} evaluated to incorrect dtype")
            new_kwargs = {
                'dtype': self.dtype,
                'shape': val.shape,
                'name': self.name,
                'qrec': self.qrec
            }
            new_kwargs.update(kwargs)
            return Constant(val,
                            **new_kwargs)
        return self.clone_with(*args)

    @property
    def is_constant(self):
        return all(sym.is_constant for sym in self._contents)

    def _extract_constants(self, other, constants=None) -> bool:
        for scont, ocont in zip(self.contents, other.contents):
            scont.extract_constants(ocont, constants=constants)

    def _equivalent(self, other) -> bool:
        # function is probably equivalent if it has the same class
        if self.__class__ != other.__class__:
            return False
        if len(self.contents) != len(other.contents):
            return False
        if not all(scont.equivalent(ocont) for scont, ocont in zip(self.contents, other.contents)):
            return False
        if not all(getattr(self, prop, None) == getattr(other, prop, None) for prop in self.COPY_PROPS):
            return False
        return True

    def _impl(self, *args, **kwargs):
        raise NotImplementedError('_impl has not been overriden')

    def _resolve(self, **kwargs):
        contents = [elem.resolve(**kwargs)
                    for elem in self._contents]
        return self._eval(*contents, **kwargs)

    def _calculate(self, calculate_ranges=False, track_results=None, dequantize_results=False, **kwargs):
        contents = [elem.calculate(calculate_ranges=calculate_ranges,
                                   track_results=track_results,
                                   dequantize_results=dequantize_results,
                                   **kwargs)
                    for elem in self._contents]
        res = self._eval(*contents, **kwargs)
        if calculate_ranges:
            self.control.add_stat(self, res.value)
        if track_results is not None:
            if self.qrec is not None and dequantize_results:
                track_results[self.name] = self.qrec.dequantize(
                    res.value.copy())
            else:
                track_results[self.name] = res.value.copy()
        return res

    def __call__(self, *args, substitute=False, **kwargs):
        val = self._resolve(
            **kwargs) if substitute else self._calculate(**kwargs)
        if isinstance(val, Constant):
            return val.value
        return val

    def call_with_constants(self, *args):
        # TODO - Nasty hack to pass test_microsp19
        save_dtype = self._dtype
        if save_dtype:
            self._dtype = np.float32
        args = [np.atleast_1d(arg).astype(np.float32) for arg in args]
        res = self._impl(*args)
        if save_dtype:
            self._dtype = save_dtype
        return res

    def calculate_shape(self):
        self._shape = self.broadcast(
            *(elem.calculate_shape() for idx, elem in enumerate(self._contents) if not isinstance(elem, ConstantBufferBase)))
        return self._shape

    def py_expr(self, *args, **kwargs) -> str:
        return self._py_expr(*(arg.py_expr(**kwargs) for arg in self._contents), **kwargs)

    def _collect_globals(self) -> dict:
        global_dict = self.ENVIRONMENT or {}
        for elem in self._contents:
            global_dict.update(elem.collect_globals())
        return global_dict

    @property
    def c_expr_func(self):
        return self._c_expr

    @property
    def py_compiled_lambda(self):
        global_dict = self.collect_globals()
# pylint: disable=eval-used
        return eval(self.py_lambda, global_dict)

    def c_expr(self, *args, **kwargs) -> str:
        return self._c_expr(*(arg.c_expr(*args, **kwargs) for arg in self._contents))

    def c_block(self, code_block=None, tags=None, with_comment=False, **kwargs):
        if code_block is None:
            code_block = CodeBlock()
        if tags is not None:
            args = []
            # func could be called with duplicated edge. Only evaluate it once.
            # if arg is duplicated (hash is the same or equals) then repeat same
            # arg since name could be different. Only Variable symbols have the
            # name in __hash__ __eq__
            # qrec is included in hash so differently quantized versions of the
            # same thing will be treated as different
            contents_refs = {arg: None for arg in self._contents}
            for arg in self._contents:
                if contents_refs[arg] is None:
                    arg.c_block(code_block=code_block, tags=tags,
                                with_comment=with_comment, **kwargs)
                    contents_refs[arg] = arg
                else:
                    arg = contents_refs[arg]
                if arg.tag:
                    if arg in tags:
                        args.append(tags[arg])
                    else:
                        name = tags.get(arg, f'{self.SYMBOL_PREFIX}{arg.name}')
                        if isinstance(name, tuple):
                            name = name[0].c_expr()
                        args.append(name)
                else:
                    args.append(code_block.lines.pop(-1).strip())
            if self.tag:
                if self.comment and with_comment:
                    code_block.write(f'// {self.comment}')
                name = tags.get(
                    self, f'{self.ctype} {self.SYMBOL_PREFIX}{self.name}')
                if isinstance(name, tuple):
                    name = name[0].c_expr(
                        dtype=name[0].dtype, declare=name[1], **kwargs)
                code_block.write(f'{name} = {self._c_expr(*args)};')
            else:
                code_block.write(f'{self._c_expr(*args)}')
        else:
            code_block.write(self.c_expr(*args, **kwargs))
        return code_block

    @property
    def py_lambda(self) -> str:
        return "lambda %s: %s" % (",".join("%s=None" % (var) for var in self.unbound_variables), self.py_expr())

    def c_assignment(self, var_name) -> str:
        return "%s=%s;" % (var_name, self.c_expr())
