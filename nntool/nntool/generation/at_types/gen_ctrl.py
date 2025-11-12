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

from abc import ABC, abstractmethod
from typing import Sequence
from nntool.generation.code_block import CodeBlock
from nntool.utils.option_list import OptionList

# char TileOrientation;	        /* Set Tiling orientation TILE_HOR TILE_VER */
# char ParallelFeatures;	    /* Parallelize along channels */
# char ForceDPconv;    	        /* Forces double precision convolution*/
# char UseHwCE;		            /* Enable HW CE */
# AT_PadType PadType;	        /* Control padding strategy */
# char EnableIm2Col;	        /* Enable mat mul based convolution when feasible */
# char ReluN;		            /* if != -1 Overides 6 as a default value for ReLUN */
# char MulBiasScalar;	        /* if != -1 Overides default non scalar for MulBias convolutions */
# char In_L3;		            /* if != 0 In (or In1) forced to be in L3 memory */
# char Filter_L3;	            /* if != 0 Filter (or In2)  forced to be in L3 memory */
# char Bias_L3;	                /* if != 0 Bias forced to be in L3 memory */
# char Out_L3;	                /* if != 0 Out forced to be in L3 memory */
# char Scale_L3;	            /* if != 0 Scale forced to be in L3 memory */
# char ScaleN_L3;	            /* if != 0 ScaleN forced to be in L3 memory */
# char RNNUseHardActivation;    /* if != -1 Overides the usage of HARD activations in
#                                  RNNs/LSTMs Generator (default use Hard ones) */
# char RNNSameInStateScales;    /* if != -1 Overides the RNNs/LSTMs input and state
#                                  Quantization handling (default they must be the same) */

class GenCtrlStruct(ABC):
    @abstractmethod
    def gen_struct_decl(self, code_block: CodeBlock, name: str) -> None:
        pass    

class GenActivationExtraArgs(GenCtrlStruct):
    def __init__(self, args: Sequence) -> None:
        self._args = args

    def gen_struct_decl(self, code_block: CodeBlock, name: str) -> None:
        args = [f'{{"{arg[0]}", {arg[1]}, {arg[2]}}}' for arg in self._args]
        code_block.write(f'CNN_ExtraActivationArgs_T {name} = {{{len(args)}, {{{",".join(args)}}}}};')

def gen_ctrl_call(api, op, val, code_block):
    if isinstance(val, str):
        val = 'AT_OPT_VAL("%s")' % val
    elif isinstance(val, bool):
        val = val and 'AT_OPT_ON' or 'AT_OPT_OFF'
    elif isinstance(val, int):
        val = 'AT_OPT_VAL(%s)' % val
    else:
        raise ValueError()

    code_block.write('{}({}, {});', api, op, val)


def gen_kernel_ctrl(op, val, code_block):
    gen_ctrl_call('AT_SetKernelCtrl', op, val, code_block)


def gen_graph_ctrl(op, val, code_block):
    gen_ctrl_call('AT_SetGraphCtrl', op, val, code_block)

CTRL_FEATURES = {
    "TILEORIENTATION": int,
    "PARALLELFEATURES": int,
    "FORCEDPCONV": int,
    "USEHWCE": int,
    "PADTYPE": int,
    "ENABLEIM2COL": int,
    "RELUN": int,
    "RELUM": int,
    "MULBIASSCALAR": int,
    "RELUNNONORM": int,
    "RNN_USE_HARDACT": int,
    "RNN_SAME_INOUT_SCALE": int,
    "HWC": int,
    "INPUT_DATASIZE": int,
    "OUTPUT_DATASIZE": int,
    "GATE_PRENORM": int,
    "FLOAT_DUMP": int,
    "MFCC_LOG_OFFSET": int,
    "EXPLICIT_PAD_CONV": int,
    "EXPLICIT_PAD_POOL": int,
    "CUSTOM_ACTIVATION_NAME": str,
    "CUSTOM_ACTIVATION_INFOS": int,
    "EXTRA_ACTIVATION_ARGS": GenActivationExtraArgs,
    'COMPRESSED_INPUT_BITS': int,
    "FORCE_NE16_FULL_TILE": int,
    'NE16_SET_BIAS': int,
    'INTERNAL_DATASIZE': int,
    'RESIZE_HSCALE': int,
    'RESIZE_WSCALE': int,
    'ARG_DTYPE': int,
}

KER_VALID_OPTIONS = {
    "KER_OPT_BUFFER_PROMOTE": int,
    "KER_OPT_PRIVILEGE_MIN_MEMORY": int,
}

class GenCtrl(OptionList):
    PREFIX = "gen_ctrl_"

    def __init__(self, options, cname=None, **kwargs):
        self._cname = cname
        val_opts = CTRL_FEATURES
        val_opts.update(KER_VALID_OPTIONS)
        super(GenCtrl, self).__init__(valid_options=val_opts, **kwargs)
        if options is not None:
            self.extend(options, name_filter=lambda name: name in val_opts)

    @property
    def is_unmodified(self):
        return len(self) == 0

    @property
    def prefixed_cname(self):
        return self.PREFIX + self._cname

    @property
    def ctrl_name(self):
        if self.is_unmodified:
            return "0"

        return "&{}".format(self.prefixed_cname)

    @property
    def cname(self):
        return self._cname

    @cname.setter
    def cname(self, val):
        self._cname = val

    def keropts_on_off(self, on):
        return [opt for opt, val in self.items() if opt in KER_VALID_OPTIONS and val == on]

    def keropts_string(self, opts):
        return "|".join(opts) if len(opts) > 0 else "KER_OPT_NONE"

    def keropts_code(self, code_block, reset=False):
        on_opts = self.keropts_on_off(True)
        off_opts = self.keropts_on_off(False)
        if len(on_opts) + len(off_opts):
            if reset:
                code_block.write(
                    f'SetKernelOpts({self.keropts_string(off_opts)}, {self.keropts_string(on_opts)});\n\n')
            else:
                code_block.write(
                    f'SetKernelOpts({self.keropts_string(on_opts)}, {self.keropts_string(off_opts)});')

    def keropts_code_set(self, code_block):
        self.keropts_code(code_block, reset=False)

    def keropts_code_reset(self, code_block):
        self.keropts_code(code_block, reset=True)

    def keropts_only(self):
        return all([a in KER_VALID_OPTIONS.keys() for a in self.keys()])

    def gen_ctrl_decl(self, code_block):
        if self.keropts_only():
            return

        code_block.write(f'CNN_GenControl_T {self.prefixed_cname};')
        code_block.write(f'CNN_InitGenCtrl({self.ctrl_name});')
        for name, val in self.items():
            if name in KER_VALID_OPTIONS.keys():
                continue
            if self.valid_options[name] == int:
                code_block.write(f'CNN_SetGenCtrl({self.ctrl_name}, "{name.upper()}", AT_OPT_VAL({val}));')
            elif self.valid_options[name] == str:
                code_block.write(f'CNN_SetGenCtrl({self.ctrl_name}, "{name.upper()}", "{val}");')
            elif isinstance(val, GenCtrlStruct):
                struct_var_name = f'{self.prefixed_cname}_{name.lower()}'
                val.gen_struct_decl(code_block, struct_var_name)
                code_block.write(f'CNN_SetGenCtrl({self.ctrl_name}, "{name.upper()}", &{struct_var_name});')
            else:
                raise NotImplementedError()
