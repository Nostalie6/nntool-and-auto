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

import numpy as np
from nntool.graph.types.dsp_preprocessing import MFCCPreprocessingNode
import logging

from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge,
                                 GNodeArgNode, Imm, NodeBindingList)
from nntool.generation.generators.general.autotiler_kernel import NewAutoTilerKernel
from nntool.generation.generators.generator_base import GeneratorBase, paramstype
from nntool.generation.generators.helpers.in_out_bindings_mixin import \
    InOutBindingsMixin
from nntool.graph.types import RFFT2DPreprocessingNode, IRFFT2DPreprocessingNode
from bfloat16 import bfloat16

LOG = logging.getLogger(__name__)

DSP_DTYPE = {
    np.int16: "FIX16",
    np.int32: "FIX16",
    np.uint32: "FIX16",
    bfloat16: "BFLOAT16",
    np.float16: "IEEE16",
    np.float32: "FLOAT32",
}

@paramstype(RFFT2DPreprocessingNode, IRFFT2DPreprocessingNode)
class GenRfftParameters(GeneratorBase):
    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.bindings.append(
            CommentBindingList(
                f"Node {cname} input_q {qrec.in_qs[0].q} window_q {qrec.in_qs[1].q} fft_twiddles_q {qrec.in_qs[2].q} rfft_twiddles {qrec.in_qs[4].q} -> out_q {qrec.out_qs[0]}")
        )
        binding_list = [
            GNodeArgEdge(in_eparams[0]),
            GNodeArgEdge(out_eparams[0], "GNA_OUT")
        ]
        if node.output_complex_stft:
            binding_list.append(GNodeArgEdge(out_eparams[1], "GNA_OUT"))
        binding_list.extend([
            GNodeArgEdge(in_eparams[2]),
            GNodeArgEdge(in_eparams[4]),
            GNodeArgEdge(in_eparams[3])
        ])
        if node.win_fn:
            binding_list.append(GNodeArgEdge(in_eparams[1]))

        gen.bindings.append(NodeBindingList(cname, *binding_list, node_weight=node.at_options.sort_node_weight))
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams
        if qrec.in_qs[0].dtype in [bfloat16, np.float16, np.float32] and (not gen.G.old_dsp_lib):
            fft_kernel_gen = RFFTKernelForward if isinstance(node, RFFT2DPreprocessingNode) else RFFTKernelInverse
        else:
            fft_kernel_gen = QRFFTKernelForward if isinstance(node, RFFT2DPreprocessingNode) else QRFFTKernelInverse
        gen.kernels.append(fft_kernel_gen(cname, node, qrec))
        return True


class RFFTKernelBase(NewAutoTilerKernel):

    def __init__(self, cname, params, qrec, gen_ctrl=None, **kwargs):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        if qrec.out_qs[0].is_floating:
            gen_ctrl.float_dump = 1

        fft_out_q = qrec.cache.get("fft_out_q", 0)
        if fft_out_q:
            fft_out_q = int(fft_out_q.q)


        attrs = {
            'n_frames': params.n_frames,
            'frame_size': params.frame_size,
            'frame_stride': params.frame_step,
            'n_fft': params.n_fft,
            'preemp_factor': params.preemp_factor,
            'skip_preemp': 0,
            'no_window': 1 if params.win_fn is None or not params.win_fn else 0,
            'apply_window': 0 if params.win_fn is None or not params.win_fn else 1,
            'invert_window': 0 if params.win_fn is None or not params.win_fn else 1,
            'fft_out_q': fft_out_q,
            'power': int(params.power),
            'data_type': DSP_DTYPE[qrec.out_qs[0].dtype],
        }

        attrs.update(kwargs)

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }

        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

class QRFFTKernelForward(RFFTKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}: N_FRAMES={n_frames}, FRAME_SIZE={frame_size}, FRAME_STEP={frame_stride}, N_FFT={n_fft}, PREEMP_FACTOR={preemp_factor}, SKIP_PREEMP={skip_preemp}, NO_WIN={no_window}, SPECT_POWER={power}, DTYPE={data_type}
RFFT_2D_GeneratorFFTQ("{cname}", {gen_ctrl}, {n_frames}, {frame_size}, {frame_stride}, {n_fft}, {fft_out_q}, {preemp_factor}, {skip_preemp}, {no_window}, {power}, {data_type});
'''

class QRFFTKernelInverse(RFFTKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}: N_FRAMES={n_frames}, N_FFT={n_fft}, INV_WIN={invert_window}, DTYPE={data_type}
IRFFT_2D_Generator("{cname}", {gen_ctrl}, {n_frames}, {n_fft}, {invert_window}, {data_type});
'''

class RFFTKernelForward(RFFTKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}: N_FRAMES={n_frames}, FRAME_SIZE={frame_size}, FRAME_STEP={frame_stride}, N_FFT={n_fft}
// PREEMP_FACTOR={preemp_factor}, SKIP_PREEMP={skip_preemp}, NO_WIN={no_window}, SPECT_POWER={power}
// POWER={power} LOG_TYPE={log_type} LOG_OFFSET={log_offset} LOG_CLIPVAL={log_clipval} OUT_STFT={out_stft} DTYPE={data_type}
DSP_RFFT_GeneratorEx("{cname}", {gen_ctrl},
    {n_frames},
    {frame_size},
    {frame_stride},
    {n_fft},
    {preemp_factor},
    {apply_window},
    {power},
    {log_type},
    {log_offset},
    {log_clipval},
    {out_stft},
    {data_type}
);
'''

    def __init__(self, cname, params, qrec, gen_ctrl=None, **kwargs):
        super().__init__(cname, params, qrec, gen_ctrl=gen_ctrl,
                         log_type=0 if not params.log_type else (2 if params.log_type == "db" else 1),
                         log_offset=float(params.log_offset), log_clipval=float(params.log_clipval),
                         out_stft=1 if params.output_complex_stft else 0)


class RFFTKernelInverse(RFFTKernelBase):
    CALL_TEMPLATE = '''// generator for {node_name}: N_FRAMES={n_frames}, FRAME_SIZE={frame_size}, FRAME_STEP={frame_stride}, N_FFT={n_fft}, PREEMP_FACTOR={preemp_factor}, SKIP_PREEMP={skip_preemp}, NO_WIN={no_window}, SPECT_POWER={power}, DTYPE={data_type}
DSP_IRFFT_Generator("{cname}", {gen_ctrl},
    {n_frames},
    {n_fft},
    {invert_window},
    {data_type}
);
'''

@paramstype(MFCCPreprocessingNode)
class GenMfccParameters(GeneratorBase):
    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        return True

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.bindings.append(
            CommentBindingList(
                f"Node {cname} input_q {qrec.in_qs[0].q} window_q {qrec.in_qs[1].q} fft_twiddles_q {qrec.in_qs[2].q} rfft_twiddles {qrec.in_qs[4].q} -> out_q {qrec.out_qs[0]}")
        )
        binding_list = [
            GNodeArgEdge(in_eparams[0]),
            GNodeArgEdge(out_eparams[0], "GNA_OUT"),
            GNodeArgEdge(in_eparams[2]),
            GNodeArgEdge(in_eparams[4]),
            GNodeArgEdge(in_eparams[3]),
            GNodeArgEdge(in_eparams[5]),
            GNodeArgEdge(in_eparams[6])
        ]
        if node.win_fn:
            binding_list.insert(5, GNodeArgEdge(in_eparams[1]))
        if not qrec.out_qs[0].dtype in [np.float16, np.float32, bfloat16]:
            binding_list.append(Imm(node.quant_norm))
        if node.n_dct:
            binding_list.append(GNodeArgEdge(in_eparams[7]))

        gen.bindings.append(NodeBindingList(cname, *binding_list, node_weight=node.at_options.sort_node_weight))
        return True

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams
        if qrec.in_qs[0].dtype in [bfloat16, np.float16, np.float32] and (not gen.G.old_dsp_lib):
            gen.kernels.append(MFCCKernelV2(cname, node, qrec, old_dsp_lib=gen.G.old_dsp_lib))
        else:
            gen.kernels.append(QMFCCKernel(cname, node, qrec))
        return True

class MFCCKernelBase(NewAutoTilerKernel):

    def __init__(self, cname, params, qrec, old_dsp_lib=True, gen_ctrl=None):
        if gen_ctrl is None:
            gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname

        if qrec.out_qs[0].is_floating:
            gen_ctrl.float_dump = 1

        if params.log_type is not None and params.log_offset and \
            (not qrec.out_qs[0].is_floating and (not old_dsp_lib)):
            gen_ctrl.mfcc_log_offset = int(np.round(params.log_offset * 2**(30)))

        attrs = {
            'n_frames': params.n_frames,
            'frame_size': params.frame_size,
            'frame_stride': params.frame_step,
            'n_fft': params.n_fft,
            'n_melbanks': params.n_fbanks,
            'size_mel_coeff': params.get_melfilter_size()[0],
            'n_dct': params.n_dct if params.n_dct else 0,
            'preemp_factor': params.preemp_factor,
            'no_window': 1 if params.win_fn is None or not params.win_fn else 0,
            'apply_window': 0 if params.win_fn is None or not params.win_fn else 1,
            'lift_coeff': 0,
            'magsquared': int(params.power == 2),
            'power': int(params.power),
            'data_type': DSP_DTYPE[qrec.out_qs[0].dtype],
            'log_type': 0 if not params.log_type else (2 if params.log_type == "db" else 1),
            'log_offset': params.log_offset,
            'log_clipval': params.log_clipval,
            'out_fft': 0,
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'node_name': params.name
        }

        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)

class MFCCKernelV2(MFCCKernelBase):
    CALL_TEMPLATE = '''
// generator for {node_name}: N_FRAMES={n_frames}, FRAME_SIZE={frame_size}, FRAME_STEP={frame_stride}, N_FFT={n_fft}, N_MELBANKS={n_melbanks}, SIZE_MEL_COEFF={size_mel_coeff}, N_DCT={n_dct}, PREEMP_FACTOR={preemp_factor}, NO_WIN={no_window}, LIFTER_COEFF={lift_coeff}, SPECT_MAGSQUARED={magsquared}, DTYPE={data_type}, LOG_TYPE={log_type}, OUT_FFT={out_fft}
DSP_MFCC_Generator("{cname}", {gen_ctrl},
    {n_frames}, {frame_size}, {frame_stride}, {n_fft},
    {n_melbanks}, {size_mel_coeff}, {n_dct},
    {preemp_factor}, {apply_window}, {power},
    {log_type}, {log_offset}, {log_clipval}, {out_fft},
    {data_type});
'''

class QMFCCKernel(MFCCKernelBase):
    CALL_TEMPLATE = '''
// generator for {node_name}: N_FRAMES={n_frames}, FRAME_SIZE={frame_size}, FRAME_STEP={frame_stride}, N_FFT={n_fft}, N_MELBANKS={n_melbanks}, SIZE_MEL_COEFF={size_mel_coeff}, N_DCT={n_dct}, PREEMP_FACTOR={preemp_factor}, NO_WIN={no_window}, LIFTER_COEFF={lift_coeff}, SPECT_MAGSQUARED={magsquared}, DTYPE={data_type}, LOG_TYPE={log_type}, OUT_FFT={out_fft}
MFCC_Generator("{cname}", {gen_ctrl}, {n_frames}, {frame_size}, {frame_stride}, {n_fft}, {n_melbanks}, {size_mel_coeff}, {n_dct}, {preemp_factor}, {no_window}, {lift_coeff}, {magsquared}, {data_type}, {log_type}, {out_fft});
'''
