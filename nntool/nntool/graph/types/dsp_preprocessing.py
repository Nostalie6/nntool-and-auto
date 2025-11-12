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
import math

import numpy as np
import scipy
from nntool.graph.types import ConstantInputNode

from nntool.utils.gen_melfilterbank import GenMelFilterbank_Sparse
from nntool.utils.gen_twiddles import (gen_fft_swaptable_lut, gen_fft_twiddles_lut,
                                gen_rfft_twiddles_lut)

from ..dim import Dim
from .base import (NNEdge, NNNodeBase, SensitiveToOrderMixin,
                   cls_op_name, nargs)

LOG = logging.getLogger(__name__)

def filter_win_name(win_fn):
    if win_fn is None:
        return None
    if win_fn == "hanning":
        return "hann"
    if win_fn == "hamming":
        return "hamm"
    return win_fn

class DSPNodeBase(NNNodeBase, SensitiveToOrderMixin):

    def __init__(self, name: str, n_fft=None, frame_size=None, frame_step=None, preemp_factor=0.0,
                 power=2, magsquared=False, window="hanning", window_size=None, pad_type="right",
                 n_frames=1, inverse_window=False, window_pad="center", pad_end=False, output_complex_stft=False, **kwargs):
        super().__init__(name, **kwargs)
        self._win_fn = filter_win_name(window)
        self._magsquared = magsquared
        self._power = 2 if magsquared else power
        self._preemp_factor = preemp_factor
        self._force_rad2 = False
        self._n_fft = n_fft
        self._n_cfft = n_fft // 2
        self._frame_size = frame_size if frame_size is not None else n_fft
        self._window_size = window_size if window_size is not None else self._frame_size
        self._frame_step = frame_step if frame_step is not None else 0
        self._n_frames = n_frames
        self._pad_type = pad_type
        self._inverse_window = inverse_window
        self._window_pad = window_pad
        self._pad_end = pad_end
        self.output_complex_stft = output_complex_stft

    def __call__(self, *args, num_outputs=1, **kwargs):
        if self.output_complex_stft:
            return super().__call__(*args, num_outputs=2, **kwargs)
        return super().__call__(*args, num_outputs=1, **kwargs)

    @property
    def input_size(self):
        if self._pad_end:
            return (self.frame_step * self.n_frames, )
        return (self.frame_step * (self.n_frames - 1) + self.frame_size, )

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        if not self.magsquared:
            super_attrs['magsquared'] = self.magsquared
        if self.win_fn != "hanning":
            super_attrs['window'] = self.win_fn
        if self.frame_size != self.n_fft:
            super_attrs['frame_size'] = self.frame_size
        if self.window_size != self.frame_size:
            super_attrs['window_size'] = self.window_size
        if self.pad_type != "right":
            super_attrs['pad_type'] = self.pad_type
        if self.n_frames != 1:
            super_attrs['n_frames'] = self.n_frames
        super_attrs.update({k: getattr(self, k) for k in [
            "n_fft", "frame_step", "preemp_factor", "magsquared", "output_complex_stft"
        ] if getattr(self, k)})
        return super_attrs

    @property
    def preemp_factor(self):
        return self._preemp_factor

    @preemp_factor.setter
    def preemp_factor(self, val):
        self._preemp_factor = val

    @property
    def frame_size(self):
        """
        Frame size in number of samples
        """
        return self._frame_size

    @frame_size.setter
    def frame_size(self, val):
        self._frame_size = val

    @property
    def window_size(self):
        """
        Size of window to apply. It can be smaller than frame_size, if so the window is padded
        """
        return self._window_size

    @window_size.setter
    def window_size(self, val):
        self._window_size = val

    @property
    def frame_step(self):
        """
        Number of samples between two consectuive frames
        """
        return self._frame_step

    @frame_step.setter
    def frame_step(self, val):
        self._frame_step = val

    @property
    def n_frames(self):
        """
        Number of frames to process. It must be coherent with frame_size, frame_step and node input dimension
        """
        return self._n_frames

    @n_frames.setter
    def n_frames(self, val):
        self._n_frames = val

    @property
    def n_fft(self):
        """
        number of fft points. Frame is padded to this number before FFT.
        """
        return self._n_fft

    @n_fft.setter
    def n_fft(self, val):
        self._n_fft = val

    @property
    def n_cfft(self):
        return self._n_cfft

    @n_cfft.setter
    def n_cfft(self, val):
        self._n_cfft = val

    @property
    def win_fn(self):
        """
        Window function to apply (it uses scipy.signal.get_window)
        """
        return self._win_fn

    @win_fn.setter
    def win_fn(self, val):
        self._win_fn = val

    @property
    def window_pad(self):
        """
        If window_size < frame_size it is the type of padding to apply to the window (Default: 'center')
        """
        return self._window_pad

    @window_pad.setter
    def window_pad(self, val):
        self._window_pad = val

    @property
    def magsquared(self):
        return self._magsquared

    @magsquared.setter
    def magsquared(self, val):
        self._magsquared = val

    @property
    def power(self):
        """
        If set it outputs the power spectrogram (=0: stft, =1: np.abs(stft), =2: np.abs(stft)**2)
        """
        return self._power

    @power.setter
    def power(self, val):
        self._power = val

    @property
    def force_rad2(self):
        return self._force_rad2

    @force_rad2.setter
    def force_rad2(self, val):
        self._force_rad2 = val

    @property
    def pad_type(self):
        """
        Type of padding to apply to the input frame before applying the FFT
        """
        return self._pad_type

    @pad_type.setter
    def pad_type(self, val):
        self._pad_type = val

    @property
    def pad_end(self):
        """
        TF pad last frame to window size
        """
        return self._pad_end

    @pad_end.setter
    def pad_end(self, val):
        self._pad_end = val

    def is_radix4(self):
        if self.force_rad2:
            return False
        return round(math.log(self.n_cfft, 4)) == math.log(self.n_cfft, 4) and self.n_cfft > 64

    def get_parameter_size(self):
        is_rad4 = self.is_radix4()
        n_fft_lut = int(self.n_cfft * 3 /
                        4) if is_rad4 else self.n_cfft // 2
        n_params = 2*n_fft_lut + self.n_cfft + 2*(self.n_fft//2)
        if self.win_fn:
            n_params += self.frame_size
        return n_params

    def get_output_size(self, _, **kwargs):
        if self.output_complex_stft:
            return [Dim.unnamed([self._n_frames, (2 if self.power == 0 else 1) * (self.n_fft//2+1)]),
                    Dim.unnamed([self._n_frames, 2 * (self.n_fft//2+1)])]
        return [Dim.unnamed([self._n_frames, (2 if self.power == 0 else 1) * (self.n_fft//2+1)])]

    @property
    def can_equalize(self):
        return False

    def compute_load(self):
        return 0

    def __str__(self):
        return f"RFFT: FrameSize={self.frame_size}, NFFT={self.n_fft}{f', Win={self.win_fn}, WindowSize={self.window_size}, WindowPad={self._window_pad}' if self.win_fn else ''}"

    def gen_fft_twiddles(self, graph=None):
        """
            Generates the Twiddles constants nodes

                Args:
                    graph: if provided it automatically add edges between the twiddles and the dsp node
        """
        is_rad4 = self.is_radix4()
        n_fft_lut = int(self.n_cfft * 3 /
                        4) if is_rad4 else self.n_cfft // 2
        if self.win_fn:
            if self._window_pad == 'center':
                pad_before = (self.frame_size - self.window_size) // 2
                pad_after = (self.frame_size - self.window_size) - pad_before
            else:
                pad_before = 0
                pad_after = self.frame_size - self.window_size

            window_arr = scipy.signal.get_window(self.win_fn, self.window_size, fftbins=True)
            window_arr = np.pad(window_arr, (pad_before, pad_after))
            if self._inverse_window:
                window_arr = window_arr / (window_arr ** 2 + 1e-8)
            win_lut = ConstantInputNode(
                self.name + "_WinLUT", value=window_arr, dims=Dim.unnamed([self.frame_size]))
        else:
            win_lut = None
        fft_twiddles = ConstantInputNode(self.name + "_FFT_Twiddles", value=gen_fft_twiddles_lut(
            self.n_cfft, rad4=is_rad4), dims=Dim.unnamed([2*n_fft_lut]))
        swaptable = ConstantInputNode(self.name + "_SwapTable", value=gen_fft_swaptable_lut(
            self.n_cfft, rad4=is_rad4), dims=Dim.unnamed([self.n_cfft]))
        rfft_twiddles = ConstantInputNode(self.name + "_RFFT_Twiddles", value=gen_rfft_twiddles_lut(
            self.n_fft), dims=Dim.unnamed([2*self.n_fft//2]))
        if graph:
            if win_lut:
                graph.add_edge(NNEdge(win_lut, self, to_idx=1))
            graph.add_edge(NNEdge(fft_twiddles, self, to_idx=2))
            graph.add_edge(NNEdge(swaptable, self, to_idx=3))
            graph.add_edge(NNEdge(rfft_twiddles, self, to_idx=4))
        return win_lut, fft_twiddles, swaptable, rfft_twiddles


@cls_op_name("RFFT2D")
@nargs({4, 5})
class RFFT2DPreprocessingNode(DSPNodeBase):
    def __init__(self,
            name: str,
            n_frames=1,
            n_fft=None,
            frame_size=None,
            frame_step=None,
            preemp_factor=0.0,
            power=2,
            magsquared=False,
            window="hanning",
            window_size=None,
            pad_type="right",
            pad_end=False,
            output_complex_stft=False,
            log_type=None,
            log_offset=0,
            log_clipval=0.0,
            **kwargs
        ):
        """
        Initialize the DSPPreprocessing object.

        Args:
            name (str): The name of the DSPPreprocessing object.
            n_frames (int, optional): The number of frames. Defaults to 1.
            n_fft (int, optional): The number of FFT points. Defaults to None.
            frame_size (int, optional): The size of each frame. Defaults to None.
            frame_step (int, optional): The step size between frames. Defaults to None.
            preemp_factor (float, optional): The pre-emphasis factor. Defaults to 0.0.
            power (int, optional): The power to raise the spectrogram. Defaults to 2. If set to None no magnitude calculation is applied.
            magsquared (bool, optional): Whether to square the magnitude (useless if you provide power). Defaults to False.
            window (str, optional): The window function to apply. Defaults to "hanning".
            window_size (int, optional): The size of the window. Defaults to None.
            pad_type (str, optional): The padding type. Defaults to "right" (i.e. pad after).
            pad_end (bool, optional): TF pad end of last window.
            output_complex_stft (bool, optional): Output the complex STFT as a second output
            log_type (str, optional): The type of logarithm to apply. Defaults to None.
            log_offset (float, optional): The offset for logarithm computation. Defaults to 0.
            log_clipval (float, optional): The clipping value for logarithm computation. Defaults to 0.0.
            **kwargs: Additional keyword arguments.

        Returns:
            None
        """
        super().__init__(name, n_frames=n_frames, n_fft=n_fft, frame_size=frame_size, frame_step=frame_step,
                         preemp_factor=preemp_factor, power=power, magsquared=magsquared,
                         window=window, window_size=window_size, pad_type=pad_type, pad_end=pad_end,
                         output_complex_stft=output_complex_stft, **kwargs)
        self.log_type = log_type
        self.log_offset = np.asarray(log_offset, dtype=np.float32)
        self.log_clipval = np.asarray(log_clipval, dtype=np.float32)
        if np.all(self.log_offset == 0.0) and np.all(self.log_clipval == 0.0):
            self.log_clipval = 1e-12
 

    @classmethod
    def librosa_stft(
        cls,
        name: str,
        n_fft: int = 2048,
        hop_length: int = None,
        win_length: int = None,
        window: str = "hann",
        power: int = 0,
        center: bool = False,
        n_frames: int = 1,
    ):
        """
        Create a Rfft object for performing Short-Time Fourier Transform (STFT) following the librosa library implementation.

        Args:
            name (str): The name of the Rfft Node object.
            n_fft (int, optional): The number of FFT points. Defaults to 2048.
            hop_length (int, optional): The number of samples between successive frames. Defaults to None.
            win_length (int, optional): The length of the window function. Defaults to None.
            window (str, optional): The type of window function to use. Defaults to "hann".
            power (int, optional): The power of the magnitude spectrogram. Defaults to 0.
            center (bool, optional): Whether to pad the signal at the edges. Defaults to False.
            n_frames (int, optional): The number of frames. Defaults to 1.

        Raises:
            ValueError: If center is set to True, as it is a padding option, it is not supported for inference in Gapflow.
            ValueError: If n_fft is not a power of 2.

        Returns:
            Rfft: A Rfft object configured for STFT using librosa.
        """
        if center:
            raise ValueError("Center in librosa is a padding option, for inference you must set it to False")
        if win_length is None:
            win_length = n_fft
        if hop_length is None:
            hop_length = int(win_length // 4)
        if np.log2(n_fft) != int(np.log2(n_fft)):
            # librosa supports dft, we don't
            raise ValueError("n_fft must be a power of 2 in GAPFlow")

        # in librosa the window is padded on the edges to reach n_fft and is multiplied 
        # always by a frame of size n_fft
        return cls(
            name,
            n_frames=n_frames,
            n_fft=n_fft,
            frame_size=n_fft,
            frame_step=hop_length,
            window=window,
            window_size=win_length,
            window_pad="center",
            power=power
        )

    def __call__(self, *args, num_outputs=1, always_return_array=False, **kwargs):
        if len(args) == 1:
            win_lut, fft_twiddles, swaptable, rfft_twiddles = self.gen_fft_twiddles()
            return super().__call__(
                args[0], win_lut, fft_twiddles, swaptable, rfft_twiddles,
                num_outputs=num_outputs, always_return_array=always_return_array, **kwargs)
        return super().__call__(*args, num_outputs=num_outputs, always_return_array=always_return_array, **kwargs)

@cls_op_name("IRFFT2D")
@nargs({4, 5})
class IRFFT2DPreprocessingNode(DSPNodeBase):
    def __init__(
            self,
            name: str,
            n_frames=1,
            n_fft=None,
            window_size=None,
            window=None,
            **kwargs
        ):
        """
        Initialize the DSPPreprocessing object.

        Args:
            name (str): The name of the DSPPreprocessing object.
            n_frames (int, optional): The number of frames. Defaults to 1.
            n_fft (int, optional): The size of the FFT. Defaults to None.
            window_size (int, optional): The size of the window. Defaults to None.
            window (str, optional): The type of window. Defaults to None.
            **kwargs: Additional keyword arguments.

        """
        super().__init__(name, n_frames=n_frames, n_fft=n_fft, frame_size=n_fft, frame_step=n_fft, window_size=n_fft if window_size is None else window_size, window=window, inverse_window=True, **kwargs)

    def __call__(self, *args, num_outputs=1, always_return_array=False, **kwargs):
        if len(args) == 1:
            win_lut, fft_twiddles, swaptable, rfft_twiddles = self.gen_fft_twiddles()
            return super().__call__(
                args[0], win_lut, fft_twiddles, swaptable, rfft_twiddles,
                num_outputs=num_outputs, always_return_array=always_return_array, **kwargs)
        return super().__call__(*args, num_outputs=num_outputs, always_return_array=always_return_array, **kwargs)

    def get_output_size(self, _, **kwargs):
        return [Dim.unnamed([self._n_frames, self.n_fft])]

@cls_op_name("MFCC")
@nargs({6, 7, 8})
class MFCCPreprocessingNode(DSPNodeBase):

    def __init__(
            self,
            name: str,
            n_frames=1,
            frame_size=None,
            frame_step=None,
            n_fft=None,
            window="hanning",
            power=2,
            magsquared=False,
            preemp_factor=0.0,
            sample_rate=16000,
            fmin=None,
            fmax=None,
            log_type="natural",
            n_fbanks=None,
            librosa_norm="slaney",
            mel_filterbanks_file=None,
            filterbanks_values=None,
            fbank_type=None,
            quant_norm=5,
            log_offset=0,
            n_dct=None,
            dct_type=2,
            dct_norm="ortho",
            window_size=None,
            pad_type="right",
            log_clipval=0.0,
            pad_end=False,
            output_complex_stft=False,
            **kwargs
        ):
        """
        Initialize the MFCCPreprocessingNode.

        Args:
            name (str): The name of the node.
            n_frames (int, optional): The number of frames. Defaults to 1.
            frame_size (int, optional): The size of each frame. Defaults to None.
            frame_step (int, optional): The step size between frames. Defaults to None.
            n_fft (int, optional): The number of FFT points. Defaults to None.
            window (str, optional): The window function to apply. Defaults to "hanning".
            power (int, optional): The power of the spectrogram. Defaults to 2.
            magsquared (bool, optional): Whether to square the magnitude. Defaults to False.
            preemp_factor (float, optional): The pre-emphasis factor. Defaults to 0.0.
            sample_rate (int, optional): The sample rate. Defaults to 16000.
            fmin (float, optional): The minimum frequency. Defaults to None.
            fmax (float, optional): The maximum frequency. Defaults to None.
            log_type (str, optional): The type of logarithm to apply. Defaults to "natural".
            n_fbanks (int, optional): The number of Mel filterbanks. Defaults to None.
            librosa_norm (str, optional): The normalization mode for Librosa. Defaults to "slaney".
            mel_filterbanks_file (str, optional): The file containing pre-computed Mel filterbanks. If provided it will not use fbank_type or other arguments related to the filterbank generation. Defaults to None.
            filterbanks_values (np.ndarray, optional): Numpy array of pre-computed filterbanks. If provided it will not use fbank_type or other arguments related to the filterbank generation. Defaults to None.
            fbank_type (str, optional): The type of filterbank. Defaults to None.
            quant_norm (int, optional): The quantization normalization factor. Defaults to 5.
            log_offset (float, optional): The offset for logarithm computation. Defaults to 0.
            n_dct (int, optional): The number of DCT coefficients for the Mfcc computation. Defaults to None.
            dct_type (int, optional): The type of DCT. Defaults to 2.
            dct_norm (str, optional): The normalization mode for DCT. Defaults to None.
            window_size (int, optional): The size of the window. Defaults to None.
            pad_type (str, optional): The padding type. Defaults to "right".
            log_clipval (float, optional): The clipping value for logarithm computation. Defaults to 0.0.
            pad_end (bool, optional): TF pad end of last window.
            output_complex_stft (bool, optional): Create a second output with the unprocessed complex output of the STFT.
            **kwargs: Additional keyword arguments.

        Raises:
            AssertionError: If the power is not 1 or 2.

        """
        assert power == 1 or power == 2, "Mel Spectrogram can work only on FFT spectrogram (power=1) or power spectrogram (power=2)"
        super().__init__(
            name, n_fft=n_fft, n_frames=n_frames, frame_size=frame_size, frame_step=frame_step,
            preemp_factor=preemp_factor, power=power, magsquared=magsquared, window=window,
            window_size=window_size, pad_type=pad_type, pad_end=pad_end, **kwargs)
        self._sample_rate = sample_rate
        self._librosa_norm = librosa_norm
        self._mel_filterbanks_file = mel_filterbanks_file
        self._filterbanks_values = filterbanks_values
        if mel_filterbanks_file or filterbanks_values:
            self._fbank_type = "custom"
        else:
            self._fbank_type = fbank_type
        self._n_fbanks = n_fbanks
        self._fmin = fmin
        self._fmax = fmax
        self._log_type = log_type
        self._log_offset = log_offset
        self._log_clipval = np.array(log_clipval)
        if np.all(self._log_offset == 0.0) and np.all(self._log_clipval == 0.0):
            self._log_clipval = 1e-12
        self._quant_norm = quant_norm
        self._n_dct = n_dct
        self._dct_type = dct_type
        self._dct_norm = dct_norm

    @classmethod
    def librosa_mfcc(
        cls,
        name: str,
        sr: float = 22050,
        n_fft: int = 2048,
        hop_length: int = None,
        win_length: int = None,
        window: str = "hann",
        # melspect opts
        power: int = 2,
        n_mels: int = 128,
        fmin: float = 0.0,
        fmax: float = None,
        htk: bool = False,
        mel_norm: str = "slaney",
        # log options
        log_type: str = "db",
        log_offset: float = 0.0,
        log_clipval: float = 1e-10,
        # mfcc opts
        n_mfcc: int = 20,
        dct_type: int = 2,
        norm: str = "ortho",
        center: bool = False,
        n_frames: int = 1,
        pad_end=False,
        n_dct: int = None
    ):
        """
        Create an NNTool MFCC preprocessing Node object which behaves like librosa.spectral.mfcc.

        Args:
            name (str): The name of the NNTool node object.
            sr (float, optional): The sampling rate of the audio signal. Defaults to 22050.
            n_fft (int, optional): The number of FFT points. Defaults to 2048.
            hop_length (int, optional): The number of samples between successive frames. Defaults to None.
            win_length (int, optional): The length of the window function. Defaults to None.
            window (str, optional): The type of window function. Defaults to "hann".
            power (int, optional): The power of the stft spectrogram before feeding to mel filter. Defaults to 2.
            n_mels (int, optional): The number of mel frequency bands. Defaults to 128.
            fmin (float, optional): The minimum frequency of the mel filter bank. Defaults to 0.0.
            fmax (float, optional): The maximum frequency of the mel filter bank. Defaults to None.
            htk (bool, optional): Whether to use HTK-style mel filter bank. Defaults to False.
            mel_norm (str, optional): The normalization scheme for the librosa mel filter bank. Defaults to "slaney".
            log_type (str, optional): The type of logarithm to apply to the mel spectrogram. Defaults to "db" (equivalent to librosa's `power_to_db`).
            log_offset (float, optional): The offset to add to the log-mel spectrogram. Defaults to 0.0.
            log_clipval (float, optional): The value to clip the log-mel spectrogram. Defaults to 1e-10.
            n_mfcc (int, optional): The number of MFCC coefficients to keep. Defaults to 20.
            dct_type (int, optional): The type of DCT transform to apply. Defaults to 2.
            norm (str, optional): The normalization scheme for the DCT transform. Defaults to "ortho".
            center (bool, optional): Whether to pad the multi-framed input signal with zeros (not relevant in inference only). Defaults to False.
            n_frames (int, optional): The number of frames. Defaults to 1.
            pad_end (bool, optional): TF pad end of last window.
            n_dct (int, option): Override n_dct. Normally equal to n_mfcc for librosa but not for Kapre.


        Raises:
            ValueError: If center is set to True, as it is a padding option, it is not supported for inference in Gapflow.
            ValueError: If HTK is used or center is set to True.
            ValueError: If n_fft is not a power of 2.

        Returns:
            Preprocessing Node object: A NNTool MFCC preprocessing node.
        """
        if htk:
            raise ValueError("HTK is not supported in GAPFlow")
        if center:
            raise ValueError("Center in librosa is a padding option, for inference you must set it to False")
        if win_length is None:
            win_length = n_fft
        if hop_length is None:
            hop_length = int(win_length // 4)
        if np.log2(n_fft) != int(np.log2(n_fft)):
            # librosa supports dft, we don't
            raise ValueError("n_fft must be a power of 2 in GAPFlow")
        if fmax is None:
            fmax = float(sr) / 2

        # in librosa the window is padded on the edges to reach n_fft and is multiplied 
        # always by a frame of size n_fft
        return cls(
            name,
            # stft opts
            n_frames=n_frames,
            n_fft=n_fft,
            frame_size=n_fft,
            frame_step=hop_length,
            window=window,
            window_size=win_length,
            window_pad="center",
            # melspect opts
            power=power,
            fbank_type="librosa",
            n_fbanks=n_mels,
            fmin=fmin,
            fmax=fmax,
            librosa_norm=mel_norm,
            # log options
            log_type=log_type,
            log_offset=log_offset,
            log_clipval=log_clipval,
            # mfcc opts
            n_dct=n_mfcc if n_dct is None else n_dct,
            dct_type=dct_type,
            dct_norm=norm,
            pad_end=pad_end
        )

    @classmethod
    def librosa_melspectrogram(
        cls,
        name: str,
        sr: float = 22050,
        n_fft: int = 2048,
        hop_length: int = None,
        win_length: int = None,
        window: str = "hann",
        power: int = 2,
        n_mels: int = 128,
        fmin: float = 0.0,
        fmax: float = None,
        htk: bool = False,
        mel_norm: str = "slaney",
        center: bool = False,
        n_frames: int = 1,
        pad_end=False,
        n_dct: int = None
    ):
        """
        Create an NNTool Melspectrogram preprocessing Node object which behaves like librosa.spectral.melspectrogram.

        Args:
            name (str): The name of the NNTool node object.
            sr (float, optional): The sampling rate of the audio signal. Defaults to 22050.
            n_fft (int, optional): The number of FFT points. Defaults to 2048.
            hop_length (int, optional): The number of samples between successive frames. Defaults to None.
            win_length (int, optional): The length of the window function. Defaults to None.
            window (str, optional): The type of window function. Defaults to "hann".
            power (int, optional): The power of the stft spectrogram before feeding to mel filter. Defaults to 2.
            n_mels (int, optional): The number of mel frequency bands. Defaults to 128.
            fmin (float, optional): The minimum frequency of the mel filter bank. Defaults to 0.0.
            fmax (float, optional): The maximum frequency of the mel filter bank. Defaults to None.
            htk (bool, optional): Whether to use HTK-style mel filter bank. Defaults to False.
            mel_norm (str, optional): The normalization scheme for the librosa mel filter bank. Defaults to "slaney".
            center (bool, optional): Whether to pad the multi-framed input signal with zeros (not relevant in inference only). Defaults to False.
            n_frames (int, optional): The number of frames. Defaults to 1.
            pad_end (bool, optional): TF pad last frame to window size.
            n_dct (int, option): Override n_dct. Normally equal to n_mfcc for librosa but not for Kapre.


        Raises:
            ValueError: If center is set to True, as it is a padding option, it is not supported for inference in Gapflow.
            ValueError: If HTK is used or center is set to True.
            ValueError: If n_fft is not a power of 2.

        Returns:
            Preprocessing Node object: A NNTool Melspectrogram preprocessing node.
        """
        return cls.librosa_mfcc(
            name,
            sr=sr,
            n_frames=n_frames,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            power=power,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
            htk=htk,
            mel_norm=mel_norm,
            log_type=None,
            n_mfcc=0,
            center=center,
            pad_end=pad_end,
            n_dct=n_dct
        )

    @classmethod
    def librosa_logmelspectrogram(
        cls,
        name: str,
        sr: float = 22050,
        n_fft: int = 2048,
        hop_length: int = None,
        win_length: int = None,
        window: str = "hann",
        power: int = 2,
        n_mels: int = 128,
        fmin: float = 0.0,
        fmax: float = None,
        htk: bool = False,
        mel_norm: str = "slaney",
        # log options
        log_type: str = None,
        log_offset: float = 0.0,
        log_clipval: float = 1e-10,
        center: bool = False,
        n_frames: int = 1,
        pad_end: bool = False,
        n_dct: int = None
    ):
        """
        Create an NNTool LogMelspectrogram preprocessing Node object which behaves like librosa.spectral.melspectrogram followed by an optional logarithm.

        Args:
            name (str): The name of the NNTool node object.
            sr (float, optional): The sampling rate of the audio signal. Defaults to 22050.
            n_fft (int, optional): The number of FFT points. Defaults to 2048.
            hop_length (int, optional): The number of samples between successive frames. Defaults to None.
            win_length (int, optional): The length of the window function. Defaults to None.
            window (str, optional): The type of window function. Defaults to "hann".
            power (int, optional): The power of the stft spectrogram before feeding to mel filter. Defaults to 2.
            n_mels (int, optional): The number of mel frequency bands. Defaults to 128.
            fmin (float, optional): The minimum frequency of the mel filter bank. Defaults to 0.0.
            fmax (float, optional): The maximum frequency of the mel filter bank. Defaults to None.
            htk (bool, optional): Whether to use HTK-style mel filter bank. Defaults to False.
            mel_norm (str, optional): The normalization scheme for the librosa mel filter bank. Defaults to "slaney".
            log_type (str, optional): The type of logarithm to apply to the mel spectrogram. Defaults to None (outputs Melspectrogram).
            log_offset (float, optional): The offset to add to the log-mel spectrogram. Defaults to 0.0.
            log_clipval (float, optional): The value to clip the log-mel spectrogram. Defaults to 1e-10.
            center (bool, optional): Whether to pad the multi-framed input signal with zeros (not relevant in inference only). Defaults to False.
            n_frames (int, optional): The number of frames. Defaults to 1.
            pad_end (bool, optional): TF pad last frame to window size.
            n_dct (int, option): Override n_dct. Normally equal to n_mfcc for librosa but not for Kapre.


        Raises:
            ValueError: If center is set to True, as it is a padding option, it is not supported for inference in Gapflow.
            ValueError: If HTK is used or center is set to True.
            ValueError: If n_fft is not a power of 2.

        Returns:
            Preprocessing Node object: A NNTool Logmelspectrogram preprocessing node.
        """
        return cls.librosa_mfcc(
            name,
            sr=sr,
            n_frames=n_frames,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            power=power,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
            htk=htk,
            mel_norm=mel_norm,
            log_type=log_type,
            log_offset=log_offset,
            log_clipval=log_clipval,
            n_mfcc=0,
            center=center,
            pad_end=pad_end,
            n_dct=n_dct
        )

    def __call__(self, *args, num_outputs=1, always_return_array=False, **kwargs):
        if len(args) == 1:
            win_lut, fft_twiddles, swaptable, rfft_twiddles = self.gen_fft_twiddles()
            melfilt_coeff_sparse_node, melfilt_sparsity_node = self.gen_melfilter()
            dct_mat = self.gen_dct_matrix() if self.n_dct else None
            return super().__call__(args[0], win_lut, fft_twiddles, swaptable, rfft_twiddles,
                                melfilt_sparsity_node, melfilt_coeff_sparse_node, dct_mat,
                                num_outputs=num_outputs, always_return_array=always_return_array, **kwargs)
        return super().__call__(*args, num_outputs=num_outputs, always_return_array=always_return_array, **kwargs)

    @property
    def attrs(self) -> dict:
        super_attrs = super().attrs
        super_attrs.update({k: getattr(self, k) for k in [
            "sample_rate", "librosa_norm", "mel_filterbanks_file", "filterbanks_values", "fbank_type",
            "n_fbanks", "fmin", "fmax", "log_type", "log_offset", "log_clipval", "quant_norm",
            "n_dct", "dct_type", "dct_norm"
        ] if getattr(self, k)})
        return super_attrs

    @property
    def sample_rate(self):
        """
        Sample rate of input signal in Hz (used to calculate the Mel filter banks)
        """
        return self._sample_rate

    @sample_rate.setter
    def sample_rate(self, val):
        self._sample_rate = val

    @property
    def fmin(self):
        """
        Lowest fraquancy in Hz (used to calculate the Mel filter banks)
        """
        return self._fmin

    @fmin.setter
    def fmin(self, val):
        self._fmin = val

    @property
    def fmax(self):
        """
        Highest fraquancy in Hz (used to calculate the Mel filter banks)
        """
        return self._fmax

    @fmax.setter
    def fmax(self, val):
        self._fmax = val

    @property
    def fbank_type(self):
        """
        Type of filter bank to use (selects the filter bank generation function). Available:
            - librosa: uses librosa.filters.mel
            - tensorflow: uses tf.signal.linear_to_mel_weight_matrix
            - custom: uses a custom filter bank file provided to mel_filterbanks_file or filterbanks_values option
            - None: uses http://practicalcryptography.com/miscellaneous/machine-learning/guide-mel-frequency-cepstral-coefficients-mfccs/ implementation
        """
        return self._fbank_type

    @fbank_type.setter
    def fbank_type(self, val):
        self._fbank_type = val

    @property
    def librosa_norm(self):
        """
        If fbank_type="librosa", it is the mel filters normalization function. default "slaney"
        """
        return self._librosa_norm

    @librosa_norm.setter
    def librosa_norm(self, val):
        self._librosa_norm = val

    @property
    def mel_filterbanks_file(self):
        """
        Filterbank numpy file to manually set the mel filters
        """
        return self._mel_filterbanks_file

    @mel_filterbanks_file.setter
    def mel_filterbanks_file(self, val):
        self._mel_filterbanks_file = val

    @property
    def filterbanks_values(self):
        """
        Filterbank numpy file to manually set the mel filters
        """
        return self._filterbanks_values

    @filterbanks_values.setter
    def filterbanks_values(self, val):
        self._filterbanks_values = val

    @property
    def n_fbanks(self):
        return self._n_fbanks

    @n_fbanks.setter
    def n_fbanks(self, val):
        self._n_fbanks = val

    @property
    def log_type(self):
        """
        Type of logarithm function to use in case of Mfcc/LogMelspectrogram. Available:
            - natural: like np.log
            - db: like librosa.power_to_db
            - None: no logarithm
        """
        return self._log_type

    @log_type.setter
    def log_type(self, val):
        self._log_type = val

    @property
    def log_offset(self):
        """
        If log_type it is the offset to apply before log: np.log(x + log_offset)
        """
        return self._log_offset

    @log_offset.setter
    def log_offset(self, val):
        self._log_offset = val

    @property
    def log_clipval(self):
        """
        If log_type it is the clip to apply before log: np.log(np.max(x, log_clipval))
        """
        return self._log_clipval

    @log_clipval.setter
    def log_clipval(self, val):
        self._log_clipval = val

    @property
    def quant_norm(self):
        return self._quant_norm

    @quant_norm.setter
    def quant_norm(self, val):
        self._quant_norm = val

    @property
    def n_dct(self):
        """
        Number of DCT features in case of Mfcc (n_dct=n_mfcc in librosa)
        """
        return self._n_dct

    @n_dct.setter
    def n_dct(self, val):
        self._n_dct = val

    @property
    def dct_type(self):
        """
        Type of DCT function to apply in case of Mfcc. (Default: 2, Available: 2, 3)
        """
        return self._dct_type

    @dct_type.setter
    def dct_type(self, val):
        self._dct_type = val

    @property
    def dct_norm(self):
        """
        DCT norm function like in librosa.
        """
        return self._dct_norm

    @dct_norm.setter
    def dct_norm(self, val):
        self._dct_norm = val

    @property
    def mel_type(self):
        if not self.n_dct:
            if self.log_type:
                return "logmelspectrogram"
            return "melspectrogram"
        return "mfcc"

    def get_parameter_size(self):
        is_rad4 = self.is_radix4()
        n_fft_lut = int(self.n_cfft * 3 /
                        4) if is_rad4 else self.n_cfft // 2
        n_params = 2*n_fft_lut + self.n_cfft + 2*(self.n_fft//2)
        if self.win_fn:
            n_params += self.frame_size
        n_params += sum(self.get_melfilter_size())
        n_params += self.n_dct * self.n_dct
        return n_params

    def get_output_size(self, _, **kwargs):
        if self._n_dct:
            return [Dim.unnamed([self._n_frames, self._n_dct])]
        return [Dim.unnamed([self._n_frames, self._n_fbanks])]

    def gen_melfilter(self, graph=None):
        """
            Generates the Mel filterbanks constants nodes

                Args:
                    graph: if provided it automatically add edges between the twiddles and the dsp node
        """
        if self.fbank_type == "tensorflow":
            from nntool.utils.gen_melfilterbank import GenMelFilters_FB_tf
            filters = GenMelFilters_FB_tf(
                self.n_fft, self.n_fbanks, Fmin=self.fmin, Fmax=self.fmax, sample_rate=self.sample_rate)
        elif self.fbank_type == "librosa":
            from nntool.utils.gen_melfilterbank import GenMelFilters_FB_librosa
            filters = GenMelFilters_FB_librosa(
                self.n_fft, self.n_fbanks, Fmin=self.fmin, Fmax=self.fmax, sample_rate=self.sample_rate, norm=self.librosa_norm)
        elif self.fbank_type == "custom":
            if self.mel_filterbanks_file:
                filters = np.load(self.mel_filterbanks_file)
            elif self.filterbanks_values:
                filters = self.filterbanks_values
            else:
                raise ValueError("fbank type is custom but no mel_filterbanks_file or filterbanks_values are provided")
        else:
            from nntool.utils.gen_melfilterbank import GenMelFilters_FB
            filters = GenMelFilters_FB(
                self.n_fft, self.n_fbanks, Fmin=self.fmin, Fmax=self.fmax, sample_rate=self.sample_rate)
        melfilt_coeff_sparse, melfilt_sparsity = GenMelFilterbank_Sparse(
            filters)
        ncoeff = len(melfilt_coeff_sparse)
        melfilt_coeff_sparse_node = ConstantInputNode(
            self.name + "_MelFiltCoeff", value=melfilt_coeff_sparse, dims=Dim.unnamed([ncoeff]))
        melfilt_sparsity_node = ConstantInputNode(
            self.name + "_MelFiltSparsityMat", value=melfilt_sparsity, dims=Dim.unnamed([self.n_fbanks, 3]))
        if graph:
            graph.add_edge(NNEdge(melfilt_sparsity_node, self, to_idx=5))
            graph.add_edge(NNEdge(melfilt_coeff_sparse_node, self, to_idx=6))
        return melfilt_coeff_sparse_node, melfilt_sparsity_node

    def get_melfilter_size(self):
        melfilt_coeff, melfilt_sparsity = self.gen_melfilter()
        return melfilt_coeff.dqvalue.size, melfilt_sparsity.dqvalue.size

    def gen_dct_matrix(self, graph=None):
        """
            Generates the DCT twiddles matrix

                Args:
                    graph: if provided it automatically add edges between the twiddles and the dsp node
        """
        if not self.n_dct:
            return None
        norm_factor = np.ones((self.n_dct, self.n_fbanks))
        if self.dct_norm == "ortho" and self.dct_type == 2:
            norm_factor *= np.sqrt(1/(2*self.n_fbanks))
            norm_factor[0] = np.sqrt(1/(4*self.n_fbanks))
        if self.dct_norm == "ortho" and self.dct_type == 3:
            norm_factor *= np.sqrt(1/(2*self.n_fbanks))
            norm_factor[0] = np.sqrt(1/(self.n_fbanks))
        DCT_Coeff = np.zeros((self.n_dct, self.n_fbanks))
        for k in range(self.n_dct):
            for i in range(self.n_fbanks):
                if self.dct_type == 2:
                    coeff = 2*np.cos(np.pi / (2*self.n_fbanks) * k * (2*i + 1))
                elif self.dct_type == 3:
                    coeff = 1 if i == 0 else 2 * \
                        np.cos(np.pi / (2*self.n_fbanks) * i * (2*k + 1))
                else:
                    raise NotImplementedError(
                        "DCT type 2 and 3 only supported")
                DCT_Coeff[k, i] = coeff
        dct_node = ConstantInputNode(self.name + "_DCT_Matrix", value=DCT_Coeff*norm_factor, dims=Dim.unnamed([self.n_dct, self.n_fbanks]))
        if graph:
            graph.add_edge(NNEdge(dct_node, self, to_idx=7))
        return dct_node

    def graph_label(self):
        label = super().graph_label()
        label += [
            f"FrameSize={self.frame_size}",
            f"FrameStep={self.frame_step}",
            f"Nfft={self.n_fft}",
            f"Power={self.power}",
            f"FBanks={self.n_fbanks}",
            f"fbank_type={self.fbank_type}",
            f"WinFn={self.win_fn}",
        ]
        if self.win_fn:
            label.append(f"WinSize={self.window_size}")
        if self.log_type:
            label.append(f"LogType={self.log_type}")
            if self.log_offset:
                label.append(f"LogOffset={self.log_offset}")
        if self.n_dct:
            label.append(f"Ndct={self.n_dct}")
            label.append(f"DctType={self.dct_type}")
            label.append(f"DctNorm={self.dct_norm}")
        return label

    def __str__(self):
        return f"{self.mel_type.capitalize()}: NFFT={self.n_fft}, Win={self.win_fn}, Rad4={self.is_radix4()}, MagSquared={self.magsquared}, Log={self.log_type}, NDCT={self.n_dct}"
