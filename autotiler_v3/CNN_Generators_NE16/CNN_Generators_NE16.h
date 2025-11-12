/*
 * Copyright (C) 2018 GreenWaves Technologies
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef __CNN_GENERATORS_NE16_SQ8_H__
#define __CNN_GENERATORS_NE16_SQ8_H__
#include <stdint.h>
#include "AutoTilerLib.h"
#include "hal_ne16.h"

void LoadCNN_NE16_SQ8_Library();

static unsigned int NE16_DefaultConfig(
        unsigned char Qw,
        unsigned char Mode16,
        unsigned char StreamoutMode,
        unsigned char FilterMode,
        unsigned char LinearMode,
        unsigned char StridedMode,
        unsigned char NormBits,
        unsigned char Streamin,
        unsigned char WOffsetCfg,
        unsigned char QuantRightShift,
        unsigned char QuantBits,
        unsigned char QuantNoRect,
        unsigned char NormShift,
        unsigned char NormBias
)

{
        unsigned int ret = 0;
        ret = ret | ((Qw-1          & NE16_MASK_WBITS_M1)          << NE16_SHIFT_WBITS_M1);            /**< weight bits minus 1. */
        ret = ret | ((Mode16        & NE16_MASK_MODE16)            << NE16_SHIFT_MODE16);              /**< mode16 (0=8-bits mode; 1=16-bits mode) */
        ret = ret | ((StreamoutMode & NE16_MASK_OUTQUANT)          << NE16_SHIFT_OUTQUANT);            /**< quantization rect(0=rectify + consider as unsigned; 1=do not rectify, keep sign) */
        ret = ret | ((FilterMode    & NE16_MASK_FILTER_MODE)       << NE16_SHIFT_FILTER_MODE);         /**< filter mode (11=reserved, 10=1x1, 01=3x3 depthwise, 00=3x3) */
        ret = ret | ((LinearMode    & NE16_MASK_LINEAR_MODE)       << NE16_SHIFT_LINEAR_MODE);         /**< linear mode (0=normal operation, 1=linear mode) */
        ret = ret | ((StridedMode   & NE16_MASK_STRIDED_MODE)      << NE16_SHIFT_STRIDED_MODE);        /**< strided 2x2 mode (0=normal operation, 1=strided mode) */
        ret = ret | ((NormBits      & NE16_MASK_NORM_BITS)         << NE16_SHIFT_NORM_BITS);           /**< normalization bits (00=8-bits, 01=16-bits, 10=32-bits) */
        ret = ret | ((Streamin      & NE16_MASK_STREAMIN)          << NE16_SHIFT_STREAMIN);            /**< streamin mode (0=normal operation, 1=perform streamin) */
        ret = ret | ((WOffsetCfg    & NE16_MASK_WEIGHT_OFFSET_CFG) << NE16_SHIFT_WEIGHT_OFFSET_CFG);   /**< weight offset cfg (0=symmetric weights, 1=use layer-wise weight_offset) */
        ret = ret | ((QuantRightShift & NE16_MASK_QUANT_RIGHT_SHIFT) << NE16_SHIFT_QUANT_RIGHT_SHIFT); /**< quantization right shift */
        ret = ret | ((QuantBits     & NE16_MASK_QUANT_BITS)        << NE16_SHIFT_QUANT_BITS);          /**< quantization bits (00=8-bits, 01=16-bits, 10=32-bits) */
        ret = ret | ((QuantNoRect   & NE16_MASK_QUANT_NORECT)      << NE16_SHIFT_QUANT_NORECT);        /**< streamout / quantization (1=quantization+streamout, 0=streamout only) */
        ret = ret | ((NormShift     & NE16_MASK_NORM_SHIFT)        << NE16_SHIFT_NORM_SHIFT);          /**< norm option shift (0=use quantization right shift; 1=load with norm) */
        ret = ret | ((NormBias      & NE16_MASK_NORM_BIAS)         << NE16_SHIFT_NORM_BIAS);           /**< norm option bias (0=do not load bias; 1=load bias) */
        GenTilingDebug(
                "NE16_DefaultConfig: Qw: %d, Mode16: %d, StreamoutMode: %d, FilterMode: %d, LinearMode: %d, StridedMode: %d, NormBits: %d, Streamin: %d, WOffsetCfg: %d, QuantRightShift: %d, QuantBits: %d, QuantNoRect: %d, NormShift: %d, NormBias: %d\n",
                Qw, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias
        );
        return ret;
}

int CNN_ConvolutionNE16(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T PoolOper,
        int Fpx,
        int Fpy,
        int Dpx,
        int Dpy,
        int Spx,
        int Spy,
        int PoolPad,

        KernelOper_T ActOper
        );

Kernel_T *CNN_MM_ConvolutionNE16(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T PoolOper,
        int Fpx,
        int Fpy,
        int Dpx,
        int Dpy,
        int Spx,
        int Spy,
        int PoolPad,

        KernelOper_T ActOper,
        int InFeatSingleTile,
        int SequentialIm2Col            /* 0: Compute the im2Col on the 9 cores while NE16 is computing the previous im2col (Use 2 im2col buffers, more utilization and performance), 1: Wait to launch NE16 when you finished the im2col in the cores (Less power and memory) */
        );

int CNN_LinearAct_NE16(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InDim,
        int OutDim,

        KernelOper_T LinearOper,
        KernelOper_T ActOper
        );

int CNN_MatMulAct_NE16(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Filter_DataSizeBits,
        int PadValue,

        int ColM1,
        int LineM1,
        int ColM2,
        int LineM2,

        KernelOper_T MatMulOper,
        KernelOper_T ActOper
        );

int CNN_BatchedMatMulAct_NE16(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Filter_DataSizeBits,
        int PadValue,

        int NBatches,
        int ColM1,
        int LineM1,
        int ColM2,
        int LineM2,

        KernelOper_T MatMulOper,
        KernelOper_T ActOper
        );

int CNN_DepthSeparableConv_NE16(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits1,
        int Filter_DataSizeBits2,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T ActOper,
        int AlwaysTakeFusedSol
        );

int CNN_ConvTransposedAct_NE16(
	char         *Name,

	CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

       	int InFeat,
       	int OutFeat,
       	int Width,
       	int Height,

	KernelOper_T ConvOper,
       	int Fcx,
       	int Fcy,
	int Dcx,
	int Dcy,
	int Scx,
	int Scy,
        int PadValue,

        int OutPadW,
        int OutPadH,
        int PadL,
        int PadR,
        int PadT,
        int PadB,

	KernelOper_T ActOper
	);

#endif
