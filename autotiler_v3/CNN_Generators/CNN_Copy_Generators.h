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

#ifndef __CNN_COPY_GENERATORS_H__
#define __CNN_COPY_GENERATORS_H__
#include <stdint.h>
#include "AutoTilerLib.h"

extern void LoadCNN_Copy_Library();

/** \brief CNN_MatTranspose

        Generator for Matrix Transposition

        Template:
        \param  Name:           Name of the generated user kernel

        \param  Ctrl:           Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)

        \param  FeatureSize:    1: byte, 2: half word, size of In/Out tensor items

        \param  InFeat          Number of matrices
        \param  Width           For 1x1 convolution, width of an input feature map
        \param  Height          For 1x1 convolution, height of an input feature map

	\parama	MatTransOper    KOP_MATTRANSP

	\param  Signature:	Name(In, Out)
*/

extern int CNN_MatTranspose(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int FeatureSize,

        int InFeat,
        int Width,
        int Height,

	KernelOper_T MatTransOper
);

#define CNN_MatTranspose_SQ8(__name, __ctrl, __feat, __width, __height, __oper)\
	CNN_MatTranspose(__name, __ctrl, 1, __feat, __width, __height, __oper)

#define CNN_MatTranspose_fp16(__name, __ctrl, __feat, __width, __height, __oper)\
	CNN_MatTranspose(__name, __ctrl, 2, __feat, __width, __height, __oper)


/** \brief CNN_3DTensorPermute
 
        Generator for 3D Tensor permutations:  CHW => {CWH, HWC, WHC, WCH, HCW}, HWC => {HCW, WCH, CWH, CHW, WHC}

        Template:
	\param	Name:           Name of the generated user kernel

	\param	Ctrl:           Overide generator default options

	\param	FeatureSize:    1: byte, 2: half word, size of In/Out tensor items

	\param	InFeat          Number of channels of the tensor
	\param	Width           Tensor width
	\param	Height          Tensor height

	\param	MatPermOper     Permutation oper:  KOP_MATPERM_CHW2CWH, KOP_MATPERM_CHW2HWC, KOP_MATPERM_CHW2WHC, KOP_MATPERM_CHW2WCH, KOP_MATPERM_CHW2HCW
						   KOP_MATPERM_HWC2HCW, KOP_MATPERM_HWC2WCH, KOP_MATPERM_HWC2CWH, KOP_MATPERM_HWC2CHW, KOP_MATPERM_HWC2WHC

	\param  Signature:	Name(In, Out)

*/
extern int CNN_3DTensorPermute(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,

	int InFeat,
	int Width,
	int Height,
 	KernelOper_T MatPermOper
);

#define CNN_3DTensorPermute_SQ8(__name, __ctrl, __feat, __width, __height, __oper) \
	CNN_3DTensorPermute(__name, __ctrl, 1, __feat, __width, __height, __oper)

#define CNN_3DTensorPermute_fp16(__name, __ctrl, __feat, __width, __height, __oper) \
	CNN_3DTensorPermute(__name, __ctrl, 2, __feat, __width, __height, __oper)

extern int CNN_Copy(
	char *Name,
	CNN_GenControl_T *Ctrl,
	int Sz,
	int FeatureSize
);

extern int CNN_Repeat(
        char *Name,
        CNN_GenControl_T *Ctrl,
        int Sz,
        int FeatureSize,
        int NRepeat
);

int CNN_Norm(
	char *Name,

	int Width,
	int Height,
	int DoOffset,
	KernelOper_T kop
);

int CNN_Convert(
	char *Name,
	int In_DataSize,
	int Out_DataSize,
	int Sz,
	KernelOper_T kop
);

int CNN_ConcatLastAxis_Generator2(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int Height,
	int NIns,
	KernelOper_T ConcatOper,
	...
);

int CNN_ConcatLastAxis_Generator(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int FeatureSize,
        int Height,

        int In1Width,
        int In2Width,
        int In3Width,
        int In4Width,

        KernelOper_T ConcatOper
);

int CNN_SplitLastAxis_Generator(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int FeatureSize,
        int Height,

        int Out1Width,
        int Out2Width,
        int Out3Width,
        int Out4Width,

        KernelOper_T SplitOper
);

int CNN_SplitLastAxis_Generator2(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int Height,
	int NOuts,
	KernelOper_T SplitOper,
	...
);

int CNN_Gather(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int IndexSize,

	int OuterDim,
	int InnerDim,
	int InnerStride,

	int IsBatched,

	int IndexLength,

	KernelOper_T GatherOper
);

int CNN_GatherElements(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int IndexSize,

	int Dim0,
	int GatherDim,
	int Dim1,

	KernelOper_T GatherOper
);

int CNN_StridedSlice(
	char *Name,
	CNN_GenControl_T *Ctrl,
        char *BasicKernelFunc,

	int FeatureSize,
	int InSize,
        int OutSize
);


int CNN_Padding_Generator(
	char *Name,
	CNN_GenControl_T *Ctrl,

        float PadValue,
        int ItemSize,

        int ParSpaceDim, // ParFeat space (>0: first, <0: last, -1,0,1: no par space)
        int Dim1,
        int Dim2,

        int PadBefore1,
        int PadAfter1,
        int PadBefore2,
        int PadAfter2
);

#endif
