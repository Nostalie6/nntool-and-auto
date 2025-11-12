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

#ifndef __RNN_GENERATORS_SQ8_H__
#define __RNN_GENERATORS_SQ8_H__

#include "at_api.h"
#include "CNN_BasicKernels_SQ8.h"
#include "CNN_Copy_Generators.h"

void Load_RNN_SQ8_Library();

static inline int RNN_Sequence(int Nc, int K0, int K1, int *n1, int *n2, int *n3, int *n2_io)

{
	int N1 = Min(K0, Nc-K1);
	int N3 = Nc - Max(K0, Nc-K1);
	int N2 = Nc - (N1 + N3);
	int N2_IO = ((N2>0)&&(K0+K1>=Nc));

	if (n1) *n1 = N1;
	if (n2) *n2 = N2;
	if (n3) *n3 = N3;
	if (n2_io) *n2_io = N2_IO;

	return ((N1!=0) + (N2!=0) + (N3!=0));
}

int RNN_Sequence(
	int Nc,
	int K0,
	int K1,
	int *n1,
	int *n2,
	int *n3,
	int *n2_io);

int RNN_Stack_SQ8(
        char *Name,
        CNN_GenControl_T *Ctrl,

	int BiasDataSize,
	int FeatDataSize,

        int NCells,
	int K0,
	int K1,
        int DimState,
        int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_Stack_SQ8(
        char *Name,
        CNN_GenControl_T *Ctrl,

	int BiasDataSize,
	int FeatDataSize,

        int NCells,
	int K0,
	int K1,
        int DimState,
        int DimIn,
	int AlwaysReset,
	int Revert
        );

int GRU_Stack_SQ8(
        char *Name,
        CNN_GenControl_T *Ctrl,

	int BiasDataSize,
	int FeatDataSize,

        int NCells,
	int K0,
	int K1,
        int DimState,
        int DimIn,
	int AlwaysReset,
	int Revert
        );

#endif
