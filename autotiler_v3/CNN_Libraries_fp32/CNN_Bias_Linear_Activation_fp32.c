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

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpointer-sign"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"

#include "at_api.h"
#include "CNN_BasicKernels_fp32.h"

static int CoreCountDynamic = 1;
static int ActiveCore = gap_ncore();

static inline unsigned int __attribute__((always_inline)) ChunkSize(unsigned int X)

{
	unsigned int NCore;
	unsigned int Log2Core;
	unsigned int Chunk;

	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	Log2Core = gap_fl1(NCore);
	Chunk = (X>>Log2Core) + ((X&(NCore-1))!=0);
	return Chunk;
}

/* Set output features maps initial bias group
 
	Single precision form is called by KOP_SETBIAS

	KerParSetBias_fp32		Bias and out are short floats, output feature maps are evaluated in parallel (one per core)
	KerSetBias_fp32			Bias and out are short floats, a single output feature map is evaluated in parallel on all cores
*/

/* Set Bias, all outputs evalauted in parallel */

void KerParSetBias_fp32(KerSetBias_fp32_T *Arg)

{
	/* Bias in non DP context: point position b, no need to adjust */
	float * __restrict__ Out = Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Bias = Arg->Bias;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);

	for (unsigned int of=First; of<Last; of++) {
		float *LineOut = (float *) (Out+W*H*of);
		float B = Bias[of];
		for (unsigned int i=0; i<((W*H)/2); i++) {
			LineOut[2*i] = B;
                        LineOut[2*i+1] = B;
		}
                LineOut[(W*H-1)] = B;
	}
	gap_waitbarrier(0);
}

/* Set bias, one output evaluated in parallel */

void KerSetBias_fp32(KerSetBias_fp32_T *Arg)

{
	/* Bias in non DP context: point position b. No need to shift this is just a container size change. */
	float * __restrict__ Out = Arg->Out;
	int W = Arg->W;
	int H = Arg->H;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(W*H);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Minu(First+ChunkCell, W*H);
	float * __restrict__ LOut = (float *) (Out+First);
	int Iter = Max(0, Last-First);
	int i;

	float Bias = *Arg->Bias;
	for (i=0; i<(Iter/2); i++) {
                LOut[2*i]   = Bias;
                LOut[2*i+1] = Bias;
        }
	if (Iter&0x1) LOut[Last-1] = Bias;
	gap_waitbarrier(0);
}

/* Activation group:

	Feature maps in and out are short floats:
		KerParReLU_fp32				All Feature maps are evaluated in parallel
		KerParReLUNM_fp32			All Feature maps are evaluated in parallel
		KerParSwish_fp32			All Feature maps are evaluated in parallel
		KerParSigmoid_fp32			All Feature maps are evaluated in parallel
		KerParLeakyReLU_fp32			All Feature maps are evaluated in parallel
*/

static inline void __attribute__((always_inline)) KerParActivation_fp32_act(
	KerActivation_fp32_T *Arg,
	CNN_ActivationOper_T Activation
	)
{
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int OutFeatures = Arg->Feat;
	float * __restrict__ Out = Arg->Out;

	unsigned int S = OutFeatures*W*H, CoreId = gap_coreid(), Chunk = ChunkSize(S), First = Min(Chunk*CoreId, S), Last = Min(First+Chunk, S), Iter = Last-First;
	float * LIn  = (float *) (In+First);
	float * LOut = (float *) (Out+First);
	float UB = Arg->UB;
	float LB = Arg->LB;

	for (unsigned int i=0; i<Iter/2; i++) {
		LOut[2*i]   = ACT_SWITCH_FP32(LIn[2*i  ], Activation, LB, UB);
		LOut[2*i+1] = ACT_SWITCH_FP32(LIn[2*i+1], Activation, LB, UB);
	}
	if (Iter&0x1) Out[Last-1] = ACT_SWITCH_FP32(In[Last-1], Activation, LB, UB);
	gap_waitbarrier(0);
}

void KerParReLU_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_RELU);
}

void KerParReLUNM_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_RELUMN);
}

void KerParSwish_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_SWISH);
}

void KerParHSwish_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_HSWISH);
}

void KerParSigmoid_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_SIGMOID);
}

void KerParHSigmoid_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_HSIGMOID);
}

void KerParTanh_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_TANH);
}

void KerParHTanh_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_HTANH);
}

void KerParLeakyReLU_fp32(KerActivation_fp32_T *Arg) {
        KerParActivation_fp32_act(Arg, ACT_LEAKYRELU);
}

/**************************************************************************************************************************************
	Linear Layer followed by optional activation 
**************************************************************************************************************************************/

/*
	All the KerParLinearLayer family evaluates output channels in parallel
*/
static inline void __attribute__((always_inline)) KerParLinearLayer_fp32_act(
	KerLinear_fp32_T *Arg,
	CNN_ActivationOper_T Activation
	)

{
	float * __restrict__ In = Arg->In;
	int TotalInDim = Arg->TotalInDim;
	int InDim = Arg->InDim;
	int Init = Arg->TileIndex==0;
	const float * __restrict__ Filter = (float *) Arg->Filter;
	const float * __restrict__ Bias = Arg->Bias;
	float * __restrict__ Out = Arg->Out;

	int OutDim = Arg->OutDim;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(OutDim);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Min(First+ChunkCell, OutDim);
	int i,j;
	float LB = Arg->LB;
	float UB = Arg->UB;

	unsigned int Iter = Max(0, Last - First);
	for (i=0; i<(Iter/2); i++) {
		float * __restrict__ Filt1 = (float *) (&Filter[(First + 2*i  )*TotalInDim]);
		float * __restrict__ Filt2 = (float *) (&Filter[(First + 2*i+1)*TotalInDim]);
		float Acc1 = Init ? Bias[(First + 2*i  )] : Out[(First + 2*i  )] ;
		float Acc2 = Init ? Bias[(First + 2*i+1)] : Out[(First + 2*i+1)] ;
		for (j = 0; j<(InDim/2); j++) {
			Acc1 += In[2*j]   * Filt1[2*j];
			Acc1 += In[2*j+1] * Filt1[2*j+1];
			Acc2 += In[2*j]   * Filt2[2*j];
			Acc2 += In[2*j+1] * Filt2[2*j+1];
		}
		if (InDim&0x1) {
			Acc1 += In[InDim-1]*Filt1[InDim-1];
			Acc2 += In[InDim-1]*Filt2[InDim-1];
		}
		Out[(First + 2*i  )] = ACT_SWITCH_FP32(Acc1, Activation, LB, UB);
		Out[(First + 2*i+1)] = ACT_SWITCH_FP32(Acc2, Activation, LB, UB);
	}
	if (Iter&0x1) {
		float * __restrict__ Filt1 = (float *) (&Filter[(Last-1)*TotalInDim]);
		float Acc1 = Init ? Bias[Last-1] : Out[Last-1] ;
		for (j = 0; j<(InDim/2); j++) {
			Acc1 += In[2*j]   * Filt1[2*j];
			Acc1 += In[2*j+1] * Filt1[2*j+1];
		}
		if (InDim&0x1) Acc1 += In[InDim-1]*Filt1[InDim-1];
		Out[Last-1] = ACT_SWITCH_FP32(Acc1, Activation, LB, UB);
	}
	gap_waitbarrier(0);
}

void KerParLinearLayer_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_NONE);
}

void KerParLinearLayerReLU_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_RELU);
}

void KerParLinearLayerReLUNM_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_RELUMN);
}

void KerParLinearLayerSwish_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_SWISH);
}

void KerParLinearLayerHSwish_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_HSWISH);
}

void KerParLinearLayerSigmoid_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_SIGMOID);
}

void KerParLinearLayerHSigmoid_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_HSIGMOID);
}

void KerParLinearLayerTanh_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_TANH);
}

void KerParLinearLayerHTanh_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_HTANH);
}

void KerParLinearLayerLeakyReLU_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_fp32_act(Arg, ACT_LEAKYRELU);
}


/*
	DynamicQuantization
	act/bias: fp32
	weights: int8
*/
static inline void __attribute__((always_inline)) KerParLinearLayer_DynQ_fp32_act(
	KerLinear_fp32_T *Arg,
	CNN_ActivationOper_T Activation
	)

{
	float * __restrict__ In = Arg->In;
	int TotalInDim = Arg->TotalInDim;
	int InDim = Arg->InDim;
	int Init = Arg->TileIndex==0;
	const signed char * __restrict__ Filter = (signed char * __restrict__) Arg->Filter;
	const float * __restrict__ Bias = Arg->Bias;
	float * __restrict__ Out = Arg->Out;
	float * __restrict__ WScales = Arg->WScales;

	int OutDim = Arg->OutDim;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(OutDim);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Min(First+ChunkCell, OutDim);
	int i,j;
	float LB = Arg->LB;
	float UB = Arg->UB;

	unsigned int Iter = Max(0, Last - First);
	for (i=0; i<(Iter/2); i++) {
		signed char * __restrict__ Filt1 = (signed char *) (&Filter[(First + 2*i  )*TotalInDim]);
		signed char * __restrict__ Filt2 = (signed char *) (&Filter[(First + 2*i+1)*TotalInDim]);
		float Acc1 = Init ? 0.0 : Out[(First + 2*i  )] ;
		float Acc2 = Init ? 0.0 : Out[(First + 2*i+1)] ;
		for (j = 0; j<(InDim/2); j++) {
			Acc1 += In[2*j]   * Filt1[2*j];
			Acc1 += In[2*j+1] * Filt1[2*j+1];
			Acc2 += In[2*j]   * Filt2[2*j];
			Acc2 += In[2*j+1] * Filt2[2*j+1];
		}
		if (InDim&0x1) {
			Acc1 += In[InDim-1]*Filt1[InDim-1];
			Acc2 += In[InDim-1]*Filt2[InDim-1];
		}
                Acc1 = Acc1 * WScales[First + 2*i  ] + (Init ? Bias[(First + 2*i  )] : 0.0);
                Acc2 = Acc2 * WScales[First + 2*i+1] + (Init ? Bias[(First + 2*i+1)] : 0.0);
		Out[(First + 2*i  )] = ACT_SWITCH_FP32(Acc1, Activation, LB, UB);
		Out[(First + 2*i+1)] = ACT_SWITCH_FP32(Acc2, Activation, LB, UB);
	}
	if (Iter&0x1) {
		signed char * __restrict__ Filt1 = (signed char *) (&Filter[(Last-1)*TotalInDim]);
		float Acc1 = Init ? 0.0 : Out[Last-1] ;
		for (j = 0; j<(InDim/2); j++) {
			Acc1 += In[2*j]   * Filt1[2*j];
			Acc1 += In[2*j+1] * Filt1[2*j+1];
		}
		if (InDim&0x1) Acc1 += In[InDim-1]*Filt1[InDim-1];
                Acc1 = Acc1 * WScales[Last-1] + (Init ? Bias[Last-1] : 0.0);
		Out[Last-1] = ACT_SWITCH_FP32(Acc1, Activation, LB, UB);
	}
	gap_waitbarrier(0);
}

void KerParLinearLayer_DynQ_fp32(KerLinear_fp32_T *Arg) {
        KerParLinearLayer_DynQ_fp32_act(Arg, ACT_NONE);
}


#pragma GCC diagnostic pop
