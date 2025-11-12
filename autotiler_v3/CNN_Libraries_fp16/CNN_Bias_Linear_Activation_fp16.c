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
#include "CNN_BasicKernels_fp16.h"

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

	KerParSetBias_fp16		Bias and out are short floats, output feature maps are evaluated in parallel (one per core)
	KerSetBias_fp16			Bias and out are short floats, a single output feature map is evaluated in parallel on all cores
*/

/* Set Bias, all outputs evalauted in parallel */

void KerParSetBias_fp16(KerSetBias_fp16_T *Arg)

{
	/* Bias in non DP context: point position b, no need to adjust */
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Bias = Arg->Bias;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);

	for (unsigned int of=First; of<Last; of++) {
		F16V *LineOut = (F16V *) (Out+W*H*of);
		F16 B = Bias[of];
		F16V Bv = (F16V) {B, B};
		for (unsigned int i=0; i<((W*H)/4); i++) {
			LineOut[2*i] = Bv; LineOut[2*i+1] = Bv;
		}
		for (unsigned int i=(4*((W*H)/4)); i<(W*H); i++) Out[W*H*of+i] = B;
	}
	gap_waitbarrier(0);
}

/* Set bias, one output evaluated in parallel */

void KerSetBias_fp16(KerSetBias_fp16_T *Arg)

{
	/* Bias in non DP context: point position b. No need to shift this is just a container size change. */
	F16 * __restrict__ Out = Arg->Out;
	int W = Arg->W;
	int H = Arg->H;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(W*H);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Minu(First+ChunkCell, W*H);
	F16V * __restrict__ VectOut = (F16V *) (Out+First);
	int Iter = Max(0, Last-First);
	int i;

	F16 Bias = *Arg->Bias;
	F16V Vb = (F16V) {Bias, Bias};
	for (i=0; i<(Iter/2); i++) VectOut[i] = Vb;
	if (Iter&0x1) Out[Last-1] = Bias;
	gap_waitbarrier(0);
}

/* Activation group:

	Feature maps in and out are short floats:
		KerParReLU_fp16				All Feature maps are evaluated in parallel
		KerParReLUNM_fp16			All Feature maps are evaluated in parallel
		KerParSwish_fp16			All Feature maps are evaluated in parallel
		KerParSigmoid_fp16			All Feature maps are evaluated in parallel
		KerParLeakyReLU_fp16			All Feature maps are evaluated in parallel
*/

static inline void __attribute__((always_inline)) KerParActivation_fp16_act(
	KerActivation_fp16_T *Arg,
	CNN_ActivationOper_T Activation
	)
{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int OutFeatures = Arg->Feat;
	F16 * __restrict__ Out = Arg->Out;
        F16 LB = Arg->LB;
        F16 UB = Arg->UB;
        F16V LBV = (F16V) {LB, LB};
        F16V UBV = (F16V) {UB, UB};

	unsigned int S = OutFeatures*W*H, CoreId = gap_coreid(), Chunk = ChunkSize(S), First = Min(Chunk*CoreId, S), Last = Min(First+Chunk, S), Iter = Last-First;
	F16V * VectIn  = (F16V *) (In+First);
	F16V * VectOut = (F16V *) (Out+First);

	for (unsigned int i=0; i<Iter/4; i++) {
		VectOut[2*i]   = ACT_SWITCH_FP16V(VectIn[2*i  ], Activation, LBV, UBV);
                VectOut[2*i+1] = ACT_SWITCH_FP16V(VectIn[2*i+1], Activation, LBV, UBV);
	}
	for (unsigned int i=4*(Iter/4); i<Iter; i++)
                Out[First+i] = ACT_SWITCH_FP16(In[First+i], Activation, LB, UB);
	gap_waitbarrier(0);
}

void KerParReLU_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_RELU);
}

void KerParReLUNM_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_RELUMN);
}

void KerParSwish_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_SWISH);
}

void KerParHSwish_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_HSWISH);
}

void KerParSigmoid_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_SIGMOID);
}

void KerParHSigmoid_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_HSIGMOID);
}

void KerParTanh_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_TANH);
}

void KerParHTanh_fp16(KerActivation_fp16_T *Arg) {
        KerParActivation_fp16_act(Arg, ACT_HTANH);
}

// LeakyRelu cannot be vectorized
void KerParLeakyReLU_fp16(KerActivation_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Wo = W;
	unsigned int Ho = H;
	unsigned int OutFeatures = Arg->Feat;
	F16 * __restrict__ Out = Arg->Out;
	F16 leak_factor = Arg->LB;

	unsigned int S = OutFeatures*W*H, CoreId = gap_coreid(), Chunk = ChunkSize(S), First = Min(Chunk*CoreId, S), Last = Min(First+Chunk, S), Iter = Last-First;

	In  = (In+First); Out = (Out+First);
	for (unsigned int i=0; i<Iter/2; i++) {
		F16 Acc0 = In[2*i], Acc1 = In[2*i+1];
		Out[2*i]   = LeakyReLU_fp16(Acc0, leak_factor);
		Out[2*i+1] = LeakyReLU_fp16(Acc1, leak_factor);
	}
	if (Iter&0x1) Out[Iter-1] = LeakyReLU_fp16(In[Iter-1], leak_factor);
	gap_waitbarrier(0);
}

/**************************************************************************************************************************************
	Linear Layer followed by optional activation 
**************************************************************************************************************************************/

/*
	All the KerParLinearLayer family evaluates output channels in parallel
*/

static inline void __attribute__((always_inline)) KerParLinearLayer_fp16_act(
        KerLinear_fp16_T *Arg,
	CNN_ActivationOper_T Activation
)

{
	F16 * __restrict__ In = Arg->In;
	int TotalInDim = Arg->TotalInDim;
	int InDim = Arg->InDim;
	int Init = Arg->TileIndex==0;
	const F16 * __restrict__ Filter = Arg->Filter;
	const F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;

	int OutDim = Arg->OutDim;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(OutDim);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Min(First+ChunkCell, OutDim);
	int i,j;
	F16V * __restrict__ VectIn = (F16V *) In;
        F16 LB = (F16) Arg->LB;
        F16 UB = (F16) Arg->UB;

	unsigned int Iter = Max(0, Last - First);
	for (i=0; i<(Iter/2); i++) {
		F16V * __restrict__ Filt1 = (F16V *) (&Filter[(First + 2*i  )*TotalInDim]);
		F16V * __restrict__ Filt2 = (F16V *) (&Filter[(First + 2*i+1)*TotalInDim]);
		F16V Acc1 = (F16V) {0.0, 0.0};
		F16V Acc2 = (F16V) {0.0, 0.0};
		for (j = 0; j<(InDim/(2*2)); j++) {
			Acc1 += VectIn[2*j]   * Filt1[2*j];
			Acc1 += VectIn[2*j+1] * Filt1[2*j+1];
			Acc2 += VectIn[2*j]   * Filt2[2*j];
			Acc2 += VectIn[2*j+1] * Filt2[2*j+1];
		}
		if (InDim&0x2) {
                        Acc1 += VectIn[InDim/2-1] * Filt1[InDim/2-1];
                        Acc2 += VectIn[InDim/2-1] * Filt2[InDim/2-1];
                }
		F16 A1 = Acc1[0]+Acc1[1];
		F16 A2 = Acc2[0]+Acc2[1];
		if (InDim&0x1) {
			A1 += In[InDim-1]*Filter[(First + 2*i  )*TotalInDim + (InDim-1)];
			A2 += In[InDim-1]*Filter[(First + 2*i+1)*TotalInDim + (InDim-1)];
		}
		if (Init) {
                        A1 += Bias[(First + 2*i  )];
                        A2 += Bias[(First + 2*i+1)];
                } else {
                        A1 += Out[(First + 2*i  )];
                        A2 += Out[(First + 2*i+1)];
                }
		Out[(First + 2*i  )] = ACT_SWITCH_FP16(A1, Activation, LB, UB);
		Out[(First + 2*i+1)] = ACT_SWITCH_FP16(A2, Activation, LB, UB);
	}
	if (Iter&0x1) {
		F16V * __restrict__ Filt = (F16V *) (&Filter[(Last-1)*TotalInDim]);
		F16V Acc = (F16V) {0.0, 0.0};
		for (j = 0; j<(InDim/(2*2)); j++) {
			Acc += VectIn[2*j] * Filt[2*j];
			Acc += VectIn[2*j+1] * Filt[2*j+1];
		}
		if (InDim&0x2) Acc += VectIn[InDim/2-1] * Filt[InDim/2-1];
		F16 A = Acc[0]+Acc[1];
		if (InDim&0x1) A += In[InDim-1]*Filter[(Last-1)*TotalInDim + (InDim-1)];
		if (Init) A += Bias[(Last-1)]; else A += Out[(Last-1)];
		Out[Last-1] = ACT_SWITCH_FP16(A, Activation, LB, UB);
	}
	gap_waitbarrier(0);
}

void KerParLinearLayer_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_NONE);
}

void KerParLinearLayerReLU_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_RELU);
}

void KerParLinearLayerReLUNM_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_RELUMN);
}

void KerParLinearLayerSwish_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_SWISH);
}

void KerParLinearLayerHSwish_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_HSWISH);
}

void KerParLinearLayerSigmoid_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_SIGMOID);
}

void KerParLinearLayerHSigmoid_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_HSIGMOID);
}

void KerParLinearLayerTanh_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_TANH);
}

void KerParLinearLayerHTanh_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_HTANH);
}

void KerParLinearLayerLeakyReLU_fp16(KerLinear_fp16_T *Arg) {
        KerParLinearLayer_fp16_act(Arg, ACT_LEAKYRELU);
}

#pragma GCC diagnostic pop
