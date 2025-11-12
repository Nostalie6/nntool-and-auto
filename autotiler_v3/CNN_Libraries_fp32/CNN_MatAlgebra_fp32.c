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

static inline void __attribute__((always_inline)) KerParMatMul_fp32_act(
        KerMatMul_fp32_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	float * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	float * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	float * __restrict__ Bias = Arg->Bias;
	float * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	float *BufferColIn2 = Arg->BufferColIn2;
	int ColFirst = Arg->ColFirst;
	float LB = Arg->LB;
	float UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;
	float *pBuff1 = (float *) (&BufferColIn2[0]);
	float *pBuff2 = (float *) (&BufferColIn2[1*H_In2]);
	float *pBuff3 = (float *) (&BufferColIn2[2*H_In2]);
	float *pBuff4 = (float *) (&BufferColIn2[3*H_In2]);

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;
	unsigned int C = ChunkSize(H_In2), F = CoreId*C, L  = Min(H_In2, F+C);
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	for (Col=0; Col<W_In2/4; Col++) {
		for (i=F; i<L; i++) {
			BufferColIn2[i        ] = In2[i*W_In2+4*Col];
			BufferColIn2[i+1*H_In2] = In2[i*W_In2+4*Col+1];
			BufferColIn2[i+2*H_In2] = In2[i*W_In2+4*Col+2];
			BufferColIn2[i+3*H_In2] = In2[i*W_In2+4*Col+3];
		}
		gap_waitbarrier(0);
		for (Line=0; Line<Iter/2; Line++) {
	        	int l1 = 2*Line + First;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
	        	float *pIn2 = (float *) (&In1[(l1+1)*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0, S5 = ApplyBias ? Bias[l1+1] : 0.0;
			float S2 = ApplyBias ? Bias[l1] : 0.0, S6 = ApplyBias ? Bias[l1+1] : 0.0;
			float S3 = ApplyBias ? Bias[l1] : 0.0, S7 = ApplyBias ? Bias[l1+1] : 0.0;
			float S4 = ApplyBias ? Bias[l1] : 0.0, S8 = ApplyBias ? Bias[l1+1] : 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += pIn1[i] * pBuff1[i];
				S2 += pIn1[i] * pBuff2[i];
				S3 += pIn1[i] * pBuff3[i];
				S4 += pIn1[i] * pBuff4[i];
				S5 += pIn2[i] * pBuff1[i];
				S6 += pIn2[i] * pBuff2[i];
				S7 += pIn2[i] * pBuff3[i];
				S8 += pIn2[i] * pBuff4[i];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP32(S5, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP32(S6, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP32(S7, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP32(S8, Activation, LB, UB);
		}
		if (Iter&0x1) {
			int l1 = Last-1;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0;
			float S2 = ApplyBias ? Bias[l1] : 0.0;
			float S3 = ApplyBias ? Bias[l1] : 0.0;
			float S4 = ApplyBias ? Bias[l1] : 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += pIn1[i] * pBuff1[i];
				S2 += pIn1[i] * pBuff2[i];
				S3 += pIn1[i] * pBuff3[i];
				S4 += pIn1[i] * pBuff4[i];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		}
		gap_waitbarrier(0);
	}
	for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
		for (i=F; i<L; i++) BufferColIn2[i] = In2[i*W_In2+Col];
		gap_waitbarrier(0);
		for (Line=0; Line<Iter/2; Line++) {
	        	int l1 = 2*Line + First;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
	        	float *pIn2 = (float *) (&In1[(l1+1)*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0, S5 = ApplyBias ? Bias[l1+1] : 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += pIn1[i] * pBuff1[i];
				S5 += pIn2[i] * pBuff1[i];
			}
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+Col  +OffCol] = ACT_SWITCH_FP32(S5, Activation, LB, UB);
		}
		if (Iter&0x1) {
			int l1 = Last-1;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0;
			for (i=0; i<W_In1; i++) {
                                S1 += pIn1[i] * pBuff1[i];
                        }
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		}
		gap_waitbarrier(0);
	}
}

static inline void __attribute__((always_inline)) KerParMatMulTransposed_fp32_act(
        KerMatMul_fp32_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	float * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	float * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	float * __restrict__ Bias = Arg->Bias;
	float * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
	float LB = Arg->LB;
	float UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	float * pOut = Out + (OffLine+First)*W_Out + OffCol;
	for (Line=0; Line<Iter/2; Line++) {
        	float *pIn2 = In2;
        	int l1 = 2*Line + First;
        	float *pIn11 = (float *) (&In1[(l1  )*W_In1 + 0]);
        	float *pIn12 = (float *) (&In1[(l1+1)*W_In1 + 0]);
		for (Col=0; Col<W_In2/4; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float *pBuff1 = (float *) (pIn2+H_In2);
			float *pBuff2 = (float *) (pIn2+2*H_In2);
			float *pBuff3 = (float *) (pIn2+3*H_In2);

			float S0 = ApplyBias ? Bias[(4*Col  )] : 0.0, S4=S0;
			float S1 = ApplyBias ? Bias[(4*Col+1)] : 0.0, S5=S1;
			float S2 = ApplyBias ? Bias[(4*Col+2)] : 0.0, S6=S2;
			float S3 = ApplyBias ? Bias[(4*Col+3)] : 0.0, S7=S3;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
				S1 += pIn11[i] * pBuff1[i];
				S2 += pIn11[i] * pBuff2[i];
				S3 += pIn11[i] * pBuff3[i];
				S4 += pIn12[i] * pBuff0[i];
				S5 += pIn12[i] * pBuff1[i];
				S6 += pIn12[i] * pBuff2[i];
				S7 += pIn12[i] * pBuff3[i];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	pOut[W_Out+(4*Col  )] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+1)] = ACT_SWITCH_FP32(S5, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+2)] = ACT_SWITCH_FP32(S6, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+3)] = ACT_SWITCH_FP32(S7, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float S0 = ApplyBias ? Bias[Col] : 0.0, S4=S0;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
				S4 += pIn12[i] * pBuff0[i];
			}
		       	pOut[      Col] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pOut[W_Out+Col] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
		pOut += 2*W_Out;
	}
	if (Iter&0x1) {
        	float *pIn2 = In2;
        	int l1 = Last-1;
        	float *pIn11 = (float *) (&In1[(l1  )*W_In1 + 0]);
        	for (Col=0; Col<W_In2/4; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float *pBuff1 = (float *) (pIn2+H_In2);
			float *pBuff2 = (float *) (pIn2+2*H_In2);
			float *pBuff3 = (float *) (pIn2+3*H_In2);
			float S0 = ApplyBias ? Bias[(4*Col  )] : 0.0;
			float S1 = ApplyBias ? Bias[(4*Col+1)] : 0.0;
			float S2 = ApplyBias ? Bias[(4*Col+2)] : 0.0;
			float S3 = ApplyBias ? Bias[(4*Col+3)] : 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
				S1 += pIn11[i] * pBuff1[i];
				S2 += pIn11[i] * pBuff2[i];
				S3 += pIn11[i] * pBuff3[i];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float S0 = ApplyBias ? Bias[Col] : 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
			}
		       	pOut[Col] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
        }
	gap_waitbarrier(0);
}

static inline void __attribute__((always_inline)) KerMatMul_fp32_act(
        KerMatMul_fp32_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	float * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	float * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	float * __restrict__ Bias = Arg->Bias;
	float * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
	float LB = Arg->LB;
	float UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(W_In2);
	unsigned int First = Min(CoreId*ChunkCell, W_In2), Last  = Min(W_In2, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;

        float *BufferColIn2 = ((float *) Arg->BufferColIn2) + CoreId*4*H_In2;
	float *pBuff1 = (float *) (&BufferColIn2[0]);
	float *pBuff2 = (float *) (&BufferColIn2[1*H_In2]);
	float *pBuff3 = (float *) (&BufferColIn2[2*H_In2]);
	float *pBuff4 = (float *) (&BufferColIn2[3*H_In2]);

	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	for (Col=0; Col<Iter/4; Col++) {
		for (i=0; i<H_In2; i++) {
			BufferColIn2[i        ] = In2[i*W_In2+First+4*Col];
			BufferColIn2[i+1*H_In2] = In2[i*W_In2+First+4*Col+1];
			BufferColIn2[i+2*H_In2] = In2[i*W_In2+First+4*Col+2];
			BufferColIn2[i+3*H_In2] = In2[i*W_In2+First+4*Col+3];
		}
		gap_waitbarrier(0);
		for (Line=0; Line<H_In1/2; Line++) {
	        	int l1 = 2*Line ;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
	        	float *pIn2 = (float *) (&In1[(l1+1)*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0, S5 = ApplyBias ? Bias[l1+1] : 0.0;
			float S2 = ApplyBias ? Bias[l1] : 0.0, S6 = ApplyBias ? Bias[l1+1] : 0.0;
			float S3 = ApplyBias ? Bias[l1] : 0.0, S7 = ApplyBias ? Bias[l1+1] : 0.0;
			float S4 = ApplyBias ? Bias[l1] : 0.0, S8 = ApplyBias ? Bias[l1+1] : 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += pIn1[i] * pBuff1[i];
				S2 += pIn1[i] * pBuff2[i];
				S3 += pIn1[i] * pBuff3[i];
				S4 += pIn1[i] * pBuff4[i];
				S5 += pIn2[i] * pBuff1[i];
				S6 += pIn2[i] * pBuff2[i];
				S7 += pIn2[i] * pBuff3[i];
				S8 += pIn2[i] * pBuff4[i];
			}
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)  +OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+1+OffCol] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+2+OffCol] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+3+OffCol] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)  +OffCol] = ACT_SWITCH_FP32(S5, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)+1+OffCol] = ACT_SWITCH_FP32(S6, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)+2+OffCol] = ACT_SWITCH_FP32(S7, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)+3+OffCol] = ACT_SWITCH_FP32(S8, Activation, LB, UB);
		}
		if (H_In1&0x1) {
			int l1 = H_In1-1;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0;
			float S2 = ApplyBias ? Bias[l1] : 0.0;
			float S3 = ApplyBias ? Bias[l1] : 0.0;
			float S4 = ApplyBias ? Bias[l1] : 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += pIn1[i] * pBuff1[i];
				S2 += pIn1[i] * pBuff2[i];
				S3 += pIn1[i] * pBuff3[i];
				S4 += pIn1[i] * pBuff4[i];
			}
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)  +OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+1+OffCol] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+2+OffCol] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+3+OffCol] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		}
		gap_waitbarrier(0);
	}
	for (Col=(Iter/4)*4; Col<Iter; Col++) {
		for (i=0; i<H_In2; i++) BufferColIn2[i] = In2[i*W_In2+First+Col];
		gap_waitbarrier(0);
		for (Line=0; Line<H_In1/2; Line++) {
	        	int l1 = 2*Line;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
	        	float *pIn2 = (float *) (&In1[(l1+1)*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0, S5 = ApplyBias ? Bias[l1+1] : 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += pIn1[i] * pBuff1[i];
				S5 += pIn2[i] * pBuff1[i];
			}
		       	Out[(l1  +OffLine)*W_Out+(First+Col)+OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+Col)+OffCol] = ACT_SWITCH_FP32(S5, Activation, LB, UB);
		}
		if (H_In1&0x1) {
			int l1 = H_In1-1;
	        	float *pIn1 = (float *) (&In1[(l1  )*W_In1 + 0]);
			float S1 = ApplyBias ? Bias[l1] : 0.0;
			for (i=0; i<W_In1; i++) {
                                S1 += pIn1[i] * pBuff1[i];
                        }
		       	Out[(l1  +OffLine)*W_Out+(First+Col)+OffCol] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		}
		gap_waitbarrier(0);
	}
}

static inline void __attribute__((always_inline)) KerMatMulTransposed_fp32_act(
        KerMatMul_fp32_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	float * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	float * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	float * __restrict__ Bias = Arg->Bias;
	float * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
	float LB = Arg->LB;
	float UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(W_In2);
	unsigned int First = Min(CoreId*ChunkCell, W_In2), Last  = Min(W_In2, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	float * pOut = Out + (OffLine)*W_Out + (OffCol+First);
	for (Line=0; Line<H_In1/2; Line++) {
        	float *pIn2 = In2 + First*H_In2;
        	int l1 = 2*Line;
        	float *pIn11 = (float *) (&In1[(l1  )*W_In1 + 0]);
        	float *pIn12 = (float *) (&In1[(l1+1)*W_In1 + 0]);
                float *pBias = Bias + First;
		for (Col=0; Col<Iter/4; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float *pBuff1 = (float *) (pIn2+H_In2);
			float *pBuff2 = (float *) (pIn2+2*H_In2);
			float *pBuff3 = (float *) (pIn2+3*H_In2);

			float S0 = ApplyBias ? pBias[(4*Col  )] : 0.0, S4=S0;
			float S1 = ApplyBias ? pBias[(4*Col+1)] : 0.0, S5=S1;
			float S2 = ApplyBias ? pBias[(4*Col+2)] : 0.0, S6=S2;
			float S3 = ApplyBias ? pBias[(4*Col+3)] : 0.0, S7=S3;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
				S1 += pIn11[i] * pBuff1[i];
				S2 += pIn11[i] * pBuff2[i];
				S3 += pIn11[i] * pBuff3[i];
				S4 += pIn12[i] * pBuff0[i];
				S5 += pIn12[i] * pBuff1[i];
				S6 += pIn12[i] * pBuff2[i];
				S7 += pIn12[i] * pBuff3[i];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	pOut[W_Out+(4*Col  )] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+1)] = ACT_SWITCH_FP32(S5, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+2)] = ACT_SWITCH_FP32(S6, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+3)] = ACT_SWITCH_FP32(S7, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(Iter/4)*4; Col<Iter; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float S0 = ApplyBias ? pBias[Col] : 0.0, S4=S0;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
				S4 += pIn12[i] * pBuff0[i];
			}
		       	pOut[      Col] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pOut[W_Out+Col] = ACT_SWITCH_FP32(S4, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
		pOut += 2*W_Out;
	}
	if (H_In1&0x1) {
        	float *pIn2 = In2 + First*H_In2;
                float *pBias = Bias + First;
        	int l1 = H_In1-1;
        	float *pIn11 = (float *) (&In1[(l1  )*W_In1 + 0]);
        	for (Col=0; Col<W_In2/4; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float *pBuff1 = (float *) (pIn2+H_In2);
			float *pBuff2 = (float *) (pIn2+2*H_In2);
			float *pBuff3 = (float *) (pIn2+3*H_In2);
			float S0 = ApplyBias ? pBias[(4*Col  )] : 0.0;
			float S1 = ApplyBias ? pBias[(4*Col+1)] : 0.0;
			float S2 = ApplyBias ? pBias[(4*Col+2)] : 0.0;
			float S3 = ApplyBias ? pBias[(4*Col+3)] : 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
				S1 += pIn11[i] * pBuff1[i];
				S2 += pIn11[i] * pBuff2[i];
				S3 += pIn11[i] * pBuff3[i];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP32(S1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP32(S2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP32(S3, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(Iter/4)*4; Col<Iter; Col++) {
			float *pBuff0 = (float *) (pIn2);
			float S0 = ApplyBias ? pBias[Col] : 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += pIn11[i] * pBuff0[i];
			}
		       	pOut[Col] = ACT_SWITCH_FP32(S0, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
        }
	gap_waitbarrier(0);
}

void KerParMatMul_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_NONE, 1);
}
void KerParMatMulNoBias_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_NONE, 0);
}

void KerParMatMulReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_RELU, 1);
}
void KerParMatMulNoBiasReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_RELU, 0);
}

void KerParMatMulReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_RELUMN, 1);
}
void KerParMatMulNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_RELUMN, 0);
}

void KerParMatMulSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_SIGMOID, 1);
}
void KerParMatMulNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_SIGMOID, 0);
}

void KerParMatMulHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_HSIGMOID, 1);
}
void KerParMatMulNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_HSIGMOID, 0);
}

void KerParMatMulSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_SWISH, 1);
}
void KerParMatMulNoBiasSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_SWISH, 0);
}

void KerParMatMulHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_HSWISH, 1);
}
void KerParMatMulNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_HSWISH, 0);
}

void KerParMatMulTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_TANH, 1);
}
void KerParMatMulNoBiasTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_TANH, 0);
}

void KerParMatMulHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_HTANH, 1);
}
void KerParMatMulNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_HTANH, 0);
}

void KerParMatMulLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_LEAKYRELU, 1);
}
void KerParMatMulNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMul_fp32_act(Arg, ACT_LEAKYRELU, 0);
}


void KerMatMul_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_NONE, 1);
}
void KerMatMulNoBias_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_NONE, 0);
}

void KerMatMulReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_RELU, 1);
}
void KerMatMulNoBiasReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_RELU, 0);
}

void KerMatMulReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_RELUMN, 1);
}
void KerMatMulNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_RELUMN, 0);
}

void KerMatMulSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_SIGMOID, 1);
}
void KerMatMulNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_SIGMOID, 0);
}

void KerMatMulHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_HSIGMOID, 1);
}
void KerMatMulNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_HSIGMOID, 0);
}

void KerMatMulSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_SWISH, 1);
}
void KerMatMulNoBiasSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_SWISH, 0);
}

void KerMatMulHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_HSWISH, 1);
}
void KerMatMulNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_HSWISH, 0);
}

void KerMatMulTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_TANH, 1);
}
void KerMatMulNoBiasTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_TANH, 0);
}

void KerMatMulHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_HTANH, 1);
}
void KerMatMulNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_HTANH, 0);
}

void KerMatMulLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_LEAKYRELU, 1);
}
void KerMatMulNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMul_fp32_act(Arg, ACT_LEAKYRELU, 0);
}


// Transposed matmul
void KerParMatMulTransposed_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_NONE, 1);
}
void KerParMatMulTransposedNoBias_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_NONE, 0);
}

void KerParMatMulTransposedReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_RELU, 1);
}
void KerParMatMulTransposedNoBiasReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_RELU, 0);
}

void KerParMatMulTransposedReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_RELUMN, 1);
}
void KerParMatMulTransposedNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_RELUMN, 0);
}

void KerParMatMulTransposedSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_SIGMOID, 1);
}
void KerParMatMulTransposedNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_SIGMOID, 0);
}

void KerParMatMulTransposedHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_HSIGMOID, 1);
}
void KerParMatMulTransposedNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_HSIGMOID, 0);
}

void KerParMatMulTransposedSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_SWISH, 1);
}
void KerParMatMulTransposedNoBiasSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_SWISH, 0);
}

void KerParMatMulTransposedHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_HSWISH, 1);
}
void KerParMatMulTransposedNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_HSWISH, 0);
}

void KerParMatMulTransposedTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_TANH, 1);
}
void KerParMatMulTransposedNoBiasTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_TANH, 0);
}

void KerParMatMulTransposedHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_HTANH, 1);
}
void KerParMatMulTransposedNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_HTANH, 0);
}

void KerParMatMulTransposedLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_LEAKYRELU, 1);
}
void KerParMatMulTransposedNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerParMatMulTransposed_fp32_act(Arg, ACT_LEAKYRELU, 0);
}

// Transposed matmul
void KerMatMulTransposed_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_NONE, 1);
}
void KerMatMulTransposedNoBias_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_NONE, 0);
}

void KerMatMulTransposedReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_RELU, 1);
}
void KerMatMulTransposedNoBiasReLU_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_RELU, 0);
}

void KerMatMulTransposedReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_RELUMN, 1);
}
void KerMatMulTransposedNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_RELUMN, 0);
}

void KerMatMulTransposedSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_SIGMOID, 1);
}
void KerMatMulTransposedNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_SIGMOID, 0);
}

void KerMatMulTransposedHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_HSIGMOID, 1);
}
void KerMatMulTransposedNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_HSIGMOID, 0);
}

void KerMatMulTransposedSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_SWISH, 1);
}
void KerMatMulTransposedNoBiasSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_SWISH, 0);
}

void KerMatMulTransposedHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_HSWISH, 1);
}
void KerMatMulTransposedNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_HSWISH, 0);
}

void KerMatMulTransposedTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_TANH, 1);
}
void KerMatMulTransposedNoBiasTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_TANH, 0);
}

void KerMatMulTransposedHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_HTANH, 1);
}
void KerMatMulTransposedNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_HTANH, 0);
}

void KerMatMulTransposedLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_LEAKYRELU, 1);
}
void KerMatMulTransposedNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg) {
        KerMatMulTransposed_fp32_act(Arg, ACT_LEAKYRELU, 0);
}
