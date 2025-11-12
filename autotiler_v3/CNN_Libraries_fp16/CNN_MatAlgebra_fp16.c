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

void KerParMatAdd_fp16(KerMat3_fp16_T *Arg)

{
	F16 * __restrict__ In1	= Arg->In1;
	F16 * __restrict__ In2	= Arg->In2;
	F16 * __restrict__ Out	= Arg->Out;
	int W			= Arg->W;
	int H			= Arg->H;
	int Feat 		= Arg->N;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Feat*W*H);
	unsigned int First = Min(Chunk*CoreId, Feat*W*H);
	unsigned int Last = Min(First+Chunk, Feat*W*H);
	int Iter = Last - First;
	int i, j;

	F16V * __restrict__ I1 = (F16V *) (In1 + First), * __restrict__ I2 = (F16V *) (In2 + First), * __restrict__ O  = (F16V *) (Out + First);
	for (i=0; i<Iter/2; i++) {
		O[i] = I1[i] + I2[i];
	}
	Out[First+Iter-1] = In1[First+Iter-1] + In2[First+Iter-1];
	gap_waitbarrier(0);
}

void KerParMatAddReLU_fp16(KerMat3_fp16_T *Arg)

{
	F16 * __restrict__ In1	= Arg->In1;
	F16 * __restrict__ In2	= Arg->In2;
	F16 * __restrict__ Out	= Arg->Out;
	int W			= Arg->W;
	int H			= Arg->H;
	int Feat 		= Arg->N;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Feat*W*H);
	unsigned int First = Min(Chunk*CoreId, Feat*W*H);
	unsigned int Last = Min(First+Chunk, Feat*W*H);
	int Iter = Last - First;
	int i, j;

	F16V M = (F16V){0,0};
	F16V * __restrict__ I1 = (F16V *) (In1 + First), * __restrict__ I2 = (F16V *) (In2 + First), * __restrict__ O  = (F16V *) (Out + First);
	for (i=0; i<Iter/2; i++) {
		O[i] = MaxF2(M, I1[i] + I2[i]);
	}
	Out[First+Iter-1] = MaxF((F16)0.0f, In1[First+Iter-1] + In2[First+Iter-1]);
	gap_waitbarrier(0);
}

/* Matrix multiplication */

static inline void __attribute__((always_inline)) KerParMatMul_fp16_act(
        KerMatMul_fp16_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int ColFirst = Arg->ColFirst;
        F16 LB = Arg->LB;
        F16 UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;
	F16V *VBuff1 = (F16V *) (&BufferColIn2[0]);
	F16V *VBuff2 = (F16V *) (&BufferColIn2[1*H_In2]);
	F16V *VBuff3 = (F16V *) (&BufferColIn2[2*H_In2]);
	F16V *VBuff4 = (F16V *) (&BufferColIn2[3*H_In2]);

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
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
	        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S5 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			F16V S2 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S6 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			F16V S3 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S7 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			F16V S4 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S8 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn1[i] * VBuff4[i];
				S5 += VIn2[i] * VBuff1[i];
				S6 += VIn2[i] * VBuff2[i];
				S7 += VIn2[i] * VBuff3[i];
				S8 += VIn2[i] * VBuff4[i];
			}
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			F16 s4 = S4[0]+S4[1];
			F16 s5 = S5[0]+S5[1];
			F16 s6 = S6[0]+S6[1];
			F16 s7 = S7[0]+S7[1];
			F16 s8 = S8[0]+S8[1];
			if (W_In1&0x1) {
				s1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s2 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				s3 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				s4 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s6 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				s7 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				s8 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP16(s5, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP16(s6, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP16(s7, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP16(s8, Activation, LB, UB);
		}
		if (Iter&0x1) {
			int l1 = Last-1;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			F16V S2 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			F16V S3 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			F16V S4 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn1[i] * VBuff4[i];
			}
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			F16 s4 = S4[0]+S4[1];
			if (W_In1&0x1) {
				s1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s2 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				s3 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				s4 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		}
		gap_waitbarrier(0);
	}
	for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
		for (i=F; i<L; i++) BufferColIn2[i] = In2[i*W_In2+Col];
		gap_waitbarrier(0);
		for (Line=0; Line<Iter/2; Line++) {
	        	int l1 = 2*Line + First;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
	        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S5 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S5 += VIn2[i] * VBuff1[i];
			}
			F16 s1 = S1[0]+S1[1];
			F16 s5 = S5[0]+S5[1];
			if (W_In1&0x1) {
				s1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
			}
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+Col  +OffCol] = ACT_SWITCH_FP16(s5, Activation, LB, UB);
		}
		if (Iter&0x1) {
			int l1 = Last-1;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) S1 += VIn1[i] * VBuff1[i];
			F16 s1 = S1[0]+S1[1];
			if (W_In1&0x1) s1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		}
		gap_waitbarrier(0);
	}
}

static inline void __attribute__((always_inline)) KerParMatMulTransposed_fp16_act(
        KerMatMul_fp16_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
        F16 LB = Arg->LB;
        F16 UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	F16 * pOut = Out + (OffLine+First)*W_Out + OffCol;
	for (Line=0; Line<Iter/2; Line++) {
        	F16 *pIn2 = In2;
        	int l1 = 2*Line + First;
        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + 0]);
		for (Col=0; Col<W_In2/4; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2);
			F16V *VBuff1 = (F16V *) (pIn2+H_In2);
			F16V *VBuff2 = (F16V *) (pIn2+2*H_In2);
			F16V *VBuff3 = (F16V *) (pIn2+3*H_In2);
			F16V S0 = (F16V) {ApplyBias ? Bias[(4*Col  )] : 0.0, 0.0}, S4=S0;
			F16V S1 = (F16V) {ApplyBias ? Bias[(4*Col+1)] : 0.0, 0.0}, S5=S1;
			F16V S2 = (F16V) {ApplyBias ? Bias[(4*Col+2)] : 0.0, 0.0}, S6=S2;
			F16V S3 = (F16V) {ApplyBias ? Bias[(4*Col+3)] : 0.0, 0.0}, S7=S3;
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn2[i] * VBuff0[i];
				S5 += VIn2[i] * VBuff1[i];
				S6 += VIn2[i] * VBuff2[i];
				S7 += VIn2[i] * VBuff3[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			F16 s4 = S4[0]+S4[1];
			F16 s5 = S5[0]+S5[1];
			F16 s6 = S6[0]+S6[1];
			F16 s7 = S7[0]+S7[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				s2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				s3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
				s4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				s6 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				s7 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	pOut[W_Out+(4*Col  )] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+1)] = ACT_SWITCH_FP16(s5, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+2)] = ACT_SWITCH_FP16(s6, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+3)] = ACT_SWITCH_FP16(s7, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2);
			F16V S0 = (F16V) {ApplyBias ? Bias[Col] : 0.0, 0.0}, S4=S0;
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
				S4 += VIn2[i] * VBuff0[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s4 = S4[0]+S4[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];
			}
		       	pOut[      Col] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pOut[W_Out+Col] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
		pOut += 2*W_Out;
	}
	if (Iter&0x1) {
        	F16 *pIn2 = In2;
        	int l1 = Last-1;
        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
        	for (Col=0; Col<W_In2/4; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2);
			F16V *VBuff1 = (F16V *) (pIn2+H_In2);
			F16V *VBuff2 = (F16V *) (pIn2+2*H_In2);
			F16V *VBuff3 = (F16V *) (pIn2+3*H_In2);
			F16V S0 = (F16V) {ApplyBias ? Bias[(4*Col  )] : 0.0, 0.0};
			F16V S1 = (F16V) {ApplyBias ? Bias[(4*Col+1)] : 0.0, 0.0};
			F16V S2 = (F16V) {ApplyBias ? Bias[(4*Col+2)] : 0.0, 0.0};
			F16V S3 = (F16V) {ApplyBias ? Bias[(4*Col+3)] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				s2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				s3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2);
			F16V S0 = (F16V) {ApplyBias ? Bias[Col] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
			}
			F16 s0 = S0[0]+S0[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
			}
		       	pOut[Col] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
        }
	gap_waitbarrier(0);
}

#if 0
static inline void __attribute__((always_inline)) KerMatMul_fp16_act(
        KerMatMul_fp16_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int ColFirst = Arg->ColFirst;
        F16 LB = Arg->LB;
        F16 UB = Arg->UB;
	static L1_CL_MEM F16 Reduct[8*8];

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(W_In1);
	unsigned int First = Min(CoreId*ChunkCell, W_In1), Last  = Min(W_In1, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;
	// unsigned int C = ChunkSize(H_In2), F = CoreId*C, L  = Min(H_In2, F+C);
	int OffLine = 0, OffCol = 0;
	F16V *VBuff1 = (F16V *) (&BufferColIn2[0       + First]);
	F16V *VBuff2 = (F16V *) (&BufferColIn2[1*H_In2 + First]);
	F16V *VBuff3 = (F16V *) (&BufferColIn2[2*H_In2 + First]);
	F16V *VBuff4 = (F16V *) (&BufferColIn2[3*H_In2 + First]);

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	for (Col=0; Col<W_In2/4; Col++) {
		for (i=First; i<Last; i++) {
			BufferColIn2[i        ] = In2[i*W_In2+4*Col];
			BufferColIn2[i+1*H_In2] = In2[i*W_In2+4*Col+1];
			BufferColIn2[i+2*H_In2] = In2[i*W_In2+4*Col+2];
			BufferColIn2[i+3*H_In2] = In2[i*W_In2+4*Col+3];
		}
		gap_waitbarrier(0);
		for (Line=0; Line<H_In1/2; Line++) {
	        	int l1 = 2*Line;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + First]);
	        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + First]);
			F16V S1 = (F16V) {0.0, 0.0}, S5 = (F16V) {0.0, 0.0};
			F16V S2 = (F16V) {0.0, 0.0}, S6 = (F16V) {0.0, 0.0};
			F16V S3 = (F16V) {0.0, 0.0}, S7 = (F16V) {0.0, 0.0};
			F16V S4 = (F16V) {0.0, 0.0}, S8 = (F16V) {0.0, 0.0};
			for (i=0; i<Iter/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn1[i] * VBuff4[i];
				S5 += VIn2[i] * VBuff1[i];
				S6 += VIn2[i] * VBuff2[i];
				S7 += VIn2[i] * VBuff3[i];
				S8 += VIn2[i] * VBuff4[i];
			}
			Reduct[8*CoreId+0] = S1[0]+S1[1];
			Reduct[8*CoreId+1] = S2[0]+S2[1];
			Reduct[8*CoreId+2] = S3[0]+S3[1];
			Reduct[8*CoreId+3] = S4[0]+S4[1];
			Reduct[8*CoreId+4] = S5[0]+S5[1];
			Reduct[8*CoreId+5] = S6[0]+S6[1];
			Reduct[8*CoreId+6] = S7[0]+S7[1];
			Reduct[8*CoreId+7] = S8[0]+S8[1];
			if (Iter&0x1) {
				Reduct[8*CoreId+0] += In1[(l1  )*W_In1 + (Last-1)] * BufferColIn2[(Last-1)];
				Reduct[8*CoreId+1] += In1[(l1  )*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+1*H_In2];
				Reduct[8*CoreId+2] += In1[(l1  )*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+2*H_In2];
				Reduct[8*CoreId+3] += In1[(l1  )*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+3*H_In2];
				Reduct[8*CoreId+4] += In1[(l1+1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)];
				Reduct[8*CoreId+5] += In1[(l1+1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+1*H_In2];
				Reduct[8*CoreId+6] += In1[(l1+1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+2*H_In2];
				Reduct[8*CoreId+7] += In1[(l1+1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+3*H_In2];
			}
		        gap_waitbarrier(0);
		        if (CoreId==0) {
                                for (int j=1;j<gap_ncore();j++) {
                                        Reduct[0] += Reduct[8*j+0];
                                        Reduct[1] += Reduct[8*j+1];
                                        Reduct[2] += Reduct[8*j+2];
                                        Reduct[3] += Reduct[8*j+3];
                                        Reduct[4] += Reduct[8*j+4];
                                        Reduct[5] += Reduct[8*j+5];
                                        Reduct[6] += Reduct[8*j+6];
                                        Reduct[7] += Reduct[8*j+7];
                                }
                                Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP16(Reduct[0] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP16(Reduct[1] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP16(Reduct[2] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP16(Reduct[3] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1+1+OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP16(Reduct[4] + (ApplyBias ? Bias[l1+1] : 0.0), Activation, LB, UB);
                                Out[(l1+1+OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP16(Reduct[5] + (ApplyBias ? Bias[l1+1] : 0.0), Activation, LB, UB);
                                Out[(l1+1+OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP16(Reduct[6] + (ApplyBias ? Bias[l1+1] : 0.0), Activation, LB, UB);
                                Out[(l1+1+OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP16(Reduct[7] + (ApplyBias ? Bias[l1+1] : 0.0), Activation, LB, UB);
                        }
		        gap_waitbarrier(0);
		}
		if (H_In1&0x1) {
			int l1 = H_In1-1;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + First]);
			F16V S1 = (F16V) {0.0, 0.0};
			F16V S2 = (F16V) {0.0, 0.0};
			F16V S3 = (F16V) {0.0, 0.0};
			F16V S4 = (F16V) {0.0, 0.0};
			for (i=0; i<Iter/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn1[i] * VBuff4[i];
			}
			Reduct[8*CoreId+0] = S1[0]+S1[1];
			Reduct[8*CoreId+1] = S2[0]+S2[1];
			Reduct[8*CoreId+2] = S3[0]+S3[1];
			Reduct[8*CoreId+3] = S4[0]+S4[1];
			if (Iter&0x1) {
				Reduct[8*CoreId+0] += In1[(l1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)];
				Reduct[8*CoreId+1] += In1[(l1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+1*H_In2];
				Reduct[8*CoreId+2] += In1[(l1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+2*H_In2];
				Reduct[8*CoreId+3] += In1[(l1)*W_In1 + (Last-1)] * BufferColIn2[(Last-1)+3*H_In2];
			}
		        gap_waitbarrier(0);
		        if (CoreId==0) {
                                for (int j=1;j<gap_ncore();j++) {
                                        Reduct[0] += Reduct[8*j+0];
                                        Reduct[1] += Reduct[8*j+1];
                                        Reduct[2] += Reduct[8*j+2];
                                        Reduct[3] += Reduct[8*j+3];
                                }
                                Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = ACT_SWITCH_FP16(Reduct[0] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = ACT_SWITCH_FP16(Reduct[1] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = ACT_SWITCH_FP16(Reduct[2] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = ACT_SWITCH_FP16(Reduct[3] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                        }
		        gap_waitbarrier(0);
		}
	}
	for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
		for (i=First; i<Last; i++) BufferColIn2[i] = In2[i*W_In2+Col];
		gap_waitbarrier(0);
		for (Line=0; Line<H_In1/2; Line++) {
	        	int l1 = 2*Line;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + First]);
	        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + First]);
			F16V S1 = (F16V) {0.0, 0.0}, S5 = (F16V) {0.0, 0.0};
			for (i=0; i<Iter/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S5 += VIn2[i] * VBuff1[i];
			}
			Reduct[8*CoreId+0] = S1[0]+S1[1];
			Reduct[8*CoreId+1] = S5[0]+S5[1];
			if (Iter&0x1) {
				Reduct[8*CoreId+0] += In1[(l1  )*W_In1 + Last-1] * BufferColIn2[Last-1];
				Reduct[8*CoreId+1] += In1[(l1+1)*W_In1 + Last-1] * BufferColIn2[Last-1];
			}
		        gap_waitbarrier(0);
		        if (CoreId==0) {
                                for (int j=1;j<gap_ncore();j++) {
                                        Reduct[0] += Reduct[8*j+0];
                                        Reduct[1] += Reduct[8*j+1];
                                }
                                Out[(l1  +OffLine)*W_Out+Col+OffCol] = ACT_SWITCH_FP16(Reduct[0] + (ApplyBias ? Bias[l1  ] : 0.0), Activation, LB, UB);
                                Out[(l1+1+OffLine)*W_Out+Col+OffCol] = ACT_SWITCH_FP16(Reduct[1] + (ApplyBias ? Bias[l1+1] : 0.0), Activation, LB, UB);
                        }
		        gap_waitbarrier(0);
		}
		if (H_In1&0x1) {
			int l1 = H_In1-1;
	        	F16V *VIn1 = (F16V *) (&In1[(l1)*W_In1 + First]);
			F16V S1 = (F16V) {0.0, 0.0};
			for (i=0; i<Iter/2; i++) S1 += VIn1[i] * VBuff1[i];
			Reduct[8*CoreId+0] = S1[0]+S1[1];
			if (Iter&0x1) Reduct[8*CoreId+0] += In1[(l1)*W_In1 + Last-1] * BufferColIn2[Last-1];
		        gap_waitbarrier(0);
		        if (CoreId==0) {
                                for (int j=1;j<gap_ncore();j++) {
                                        Reduct[0] += Reduct[8*j+0];
                                }
                                Out[(l1+OffLine)*W_Out+Col+OffCol] = ACT_SWITCH_FP16(Reduct[0] + (ApplyBias ? Bias[l1] : 0.0), Activation, LB, UB);
                        }
		        gap_waitbarrier(0);
		}
	}
}
#else
static inline void __attribute__((always_inline)) KerMatMul_fp16_act(
        KerMatMul_fp16_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
        F16 LB = Arg->LB;
        F16 UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(W_In2);
	unsigned int First = Min(CoreId*ChunkCell, W_In2), Last  = Min(W_In2, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;

	int OffLine = 0, OffCol = 0;
        /* Each core has its own set of buffers */
        F16 *BufferColIn2 = ((F16 *) Arg->BufferColIn2) + CoreId*4*H_In2;
	F16V *VBuff1 = (F16V *) (&BufferColIn2[0]);
	F16V *VBuff2 = (F16V *) (&BufferColIn2[1*H_In2]);
	F16V *VBuff3 = (F16V *) (&BufferColIn2[2*H_In2]);
	F16V *VBuff4 = (F16V *) (&BufferColIn2[3*H_In2]);

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	for (Col=0; Col<Iter/4; Col++) {
		for (i=0; i<H_In2; i++) {
			BufferColIn2[i        ] = In2[i*W_In2+First+4*Col];
			BufferColIn2[i+1*H_In2] = In2[i*W_In2+First+4*Col+1];
			BufferColIn2[i+2*H_In2] = In2[i*W_In2+First+4*Col+2];
			BufferColIn2[i+3*H_In2] = In2[i*W_In2+First+4*Col+3];
		}
		for (Line=0; Line<H_In1/2; Line++) {
	        	int l1 = 2*Line;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
	        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S5 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			F16V S2 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S6 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			F16V S3 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S7 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			F16V S4 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S8 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn1[i] * VBuff4[i];
				S5 += VIn2[i] * VBuff1[i];
				S6 += VIn2[i] * VBuff2[i];
				S7 += VIn2[i] * VBuff3[i];
				S8 += VIn2[i] * VBuff4[i];
			}
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			F16 s4 = S4[0]+S4[1];
			F16 s5 = S5[0]+S5[1];
			F16 s6 = S6[0]+S6[1];
			F16 s7 = S7[0]+S7[1];
			F16 s8 = S8[0]+S8[1];
			if (W_In1&0x1) {
				s1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s2 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				s3 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				s4 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s6 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				s7 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				s8 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+1+OffCol] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+2+OffCol] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+3+OffCol] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)  +OffCol] = ACT_SWITCH_FP16(s5, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)+1+OffCol] = ACT_SWITCH_FP16(s6, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)+2+OffCol] = ACT_SWITCH_FP16(s7, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+4*Col)+3+OffCol] = ACT_SWITCH_FP16(s8, Activation, LB, UB);
		}
		if (H_In1&0x1) {
			int l1 = H_In1-1;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			F16V S2 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			F16V S3 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			F16V S4 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn1[i] * VBuff4[i];
			}
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			F16 s4 = S4[0]+S4[1];
			if (W_In1&0x1) {
				s1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s2 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				s3 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				s4 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+1+OffCol] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+2+OffCol] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	Out[(l1  +OffLine)*W_Out+(First+4*Col)+3+OffCol] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		}
	}
	for (Col=(Iter/4)*4; Col<Iter; Col++) {
		for (i=0; i<H_In2; i++) BufferColIn2[i] = In2[i*W_In2+First+Col];
		for (Line=0; Line<H_In1/2; Line++) {
	        	int l1 = 2*Line;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
	        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0}, S5 = (F16V) {ApplyBias ? Bias[l1+1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S1 += VIn1[i] * VBuff1[i];
				S5 += VIn2[i] * VBuff1[i];
			}
			F16 s1 = S1[0]+S1[1];
			F16 s5 = S5[0]+S5[1];
			if (W_In1&0x1) {
				s1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
			}
		       	Out[(l1  +OffLine)*W_Out+(First+Col)  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(l1+1+OffLine)*W_Out+(First+Col)  +OffCol] = ACT_SWITCH_FP16(s5, Activation, LB, UB);
		}
		if (H_In1&0x1) {
			int l1 = H_In1-1;
	        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
			F16V S1 = (F16V) {ApplyBias ? Bias[l1] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) S1 += VIn1[i] * VBuff1[i];
			F16 s1 = S1[0]+S1[1];
			if (W_In1&0x1) s1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
		       	Out[(l1  +OffLine)*W_Out+(First+Col)  +OffCol] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		}
	}
	gap_waitbarrier(0);
}
#endif

static inline void __attribute__((always_inline)) KerMatMulTransposed_fp16_act(
        KerMatMul_fp16_T *Arg,
        CNN_ActivationOper_T Activation,
        int ApplyBias)

{
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
        F16 LB = Arg->LB;
        F16 UB = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(W_In2);
	unsigned int First = Min(CoreId*ChunkCell, W_In2), Last  = Min(W_In2, First+ChunkCell);
	unsigned int Iter = (Last>First)?(Last-First):0;
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	F16 * pOut = Out + (OffLine)*W_Out + (OffCol+First);
	for (Line=0; Line<H_In1/2; Line++) {
        	int l1 = 2*Line;
        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
        	F16V *VIn2 = (F16V *) (&In1[(l1+1)*W_In1 + 0]);
        	F16 *pIn2 = In2 + First*H_In2;
        	F16 *pBias = Bias + First;
		for (Col=0; Col<Iter/4; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2        );
			F16V *VBuff1 = (F16V *) (pIn2+  H_In2);
			F16V *VBuff2 = (F16V *) (pIn2+2*H_In2);
			F16V *VBuff3 = (F16V *) (pIn2+3*H_In2);
			F16V S0 = (F16V) {ApplyBias ? pBias[(4*Col  )] : 0.0, 0.0}, S4=S0;
			F16V S1 = (F16V) {ApplyBias ? pBias[(4*Col+1)] : 0.0, 0.0}, S5=S1;
			F16V S2 = (F16V) {ApplyBias ? pBias[(4*Col+2)] : 0.0, 0.0}, S6=S2;
			F16V S3 = (F16V) {ApplyBias ? pBias[(4*Col+3)] : 0.0, 0.0}, S7=S3;
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
				S4 += VIn2[i] * VBuff0[i];
				S5 += VIn2[i] * VBuff1[i];
				S6 += VIn2[i] * VBuff2[i];
				S7 += VIn2[i] * VBuff3[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			F16 s4 = S4[0]+S4[1];
			F16 s5 = S5[0]+S5[1];
			F16 s6 = S6[0]+S6[1];
			F16 s7 = S7[0]+S7[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				s2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				s3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
				s4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				s6 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				s7 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	pOut[W_Out+(4*Col  )] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+1)] = ACT_SWITCH_FP16(s5, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+2)] = ACT_SWITCH_FP16(s6, Activation, LB, UB);
		       	pOut[W_Out+(4*Col+3)] = ACT_SWITCH_FP16(s7, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(Iter/4)*4; Col<Iter; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2);
			F16V S0 = (F16V) {ApplyBias ? pBias[Col] : 0.0, 0.0}, S4=S0;
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
				S4 += VIn2[i] * VBuff0[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s4 = S4[0]+S4[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];
			}
		       	pOut[      Col] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pOut[W_Out+Col] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
		pOut += 2*W_Out;
	}
	if (H_In1&0x1) {
        	int l1 = H_In1-1;
        	F16V *VIn1 = (F16V *) (&In1[(l1  )*W_In1 + 0]);
        	F16 *pIn2 = In2 + First*H_In2;
        	F16 *pBias = Bias + First;
        	for (Col=0; Col<Iter/4; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2);
			F16V *VBuff1 = (F16V *) (pIn2+H_In2);
			F16V *VBuff2 = (F16V *) (pIn2+2*H_In2);
			F16V *VBuff3 = (F16V *) (pIn2+3*H_In2);
			F16V S0 = (F16V) {ApplyBias ? pBias[(4*Col  )] : 0.0, 0.0};
			F16V S1 = (F16V) {ApplyBias ? pBias[(4*Col+1)] : 0.0, 0.0};
			F16V S2 = (F16V) {ApplyBias ? pBias[(4*Col+2)] : 0.0, 0.0};
			F16V S3 = (F16V) {ApplyBias ? pBias[(4*Col+3)] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
				S1 += VIn1[i] * VBuff1[i];
				S2 += VIn1[i] * VBuff2[i];
				S3 += VIn1[i] * VBuff3[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				s1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				s2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				s3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
			}
		       	pOut[      (4*Col  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pOut[      (4*Col+1)] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	pOut[      (4*Col+2)] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	pOut[      (4*Col+3)] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(Iter/4)*4; Col<Iter; Col++) {
			F16V *VBuff0 = (F16V *) (pIn2);
			F16V S0 = (F16V) {ApplyBias ? pBias[Col] : 0.0, 0.0};
			for (i=0; i<W_In1/2; i++) {
				S0 += VIn1[i] * VBuff0[i];
			}
			F16 s0 = S0[0]+S0[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
			}
		       	pOut[Col] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	pIn2 += H_In2;
		}
        }
	gap_waitbarrier(0);
}


void KerParMatMul_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_NONE, 1);
}
void KerParMatMulNoBias_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_NONE, 0);
}

void KerParMatMulReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_RELU, 1);
}
void KerParMatMulNoBiasReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_RELU, 0);
}

void KerParMatMulReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_RELUMN, 1);
}
void KerParMatMulNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_RELUMN, 0);
}

void KerParMatMulSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_SIGMOID, 1);
}
void KerParMatMulNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_SIGMOID, 0);
}

void KerParMatMulHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_HSIGMOID, 1);
}
void KerParMatMulNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_HSIGMOID, 0);
}

void KerParMatMulSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_SWISH, 1);
}
void KerParMatMulNoBiasSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_SWISH, 0);
}

void KerParMatMulHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_HSWISH, 1);
}
void KerParMatMulNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_HSWISH, 0);
}

void KerParMatMulTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_TANH, 1);
}
void KerParMatMulNoBiasTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_TANH, 0);
}

void KerParMatMulHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_HTANH, 1);
}
void KerParMatMulNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_HTANH, 0);
}

void KerParMatMulLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_LEAKYRELU, 1);
}
void KerParMatMulNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMul_fp16_act(Arg, ACT_LEAKYRELU, 0);
}

void KerMatMul_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_NONE, 1);
}
void KerMatMulNoBias_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_NONE, 0);
}

void KerMatMulReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_RELU, 1);
}
void KerMatMulNoBiasReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_RELU, 0);
}

void KerMatMulReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_RELUMN, 1);
}
void KerMatMulNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_RELUMN, 0);
}

void KerMatMulSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_SIGMOID, 1);
}
void KerMatMulNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_SIGMOID, 0);
}

void KerMatMulHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_HSIGMOID, 1);
}
void KerMatMulNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_HSIGMOID, 0);
}

void KerMatMulSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_SWISH, 1);
}
void KerMatMulNoBiasSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_SWISH, 0);
}

void KerMatMulHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_HSWISH, 1);
}
void KerMatMulNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_HSWISH, 0);
}

void KerMatMulTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_TANH, 1);
}
void KerMatMulNoBiasTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_TANH, 0);
}

void KerMatMulHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_HTANH, 1);
}
void KerMatMulNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_HTANH, 0);
}

void KerMatMulLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_LEAKYRELU, 1);
}
void KerMatMulNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMul_fp16_act(Arg, ACT_LEAKYRELU, 0);
}


// Transposed matmul
void KerParMatMulTransposed_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_NONE, 1);
}
void KerParMatMulTransposedNoBias_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_NONE, 0);
}

void KerParMatMulTransposedReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_RELU, 1);
}
void KerParMatMulTransposedNoBiasReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_RELU, 0);
}

void KerParMatMulTransposedReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_RELUMN, 1);
}
void KerParMatMulTransposedNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_RELUMN, 0);
}

void KerParMatMulTransposedSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_SIGMOID, 1);
}
void KerParMatMulTransposedNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_SIGMOID, 0);
}

void KerParMatMulTransposedHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_HSIGMOID, 1);
}
void KerParMatMulTransposedNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_HSIGMOID, 0);
}

void KerParMatMulTransposedSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_SWISH, 1);
}
void KerParMatMulTransposedNoBiasSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_SWISH, 0);
}

void KerParMatMulTransposedHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_HSWISH, 1);
}
void KerParMatMulTransposedNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_HSWISH, 0);
}

void KerParMatMulTransposedTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_TANH, 1);
}
void KerParMatMulTransposedNoBiasTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_TANH, 0);
}

void KerParMatMulTransposedHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_HTANH, 1);
}
void KerParMatMulTransposedNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_HTANH, 0);
}

void KerParMatMulTransposedLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_LEAKYRELU, 1);
}
void KerParMatMulTransposedNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulTransposed_fp16_act(Arg, ACT_LEAKYRELU, 0);
}

// Transposed matmul
void KerMatMulTransposed_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_NONE, 1);
}
void KerMatMulTransposedNoBias_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_NONE, 0);
}

void KerMatMulTransposedReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_RELU, 1);
}
void KerMatMulTransposedNoBiasReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_RELU, 0);
}

void KerMatMulTransposedReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_RELUMN, 1);
}
void KerMatMulTransposedNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_RELUMN, 0);
}

void KerMatMulTransposedSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_SIGMOID, 1);
}
void KerMatMulTransposedNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_SIGMOID, 0);
}

void KerMatMulTransposedHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_HSIGMOID, 1);
}
void KerMatMulTransposedNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_HSIGMOID, 0);
}

void KerMatMulTransposedSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_SWISH, 1);
}
void KerMatMulTransposedNoBiasSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_SWISH, 0);
}

void KerMatMulTransposedHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_HSWISH, 1);
}
void KerMatMulTransposedNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_HSWISH, 0);
}

void KerMatMulTransposedTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_TANH, 1);
}
void KerMatMulTransposedNoBiasTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_TANH, 0);
}

void KerMatMulTransposedHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_HTANH, 1);
}
void KerMatMulTransposedNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_HTANH, 0);
}

void KerMatMulTransposedLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_LEAKYRELU, 1);
}
void KerMatMulTransposedNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerMatMulTransposed_fp16_act(Arg, ACT_LEAKYRELU, 0);
}

/* MatMul for CHW pointwise convolution with stride */

void KerParMatMulSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V){Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
	       		Out[(Line+OffLine)*W_Out+Oo] = s;
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}

void KerParMatMulSxSyReLU_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	F16 LB = (F16) 0.0;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V){Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
	       		Out[(Line+OffLine)*W_Out+Oo] = MaxF(LB, s);
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}

void KerParMatMulSxSyReLUNM_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	F16 LB = Arg->LB;
	F16 UB = Arg->UB;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V){Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
	       		Out[(Line+OffLine)*W_Out+Oo] = MinF(MaxF(LB, s), UB);
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}


void KerParMatMulSigmoidSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V){Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
			Out[(Line+OffLine)*W_Out+Oo] = FastSigmoidF16(s);
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}

void KerParMatMulHSigmoidSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;
	F16 Offset = Arg->UB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V){Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
			Out[(Line+OffLine)*W_Out+Oo] = MinF(MaxF(s + Offset, (F16)0.0), (F16)6.0) / (F16)6.0;
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}


void KerParMatMulSwishSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V) {Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
			Out[(Line+OffLine)*W_Out+Oo] = FastSwishF16(s);
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}

void KerParMatMulHSwishSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V) {Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
			Out[(Line+OffLine)*W_Out+Oo] = MinF(MaxF(s + (F16)3.0, (F16)0.0), (F16)6.0) / (F16)6.0;
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}

void KerParMatMulTanhSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V) {Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
			Out[(Line+OffLine)*W_Out+Oo] = FastTanhF16(s);
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}

void KerParMatMulHTanhSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V) {Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
			Out[(Line+OffLine)*W_Out+Oo] = MinF(MaxF(s, (F16)-1.0), (F16)1.0);
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}


void KerParMatMulLeakyreluSxSy_fp16(KerMatMul_fp16_T *Arg)

{
/*
	In1 is usually the Conv1x1 filter set, e,g In1 is [OutFeat][InFeat]
	In2 is  [InFeat][Width*Height]

	When we receive tiles In2 and if StrideY is != 1 tile is always [OutFeat][K*(Width*Scy)]
*/
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W_Out = Arg->W_Out;
	int Pi = Arg->OutFirstCol;
	F16 *BufferColIn2 = Arg->BufferColIn2;
	int Wi = Arg->W, Hi = Arg->H;
	int Sx = Arg->Sx, Sy = Arg->Sy;
	int ColFirst = Arg->ColFirst;
	F16 leak_constant = Arg->LB;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;

	int Wo  = (Wi+Sx-1)/Sx, Ho = (Hi+Sy-1)/Sy;
	int Oo, OffLine;
	int At, F=0, L = W_In2;

	unsigned int Line, Col, i;
	F16V *VBuff = (F16V *) BufferColIn2;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(CoreId*ChunkCell, H_In1), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Ci = ChunkSize(H_In2), Fi = CoreId*Ci, Li  = Min(H_In2, Fi+Ci);

	At=0; OffLine=0; Oo=0;
	if (ColFirst) OffLine=Pi; else Oo=Pi;
	while (L>0) {
	       	for (i=Fi;i<Li; i++) BufferColIn2[i] = In2[i*W_In2+At];
	       	gap_waitbarrier(0);
	       	for (Line=First; Line<Last; Line++) {
		       	F16V *VIn1 = (F16V *) (&In1[Line*W_In1 + 0]);
			F16V S = (F16V) {Bias[Line], 0.0};
		       	for (i=0; i<W_In1/4; i++) {
			       	S += VIn1[2*i  ] * VBuff[2*i  ];
			       	S += VIn1[2*i+1] * VBuff[2*i+1];
		       	}
			F16 s = S[0]+S[1];
		       	for (i=(W_In1/4)*4; i<W_In1; i++) s += In1[Line*W_In1 + i] * BufferColIn2[i];
			if (s<0) s *= leak_constant;
			Out[(Line+OffLine)*W_Out+Oo] = s;
	       	}
		int nF = F+Sx;
		if (nF<Wi) {
			F = nF; At += Sx; L -= Sx; Oo++;
		} else {
			int d = Wi-F+(Sy-1)*Wi;
			F = 0; L -= d; At += d; Oo++;
		}
	       	gap_waitbarrier(0);
	}
}


/* Matrix mult for small first matrix in the product, goal is to improve parallelism in this specific situation */

/* In1 fits completly in shared L1, usually conv weights
   In2 has been transposed before being used, usually conv Features
   Parallelization scheme partition In2 along H_In2
*/

static inline void __attribute__((always_inline)) KerParMatMulSmallFeat_fp16_act(
        KerMatMul_fp16_T *Arg,
        CNN_ActivationOper_T Activation
        )
{
	F16 * __restrict__ In1 = Arg->In1;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	F16 * __restrict__ In2 = Arg->In2;
	unsigned int H_In2 = Arg->W_In2;
	unsigned int W_In2 = W_In1;
	F16 * __restrict__ Bias = Arg->Bias;
	F16 * __restrict__ Out = Arg->Out;
        F16 LB = Arg->LB;
        F16 UB = Arg->UB;

        unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(H_In2), First = Chunk*CoreId, Last = Min(First+Chunk, H_In2);
        unsigned int Iter = (Last>First) ? (Last-First) : 0;
	// for (int l2=0; l2<H_In2; l2++) {
        // printf("%d %d %d\n", CoreId, First, Last);
	for (int Line=0; Line<Iter/2; Line++) {
                int l2 = First + Line*2;
		F16V *pIn2_0 = (F16V *) (In2 + (l2  )*W_In1);
		F16V *pIn2_1 = (F16V *) (In2 + (l2+1)*W_In1);
		for (int l1=0; l1<H_In1/4; l1++) {
			F16V *pIn1_0 = (F16V *) (In1 + (4*l1  )*W_In1);
			F16V *pIn1_1 = (F16V *) (In1 + (4*l1+1)*W_In1);
			F16V *pIn1_2 = (F16V *) (In1 + (4*l1+2)*W_In1);
			F16V *pIn1_3 = (F16V *) (In1 + (4*l1+3)*W_In1);
			F16V S0 = (F16V) {Bias[4*l1  ], 0.0}, S4 = S0;
			F16V S1 = (F16V) {Bias[4*l1+1], 0.0}, S5 = S1;
			F16V S2 = (F16V) {Bias[4*l1+2], 0.0}, S6 = S2;
			F16V S3 = (F16V) {Bias[4*l1+3], 0.0}, S7 = S3;
			for (int i=0; i<W_In1/2; i++) {
				S0 += pIn1_0[i] * pIn2_0[i];
				S1 += pIn1_1[i] * pIn2_0[i];
				S2 += pIn1_2[i] * pIn2_0[i];
				S3 += pIn1_3[i] * pIn2_0[i];
				S4 += pIn1_0[i] * pIn2_1[i];
				S5 += pIn1_1[i] * pIn2_1[i];
				S6 += pIn1_2[i] * pIn2_1[i];
				S7 += pIn1_3[i] * pIn2_1[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			F16 s4 = S4[0]+S4[1];
			F16 s5 = S5[0]+S5[1];
			F16 s6 = S6[0]+S6[1];
			F16 s7 = S7[0]+S7[1];
			if (W_In1&0x1) {
				s0 += In1[(4*l1  )*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s1 += In1[(4*l1+1)*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s2 += In1[(4*l1+2)*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s3 += In1[(4*l1+3)*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s4 += In1[(4*l1  )*W_In1 + W_In1-1] * In2[(l2+1)*W_In1 + W_In1-1];
				s5 += In1[(4*l1+1)*W_In1 + W_In1-1] * In2[(l2+1)*W_In1 + W_In1-1];
				s6 += In1[(4*l1+2)*W_In1 + W_In1-1] * In2[(l2+1)*W_In1 + W_In1-1];
				s7 += In1[(4*l1+3)*W_In1 + W_In1-1] * In2[(l2+1)*W_In1 + W_In1-1];
			}
		       	Out[(4*l1  )*H_In2 + (l2  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	Out[(4*l1+1)*H_In2 + (l2  )] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(4*l1+2)*H_In2 + (l2  )] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	Out[(4*l1+3)*H_In2 + (l2  )] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		       	Out[(4*l1  )*H_In2 + (l2+1)] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
		       	Out[(4*l1+1)*H_In2 + (l2+1)] = ACT_SWITCH_FP16(s5, Activation, LB, UB);
		       	Out[(4*l1+2)*H_In2 + (l2+1)] = ACT_SWITCH_FP16(s6, Activation, LB, UB);
		       	Out[(4*l1+3)*H_In2 + (l2+1)] = ACT_SWITCH_FP16(s7, Activation, LB, UB);
		}
                for (int l1=(H_In1/4)*4; l1<H_In1; l1++) {
			F16V *pIn1_0 = (F16V *) (In1 + l1*W_In1);
			F16V S0 = (F16V) {Bias[l1  ], 0.0}, S4 = S0;
			for (int i=0; i<W_In1/2; i++) {
				S0 += pIn1_0[i] * pIn2_0[i];
				S4 += pIn1_0[i] * pIn2_1[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s4 = S4[0]+S4[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s4 += In1[(l1  )*W_In1 + W_In1-1] * In2[(l2+1)*W_In1 + W_In1-1];
			}
		       	Out[(l1  )*H_In2 + (l2  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	Out[(l1  )*H_In2 + (l2+1)] = ACT_SWITCH_FP16(s4, Activation, LB, UB);
                }
	}
        if (Iter&0x1) {
                int l2 = Last-1;
		F16V *pIn2_0 = (F16V *) (In2 + (l2  )*W_In1);
		for (int l1=0; l1<H_In1/4; l1++) {
			F16V *pIn1_0 = (F16V *) (In1 + (4*l1  )*W_In1);
			F16V *pIn1_1 = (F16V *) (In1 + (4*l1+1)*W_In1);
			F16V *pIn1_2 = (F16V *) (In1 + (4*l1+2)*W_In1);
			F16V *pIn1_3 = (F16V *) (In1 + (4*l1+3)*W_In1);
			F16V S0 = (F16V) {Bias[4*l1  ], 0.0};
			F16V S1 = (F16V) {Bias[4*l1+1], 0.0};
			F16V S2 = (F16V) {Bias[4*l1+2], 0.0};
			F16V S3 = (F16V) {Bias[4*l1+3], 0.0};
			for (int i=0; i<W_In1/2; i++) {
				S0 += pIn1_0[i] * pIn2_0[i];
				S1 += pIn1_1[i] * pIn2_0[i];
				S2 += pIn1_2[i] * pIn2_0[i];
				S3 += pIn1_3[i] * pIn2_0[i];
			}
			F16 s0 = S0[0]+S0[1];
			F16 s1 = S1[0]+S1[1];
			F16 s2 = S2[0]+S2[1];
			F16 s3 = S3[0]+S3[1];
			if (W_In1&0x1) {
				s0 += In1[(4*l1  )*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s1 += In1[(4*l1+1)*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s2 += In1[(4*l1+2)*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
				s3 += In1[(4*l1+3)*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
			}
		       	Out[(4*l1  )*H_In2 + (l2  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
		       	Out[(4*l1+1)*H_In2 + (l2  )] = ACT_SWITCH_FP16(s1, Activation, LB, UB);
		       	Out[(4*l1+2)*H_In2 + (l2  )] = ACT_SWITCH_FP16(s2, Activation, LB, UB);
		       	Out[(4*l1+3)*H_In2 + (l2  )] = ACT_SWITCH_FP16(s3, Activation, LB, UB);
		}
                for (int l1=(H_In1/4)*4; l1<H_In1; l1++) {
			F16V *pIn1_0 = (F16V *) (In1 + l1*W_In1);
			F16V S0 = (F16V) {Bias[l1  ], 0.0};
			for (int i=0; i<W_In1/2; i++) {
				S0 += pIn1_0[i] * pIn2_0[i];
			}
			F16 s0 = S0[0]+S0[1];
			if (W_In1&0x1) {
				s0 += In1[(l1  )*W_In1 + W_In1-1] * In2[(l2  )*W_In1 + W_In1-1];
			}
		       	Out[(l1  )*H_In2 + (l2  )] = ACT_SWITCH_FP16(s0, Activation, LB, UB);
                }
        }
	gap_waitbarrier(0);
}

void KerParMatMulSmallFeat_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_NONE);
}


void KerParMatMulSmallFeatReLU_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_RELU);
}

void KerParMatMulSmallFeatReLUNM_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_RELUMN);
}

void KerParMatMulSmallFeatSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_SWISH);
}

void KerParMatMulSmallFeatHSwish_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_HSWISH);
}

void KerParMatMulSmallFeatSigmoid_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_SIGMOID);
}

void KerParMatMulSmallFeatHSigmoid_fp16(KerMatMul_fp16_T *Arg){
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_HSIGMOID);
}

void KerParMatMulSmallFeatTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_TANH);
}

void KerParMatMulSmallFeatHTanh_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_HTANH);
}

void KerParMatMulSmallFeatLeakyrelu_fp16(KerMatMul_fp16_T *Arg) {
        KerParMatMulSmallFeat_fp16_act(Arg, ACT_LEAKYRELU);
}

#pragma GCC diagnostic pop
