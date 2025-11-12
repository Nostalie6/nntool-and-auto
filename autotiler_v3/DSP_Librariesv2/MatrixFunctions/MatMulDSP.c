#include <stdio.h>
#include "FastFloatApprox16.h"
#include "DspLib.h"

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


void KerParMatMulDSP_Fix16(MatMul_DSP_T *Arg)

{
	short int * __restrict__ In1 = (short int * __restrict__) Arg->In1;
	short int * __restrict__ In2 = (short int * __restrict__) Arg->In2;
	short int * __restrict__ Out = (short int * __restrict__) Arg->Out;
	short int *BufferColIn2      = (short int *) Arg->BufferColIn2;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
	int Norm = Arg->Norm;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;
	v2s *VBuff1 = (v2s *) (&BufferColIn2[0]);
	v2s *VBuff2 = (v2s *) (&BufferColIn2[1*H_In2]);
	v2s *VBuff3 = (v2s *) (&BufferColIn2[2*H_In2]);
	v2s *VBuff4 = (v2s *) (&BufferColIn2[3*H_In2]);

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = Last-First;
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
	        	v2s *VIn1 = (v2s *) (&In1[(l1  )*W_In1 + 0]);
	        	v2s *VIn2 = (v2s *) (&In1[(l1+1)*W_In1 + 0]);
			int S1 = 0, S5 = 0;
			int S2 = 0, S6 = 0;
			int S3 = 0, S7 = 0;
			int S4 = 0, S8 = 0;
			for (i=0; i<W_In1/2; i++) {
				S1 = gap_sumdotp2(VIn1[i], VBuff1[i], S1);
				S2 = gap_sumdotp2(VIn1[i], VBuff2[i], S2);
				S3 = gap_sumdotp2(VIn1[i], VBuff3[i], S3);
				S4 = gap_sumdotp2(VIn1[i], VBuff4[i], S4);
				S5 = gap_sumdotp2(VIn2[i], VBuff1[i], S5);
				S6 = gap_sumdotp2(VIn2[i], VBuff2[i], S6);
				S7 = gap_sumdotp2(VIn2[i], VBuff3[i], S7);
				S8 = gap_sumdotp2(VIn2[i], VBuff4[i], S8);
			}
			if (W_In1&0x1) {
				S1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				S2 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				S3 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				S4 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
				S5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				S6 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				S7 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				S8 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = gap_clip(gap_roundnorm_reg(S1, Norm), 15);
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = gap_clip(gap_roundnorm_reg(S2, Norm), 15);
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = gap_clip(gap_roundnorm_reg(S3, Norm), 15);
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = gap_clip(gap_roundnorm_reg(S4, Norm), 15);
		       	Out[(l1+1+OffLine)*W_Out+4*Col  +OffCol] = gap_clip(gap_roundnorm_reg(S5, Norm), 15);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+1+OffCol] = gap_clip(gap_roundnorm_reg(S6, Norm), 15);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+2+OffCol] = gap_clip(gap_roundnorm_reg(S7, Norm), 15);
		       	Out[(l1+1+OffLine)*W_Out+4*Col+3+OffCol] = gap_clip(gap_roundnorm_reg(S8, Norm), 15);
		}
		if (Iter&0x1) {
			int l1 = Last-1;
	        	v2s *VIn1 = (v2s *) (&In1[(l1  )*W_In1 + 0]);
			int S1 = 0;
			int S2 = 0;
			int S3 = 0;
			int S4 = 0;
			for (i=0; i<W_In1/2; i++) {
				S1 = gap_sumdotp2(VIn1[i], VBuff1[i], S1);
				S2 = gap_sumdotp2(VIn1[i], VBuff2[i], S2);
				S3 = gap_sumdotp2(VIn1[i], VBuff3[i], S3);
				S4 = gap_sumdotp2(VIn1[i], VBuff4[i], S4);
			}
			if (W_In1&0x1) {
				S1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				S2 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];
				S3 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];
				S4 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = gap_clip(gap_roundnorm_reg(S1, Norm), 15);
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = gap_clip(gap_roundnorm_reg(S2, Norm), 15);
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = gap_clip(gap_roundnorm_reg(S3, Norm), 15);
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = gap_clip(gap_roundnorm_reg(S4, Norm), 15);
		}
		gap_waitbarrier(0);
	}
	for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
		for (i=F; i<L; i++) BufferColIn2[i] = In2[i*W_In2+Col];
		gap_waitbarrier(0);
		for (Line=0; Line<Iter/2; Line++) {
	        	int l1 = 2*Line + First;
	        	v2s *VIn1 = (v2s *) (&In1[(l1  )*W_In1 + 0]);
	        	v2s *VIn2 = (v2s *) (&In1[(l1+1)*W_In1 + 0]);
			int S1 = 0, S5 = 0;
			for (i=0; i<W_In1/2; i++) {
				S1 = gap_sumdotp2(VIn1[i], VBuff1[i], S1);
				S5 = gap_sumdotp2(VIn2[i], VBuff1[i], S5);
			}
			if (W_In1&0x1) {
				S1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
				S5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
			}
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = gap_clip(gap_roundnorm_reg(S1, Norm), 15);
		       	Out[(l1+1+OffLine)*W_Out+Col  +OffCol] = gap_clip(gap_roundnorm_reg(S5, Norm), 15);
		}
		if (Iter&0x1) {
			int l1 = Last-1;
	        	v2s *VIn1 = (v2s *) (&In1[(l1  )*W_In1 + 0]);
			int S1 = 0;
			for (i=0; i<W_In1/2; i++) S1 = gap_sumdotp2(VIn1[i], VBuff1[i], S1);
			if (W_In1&0x1) S1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = gap_clip(gap_roundnorm_reg(S1, Norm), 15);
		}
		gap_waitbarrier(0);
	}
}

void KerParMatMulDSPT_Fix16(MatMul_DSP_T *Arg)

{
	short int * __restrict__ In1 = (short int * __restrict__) Arg->In1;
	short int * __restrict__ In2 = (short int * __restrict__) Arg->In2;
	short int * __restrict__ Out = (short int * __restrict__) Arg->Out;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;
	int Norm = Arg->Norm;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = Last-First;
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	short int * pOut = Out + (OffLine+First)*W_Out + OffCol;
	for (Line=0; Line<Iter/2; Line++) {
        	short int *pIn2 = In2;
        	int l1 = 2*Line + First;
        	v2s *VIn1 = (v2s *) (&In1[(l1  )*W_In1 + 0]);
        	v2s *VIn2 = (v2s *) (&In1[(l1+1)*W_In1 + 0]);
		for (Col=0; Col<W_In2/4; Col++) {
			v2s *VBuff0 = (v2s *) (pIn2);
			v2s *VBuff1 = (v2s *) (pIn2+H_In2);
			v2s *VBuff2 = (v2s *) (pIn2+2*H_In2);
			v2s *VBuff3 = (v2s *) (pIn2+3*H_In2);
			int S0 = 0, S4=S0;
			int S1 = 0, S5=S1;
			int S2 = 0, S6=S2;
			int S3 = 0, S7=S3;
			for (i=0; i<W_In1/2; i++) {
				S0 = gap_sumdotp2(VIn1[i], VBuff0[i], S0);
				S1 = gap_sumdotp2(VIn1[i], VBuff1[i], S1);
				S2 = gap_sumdotp2(VIn1[i], VBuff2[i], S2);
				S3 = gap_sumdotp2(VIn1[i], VBuff3[i], S3);
				S4 = gap_sumdotp2(VIn2[i], VBuff0[i], S4);
				S5 = gap_sumdotp2(VIn2[i], VBuff1[i], S5);
				S6 = gap_sumdotp2(VIn2[i], VBuff2[i], S6);
				S7 = gap_sumdotp2(VIn2[i], VBuff3[i], S7);
			}
			if (W_In1&0x1) {
				S0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				S1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				S2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				S3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
				S4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];
				S5 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				S6 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				S7 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
			}
		       	pOut[      (4*Col  )] = gap_clip(gap_roundnorm_reg(S0, Norm), 15);
		       	pOut[      (4*Col+1)] = gap_clip(gap_roundnorm_reg(S1, Norm), 15);
		       	pOut[      (4*Col+2)] = gap_clip(gap_roundnorm_reg(S2, Norm), 15);
		       	pOut[      (4*Col+3)] = gap_clip(gap_roundnorm_reg(S3, Norm), 15);
		       	pOut[W_Out+(4*Col  )] = gap_clip(gap_roundnorm_reg(S4, Norm), 15);
		       	pOut[W_Out+(4*Col+1)] = gap_clip(gap_roundnorm_reg(S5, Norm), 15);
		       	pOut[W_Out+(4*Col+2)] = gap_clip(gap_roundnorm_reg(S6, Norm), 15);
		       	pOut[W_Out+(4*Col+3)] = gap_clip(gap_roundnorm_reg(S7, Norm), 15);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			v2s *VBuff0 = (v2s *) (pIn2);
			int S0 = 0, S4=S0;
			for (i=0; i<W_In1/2; i++) {
				S0 = gap_sumdotp2(VIn1[i], VBuff0[i], S0);
				S4 = gap_sumdotp2(VIn2[i], VBuff0[i], S4);
			}
			if (W_In1&0x1) {
				S0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				S4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];
			}
		       	pOut[      Col] = gap_clip(gap_roundnorm_reg(S0, Norm), 15);
		       	pOut[W_Out+Col] = gap_clip(gap_roundnorm_reg(S4, Norm), 15);
		       	pIn2 += H_In2;
		}
		pOut += 2*W_Out;
	}
	if (Iter&0x1) {
        	short int *pIn2 = In2;
        	int l1 = Last-1;
        	v2s *VIn1 = (v2s *) (&In1[(l1  )*W_In1 + 0]);
        	for (Col=0; Col<W_In2/4; Col++) {
			v2s *VBuff0 = (v2s *) (pIn2);
			v2s *VBuff1 = (v2s *) (pIn2+H_In2);
			v2s *VBuff2 = (v2s *) (pIn2+2*H_In2);
			v2s *VBuff3 = (v2s *) (pIn2+3*H_In2);
			int S0 = 0;
			int S1 = 0;
			int S2 = 0;
			int S3 = 0;
			for (i=0; i<W_In1/2; i++) {
				S0 = gap_sumdotp2(VIn1[i], VBuff0[i], S0);
				S1 = gap_sumdotp2(VIn1[i], VBuff1[i], S1);
				S2 = gap_sumdotp2(VIn1[i], VBuff2[i], S2);
				S3 = gap_sumdotp2(VIn1[i], VBuff3[i], S3);
			}
			if (W_In1&0x1) {
				S0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
				S1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];
				S2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];
				S3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];
			}
		       	pOut[      (4*Col  )] = gap_clip(gap_roundnorm_reg(S0, Norm), 15);
		       	pOut[      (4*Col+1)] = gap_clip(gap_roundnorm_reg(S1, Norm), 15);
		       	pOut[      (4*Col+2)] = gap_clip(gap_roundnorm_reg(S2, Norm), 15);
		       	pOut[      (4*Col+3)] = gap_clip(gap_roundnorm_reg(S3, Norm), 15);
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			v2s *VBuff0 = (v2s *) (pIn2);
			int S0 = 0;
			for (i=0; i<W_In1/2; i++) {
				S0 = gap_sumdotp2(VIn1[i], VBuff0[i], S0);
			}
			if (W_In1&0x1) {
				S0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];
			}
		       	pOut[Col] = gap_clip(gap_roundnorm_reg(S0, Norm), 15);
		       	pIn2 += H_In2;
		}
        }
	gap_waitbarrier(0);
}

#define KERPARMATMULDSP_FLOAT16(__TYPE, __TYPEV)                                                     \
	__TYPE * __restrict__ In1 = (__TYPE * __restrict__) Arg->In1;                                \
	__TYPE * __restrict__ In2 = (__TYPE * __restrict__) Arg->In2;                                \
	__TYPE * __restrict__ Out = (__TYPE * __restrict__) Arg->Out;                                \
	__TYPE *BufferColIn2      = (__TYPE *) Arg->BufferColIn2;                                    \
	unsigned int W_In1 = Arg->W_In1;                                                             \
	unsigned int H_In1 = Arg->H_In1;                                                             \
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */                  \
	unsigned int W_Out = Arg->W_Out;                                                             \
	unsigned int OutFirstCol = Arg->OutFirstCol;                                                 \
	int ColFirst = Arg->ColFirst;                                                                \
                                                                                                     \
	unsigned int H_In2 = W_In1;                                                                  \
	unsigned int H_Out = H_In1;                                                                  \
	unsigned int Line, Col, i;                                                                   \
	__TYPEV *VBuff1 = (__TYPEV *) (&BufferColIn2[0]);                                            \
	__TYPEV *VBuff2 = (__TYPEV *) (&BufferColIn2[1*H_In2]);                                      \
	__TYPEV *VBuff3 = (__TYPEV *) (&BufferColIn2[2*H_In2]);                                      \
	__TYPEV *VBuff4 = (__TYPEV *) (&BufferColIn2[3*H_In2]);                                      \
                                                                                                     \
	unsigned int CoreId = gap_coreid();                                                          \
	unsigned int ChunkCell = ChunkSize(H_In1);                                                   \
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell);      \
	unsigned int Iter = Last-First;                                                              \
	unsigned int C = ChunkSize(H_In2), F = CoreId*C, L  = Min(H_In2, F+C);                       \
	int OffLine = 0, OffCol = 0;                                                                 \
                                                                                                     \
	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;                              \
	for (Col=0; Col<W_In2/4; Col++) {                                                            \
		for (i=F; i<L; i++) {                                                                \
			BufferColIn2[i        ] = In2[i*W_In2+4*Col];                                \
			BufferColIn2[i+1*H_In2] = In2[i*W_In2+4*Col+1];                              \
			BufferColIn2[i+2*H_In2] = In2[i*W_In2+4*Col+2];                              \
			BufferColIn2[i+3*H_In2] = In2[i*W_In2+4*Col+3];                              \
		}                                                                                    \
		gap_waitbarrier(0);                                                                  \
		for (Line=0; Line<Iter/2; Line++) {                                                  \
	        	int l1 = 2*Line + First;                                                     \
	        	__TYPEV *VIn1 = (__TYPEV *) (&In1[(l1  )*W_In1 + 0]);                        \
	        	__TYPEV *VIn2 = (__TYPEV *) (&In1[(l1+1)*W_In1 + 0]);                        \
			__TYPEV S1 = (__TYPEV) {0.0, 0.0}, S5 = (__TYPEV) {0.0, 0.0};                \
			__TYPEV S2 = (__TYPEV) {0.0, 0.0}, S6 = (__TYPEV) {0.0, 0.0};                \
			__TYPEV S3 = (__TYPEV) {0.0, 0.0}, S7 = (__TYPEV) {0.0, 0.0};                \
			__TYPEV S4 = (__TYPEV) {0.0, 0.0}, S8 = (__TYPEV) {0.0, 0.0};                \
			for (i=0; i<W_In1/2; i++) {                                                  \
				S1 += VIn1[i] * VBuff1[i];                                           \
				S2 += VIn1[i] * VBuff2[i];                                           \
				S3 += VIn1[i] * VBuff3[i];                                           \
				S4 += VIn1[i] * VBuff4[i];                                           \
				S5 += VIn2[i] * VBuff1[i];                                           \
				S6 += VIn2[i] * VBuff2[i];                                           \
				S7 += VIn2[i] * VBuff3[i];                                           \
				S8 += VIn2[i] * VBuff4[i];                                           \
			}                                                                            \
			__TYPE s1 = S1[0]+S1[1];                                                     \
			__TYPE s2 = S2[0]+S2[1];                                                     \
			__TYPE s3 = S3[0]+S3[1];                                                     \
			__TYPE s4 = S4[0]+S4[1];                                                     \
			__TYPE s5 = S5[0]+S5[1];                                                     \
			__TYPE s6 = S6[0]+S6[1];                                                     \
			__TYPE s7 = S7[0]+S7[1];                                                     \
			__TYPE s8 = S8[0]+S8[1];                                                     \
			if (W_In1&0x1) {                                                             \
				s1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];           \
				s2 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];   \
				s3 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];   \
				s4 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];   \
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];           \
				s6 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];   \
				s7 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];   \
				s8 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];   \
			}                                                                            \
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = s1;                               \
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = s2;                               \
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = s3;                               \
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = s4;                               \
		       	Out[(l1+1+OffLine)*W_Out+4*Col  +OffCol] = s5;                               \
		       	Out[(l1+1+OffLine)*W_Out+4*Col+1+OffCol] = s6;                               \
		       	Out[(l1+1+OffLine)*W_Out+4*Col+2+OffCol] = s7;                               \
		       	Out[(l1+1+OffLine)*W_Out+4*Col+3+OffCol] = s8;                               \
		}                                                                                    \
		if (Iter&0x1) {                                                                      \
			int l1 = Last-1;                                                             \
	        	__TYPEV *VIn1 = (__TYPEV *) (&In1[(l1  )*W_In1 + 0]);                        \
			__TYPEV S1 = (__TYPEV) {0.0, 0.0};                                           \
			__TYPEV S2 = (__TYPEV) {0.0, 0.0};                                           \
			__TYPEV S3 = (__TYPEV) {0.0, 0.0};                                           \
			__TYPEV S4 = (__TYPEV) {0.0, 0.0};                                           \
			for (i=0; i<W_In1/2; i++) {                                                  \
				S1 += VIn1[i] * VBuff1[i];                                           \
				S2 += VIn1[i] * VBuff2[i];                                           \
				S3 += VIn1[i] * VBuff3[i];                                           \
				S4 += VIn1[i] * VBuff4[i];                                           \
			}                                                                            \
			__TYPE s1 = S1[0]+S1[1];                                                     \
			__TYPE s2 = S2[0]+S2[1];                                                     \
			__TYPE s3 = S3[0]+S3[1];                                                     \
			__TYPE s4 = S4[0]+S4[1];                                                     \
			if (W_In1&0x1) {                                                             \
				s1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];             \
				s2 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+1*H_In2];     \
				s3 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+2*H_In2];     \
				s4 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1+3*H_In2];     \
			}                                                                            \
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = s1;                               \
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = s2;                               \
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = s3;                               \
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = s4;                               \
		}                                                                                    \
		gap_waitbarrier(0);                                                                  \
	}                                                                                            \
	for (Col=(W_In2/4)*4; Col<W_In2; Col++) {                                                    \
		for (i=F; i<L; i++) BufferColIn2[i] = In2[i*W_In2+Col];                              \
		gap_waitbarrier(0);                                                                  \
		for (Line=0; Line<Iter/2; Line++) {                                                  \
	        	int l1 = 2*Line + First;                                                     \
	        	__TYPEV *VIn1 = (__TYPEV *) (&In1[(l1  )*W_In1 + 0]);                        \
	        	__TYPEV *VIn2 = (__TYPEV *) (&In1[(l1+1)*W_In1 + 0]);                        \
			__TYPEV S1 = (__TYPEV) {0.0, 0.0}, S5 = (__TYPEV) {0.0, 0.0};                \
			for (i=0; i<W_In1/2; i++) {                                                  \
				S1 += VIn1[i] * VBuff1[i];                                           \
				S5 += VIn2[i] * VBuff1[i];                                           \
			}                                                                            \
			__TYPE s1 = S1[0]+S1[1];                                                     \
			__TYPE s5 = S5[0]+S5[1];                                                     \
			if (W_In1&0x1) {                                                             \
				s1 += In1[(l1  )*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];           \
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];           \
			}                                                                            \
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = s1;                                 \
		       	Out[(l1+1+OffLine)*W_Out+Col  +OffCol] = s5;                                 \
		}                                                                                    \
		if (Iter&0x1) {                                                                      \
			int l1 = Last-1;                                                             \
	        	__TYPEV *VIn1 = (__TYPEV *) (&In1[(l1  )*W_In1 + 0]);                        \
			__TYPEV S1 = (__TYPEV) {0.0, 0.0};                                           \
			for (i=0; i<W_In1/2; i++) S1 += VIn1[i] * VBuff1[i];                         \
			__TYPE s1 = S1[0]+S1[1];                                                     \
			if (W_In1&0x1) s1 += In1[(l1)*W_In1 + W_In1-1] * BufferColIn2[W_In1-1];      \
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = s1;                                 \
		}                                                                                    \
		gap_waitbarrier(0);                                                                  \
	}                                                                                            \

// void KerParMatMulDSP_fp16(MatMul_DSP_T *Arg) {
//         KERPARMATMULDSP_FLOAT16(F16_DSP, F16V_DSP)
// }

void KerParMatMulDSP_f16(MatMul_DSP_T *Arg) {
        KERPARMATMULDSP_FLOAT16(f16, v2h)
}

void KerParMatMulDSP_f16a(MatMul_DSP_T *Arg) {
        KERPARMATMULDSP_FLOAT16(f16a, v2ah)
}


#define KERPARMATMULDSP_TRANSPOSED_FLOAT16(__TYPE, __TYPEV)                                     \
	__TYPE * __restrict__ In1 = (__TYPE * __restrict__) Arg->In1;                           \
	__TYPE * __restrict__ In2 = (__TYPE * __restrict__) Arg->In2;                           \
	__TYPE * __restrict__ Out = (__TYPE * __restrict__) Arg->Out;                           \
	unsigned int W_In1 = Arg->W_In1;                                                        \
	unsigned int H_In1 = Arg->H_In1;                                                        \
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */             \
	unsigned int W_Out = Arg->W_Out;                                                        \
	unsigned int OutFirstCol = Arg->OutFirstCol;                                            \
	int ColFirst = Arg->ColFirst;                                                           \
                                                                                                \
	unsigned int H_In2 = W_In1;                                                             \
	unsigned int H_Out = H_In1;                                                             \
	unsigned int Line, Col, i;                                                              \
                                                                                                \
	unsigned int CoreId = gap_coreid();                                                     \
	unsigned int ChunkCell = ChunkSize(H_In1);                                              \
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell); \
	unsigned int Iter = Last-First;                                                         \
	int OffLine = 0, OffCol = 0;                                                            \
                                                                                                \
	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;                         \
	__TYPE * pOut = Out + (OffLine+First)*W_Out + OffCol;                                   \
	for (Line=0; Line<Iter/2; Line++) {                                                     \
        	__TYPE *pIn2 = In2;                                                             \
        	int l1 = 2*Line + First;                                                        \
        	__TYPEV *VIn1 = (__TYPEV *) (&In1[(l1  )*W_In1 + 0]);                           \
        	__TYPEV *VIn2 = (__TYPEV *) (&In1[(l1+1)*W_In1 + 0]);                           \
		for (Col=0; Col<W_In2/4; Col++) {                                               \
			__TYPEV *VBuff0 = (__TYPEV *) (pIn2);                                   \
			__TYPEV *VBuff1 = (__TYPEV *) (pIn2+H_In2);                             \
			__TYPEV *VBuff2 = (__TYPEV *) (pIn2+2*H_In2);                           \
			__TYPEV *VBuff3 = (__TYPEV *) (pIn2+3*H_In2);                           \
			__TYPEV S0 = (__TYPEV) {0.0, 0.0}, S4=S0;                               \
			__TYPEV S1 = (__TYPEV) {0.0, 0.0}, S5=S1;                               \
			__TYPEV S2 = (__TYPEV) {0.0, 0.0}, S6=S2;                               \
			__TYPEV S3 = (__TYPEV) {0.0, 0.0}, S7=S3;                               \
			for (i=0; i<W_In1/2; i++) {                                             \
				S0 += VIn1[i] * VBuff0[i];                                      \
				S1 += VIn1[i] * VBuff1[i];                                      \
				S2 += VIn1[i] * VBuff2[i];                                      \
				S3 += VIn1[i] * VBuff3[i];                                      \
				S4 += VIn2[i] * VBuff0[i];                                      \
				S5 += VIn2[i] * VBuff1[i];                                      \
				S6 += VIn2[i] * VBuff2[i];                                      \
				S7 += VIn2[i] * VBuff3[i];                                      \
			}                                                                       \
			__TYPE s0 = S0[0]+S0[1];                                                \
			__TYPE s1 = S1[0]+S1[1];                                                \
			__TYPE s2 = S2[0]+S2[1];                                                \
			__TYPE s3 = S3[0]+S3[1];                                                \
			__TYPE s4 = S4[0]+S4[1];                                                \
			__TYPE s5 = S5[0]+S5[1];                                                \
			__TYPE s6 = S6[0]+S6[1];                                                \
			__TYPE s7 = S7[0]+S7[1];                                                \
			if (W_In1&0x1) {                                                        \
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];              \
				s1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];        \
				s2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];      \
				s3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];      \
				s4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];              \
				s5 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];        \
				s6 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];      \
				s7 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];      \
			}                                                                       \
		       	pOut[      (4*Col  )] = s0;                                             \
		       	pOut[      (4*Col+1)] = s1;                                             \
		       	pOut[      (4*Col+2)] = s2;                                             \
		       	pOut[      (4*Col+3)] = s3;                                             \
		       	pOut[W_Out+(4*Col  )] = s4;                                             \
		       	pOut[W_Out+(4*Col+1)] = s5;                                             \
		       	pOut[W_Out+(4*Col+2)] = s6;                                             \
		       	pOut[W_Out+(4*Col+3)] = s7;                                             \
		       	pIn2 += 4*H_In2;                                                        \
		}                                                                               \
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {                                       \
			__TYPEV *VBuff0 = (__TYPEV *) (pIn2);                                   \
			__TYPEV S0 = (__TYPEV) {0.0, 0.0}, S4=S0;                               \
			for (i=0; i<W_In1/2; i++) {                                             \
				S0 += VIn1[i] * VBuff0[i];                                      \
				S4 += VIn2[i] * VBuff0[i];                                      \
			}                                                                       \
			__TYPE s0 = S0[0]+S0[1];                                                \
			__TYPE s4 = S4[0]+S4[1];                                                \
			if (W_In1&0x1) {                                                        \
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];              \
				s4 += In1[(l1+1)*W_In1 + W_In1-1] * pIn2[W_In1-1];              \
			}                                                                       \
		       	pOut[      Col] = s0;                                                   \
		       	pOut[W_Out+Col] = s4;                                                   \
		       	pIn2 += H_In2;                                                          \
		}                                                                               \
		pOut += 2*W_Out;                                                                \
	}                                                                                       \
	if (Iter&0x1) {                                                                         \
        	__TYPE *pIn2 = In2;                                                             \
        	int l1 = Last-1;                                                                \
        	__TYPEV *VIn1 = (__TYPEV *) (&In1[(l1  )*W_In1 + 0]);                           \
        	for (Col=0; Col<W_In2/4; Col++) {                                               \
			__TYPEV *VBuff0 = (__TYPEV *) (pIn2);                                   \
			__TYPEV *VBuff1 = (__TYPEV *) (pIn2+H_In2);                             \
			__TYPEV *VBuff2 = (__TYPEV *) (pIn2+2*H_In2);                           \
			__TYPEV *VBuff3 = (__TYPEV *) (pIn2+3*H_In2);                           \
			__TYPEV S0 = (__TYPEV) {0.0, 0.0};                                      \
			__TYPEV S1 = (__TYPEV) {0.0, 0.0};                                      \
			__TYPEV S2 = (__TYPEV) {0.0, 0.0};                                      \
			__TYPEV S3 = (__TYPEV) {0.0, 0.0};                                      \
			for (i=0; i<W_In1/2; i++) {                                             \
				S0 += VIn1[i] * VBuff0[i];                                      \
				S1 += VIn1[i] * VBuff1[i];                                      \
				S2 += VIn1[i] * VBuff2[i];                                      \
				S3 += VIn1[i] * VBuff3[i];                                      \
			}                                                                       \
			__TYPE s0 = S0[0]+S0[1];                                                \
			__TYPE s1 = S1[0]+S1[1];                                                \
			__TYPE s2 = S2[0]+S2[1];                                                \
			__TYPE s3 = S3[0]+S3[1];                                                \
			if (W_In1&0x1) {                                                        \
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];              \
				s1 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+H_In2];        \
				s2 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+2*H_In2];      \
				s3 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1+3*H_In2];      \
			}                                                                       \
		       	pOut[      (4*Col  )] = s0;                                             \
		       	pOut[      (4*Col+1)] = s1;                                             \
		       	pOut[      (4*Col+2)] = s2;                                             \
		       	pOut[      (4*Col+3)] = s3;                                             \
		       	pIn2 += 4*H_In2;                                                        \
		}                                                                               \
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {                                       \
			__TYPEV *VBuff0 = (__TYPEV *) (pIn2);                                   \
			__TYPEV S0 = (__TYPEV) {0.0, 0.0};                                      \
			for (i=0; i<W_In1/2; i++) {                                             \
				S0 += VIn1[i] * VBuff0[i];                                      \
			}                                                                       \
			__TYPE s0 = S0[0]+S0[1];                                                \
			if (W_In1&0x1) {                                                        \
				s0 += In1[(l1  )*W_In1 + W_In1-1] * pIn2[W_In1-1];              \
			}                                                                       \
		       	pOut[(W_In2-1)] = s0;                                                   \
		       	pIn2 += H_In2;                                                          \
		}                                                                               \
        }                                                                                       \
	gap_waitbarrier(0);                                                                     \

// void KerParMatMulDSPT_fp16(MatMul_DSP_T *Arg) {
//         KERPARMATMULDSP_TRANSPOSED_FLOAT16(F16_DSP, F16V_DSP)
// }

void KerParMatMulDSPT_f16(MatMul_DSP_T *Arg) {
        KERPARMATMULDSP_TRANSPOSED_FLOAT16(f16, v2h)
}

void KerParMatMulDSPT_f16a(MatMul_DSP_T *Arg) {
        KERPARMATMULDSP_TRANSPOSED_FLOAT16(f16a, v2ah)
}


void KerParMatMulDSP_f32(MatMul_DSP_T *Arg)

{
	float * __restrict__ In1 = (float *__restrict__) Arg->In1;
	float * __restrict__ In2 = (float *__restrict__) Arg->In2;
	float * __restrict__ Out = (float *__restrict__) Arg->Out;
	float *BufferColIn2      = (float *) Arg->BufferColIn2;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = Last-First;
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
			float S1 = 0.0, S5 = 0.0;
			float S2 = 0.0, S6 = 0.0;
			float S3 = 0.0, S7 = 0.0;
			float S4 = 0.0, S8 = 0.0;
			for (i=0; i<W_In1; i++) {
                                float In11 = In1[(l1  )*W_In1+i];
				S1 += In1[(l1  )*W_In1+i] * BufferColIn2[i        ];
				S2 += In1[(l1  )*W_In1+i] * BufferColIn2[i+1*H_In2];
				S3 += In1[(l1  )*W_In1+i] * BufferColIn2[i+2*H_In2];
				S4 += In1[(l1  )*W_In1+i] * BufferColIn2[i+3*H_In2];

				S5 += In1[(l1+1)*W_In1+i] * BufferColIn2[i        ];
				S6 += In1[(l1+1)*W_In1+i] * BufferColIn2[i+1*H_In2];
				S7 += In1[(l1+1)*W_In1+i] * BufferColIn2[i+2*H_In2];
				S8 += In1[(l1+1)*W_In1+i] * BufferColIn2[i+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = S1;
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = S2;
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = S3;
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = S4;
		       	Out[(l1+1+OffLine)*W_Out+4*Col  +OffCol] = S5;
		       	Out[(l1+1+OffLine)*W_Out+4*Col+1+OffCol] = S6;
		       	Out[(l1+1+OffLine)*W_Out+4*Col+2+OffCol] = S7;
		       	Out[(l1+1+OffLine)*W_Out+4*Col+3+OffCol] = S8;
		}
		if (Iter&0x1) {
			int l1 = Last-1;
			float S1 = 0.0;
			float S2 = 0.0;
			float S3 = 0.0;
			float S4 = 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += In1[(l1  )*W_In1+i] * BufferColIn2[i        ];
				S2 += In1[(l1  )*W_In1+i] * BufferColIn2[i+1*H_In2];
				S3 += In1[(l1  )*W_In1+i] * BufferColIn2[i+2*H_In2];
				S4 += In1[(l1  )*W_In1+i] * BufferColIn2[i+3*H_In2];
			}
		       	Out[(l1  +OffLine)*W_Out+4*Col  +OffCol] = S1;
		       	Out[(l1  +OffLine)*W_Out+4*Col+1+OffCol] = S2;
		       	Out[(l1  +OffLine)*W_Out+4*Col+2+OffCol] = S3;
		       	Out[(l1  +OffLine)*W_Out+4*Col+3+OffCol] = S4;
		}
		gap_waitbarrier(0);
	}
	for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
		for (i=F; i<L; i++) BufferColIn2[i] = In2[i*W_In2+Col];
		gap_waitbarrier(0);
		for (Line=0; Line<Iter/2; Line++) {
	        	int l1 = 2*Line + First;
			float S1 = 0.0, S5 = 0.0;
			for (i=0; i<W_In1; i++) {
				S1 += In1[(l1  )*W_In1+i] * BufferColIn2[i];
				S5 += In1[(l1+1)*W_In1+i] * BufferColIn2[i];
			}
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = S1;
		       	Out[(l1+1+OffLine)*W_Out+Col  +OffCol] = S5;
		}
		if (Iter&0x1) {
			int l1 = Last-1;
			float S1 = 0.0;
			for (i=0; i<W_In1; i++) S1 += In1[l1*W_In1+i] * BufferColIn2[i];
		       	Out[(l1  +OffLine)*W_Out+Col  +OffCol] = S1;
		}
		gap_waitbarrier(0);
	}
}

void KerParMatMulDSPT_f32(MatMul_DSP_T *Arg)

{
	float * __restrict__ In1 = (float *__restrict__) Arg->In1;
	float * __restrict__ In2 = (float *__restrict__) Arg->In2;
	float * __restrict__ Out = (float *__restrict__) Arg->Out;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = Last-First;
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	float * pOut = Out + (OffLine+First)*W_Out + OffCol;
	for (Line=0; Line<Iter/2; Line++) {
        	float *pIn2 = In2;
        	int l1 = 2*Line + First;
		for (Col=0; Col<W_In2/4; Col++) {
			float S0 = 0.0, S4 = 0.0;
			float S1 = 0.0, S5 = 0.0;
			float S2 = 0.0, S6 = 0.0;
			float S3 = 0.0, S7 = 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += In1[(l1  )*W_In1+i] * pIn2[i        ];
				S1 += In1[(l1  )*W_In1+i] * pIn2[i+  H_In2];
				S2 += In1[(l1  )*W_In1+i] * pIn2[i+2*H_In2];
				S3 += In1[(l1  )*W_In1+i] * pIn2[i+3*H_In2];

				S4 += In1[(l1+1)*W_In1+i] * pIn2[i        ];
				S5 += In1[(l1+1)*W_In1+i] * pIn2[i+  H_In2];
				S6 += In1[(l1+1)*W_In1+i] * pIn2[i+2*H_In2];
				S7 += In1[(l1+1)*W_In1+i] * pIn2[i+3*H_In2];
			}
		       	pOut[      (4*Col  )] = S0;
		       	pOut[      (4*Col+1)] = S1;
		       	pOut[      (4*Col+2)] = S2;
		       	pOut[      (4*Col+3)] = S3;
		       	pOut[W_Out+(4*Col  )] = S4;
		       	pOut[W_Out+(4*Col+1)] = S5;
		       	pOut[W_Out+(4*Col+2)] = S6;
		       	pOut[W_Out+(4*Col+3)] = S7;
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			float S0 = 0.0, S4 = 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += In1[(l1  )*W_In1+i] * pIn2[i];
				S4 += In1[(l1+1)*W_In1+i] * pIn2[i];
			}
		       	pOut[      Col] = S0;
		       	pOut[W_Out+Col] = S4;
		       	pIn2 += H_In2;
		}
		pOut += 2*W_Out;
	}
	if (Iter&0x1) {
        	float *pIn2 = In2;
        	int l1 = Last-1;
        	for (Col=0; Col<W_In2/4; Col++) {
			float S0 = 0.0;
			float S1 = 0.0;
			float S2 = 0.0;
			float S3 = 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += In1[(l1  )*W_In1+i] * pIn2[i        ];
				S1 += In1[(l1  )*W_In1+i] * pIn2[i+  H_In2];
				S2 += In1[(l1  )*W_In1+i] * pIn2[i+2*H_In2];
				S3 += In1[(l1  )*W_In1+i] * pIn2[i+3*H_In2];
			}
		       	pOut[      (4*Col  )] = S0;
		       	pOut[      (4*Col+1)] = S1;
		       	pOut[      (4*Col+2)] = S2;
		       	pOut[      (4*Col+3)] = S3;
		       	pIn2 += 4*H_In2;
		}
		for (Col=(W_In2/4)*4; Col<W_In2; Col++) {
			float S0 = 0.0;
			for (i=0; i<W_In1; i++) {
				S0 += In1[(l1  )*W_In1+i] * pIn2[i];
			}
		       	pOut[Col] = S0;
		       	pIn2 += H_In2;
		}
        }
	gap_waitbarrier(0);
}

void KerParCplxMatMulDSP_f32(MatMul_DSP_T *Arg)

{
	float * __restrict__ In1 = (float *__restrict__) Arg->In1;
	float * __restrict__ In2 = (float *__restrict__) Arg->In2;
	float * __restrict__ Out = (float *__restrict__) Arg->Out;
	float *BufferColIn2      = (float *) Arg->BufferColIn2;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = Last-First;
	unsigned int C = ChunkSize(H_In2), F = CoreId*C, L  = Min(H_In2, F+C);
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	for (Col=0; Col<W_In2/2; Col++) {
		for (i=F; i<L; i++) {
			BufferColIn2[(2*i  )          ] = In2[i*2*W_In2+(2*(2*Col  )  )];
                        BufferColIn2[(2*i+1)          ] = In2[i*2*W_In2+(2*(2*Col  )+1)];

                        BufferColIn2[(2*i  )+2*1*H_In2] = In2[i*2*W_In2+(2*(2*Col+1)  )];
                        BufferColIn2[(2*i+1)+2*1*H_In2] = In2[i*2*W_In2+(2*(2*Col+1)+1)];
		}
		gap_waitbarrier(0);
		for (unsigned int l1=0; l1<Iter/2; l1++) {
			float S1R = 0.0, S1I = 0.0;
			float S2R = 0.0, S2I = 0.0;
			float S3R = 0.0, S3I = 0.0;
			float S4R = 0.0, S4I = 0.0;
			for (i=0; i<W_In1; i++) {
                                float In1R = In1[(First + 2*l1  )*2*W_In1+(2*i  )];
                                float In1I = In1[(First + 2*l1  )*2*W_In1+(2*i+1)];
                                float In2R = In1[(First + 2*l1+1)*2*W_In1+(2*i  )];
                                float In2I = In1[(First + 2*l1+1)*2*W_In1+(2*i+1)];

				S1R += In1R * BufferColIn2[(2*i  )          ];
                                S1R -= In1I * BufferColIn2[(2*i+1)          ];

				S1I += In1R * BufferColIn2[(2*i+1)          ];
                                S1I += In1I * BufferColIn2[(2*i  )          ];

				S2R += In1R * BufferColIn2[(2*i  )+2*1*H_In2];
                                S2R -= In1I * BufferColIn2[(2*i+1)+2*1*H_In2];

				S2I += In1R * BufferColIn2[(2*i+1)+2*1*H_In2];
                                S2I += In1I * BufferColIn2[(2*i  )+2*1*H_In2];

				S3R += In2R * BufferColIn2[(2*i  )          ];
                                S3R -= In2I * BufferColIn2[(2*i+1)          ];

				S3I += In2R * BufferColIn2[(2*i+1)          ];
                                S3I += In2I * BufferColIn2[(2*i  )          ];

				S4R += In2R * BufferColIn2[(2*i  )+2*1*H_In2];
                                S4R -= In2I * BufferColIn2[(2*i+1)+2*1*H_In2];

				S4I += In2R * BufferColIn2[(2*i+1)+2*1*H_In2];
                                S4I += In2I * BufferColIn2[(2*i  )+2*1*H_In2];

			}

		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col  ] = S1R;
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col+1] = S1I;
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col+2] = S2R;
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col+3] = S2I;

		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col  ] = S3R;
		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+1] = S3I;
		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+2] = S4R;
		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+3] = S4I;
		}
                if (Iter & 0x1) {
			float S1R = 0.0, S1I = 0.0;
			float S2R = 0.0, S2I = 0.0;
			for (i=0; i<W_In1; i++) {
                                float In1R = In1[(Last-1)*2*W_In1+(2*i  )];
                                float In1I = In1[(Last-1)*2*W_In1+(2*i+1)];

				S1R += In1R * BufferColIn2[(2*i  )          ];
                                S1R -= In1I * BufferColIn2[(2*i+1)          ];

				S1I += In1R * BufferColIn2[(2*i+1)          ];
                                S1I += In1I * BufferColIn2[(2*i  )          ];

				S2R += In1R * BufferColIn2[(2*i  )+2*1*H_In2];
                                S2R -= In1I * BufferColIn2[(2*i+1)+2*1*H_In2];

				S2I += In1R * BufferColIn2[(2*i+1)+2*1*H_In2];
                                S2I += In1I * BufferColIn2[(2*i  )+2*1*H_In2];

			}

		       	Out[(Last-1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col  ] = S1R;
		       	Out[(Last-1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+1] = S1I;
		       	Out[(Last-1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+2] = S2R;
		       	Out[(Last-1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+3] = S2I;

		}
		gap_waitbarrier(0);
	}
	if (W_In2 & 0x1) {
		for (i=F; i<L; i++) {
                        BufferColIn2[2*i] = In2[i*2*W_In2+(W_In2-1)];
                }
		gap_waitbarrier(0);
		for (unsigned int l1=First; l1<Last; l1++) {
			float S1R = 0.0, S1I = 0.0;
			for (i=0; i<W_In1; i++) {
				S1R += In1[l1*2*W_In1+(2*i)  ] * BufferColIn2[(2*i  )] - \
                                       In1[l1*2*W_In1+(2*i+1)] * BufferColIn2[(2*i+1)];

				S1I += In1[l1*2*W_In1+(2*i)  ] * BufferColIn2[(2*i+1)] + \
                                       In1[l1*2*W_In1+(2*i+1)] * BufferColIn2[(2*i  )];

			}
		       	Out[(l1+OffLine)*2*W_Out + 2*OffCol + 2*Col  ] = S1R;
		       	Out[(l1+OffLine)*2*W_Out + 2*OffCol + 2*Col+1] = S1I;
		}
		gap_waitbarrier(0);
	}
}

void KerParCplxMatMulDSPT_f32(MatMul_DSP_T *Arg)

{
	float * __restrict__ In1 = (float *__restrict__) Arg->In1;
	float * __restrict__ In2 = (float *__restrict__) Arg->In2;
	float * __restrict__ Out = (float *__restrict__) Arg->Out;
	unsigned int W_In1 = Arg->W_In1;
	unsigned int H_In1 = Arg->H_In1;
	unsigned int W_In2 = Arg->W_In2; 	/* H_In2 = W_In1 by construction */
	unsigned int W_Out = Arg->W_Out;
	unsigned int OutFirstCol = Arg->OutFirstCol;
	int ColFirst = Arg->ColFirst;

	unsigned int H_In2 = W_In1;
	unsigned int H_Out = H_In1;
	unsigned int Line, Col, i;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H_In1);
	unsigned int First = Min(H_In1, CoreId*ChunkCell), Last  = Min(H_In1, First+ChunkCell);
	unsigned int Iter = Last-First;
	int OffLine = 0, OffCol = 0;

	if (ColFirst) OffLine = OutFirstCol; else OffCol = OutFirstCol;
	for (unsigned int l1=0; l1<Iter/2; l1++) {
        	float *pIn2 = In2;
		for (Col=0; Col<W_In2/2; Col++) {
			float S0R = 0.0, S0I = 0.0;
			float S1R = 0.0, S1I = 0.0;
			float S2R = 0.0, S2I = 0.0;
			float S3R = 0.0, S3I = 0.0;
			for (i=0; i<W_In1; i++) {
				S0R += In1[(First+2*l1  )*2*W_In1+(2*i  )] * pIn2[(2*i  )];
                                S0R -= In1[(First+2*l1  )*2*W_In1+(2*i+1)] * pIn2[(2*i+1)];

				S0I += In1[(First+2*l1  )*2*W_In1+(2*i  )] * pIn2[(2*i+1)];
                                S0I += In1[(First+2*l1  )*2*W_In1+(2*i+1)] * pIn2[(2*i  )];

				S1R += In1[(First+2*l1  )*2*W_In1+(2*i  )] * pIn2[(2*i  )+2*1*H_In2];
                                S1R -= In1[(First+2*l1  )*2*W_In1+(2*i+1)] * pIn2[(2*i+1)+2*1*H_In2];

				S1I += In1[(First+2*l1  )*2*W_In1+(2*i  )] * pIn2[(2*i+1)+2*1*H_In2];
                                S1I += In1[(First+2*l1  )*2*W_In1+(2*i+1)] * pIn2[(2*i  )+2*1*H_In2];

				S2R += In1[(First+2*l1+1)*2*W_In1+(2*i  )] * pIn2[(2*i  )];
                                S2R -= In1[(First+2*l1+1)*2*W_In1+(2*i+1)] * pIn2[(2*i+1)];

				S2I += In1[(First+2*l1+1)*2*W_In1+(2*i  )] * pIn2[(2*i+1)];
                                S2I += In1[(First+2*l1+1)*2*W_In1+(2*i+1)] * pIn2[(2*i  )];

				S3R += In1[(First+2*l1+1)*2*W_In1+(2*i  )] * pIn2[(2*i  )+2*1*H_In2];
                                S3R -= In1[(First+2*l1+1)*2*W_In1+(2*i+1)] * pIn2[(2*i+1)+2*1*H_In2];

				S3I += In1[(First+2*l1+1)*2*W_In1+(2*i  )] * pIn2[(2*i+1)+2*1*H_In2];
                                S3I += In1[(First+2*l1+1)*2*W_In1+(2*i+1)] * pIn2[(2*i  )+2*1*H_In2];
			}
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col  ] = S0R;
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col+1] = S0I;
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col+2] = S1R;
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*2*Col+3] = S1I;

		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col  ] = S2R;
		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+1] = S2I;
		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+2] = S3R;
		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*2*Col+3] = S3I;
		       	pIn2 += 2*2*H_In2;
		}
                if (W_In2 & 0x1) {
			float S0R = 0.0, S0I = 0.0;
			float S2R = 0.0, S2I = 0.0;
			for (i=0; i<W_In1; i++) {
				S0R += In1[(First+2*l1  )*2*W_In1+(2*i  )] * pIn2[(2*i  )];
                                S0R -= In1[(First+2*l1  )*2*W_In1+(2*i+1)] * pIn2[(2*i+1)];

				S0I += In1[(First+2*l1  )*2*W_In1+(2*i  )] * pIn2[(2*i+1)];
                                S0I += In1[(First+2*l1  )*2*W_In1+(2*i+1)] * pIn2[(2*i  )];

				S2R += In1[(First+2*l1+1)*2*W_In1+(2*i  )] * pIn2[(2*i  )];
                                S2R -= In1[(First+2*l1+1)*2*W_In1+(2*i+1)] * pIn2[(2*i+1)];

				S2I += In1[(First+2*l1+1)*2*W_In1+(2*i  )] * pIn2[(2*i+1)];
                                S2I += In1[(First+2*l1+1)*2*W_In1+(2*i+1)] * pIn2[(2*i  )];
			}
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*(W_In2-1)  ] = S0R;
		       	Out[(First+2*l1  +OffLine)*2*W_Out + 2*OffCol + 2*(W_In2-1)+1] = S0I;

		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*(W_In2-1)  ] = S2R;
		       	Out[(First+2*l1+1+OffLine)*2*W_Out + 2*OffCol + 2*(W_In2-1)+1] = S2I;
                }
	}
        if (Iter & 0x1) {
        	float *pIn2 = In2;
		for (Col=0; Col<W_In2; Col++) {
			float S1R = 0.0, S1I = 0.0;
			for (i=0; i<W_In1; i++) {
				S1R += In1[(Last-1)*2*W_In1+(2*i)  ] * In2[2*H_In2*Col + (2*i  )];
                                S1R -= In1[(Last-1)*2*W_In1+(2*i+1)] * In2[2*H_In2*Col + (2*i+1)];

				S1I += In1[(Last-1)*2*W_In1+(2*i)  ] * In2[2*H_In2*Col + (2*i+1)];
                                S1I += In1[(Last-1)*2*W_In1+(2*i+1)] * In2[2*H_In2*Col + (2*i  )];

			}
		       	Out[((Last-1)+OffLine)*2*W_Out + 2*OffCol + 2*Col  ] = S1R;
		       	Out[((Last-1)+OffLine)*2*W_Out + 2*OffCol + 2*Col+1] = S1I;
		}
		gap_waitbarrier(0);
        }
	gap_waitbarrier(0);
}
