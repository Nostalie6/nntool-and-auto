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


#if 1
static inline v2h CplxMult_f16(v2h A, v2h B)

{
        v2h P0, P1, P2, P3;

        P0 = A*B;
        B = __builtin_shuffle(B, (v2s){1,0});
        P1 = A*B;
        P2 = __builtin_shuffle(P0, P1, (v2s){0,2});
        P3 = __builtin_shuffle(P0, P1, (v2s){1,3});
        P3 = P3 * (v2h) {-1.0, 1.0};
        return P3+P2;
}
#else
static inline v2h CplxMult_f16(v2h A, v2h B)

{
        f16 Ar=A[0];
        f16 Ai=A[1];
        f16 Br=B[0];
        f16 Bi=B[1];

        return (v2h){(Ar*Br-Ai*Bi), (Ar*Bi+Ai*Br)};
}
#endif

void KerParCplxMatMulDSP_f16(MatMul_DSP_T *Arg)

{
        v2h * __restrict__ In1 = (v2h *__restrict__) Arg->In1;
        v2h * __restrict__ In2 = (v2h *__restrict__) Arg->In2;
        v2h * __restrict__ Out = (v2h *__restrict__) Arg->Out;
        v2h *BufferColIn2      = (v2h *) Arg->BufferColIn2;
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
                        BufferColIn2[        i] = In2[i*W_In2+(2*Col  )];
                        BufferColIn2[H_In2 + i] = In2[i*W_In2+(2*Col+1)];
                }
                gap_waitbarrier(0);
                for (unsigned int l1=0; l1<Iter/2; l1++) {
                        v2h S1 = (v2h) {0.0, 0.0};
                        v2h S2 = (v2h) {0.0, 0.0};
                        v2h S3 = (v2h) {0.0, 0.0};
                        v2h S4 = (v2h) {0.0, 0.0};
                        for (i=0; i<W_In1; i++) {
                                v2h In11cplx = In1[(First + 2*l1  )*W_In1+i];
                                v2h In12cplx = In1[(First + 2*l1+1)*W_In1+i];

                                S1 += CplxMult_f16(In11cplx, BufferColIn2[i      ]);
                                S2 += CplxMult_f16(In11cplx, BufferColIn2[i+H_In2]);
                                S3 += CplxMult_f16(In12cplx, BufferColIn2[i      ]);
                                S4 += CplxMult_f16(In12cplx, BufferColIn2[i+H_In2]);
                        }

                        Out[(First+2*l1  +OffLine)*W_Out + OffCol + 2*Col  ] = S1;
                        Out[(First+2*l1  +OffLine)*W_Out + OffCol + 2*Col+1] = S2;
                        Out[(First+2*l1+1+OffLine)*W_Out + OffCol + 2*Col  ] = S3;
                        Out[(First+2*l1+1+OffLine)*W_Out + OffCol + 2*Col+1] = S4;
                }
                if (Iter & 0x1) {
                        v2h S1 = (v2h) {0.0, 0.0};
                        v2h S2 = (v2h) {0.0, 0.0};
                        for (i=0; i<W_In1; i++) {
                                v2h In1cplx = In1[(Last-1)*W_In1+i];

                                S1 += CplxMult_f16(In1cplx, BufferColIn2[i      ]);
                                S2 += CplxMult_f16(In1cplx, BufferColIn2[i+H_In2]);
                        }

                        Out[(Last-1+OffLine)*W_Out + OffCol + 2*Col  ] = S1;
                        Out[(Last-1+OffLine)*W_Out + OffCol + 2*Col+1] = S2;
                }
                gap_waitbarrier(0);
        }
        if (W_In2 & 0x1) {
                for (i=F; i<L; i++) {
                        BufferColIn2[i] = In2[i*W_In2+(W_In2-1)];
                }
                gap_waitbarrier(0);
                for (unsigned int l1=First; l1<Last; l1++) {
                        v2h S1 = (v2h) {0.0, 0.0};
                        for (i=0; i<W_In1; i++) {
                                S1 += CplxMult_f16(In1[l1*W_In1+i], BufferColIn2[i]);
                        }
                        Out[(l1+OffLine)*W_Out + OffCol + Col  ] = S1;
                }
                gap_waitbarrier(0);
        }
}

void KerParCplxMatMulDSPT_f16(MatMul_DSP_T *Arg)

{
        v2h * __restrict__ In1 = (v2h *__restrict__) Arg->In1;
        v2h * __restrict__ In2 = (v2h *__restrict__) Arg->In2;
        v2h * __restrict__ Out = (v2h *__restrict__) Arg->Out;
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
                v2h *pIn2 = In2;
                for (Col=0; Col<W_In2/2; Col++) {
                        v2h S0 = (v2h) {0.0, 0.0};
                        v2h S1 = (v2h) {0.0, 0.0};
                        v2h S2 = (v2h) {0.0, 0.0};
                        v2h S3 = (v2h) {0.0, 0.0};
                        for (i=0; i<W_In1; i++) {
                                S0 += CplxMult_f16(In1[(First + 2*l1  )*W_In1+i], pIn2[i      ]);
                                S1 += CplxMult_f16(In1[(First + 2*l1  )*W_In1+i], pIn2[i+H_In2]);
                                S2 += CplxMult_f16(In1[(First + 2*l1+1)*W_In1+i], pIn2[i      ]);
                                S3 += CplxMult_f16(In1[(First + 2*l1+1)*W_In1+i], pIn2[i+H_In2]);
                        }
                        Out[(First+2*l1  +OffLine)*W_Out + OffCol + 2*Col  ] = S0;
                        Out[(First+2*l1  +OffLine)*W_Out + OffCol + 2*Col+1] = S1;
                        Out[(First+2*l1+1+OffLine)*W_Out + OffCol + 2*Col  ] = S2;
                        Out[(First+2*l1+1+OffLine)*W_Out + OffCol + 2*Col+1] = S3;

                        pIn2 += 2*H_In2;
                }
                if (W_In2 & 0x1) {
                        v2h S0 = (v2h) {0.0, 0.0};
                        v2h S2 = (v2h) {0.0, 0.0};
                        for (i=0; i<W_In1; i++) {
                                S0 += CplxMult_f16(In1[(First + 2*l1  )*W_In1+i], pIn2[i]);
                                S2 += CplxMult_f16(In1[(First + 2*l1+1)*W_In1+i], pIn2[i]);
                        }
                        Out[(First+2*l1  +OffLine)*W_Out + OffCol + (W_In2-1)] = S0;
                        Out[(First+2*l1+1+OffLine)*W_Out + OffCol + (W_In2-1)] = S2;
                }
        }
        if (Iter & 0x1) {
                v2h *pIn2 = In2;
                for (Col=0; Col<W_In2; Col++) {
                        v2h S0 = (v2h) {0.0, 0.0};
                        for (i=0; i<W_In1; i++) {
                                S0 += CplxMult_f16(In1[(Last-1)*W_In1+i], In2[H_In2*Col + i]);

                        }
                        Out[((Last-1)+OffLine)*W_Out + OffCol + Col] = S0;
                }
        }
        gap_waitbarrier(0);
}
