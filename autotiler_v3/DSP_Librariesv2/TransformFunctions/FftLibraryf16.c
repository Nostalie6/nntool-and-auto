#include "at_api.h"
#include "DspLib.h"

static inline unsigned int __attribute__((always_inline)) ChunkSize(unsigned int X)

{
  unsigned int NCore;
  unsigned int Log2Core;
  unsigned int Chunk;

  NCore = gap_ncore();
  Log2Core = gap_fl1(NCore);
  Chunk = (X>>Log2Core) + ((X&(NCore-1))!=0);
  return Chunk;

}

/* ------------------------------------------- FFT Butterfly Kernels for Radix4 ------------------------------------------- */

static inline void Radix4FFTKernel_Twiddle0_f16(v2h *InOutA, v2h *InOutB, v2h *InOutC, v2h *InOutD, int Inverse)

{
        v2h A = *InOutA;
        v2h B = *InOutB;
        v2h C = *InOutC;
        v2h D = *InOutD;

        v2h rotmjB = B-D;
        rotmjB = __builtin_shuffle(rotmjB, (v2s){1, 0});
        rotmjB = rotmjB * (v2h){1.0, -1.0}; // --> rotmjB = {Bi - Di, -(Br - Dr)}

        *InOutA = ((A + C) + (B  + D ));
        *InOutB = ((A - C) + rotmjB);
        *InOutC = ((A + C) - (B  + D ));
        *InOutD = ((A - C) - rotmjB);

        A = *InOutA;
        B = *InOutB;
        C = *InOutC;
        D = *InOutD;
}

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

static inline v2h CplxMult_f16_Bis(v2h A, v2h B)

{
        f16 Ar=A[0];
        f16 Ai=A[1];
        f16 Br=B[0];
        f16 Bi=B[1];

        return (v2h){(Ar*Br-Ai*Bi), (Ar*Bi+Ai*Br)};
}

static inline void Radix4FFTKernelDIF_f16(v2h *InOutA, v2h *InOutB, v2h *InOutC, v2h *InOutD,
                                   v2h W1, v2h W2, v2h W3, int Inverse)

{
        v2h A = *InOutA;
        v2h B = *InOutB;
        v2h C = *InOutC;
        v2h D = *InOutD;

        v2h A1, B1, C1, D1, B2, D2;
        v2h rotmjB = B-D;

        rotmjB = __builtin_shuffle(rotmjB, (v2s){1, 0});
        rotmjB = rotmjB * (v2h){1.0, -1.0}; // --> rotmjB = {Bi - Di, -(Br - Dr)}

        A1 = ((A + C) + (B + D)); // A1 = {(Ar + Cr) + (Br + Dr), (Ai + Ci) + (Bi + Di)}
        B1 = ((A - C) + rotmjB ); // B1 = {(Ar - Cr) + (Bi - Di), (Ai - Ci) - (Br - Dr)}
        C1 = ((A + C) - (B + D)); // C1 = {(Ar + Cr) - (Br + Dr), (Ai + Ci) - (Bi + Di)}
        D1 = ((A - C) - rotmjB ); // D1 = {(Ar - Cr) - (Bi - Di), (Ai - Ci) + (Br - Dr)}

        B1 = CplxMult_f16(B1, W1); C1 = CplxMult_f16(C1, W2); D1 = CplxMult_f16(D1, W3);

        *InOutA = A1; *InOutB = B1; *InOutC = C1; *InOutD = D1;
}

/* ---------------------------------------- FFT Kernels -------------------------------------------- */

void Radix4FFT_DIF_Seq_f16(f16 *__restrict__ Data, f16 *__restrict__ Twiddles, int N_fft, int Inverse)

{
        int iCnt1, iCnt2, iCnt3,
            iL,    iM,    iQ,
            iA,    iB,    iC,     iD;
        int iLog4N  = (gap_fl1(N_fft))>>1;
        v2h *DataV  = (v2h *) Data;
        v2h *CoeffV = (v2h *) Twiddles;
        int CoreId;

        int i;

        if (Inverse) {
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        DataV[iCnt1][1] = -DataV[iCnt1][1];
                }
        }
        // Layers 0,1,2 ...
        iL = 1; iM = N_fft >> 2;
        for (iCnt1 = 0; iCnt1 < (iLog4N-1); ++iCnt1) {
                iQ = 0;
                for (iCnt2 = 0; iCnt2 < iM; ++iCnt2) {
                        iA = iCnt2;
                        v2h W1 = CoeffV[  iQ], W2 = CoeffV[2*iQ], W3 = CoeffV[3*iQ];
                        for (iCnt3 = 0; iCnt3 < iL; ++iCnt3) {
                                Radix4FFTKernelDIF_f16((v2h *) (DataV + iA       ), (v2h *) (DataV + iA + iM), 
                                                       (v2h *) (DataV + iA + 2*iM), (v2h *) (DataV + iA + 3*iM),
                                                       W1, W2, W3, 0);
                                iA = iA + 4 * iM;
                        }
                        iQ += iL;
                }
                iL <<= 2; iM >>= 2;
        }
        // Final layer for known twiddles
        iA = 0; iL = (N_fft>>2); iM = 1;
        for (iCnt3 = 0; iCnt3 < iL; ++iCnt3) {
                Radix4FFTKernel_Twiddle0_f16((v2h *) (DataV + iA       ), (v2h *) (DataV + iA +   iM),
                                             (v2h *) (DataV + iA + 2*iM), (v2h *) (DataV + iA + 3*iM), 0);
                iA =  iA + 4 * iM;
        }
        if (Inverse) {
                float invN = 1.0 / (float) N_fft;
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        DataV[iCnt1][0] =  DataV[iCnt1][0] * invN;
                        DataV[iCnt1][1] = -DataV[iCnt1][1] * invN;
                }
        }
}

void Radix4FFT_DIF_Par_f16(FFT_Arg_T *Arg)

{
        f16 *__restrict__ Data = (f16 *) Arg->Data;
        f16 *__restrict__ Twiddles = (f16 *) Arg->Twiddles;
        unsigned int N_fft = Arg->N_fft;
        int Inverse = Arg->Inverse;

        int iCnt1, iCnt2, iCnt3,
            iL,    iM,    iQ,
            iA,    iB,    iC,     iD;
        int iLog4N  = (gap_fl1(N_fft))>>1;
        v2h *DataV  = (v2h *) Data;
        v2h *CoeffV = (v2h *) Twiddles;
        unsigned int CoreId;
        int First, Last, Chunk;

        int i;

        CoreId = gap_coreid();
        if (Arg->Inverse) {
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        DataV[iCnt1][1] = -DataV[iCnt1][1];
                }
                gap_waitbarrier(0);
        }

        // Layers 0,1, ... , (iLog4N-2)
        iM = N_fft >> 2; iL = 1;
        for (iCnt1 = 0; iCnt1 < (iLog4N-2); ++iCnt1) {
                Chunk = (iM/gap_ncore());
                First =  CoreId*Chunk; Last = First+Chunk;
                iQ    = First*iL;
                for (iCnt2 = First; iCnt2 < Last; ++iCnt2) {
                        iA = iCnt2;
                        v2h W1 = CoeffV[  iQ], W2 = CoeffV[2*iQ], W3 = CoeffV[3*iQ];
                        for (iCnt3 = 0; iCnt3 < iL; ++iCnt3) {
                                Radix4FFTKernelDIF_f16((v2h *) (DataV + iA       ), (v2h *) (DataV + iA + iM), 
                                                       (v2h *) (DataV + iA + 2*iM), (v2h *) (DataV + iA + 3*iM),
                                                       W1, W2, W3, Inverse);
                                iA = iA + 4 * iM;
                        }
                        iQ += iL;
                }
                iL <<= 2; iM >>= 2;
                // Synchronize all cores for current layer of the trellis
                gap_waitbarrier(0);
        }
        // Layer iLog4N - 2
        iM = 4; iL = (N_fft>>(2+2)); iQ = 0;
        for (iCnt2 = 0; iCnt2 < iM; ++iCnt2) {
                v2h W1 = CoeffV[  iQ], W2 = CoeffV[2*iQ], W3 = CoeffV[3*iQ];
                Chunk = (iL/gap_ncore());
                First =  CoreId*Chunk; Last = First+Chunk;
                iA = iCnt2 + Chunk*CoreId*4*iM;
                for (iCnt3 = First; iCnt3 < Last; ++iCnt3) {
                        Radix4FFTKernelDIF_f16((v2h *) (DataV + iA       ), (v2h *) (DataV + iA + iM), 
                                               (v2h *) (DataV + iA + 2*iM), (v2h *) (DataV + iA + 3*iM),
                                               W1, W2, W3, Inverse);
                        iA = iA + 4 * iM;
                }
                iQ += iL;
                // Synchronize all cores for current layer of the trellis
                gap_waitbarrier(0);
        }

        // Layer iLog4N - 1
        iM = 1; iL = (N_fft>>2);
        Chunk = iL/gap_ncore();
        First =  CoreId*Chunk; Last = First+Chunk;
        iA =  CoreId*Chunk*4*iM;
        for (iCnt3 = First; iCnt3 < Last; ++iCnt3) {
                Radix4FFTKernel_Twiddle0_f16((v2h *) (DataV + iA       ), (v2h *) (DataV + iA +   iM),
                                             (v2h *) (DataV + iA + 2*iM), (v2h *) (DataV + iA + 3*iM), Inverse);
                iA =  iA + 4 * iM;
        }
        // Synchronize all cores for last layer of the trellis
        gap_waitbarrier(0);
        if (Arg->Inverse) {
                f16 invN = (f16) 1.0 / N_fft;
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        DataV[iCnt1][0] =  DataV[iCnt1][0]*invN;
                        DataV[iCnt1][1] = -DataV[iCnt1][1]*invN;
                }
                gap_waitbarrier(0);
        }
}

/* ------------------------------------------------------------ Radix 2 FFT Implementations -------------------------------------------------------- */

void Radix2FFT_DIF_Seq_f16(f16 *__restrict__ Data, f16 *__restrict__ Twiddles, int N_fft, int Inverse)

{
        int iLog2N  = gap_fl1(N_fft);
        int iCnt1, iCnt2, iCnt3,
            iQ,    iL,    iM,
            iA,    iB;
        v2h *CoeffV = (v2h *) Twiddles;
        v2h *DataV  = (v2h *) Data;

        iL = 1;
        iM = N_fft / 2;

        if (Inverse) {
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        DataV[iCnt1][1] = -DataV[iCnt1][1];
                }
        }
        for (iCnt1 = 0; iCnt1 < (iLog2N-1); iCnt1++) {
                iQ = 0;
                for (iCnt2 = 0; iCnt2 < iM; iCnt2++) {
                        v2h W = CoeffV[iQ];
                        iA = iCnt2;
                        for (iCnt3 = 0; iCnt3 < iL; iCnt3++) {
                                v2h Tmp;
                                iB = iA + iM;
                                Tmp       = DataV[iA] - DataV[iB];
                                DataV[iA] = DataV[iA] + DataV[iB];
                                DataV[iB] = CplxMult_f16(Tmp, W);
                                iA = iA + 2 * iM;
                        }
                        iQ += iL;
                }
                iL <<= 1;
                iM >>= 1;
        }
        iA = 0;
        /* Last Layer: W = (1, 0) */
        for (iCnt3 = 0; iCnt3 < (N_fft>>1); iCnt3++) {
                v2h Tmp;
                iB = iA + 1;
                Tmp = (DataV[iA] - DataV[iB]);
                DataV[iA] = (DataV[iA] + DataV[iB]);
                DataV[iB] = Tmp;
                iA = iA + 2;
        }
        if (Inverse) {
                f16 invN = 1.0 / (f16) N_fft;
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        DataV[iCnt1][0] =  DataV[iCnt1][0] * invN;
                        DataV[iCnt1][1] = -DataV[iCnt1][1] * invN;
                }
        }
}

void Radix2FFT_DIF_Par_f16(FFT_Arg_T *Arg)

{
        f16 *__restrict__ Data = (f16 * __restrict__) Arg->Data;
        f16 *__restrict__ Twiddles = (f16 * __restrict__) Arg->Twiddles;
        unsigned int N_fft = Arg->N_fft;

        int iLog2N  = gap_fl1(N_fft);
        int iCnt1, iCnt2, iCnt3,
            iQ,    iL,    iM,
            iA,    iB;
        v2h *CoeffV = (v2h *) Twiddles;
        v2h *DataV  = (v2h *) Data;
        unsigned int CoreId;
        int First, Last, Chunk;

        CoreId = gap_coreid();
        if (Arg->Inverse) {
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        DataV[iCnt1][1] = -DataV[iCnt1][1];
                }
                gap_waitbarrier(0);
        }

        iL = 1;
        iM = N_fft / 2;
        for (iCnt1 = 0; iCnt1 < (iLog2N-3); iCnt1++) {
                Chunk = (iM/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                iQ = First*iL;
                for (iCnt2 = First; iCnt2 < Last; iCnt2++) {
                        v2h W = CoeffV[iQ];
                        iA = iCnt2;
                        for (iCnt3 = 0; iCnt3 < iL; iCnt3++) {
                                v2h Tmp;
                                iB = iA + iM;
                                Tmp       = DataV[iA] - DataV[iB];
                                DataV[iA] = DataV[iA] + DataV[iB];
                                DataV[iB] = CplxMult_f16(Tmp, W);
                                iA = iA + 2 * iM;
                        }
                        iQ += iL;
                }
                iL <<= 1;
                iM >>= 1;
                // Synchronize all cores for current layer of the trellis
                gap_waitbarrier(0);
        }

        iM = 4;
        iL = N_fft >> 3;
        iQ = 0;
        for (iCnt2 = 0; iCnt2 < iM; iCnt2++) {
                v2h W = CoeffV[iQ];
                Chunk = (iL/gap_ncore()); First =  CoreId*Chunk; Last = First+Chunk;
                iA = iCnt2 + Chunk*CoreId*2*iM;

                for (iCnt3 = First; iCnt3 < Last; iCnt3++) {
                        v2h Tmp;
                        iB = iA + iM;
                        Tmp       = (DataV[iA] - DataV[iB]);
                        DataV[iA] = (DataV[iA] + DataV[iB]);
                        DataV[iB] = CplxMult_f16(Tmp, W);
                        iA = iA + 2 * iM;
                }
                iQ += iL;
        }
        // Synchronize all cores for current layer of the trellis
        gap_waitbarrier(0);

        iM = 2;
        iL = N_fft >> 2;
        iQ = 0;
        for (iCnt2 = 0; iCnt2 < iM; iCnt2++) {
                v2h W = CoeffV[iQ];
                Chunk = (iL/gap_ncore()); First =  CoreId*Chunk; Last = First+Chunk;
                iA = iCnt2 + Chunk*CoreId*2*iM;

                for (iCnt3 = First; iCnt3 < Last; iCnt3++) {
                        v2h Tmp;
                        iB = iA + iM;
                        Tmp       = (DataV[iA] - DataV[iB]);
                        DataV[iA] = (DataV[iA] + DataV[iB]);
                        DataV[iB] = CplxMult_f16(Tmp, W);
                        iA = iA + 2 * iM;
                }
                iQ += iL;
        }
        // Synchronize all cores for current layer of the trellis
        gap_waitbarrier(0);

        /* Last Layer: W = (1, 0) */
        Chunk = ((N_fft>>1)/gap_ncore()); First =  CoreId*Chunk; Last = Min(First+Chunk, (N_fft>>1));
        iA = 2*Chunk*CoreId;
        for (iCnt3 = First; iCnt3 < Last; iCnt3++) {
                v2h A = DataV[iA];
                v2h B = DataV[iA+1];
                DataV[iA  ] = A + B;
                DataV[iA+1] = A - B;
                iA = iA + 2;
        }
        // Synchronize all cores for current layer of the trellis
        gap_waitbarrier(0);
        if (Arg->Inverse) {
                f16 invN = (f16) 1.0 / N_fft;
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        DataV[iCnt1][0] =  DataV[iCnt1][0]*invN;
                        DataV[iCnt1][1] = -DataV[iCnt1][1]*invN;
                }
                gap_waitbarrier(0);
        }
}

/* Real Sample FFT functions: Sequential */

void RFFT_DIF_Seq_f16(f16 *Data, f16 *RFFT_Out, f16 *Twiddles, f16 *RTwiddles, short int *SwapTable, int N_fft)
{
        v2h *__restrict__ RFFT_OutV = (v2h * __restrict__) RFFT_Out;
        v2h *__restrict__ RTwiddlesV = (v2h * __restrict__) RTwiddles;

        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Seq_f16(Data, Twiddles, (N_fft>>1), 0);
        } else {
                Radix2FFT_DIF_Seq_f16(Data, Twiddles, (N_fft>>1), 0);
        }
        SwapSamples_Seq_f16(Data, SwapTable, (N_fft>>1));

        int  k;                                 /* Loop Counter */
        f16 twR, twI;                         /* RFFT Twiddle coefficients */
        v2h *pA = (v2h *) Data;               /* increasing pointer */
        v2h *pB = (v2h *) Data;               /* decreasing pointer */
        f16 xAR, xAI, xBR, xBI;               /* temporary variables */
        v2h xA, xB, t1, t2, tw;
        f16 t1a, t1b;                         /* temporary variables */
        f16 p0, p1, p2, p3;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        /* Pack first and last sample of the frequency domain together */
        xBR = pB[0][0];
        xBI = pB[0][1];
 
        // real(tw * (xB - xA)) = twR * (xBR - xAR) - twI * (xBI - xAI);
        // imag(tw * (xB - xA)) = twI * (xBR - xAR) + twR * (xBI - xAI);
        RFFT_OutV[0][0] = xBR + xBI;
        RFFT_OutV[0][1] = 0.0f;
        // XA(1) = 1/2*( U1 - imag(U2) +  i*( U1 +imag(U2) ));
        RFFT_OutV[k+1][0] = xBR - xBI;
        RFFT_OutV[k+1][1] = 0.0f;

        pB  = pA + k;
        pA += 1;
        RTwiddlesV += 1;
        RFFT_OutV += 1;
        for (int i=0; i<k; i++) {
                /*
                    function X = my_split_rfft(X, ifftFlag)
                    % X is a series of real numbers
                    L  = length(X);
                    XC = X(1:2:end) +i*X(2:2:end);
                    XA = fft(XC);
                    XB = conj(XA([1 end:-1:2]));
                    TW = i*exp(-2*pi*i*[0:L/2-1]/L).';
                    for l = 2:L/2
                    XA(l) = 1/2 * (XA(l) + XB(l) + TW(l) * (XB(l) - XA(l)));
                    end
                    XA(1) = 1/2* (XA(1) + XB(1) + TW(1) * (XB(1) - XA(1))) + i*( 1/2*( XA(1) + XB(1) + i*( XA(1) - XB(1))));
                    X = XA;
                */
                xA = pA[ i];
                xB = pB[-i];

                tw = RTwiddlesV[i];
                /* t1 = {xBR - xAR, xBI + xAI} */
                /* t1 = {xBR + xAR,-xBI + xAI} */
                t2 = xB * (v2h) {1.0, -1.0};
                t1 = t2 - xA;
                t2 = t2 + xA;
                RFFT_OutV[i] = (CplxMult_f16(tw, t1) + t2) * (v2h) {0.5f, 0.5f};
        }
        #ifdef PRINTDEB
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) ((N_fft>>1)+1); j++) printf("%f%+fj, ",  RFFT_OutV[j-1][0], RFFT_OutV[j-1][1]); printf("])\n");
        #endif
}

void IRFFT_DIF_Seq_f16(f16 *Data, f16 *RFFT_Out, f16 *Twiddles, f16 *RTwiddles, short int *SwapTable, int N_fft)
{
        v2h *__restrict__ RFFT_OutV = (v2h * __restrict__) RFFT_Out;
        v2h *__restrict__ RTwiddlesV = (v2h * __restrict__) RTwiddles;

        int  k;                                 /* Loop Counter */
        f16 twR, twI;                         /* RFFT Twiddle coefficients */
        v2h *pA = (v2h *) Data;               /* increasing pointer */
        v2h *pB = (v2h *) Data;               /* decreasing pointer */
        f16 xAR, xAI, xBR, xBI;               /* temporary variables */
        v2h xA, xB, xBconj, t1, t2, tw;
        f16 t1a, t1b;                         /* temporary variables */
        f16 p0, p1, p2, p3;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        xAR = pA[0][0];
        xAI = pA[0][1];
        xBR = pA[k+1][0];

        RFFT_OutV[0][0] = 0.5f * ( xAR + xAI + xBR);
        RFFT_OutV[0][1] = 0.5f * ( xAR + xAI - xBR);

        pB  =  pA + k;
        pA +=  1;
        RTwiddlesV += 1;
        RFFT_OutV += 1;
        for (int i=0; i<k; i++)
        {
                /* G is half of the frequency complex spectrum */
                //for k = 2:N
                //    Xk(k) = 1/2 * (G(k) + conj(G(N-k+2)) + Tw(k)*( G(k) - conj(G(N-k+2))));
                xB =  pB[-i];
                xA =  pA[ i];

                tw = RTwiddlesV[i];
                xBconj = xB * (v2h) {1.0, -1.0};
                t1 = xA - xBconj;
                t2 = xA + xBconj;

                // xA + xB* - {t1R*twR + twI*t1I, -t1R*twI + t1I*twR} = 
                // {xAR + xBR - t1R*twR - twI*t1I = xAR + xBR - r - s,
                //  xAI - xBI + t1R*twI - twR*t1I = xAI - xBI + t - u}
                RFFT_OutV[i] = (t2 - CplxMult_f16(tw*(v2h){1.0, -1.0}, t1)) * (v2h) {0.5f, 0.5f};
        }
        RFFT_OutV -= 1;

        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Seq_f16(RFFT_Out, Twiddles, (N_fft>>1), 1);
        } else {
                Radix2FFT_DIF_Seq_f16(RFFT_Out, Twiddles, (N_fft>>1), 1);
        }
        SwapSamples_Seq_f16(RFFT_Out, SwapTable, (N_fft>>1));

        #ifdef PRINTDEB
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) (N_fft>>1); j++) printf("%f%+fj, ",  RFFT_OutV[j][0], RFFT_OutV[j][1]); printf("])\n");
        #endif
}

void RFFT_DIF_ParSeq_f16(RFFT_Arg_T *Arg){
        AT_DSP_PARSEQ_HEADER_RFFT(f16, RFFT_DIF_Seq_f16)
}

/* Real Sample FFT functions: Parallel */
void RFFT_DIF_Par_f16(RFFT_Arg_T *Arg){
        v2h *__restrict__ Data = (v2h * __restrict__) Arg->Data;
        v2h *__restrict__ RFFT_Out = (v2h * __restrict__) Arg->RFFT_Out;
        v2h *__restrict__ Twiddles = (v2h * __restrict__) Arg->Twiddles;
        v2h *__restrict__ RTwiddles = (v2h * __restrict__) Arg->RTwiddles;
        short *__restrict__ SwapTable = (short int *__restrict__) Arg->SwapTable;
        unsigned int N_fft = Arg->N_fft;

        FFT_Arg_T FFTArg = (FFT_Arg_T){Data, Twiddles, N_fft>>1, 0};
        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Par_f16(&FFTArg);
        } else {
                Radix2FFT_DIF_Par_f16(&FFTArg);
        }
        SwapSamples_Arg_T SwapArg = (SwapSamples_Arg_T){Data, SwapTable, N_fft>>1};
        SwapSamples_Par_f16(&SwapArg);
        // for (int i=0; i<N_fft>>1; i++) printf("%f%+fj, ", Data[i][0], Data[i][1]);

        int First, Last, Chunk, CoreId;
        CoreId = gap_coreid();

        int  k;                                 /* Loop Counter */
        f16 twR, twI;                         /* RFFT Twiddle coefficients */
        v2h *pA = (v2h *) Data;               /* increasing pointer */
        v2h *pB = (v2h *) Data;               /* decreasing pointer */
        f16 xAR, xAI, xBR, xBI;               /* temporary variables */
        v2h xA, xB, t1, t2, tw;
        f16 t1a, t1b;                         /* temporary variables */
        f16 p0, p1, p2, p3;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        /* Pack first and last sample of the frequency domain together */
        if (CoreId == 0){
                xBR = pB[0][0];
                xBI = pB[0][1];
         
                // real(tw * (xB - xA)) = twR * (xBR - xAR) - twI * (xBI - xAI);
                // imag(tw * (xB - xA)) = twI * (xBR - xAR) + twR * (xBI - xAI);
                RFFT_Out[0][0] = xBR + xBI;
                RFFT_Out[0][1] = 0.0f;
                // XA(1) = 1/2*( U1 - imag(U2) +  i*( U1 +imag(U2) ));
                RFFT_Out[k+1][0] = xBR - xBI;
                RFFT_Out[k+1][1] = 0.0f;
        }
        gap_waitbarrier(0);

        Chunk = ChunkSize(k);
        First = CoreId*Chunk; Last = Min(First+Chunk, k);
        pB  = pA + k;
        pA += 1;
        RTwiddles += 1;
        RFFT_Out += 1;
        for (int i=First; i<Last; i++) {
                /*
                    function X = my_split_rfft(X, ifftFlag)
                    % X is a series of real numbers
                    L  = length(X);
                    XC = X(1:2:end) +i*X(2:2:end);
                    XA = fft(XC);
                    XB = conj(XA([1 end:-1:2]));
                    TW = i*exp(-2*pi*i*[0:L/2-1]/L).';
                    for l = 2:L/2
                    XA(l) = 1/2 * (XA(l) + XB(l) + TW(l) * (XB(l) - XA(l)));
                    end
                    XA(1) = 1/2* (XA(1) + XB(1) + TW(1) * (XB(1) - XA(1))) + i*( 1/2*( XA(1) + XB(1) + i*( XA(1) - XB(1))));
                    X = XA;
                */
                xA = pA[ i];
                xB = pB[-i];

                tw = RTwiddles[i];
                /* t1 = {xBR - xAR, xBI + xAI} */
                /* t1 = {xBR + xAR,-xBI + xAI} */
                t2 = xB * (v2h) {1.0, -1.0};
                t1 = t2 - xA;
                t2 = t2 + xA;
                RFFT_Out[i] = (CplxMult_f16(tw, t1) + t2) * (v2h) {0.5f, 0.5f};
        }
        gap_waitbarrier(0);
#ifdef PRINTDEB
if (CoreId==0){
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) ((N_fft>>1)+1); j++) printf("%f%+fj, ",  RFFT_Out[j-1][0], RFFT_Out[j-1][1]); printf("])\n");
}
#endif
}

void IRFFT_DIF_Par_f16(RFFT_Arg_T *Arg){
        v2h *__restrict__ Data = (v2h * __restrict__) Arg->Data;
        v2h *__restrict__ RFFT_Out = (v2h * __restrict__) Arg->RFFT_Out;
        v2h *__restrict__ Twiddles = (v2h * __restrict__) Arg->Twiddles;
        v2h *__restrict__ RTwiddles = (v2h * __restrict__) Arg->RTwiddles;
        short *__restrict__ SwapTable = (short int *__restrict__) Arg->SwapTable;
        unsigned int N_fft = Arg->N_fft;

        int First, Last, Chunk, CoreId;
        CoreId = gap_coreid();

        int  k;                                 /* Loop Counter */
        f16 twR, twI;                         /* RFFT Twiddle coefficients */
        v2h *pA = (v2h *) Data;               /* increasing pointer */
        v2h *pB = (v2h *) Data;               /* decreasing pointer */
        f16 xAR, xAI, xBR, xBI;               /* temporary variables */
        v2h xA, xB, xBconj, t1, t2, tw;
        f16 t1a, t1b;                         /* temporary variables */
        f16 p0, p1, p2, p3;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        if (CoreId == 0){
                xAR = pA[0][0];
                xAI = pA[0][1];
                xBR = pA[k+1][0];

                RFFT_Out[0][0] = 0.5f * ( xAR + xAI + xBR);
                RFFT_Out[0][1] = 0.5f * ( xAR + xAI - xBR);
        }
        Chunk = ChunkSize(k);
        First = CoreId*Chunk; Last = Min(First+Chunk, k);
        pB  =  pA + k;
        pA +=  1;
        RTwiddles += 1;
        RFFT_Out += 1;
        for (int i=First; i<Last; i++)
        {
                /* G is half of the frequency complex spectrum */
                //for k = 2:N
                //    Xk(k) = 1/2 * (G(k) + conj(G(N-k+2)) + Tw(k)*( G(k) - conj(G(N-k+2))));
                xB =  pB[-i];
                xA =  pA[ i];

                tw = RTwiddles[i];
                xBconj = xB * (v2h) {1.0, -1.0};
                t1 = xA - xBconj;
                t2 = xA + xBconj;

                // xA + xB* - {t1R*twR + twI*t1I, -t1R*twI + t1I*twR} = 
                // {xAR + xBR - t1R*twR - twI*t1I = xAR + xBR - r - s,
                //  xAI - xBI + t1R*twI - twR*t1I = xAI - xBI + t - u}
                RFFT_Out[i] = (t2 - CplxMult_f16(tw*(v2h){1.0, -1.0}, t1)) * (v2h) {0.5f, 0.5f};
        }
        gap_waitbarrier(0);
        RFFT_Out -= 1;

#ifdef PRINTDEB
if (CoreId==0){
        printf("\nin_ifft = np.array([\n\t"); for (int j=0; j<(int) (N_fft>>1); j++) printf("%f%+fj, ",  RFFT_Out[j][0], RFFT_Out[j][1]); printf("])\n");
}
#endif
        FFT_Arg_T FFTArg = (FFT_Arg_T){RFFT_Out, Twiddles, N_fft>>1, 1};
        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Par_f16(&FFTArg);
        } else {
                Radix2FFT_DIF_Par_f16(&FFTArg);
        }
        SwapSamples_Arg_T SwapArg = (SwapSamples_Arg_T){RFFT_Out, SwapTable, N_fft>>1};
        SwapSamples_Par_f16(&SwapArg);

#ifdef PRINTDEB
if (CoreId==0){
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) (N_fft>>1); j++) printf("%f, %f, ",  RFFT_Out[j][0], RFFT_Out[j][1]); printf("])\n");
}
#endif
}

/* -------------------------------------------------------- Swap Functions ------------------------------------------------------------- */

void SwapSamples_Seq_f16(f16 *Data, short int *SwapTable, int Ni)

{
        v2h *__restrict__ DataV = (v2h *) Data;
        for (int i = 0; i < Ni; i++) {
                int SwapIndex = SwapTable[i];
                if (i < SwapIndex) {
                v2h S = DataV[i];
                       DataV[i] = DataV[SwapIndex]; DataV[SwapIndex] = S;
                }
        }
}

void SwapSamples_Par_f16(SwapSamples_Arg_T *Arg)

{
        v2h *__restrict__ Data = (v2h *) Arg->Data;
        short *__restrict__ SwapTable = Arg->SwapTable;
        int Ni = Arg->Ni;
        int i;
        unsigned int CoreId;
        int First, Last, Chunk;

        CoreId = gap_coreid();

        Chunk = (Ni/gap_ncore()); First =  CoreId*Chunk; Last = Min(First+Chunk, Ni);
        // for (i = 0; i < Ni; i++) {
        for (i = First; i < Last; i++) {
                int SwapIndex = SwapTable[i];
                if (i < SwapIndex) {
                        v2h S = Data[i];
                        Data[i] = Data[SwapIndex]; Data[SwapIndex] = S;
                }
        }
        // Synchronize all cores for current layer of the trellis
        gap_waitbarrier(0);
        #ifdef PRINTDEB
        if (CoreId==0){
                printf("\nout_swapped_fft = np.array([\n\t"); for (int j=0; j<Ni; j++) printf("%f%+fj, ",  Data[j][0], Data[j][1]); printf("])\n");
        }
        #endif
}
