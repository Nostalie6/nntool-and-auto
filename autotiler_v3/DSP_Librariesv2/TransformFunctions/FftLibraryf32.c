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

static inline void Radix4FFTKernel_Twiddle0_f32(float *InOutA, float *InOutB, float *InOutC, float *InOutD, unsigned int Inverse)

{
        float B1r, D1r;
        float B1i, D1i;

        float Ar = InOutA[0];
        float Ai = InOutA[1];
        float Br = InOutB[0];
        float Bi = InOutB[1];
        float Cr = InOutC[0];
        float Ci = InOutC[1];
        float Dr = InOutD[0];
        float Di = InOutD[1];

        B1r = Bi; B1i = -Br;
        D1r = Di; D1i = -Dr;

        InOutA[0] = ((Ar + Cr) + (Br  + Dr ));
        InOutA[1] = ((Ai + Ci) + (Bi  + Di ));
        InOutB[0] = ((Ar - Cr) + (B1r - D1r));
        InOutB[1] = ((Ai - Ci) + (B1i - D1i));
        InOutC[0] = ((Ar + Cr) - (Br  + Dr ));
        InOutC[1] = ((Ai + Ci) - (Bi  + Di ));
        InOutD[0] = ((Ar - Cr) - (B1r - D1r));
        InOutD[1] = ((Ai - Ci) - (B1i - D1i));
}

static inline void Radix4FFTKernelDIF_f32(float *InOutA, float *InOutB, float *InOutC, float *InOutD,
                                   float W1r, float W1i, float W2r, float W2i, float W3r, float W3i, unsigned int Inverse)

{
        float A1r, A1i, B1r, B1i, C1r, C1i, D1r, D1i;
        float Tmp; //B2r, B2i, D2r, D2i,

        float Ar = InOutA[0];
        float Ai = InOutA[1];
        float Br = InOutB[0];
        float Bi = InOutB[1];
        float Cr = InOutC[0];
        float Ci = InOutC[1];
        float Dr = InOutD[0];
        float Di = InOutD[1];

        A1r = ((Ar + Cr) + (Br  +  Dr));
        A1i = ((Ai + Ci) + (Bi  +  Di));
        B1r = ((Ar - Cr) + (Bi  -  Di));
        B1i = ((Ai - Ci) - (Br  -  Dr));
        C1r = ((Ar + Cr) - (Br  +  Dr));
        C1i = ((Ai + Ci) - (Bi  +  Di));
        D1r = ((Ar - Cr) - (Bi  -  Di));
        D1i = ((Ai - Ci) + (Br  -  Dr));

        Tmp = B1r; B1r = (B1r*W1r - B1i*W1i); B1i = (Tmp*W1i + B1i*W1r);
        Tmp = C1r; C1r = (C1r*W2r - C1i*W2i); C1i = (Tmp*W2i + C1i*W2r);
        Tmp = D1r; D1r = (D1r*W3r - D1i*W3i); D1i = (Tmp*W3i + D1i*W3r);

        InOutA[0] = A1r;
        InOutA[1] = A1i;
        InOutB[0] = B1r;
        InOutB[1] = B1i;
        InOutC[0] = C1r;
        InOutC[1] = C1i;
        InOutD[0] = D1r;
        InOutD[1] = D1i;

}

void Radix4FFT_DIF_Seq_f32(float *__restrict__ Data, float *__restrict__ Twiddles, int N_fft, int Inverse)

{
        int iCnt1, iCnt2, iCnt3,
            iL,    iM,    iQ,
            iA,    iB,    iC,     iD;
        int iLog4N  = (gap_fl1(N_fft))>>1;
        int CoreId;

        int i;

        if (Inverse) {
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1];
                }
        }
        // Layers 0,1,2 ...
        iL = 1; iM = N_fft >> 2;
        for (iCnt1 = 0; iCnt1 < (iLog4N-1); ++iCnt1) {
                iQ = 0;
                for (iCnt2 = 0; iCnt2 < iM; ++iCnt2) {
                        float W1r = Twiddles[2*  iQ], W1i = Twiddles[2*  iQ + 1],
                              W2r = Twiddles[2*2*iQ], W2i = Twiddles[2*2*iQ + 1],
                              W3r = Twiddles[2*3*iQ], W3i = Twiddles[2*3*iQ + 1];
                        iA = iCnt2;
                        for (iCnt3 = 0; iCnt3 < iL; ++iCnt3) {
                                Radix4FFTKernelDIF_f32((Data + 2*(iA       )), (Data + 2*(iA +   iM)), 
                                                       (Data + 2*(iA + 2*iM)), (Data + 2*(iA + 3*iM)),
                                                       W1r, W1i, W2r, W2i, W3r, W3i, 0);
                                iA = iA + 4 * iM;
                        }
                        iQ += iL;
                }
                iL <<= 2; iM >>= 2;
        }
        // Final layer for known twiddles
        iA = 0; iL = (N_fft>>2); iM = 1;
        for (iCnt3 = 0; iCnt3 < iL; ++iCnt3) {
                Radix4FFTKernel_Twiddle0_f32((Data + 2*(iA       )), (Data + 2*(iA +   iM)),
                                             (Data + 2*(iA + 2*iM)), (Data + 2*(iA + 3*iM)), 0);
                iA =  iA + 4 * iM;
        }
        if (Inverse) {
                float invN = 1.0 / (float) N_fft;
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        Data[2*iCnt1  ] =  Data[2*iCnt1  ] * invN;
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1] * invN;
                }
        }
}

void Radix4FFT_DIF_Par_f32(FFT_Arg_T *Arg)

{
        float *__restrict__ Data = (float *) Arg->Data;
        float *__restrict__ Twiddles = (float *) Arg->Twiddles;
        unsigned int N_fft = Arg->N_fft;
        int Inverse = Arg->Inverse;

        int iCnt1, iCnt2, iCnt3,
            iL,    iM,    iQ,
            iA,    iB,    iC,     iD;
        int iLog4N  = (gap_fl1(N_fft))>>1;
        unsigned int CoreId;
        int First, Last, Chunk;

        int i;

        CoreId = gap_coreid();
        if (Arg->Inverse) {
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1];
                }
                gap_waitbarrier(0);
        }

        // Layers 0,1, ... , (iLog4N-2)
        iM = N_fft >> 2; iL = 1;
        for (iCnt1 = 0; iCnt1 < (iLog4N-2); ++iCnt1) {
                Chunk = (iM/gap_ncore());
                First = CoreId*Chunk; Last = First+Chunk;
                iQ    = First*iL;
                for (iCnt2 = First; iCnt2 < Last; ++iCnt2) {
                        float W1r = Twiddles[2*  iQ], W1i = Twiddles[2*  iQ + 1],
                              W2r = Twiddles[2*2*iQ], W2i = Twiddles[2*2*iQ + 1],
                              W3r = Twiddles[2*3*iQ], W3i = Twiddles[2*3*iQ + 1];
                        iA = iCnt2;
                        for (iCnt3 = 0; iCnt3 < iL; ++iCnt3) {
                                Radix4FFTKernelDIF_f32((Data + 2*(iA       )), (Data + 2*(iA +   iM)), 
                                                       (Data + 2*(iA + 2*iM)), (Data + 2*(iA + 3*iM)),
                                                       W1r, W1i, W2r, W2i, W3r, W3i, 0);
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
                float W1r = Twiddles[2*  iQ], W1i = Twiddles[2*  iQ + 1],
                      W2r = Twiddles[2*2*iQ], W2i = Twiddles[2*2*iQ + 1],
                      W3r = Twiddles[2*3*iQ], W3i = Twiddles[2*3*iQ + 1];
                Chunk = (iL/gap_ncore());
                First =  CoreId*Chunk; Last = First+Chunk;
                iA = iCnt2 + Chunk*CoreId*4*iM;
                for (iCnt3 = First; iCnt3 < Last; ++iCnt3) {
                        Radix4FFTKernelDIF_f32((Data + 2*(iA       )), (Data + 2*(iA +   iM)), 
                                               (Data + 2*(iA + 2*iM)), (Data + 2*(iA + 3*iM)),
                                               W1r, W1i, W2r, W2i, W3r, W3i, 0);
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
                Radix4FFTKernel_Twiddle0_f32((Data + 2*(iA       )), (Data + 2*(iA +   iM)),
                                             (Data + 2*(iA + 2*iM)), (Data + 2*(iA + 3*iM)), 0);
                iA =  iA + 4 * iM;
        }
        // Synchronize all cores for last layer of the trellis
        gap_waitbarrier(0);

        if (Arg->Inverse) {
                float invN = 1.0 / (float) N_fft;
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        Data[2*iCnt1]   =  Data[2*iCnt1]   * invN;
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1] * invN;
                }
                gap_waitbarrier(0);
        }
}

/* ------------------------------------------------------------ Radix 2 FFT Implementations -------------------------------------------------------- */

void Radix2FFT_DIF_Seq_f32(float *__restrict__ Data, float *__restrict__ Twiddles, int N_fft, int Inverse)

{
        int iLog2N  = gap_fl1(N_fft);
        int iCnt1, iCnt2, iCnt3,
            iQ,    iL,    iM,
            iA,    iB;

        iL = 1;
        iM = N_fft / 2;

        if (Inverse) {
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1];
                }
        }
        for (iCnt1 = 0; iCnt1 < (iLog2N-1); iCnt1++) {
                iQ = 0;
                for (iCnt2 = 0; iCnt2 < iM; iCnt2++) {
                        float Wr = Twiddles[2*iQ], Wi = Twiddles[2*iQ+1];
                        iA = iCnt2;
                        for (iCnt3 = 0; iCnt3 < iL; iCnt3++) {
                                float Tmpr, Tmpi;
                                iB = iA + iM;
                                Tmpr = Data[2*iA  ] - Data[2*iB  ];
                                Tmpi = Data[2*iA+1] - Data[2*iB+1];
                                Data[2*iA  ] = (Data[2*iA  ] + Data[2*iB  ]);
                                Data[2*iA+1] = (Data[2*iA+1] + Data[2*iB+1]);
                                Data[2*iB  ] = (Tmpr*Wr - Tmpi*Wi);
                                Data[2*iB+1] = (Tmpr*Wi + Tmpi*Wr);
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
                float Tmpr, Tmpi;
                iB = iA + 1;
                Tmpr = Data[2*iA  ] - Data[2*iB  ];
                Tmpi = Data[2*iA+1] - Data[2*iB+1];
                Data[2*iA  ] = (Data[2*iA  ] + Data[2*iB  ]);
                Data[2*iA+1] = (Data[2*iA+1] + Data[2*iB+1]);
                Data[2*iB  ] = Tmpr;
                Data[2*iB+1] = Tmpi;
                iA = iA + 2;
        }
        if (Inverse) {
                float invN = 1.0 / (float) N_fft;
                for (iCnt1=0; iCnt1<N_fft; iCnt1++){
                        Data[2*iCnt1  ] =  Data[2*iCnt1  ] * invN;
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1] * invN;
                }
        }
}

void Radix2FFT_DIF_Par_f32(FFT_Arg_T *Arg)

{
        float *__restrict__ Data = (float * __restrict__) Arg->Data;
        float *__restrict__ Twiddles = (float * __restrict__) Arg->Twiddles;
        unsigned int N_fft = Arg->N_fft;

        int iLog2N  = gap_fl1(N_fft);
        int iCnt1, iCnt2, iCnt3,
            iQ,    iL,    iM,
            iA,    iB;
        unsigned int CoreId;
        int First, Last, Chunk;

        CoreId = gap_coreid();
        if (Arg->Inverse) {
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1];
                }
                gap_waitbarrier(0);
        }

        iL = 1;
        iM = N_fft / 2;
        for (iCnt1 = 0; iCnt1 < (iLog2N-3); iCnt1++) {
                Chunk = (iM/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                iQ = First*iL;
                for (iCnt2 = First; iCnt2 < Last; iCnt2++) {
                        float Wr = Twiddles[2*iQ], Wi = Twiddles[2*iQ+1];
                        iA = iCnt2;
                        for (iCnt3 = 0; iCnt3 < iL; iCnt3++) {
                                float Tmpr, Tmpi;
                                iB = iA + iM;
                                Tmpr = Data[2*iA  ] - Data[2*iB  ];
                                Tmpi = Data[2*iA+1] - Data[2*iB+1];
                                Data[2*iA  ] = (Data[2*iA  ] + Data[2*iB  ]);
                                Data[2*iA+1] = (Data[2*iA+1] + Data[2*iB+1]);
                                Data[2*iB  ] = (Tmpr*Wr - Tmpi*Wi);
                                Data[2*iB+1] = (Tmpr*Wi + Tmpi*Wr);
                                iA = iA + 2 * iM;
                        }
                        iQ += iL;
                }
                iL <<= 1;
                iM >>= 1;
                // Synchronize all cores for current layer of the trellis
                gap_waitbarrier(0);
        }

        // Layer iLog2N - 3
        iM = 4;
        iL = N_fft >> 3;
        iQ = 0;
        for (iCnt2 = 0; iCnt2 < iM; iCnt2++) {
                float Wr = Twiddles[2*iQ], Wi = Twiddles[2*iQ+1];
                Chunk = (iL/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                iA = iCnt2 + Chunk*CoreId*2*iM;
                for (iCnt3 = First; iCnt3 < Last; iCnt3++) {
                        float Tmpr, Tmpi;
                        iB = iA + iM;
                        Tmpr = Data[2*iA  ] - Data[2*iB  ];
                        Tmpi = Data[2*iA+1] - Data[2*iB+1];
                        Data[2*iA  ] = (Data[2*iA  ] + Data[2*iB  ]);
                        Data[2*iA+1] = (Data[2*iA+1] + Data[2*iB+1]);
                        Data[2*iB  ] = (Tmpr*Wr - Tmpi*Wi);
                        Data[2*iB+1] = (Tmpr*Wi + Tmpi*Wr);
                        iA = iA + 2 * iM;
                }
                iQ += iL;
        }
        // Synchronize all cores for current layer of the trellis
        gap_waitbarrier(0);

        // Layer iLog2N - 2
        iM = 2;
        iL = N_fft >> 2;
        iQ = 0;
        for (iCnt2 = 0; iCnt2 < iM; iCnt2++) {
                float Wr = Twiddles[2*iQ], Wi = Twiddles[2*iQ+1];
                Chunk = (iL/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                iA = iCnt2 + Chunk*CoreId*2*iM;
                for (iCnt3 = First; iCnt3 < Last; iCnt3++) {
                        float Tmpr, Tmpi;
                        iB = iA + iM;
                        Tmpr = Data[2*iA  ] - Data[2*iB  ];
                        Tmpi = Data[2*iA+1] - Data[2*iB+1];
                        Data[2*iA  ] = (Data[2*iA  ] + Data[2*iB  ]);
                        Data[2*iA+1] = (Data[2*iA+1] + Data[2*iB+1]);
                        Data[2*iB  ] = (Tmpr*Wr - Tmpi*Wi);
                        Data[2*iB+1] = (Tmpr*Wi + Tmpi*Wr);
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
                float Tmpr, Tmpi;
                iB = iA + 1;
                Tmpr = Data[2*iA  ] - Data[2*iB  ];
                Tmpi = Data[2*iA+1] - Data[2*iB+1];
                Data[2*iA  ] = (Data[2*iA  ] + Data[2*iB  ]);
                Data[2*iA+1] = (Data[2*iA+1] + Data[2*iB+1]);
                Data[2*iB  ] = Tmpr;
                Data[2*iB+1] = Tmpi;
                iA = iA + 2;
        }
        // Synchronize all cores for current layer of the trellis
        gap_waitbarrier(0);

        if (Arg->Inverse) {
                float invN = 1.0 / (float) N_fft;
                Chunk = (N_fft/gap_ncore()); First = CoreId*Chunk; Last = First+Chunk;
                for (iCnt1=First; iCnt1<Last; iCnt1++){
                        Data[2*iCnt1]   =  Data[2*iCnt1]   * invN;
                        Data[2*iCnt1+1] = -Data[2*iCnt1+1] * invN;
                }
                gap_waitbarrier(0);
        }
}


void RFFT_DIF_Seq_f32(float *Data, float *RFFT_Out, float *Twiddles, float *RTwiddles, short int *SwapTable, int N_fft)
{
        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Seq_f32(Data, Twiddles, (N_fft>>1), 0);
        } else {
                Radix2FFT_DIF_Seq_f32(Data, Twiddles, (N_fft>>1), 0);
        }
        SwapSamples_Seq_f32(Data, SwapTable, (N_fft>>1));

        int  k;                                 /* Loop Counter */
        float twR, twI;                         /* RFFT Twiddle coefficients */
        float *pA = Data;                       /* increasing pointer */
        float *pB = Data;                       /* decreasing pointer */
        float xAR, xAI, xBR, xBI;               /* temporary variables */
        float t1a, t1b;                         /* temporary variables */
        float p0, p1, p2, p3;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        /* Pack first and last sample of the frequency domain together */
        xBR = pB[0];
        xBI = pB[1];
        RFFT_Out[0] = xBR + xBI;
        RFFT_Out[1] = 0.0f;
        RFFT_Out[2*(k+1)]   = xBR - xBI;
        RFFT_Out[2*(k+1)+1] = 0.0f;

        pB  = pA + 2*k;
        pA += 2;
        RTwiddles += 2;
        RFFT_Out += 2;
        for (int i=0; i<k; i++)
        {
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

                xBR = pB[-2*i];
                xBI = pB[-2*i+1];
                xAR = pA[2*i];
                xAI = pA[2*i+1];

                twR = RTwiddles[2*i];
                twI = RTwiddles[2*i+1];

                t1a = xBR - xAR ;
                t1b = xBI + xAI ;

                // printf("%d xAr %10.8f, xAI %10.8f, xBR %10.8f, xBI %10.8f, twR %10.8f, twI %10.8f\n", i, xAR, xAI, xBR, xBI, twR, twI);
                // real(tw * (xB - xA)) = twR * (xBR - xAR) - twI * (xBI - xAI);
                // imag(tw * (xB - xA)) = twI * (xBR - xAR) + twR * (xBI - xAI);
                p0 = twR * t1a;
                p1 = twI * t1a;
                p2 = twR * t1b;
                p3 = twI * t1b;

                RFFT_Out[2*i]   = 0.5f * (xAR + xBR + p0 + p3 ); //xAR
                RFFT_Out[2*i+1] = 0.5f * (xAI - xBI + p1 - p2 ); //xAI
        }
        #ifdef PRINTDEB
        RFFT_Out -= 2;
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) ((N_fft>>1)+1); j++) printf("%f%+fj, ",  RFFT_Out[2*(j)], RFFT_Out[2*(j)+1]); printf("])\n");
        #endif
}

void RFFT_DIF_ParSeq_f32(RFFT_Arg_T *Arg){
        AT_DSP_PARSEQ_HEADER_RFFT(float, RFFT_DIF_Seq_f32)
}

void RFFT_DIF_Par_f32(RFFT_Arg_T *Arg){
        float *__restrict__ Data = (float * __restrict__) Arg->Data;
        float *__restrict__ RFFT_Out = (float * __restrict__) Arg->RFFT_Out;
        float *__restrict__ Twiddles = (float * __restrict__) Arg->Twiddles;
        float *__restrict__ RTwiddles = (float * __restrict__) Arg->RTwiddles;
        short *__restrict__ SwapTable = (short int *__restrict__) Arg->SwapTable;
        unsigned int N_fft = Arg->N_fft;

        FFT_Arg_T FFTArg = (FFT_Arg_T){Data, Twiddles, N_fft>>1, 0};
        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Par_f32(&FFTArg);
        } else {
                Radix2FFT_DIF_Par_f32(&FFTArg);
        }
        SwapSamples_Arg_T SwapArg = (SwapSamples_Arg_T){Data, SwapTable, N_fft>>1};
        SwapSamples_Par_f32(&SwapArg);

        int First, Last, Chunk, CoreId;
        CoreId = gap_coreid();

        int  k;                                 /* Loop Counter */
        float twR, twI;                         /* RFFT Twiddle coefficients */
        float *pA = Data;                       /* increasing pointer */
        float *pB = Data;                       /* decreasing pointer */
        float xAR, xAI, xBR, xBI;               /* temporary variables */
        float t1a, t1b;                         /* temporary variables */
        float p0, p1, p2, p3;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        /* Pack first and last sample of the frequency domain together */
        if (CoreId == 0){
                xBR = pB[0];
                xBI = pB[1];
                RFFT_Out[0] = xBR + xBI;
                RFFT_Out[1] = 0.0f;
                RFFT_Out[2*(k+1)]   = xBR - xBI;
                RFFT_Out[2*(k+1)+1] = 0.0f;
        }
        gap_waitbarrier(0);

        Chunk = ChunkSize(k);
        First = CoreId*Chunk; Last = Min(First+Chunk, k);
        pB  = pA + 2*k;
        pA += 2;
        RTwiddles += 2;
        RFFT_Out += 2;
        for (int i=First; i<Last; i++)
        {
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

                xBR = pB[-2*i];
                xBI = pB[-2*i+1];
                xAR = pA[2*i];
                xAI = pA[2*i+1];

                twR = RTwiddles[2*i];
                twI = RTwiddles[2*i+1];

                t1a = xBR - xAR ;
                t1b = xBI + xAI ;

                // printf("%d xAr %10.8f, xAI %10.8f, xBR %10.8f, xBI %10.8f, twR %10.8f, twI %10.8f\n", i, xAR, xAI, xBR, xBI, twR, twI);
                // real(tw * (xB - xA)) = twR * (xBR - xAR) - twI * (xBI - xAI);
                // imag(tw * (xB - xA)) = twI * (xBR - xAR) + twR * (xBI - xAI);
                p0 = twR * t1a;
                p1 = twI * t1a;
                p2 = twR * t1b;
                p3 = twI * t1b;

                RFFT_Out[2*i]   = 0.5f * (xAR + xBR + p0 + p3 ); //xAR
                RFFT_Out[2*i+1] = 0.5f * (xAI - xBI + p1 - p2 ); //xAI
        }
        gap_waitbarrier(0);
#ifdef PRINTDEB
if (CoreId==0){
        RFFT_Out -= 2;
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) ((N_fft>>1)+1); j++) printf("%f%+fj, ",  RFFT_Out[2*(j)], RFFT_Out[2*(j)+1]); printf("])\n");
}
#endif
}

void IRFFT_DIF_Seq_f32(float *Data, float *RFFT_Out, float *Twiddles, float *RTwiddles, short int *SwapTable, int N_fft)
{
        int  k;                                 /* Loop Counter */
        float twR, twI;                         /* RFFT Twiddle coefficients */
        float *pA = Data;                       /* increasing pointer */
        float *pB = Data;                       /* decreasing pointer */
        float xAR, xAI, xBR, xBI;               /* temporary variables */
        float t1a, t1b;                         /* temporary variables */
        float r, s, t, u;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        xAR = pA[0];
        xAI = pA[1];
        xBR = pA[2*(k+1)];

        RFFT_Out[0] = 0.5f * ( xAR + xAI + xBR );
        RFFT_Out[1] = 0.5f * ( xAR + xAI - xBR );

        pB  =  pA + 2*k;
        pA +=  2;
        RTwiddles += 2;
        RFFT_Out += 2;

        for (int i=0; i<k; i++)
        {
                /* G is half of the frequency complex spectrum */
                //for k = 2:N
                //    Xk(k) = 1/2 * (G(k) + conj(G(N-k+2)) + Tw(k)*( G(k) - conj(G(N-k+2))));
                xBR =  pB[-2*i];
                xBI =  pB[-2*i+1];
                xAR =  pA[2*i];
                xAI =  pA[2*i+1];

                twR = RTwiddles[2*i];
                twI = RTwiddles[2*i+1];

                t1a = xAR - xBR ;
                t1b = xAI + xBI ;

                r = twR * t1a;
                s = twI * t1b;
                t = twI * t1a;
                u = twR * t1b;

                // real(tw * (xA - xB)) = twR * (xAR - xBR) - twI * (xAI - xBI);
                // imag(tw * (xA - xB)) = twI * (xAR - xBR) + twR * (xAI - xBI);
                RFFT_Out[2*i]   = 0.5f * (xAR + xBR - r - s ); //xAR
                RFFT_Out[2*i+1] = 0.5f * (xAI - xBI + t - u ); //xAI
        }
        RFFT_Out -= 2;

        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Seq_f32(RFFT_Out, Twiddles, (N_fft>>1), 1);
        } else {
                Radix2FFT_DIF_Seq_f32(RFFT_Out, Twiddles, (N_fft>>1), 1);
        }
        SwapSamples_Seq_f32(RFFT_Out, SwapTable, (N_fft>>1));

        #ifdef PRINTDEB
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) (N_fft>>1); j++) printf("%f%+fj, ",  RFFT_Out[2*j+0], RFFT_Out[2*j+1]); printf("])\n");
        #endif
}


void IRFFT_DIF_Par_f32(RFFT_Arg_T *Arg){
        float *__restrict__ Data = (float * __restrict__) Arg->Data;
        float *__restrict__ RFFT_Out = (float * __restrict__) Arg->RFFT_Out;
        float *__restrict__ Twiddles = (float * __restrict__) Arg->Twiddles;
        float *__restrict__ RTwiddles = (float * __restrict__) Arg->RTwiddles;
        short *__restrict__ SwapTable = (short int *__restrict__) Arg->SwapTable;
        unsigned int N_fft = Arg->N_fft;

        int First, Last, Chunk, CoreId;
        CoreId = gap_coreid();
        int  k;                                 /* Loop Counter */
        float twR, twI;                         /* RFFT Twiddle coefficients */
        float *pA = Data;                       /* increasing pointer */
        float *pB = Data;                       /* decreasing pointer */
        float xAR, xAI, xBR, xBI;               /* temporary variables */
        float t1a, t1b;                         /* temporary variables */
        float r, s, t, u;                   /* temporary variables */

        k = (N_fft>>1) - 1;
        if (CoreId == 0){
                xAR = pA[0];
                xAI = pA[1];
                xBR = pA[2*(k+1)];

                RFFT_Out[0] = 0.5f * ( xAR + xAI + xBR );
                RFFT_Out[1] = 0.5f * ( xAR + xAI - xBR );
        }
        Chunk = ChunkSize(k);
        First = CoreId*Chunk; Last = Min(First+Chunk, k);
        pB  =  pA + 2*k;
        pA +=  2;
        RTwiddles += 2;
        RFFT_Out += 2;

        for (int i=First; i<Last; i++)
        {
                /* G is half of the frequency complex spectrum */
                //for k = 2:N
                //    Xk(k) = 1/2 * (G(k) + conj(G(N-k+2)) + Tw(k)*( G(k) - conj(G(N-k+2))));
                xBR =  pB[-2*i];
                xBI =  pB[-2*i+1];
                xAR =  pA[2*i];
                xAI =  pA[2*i+1];

                twR = RTwiddles[2*i];
                twI = RTwiddles[2*i+1];

                t1a = xAR - xBR ;
                t1b = xAI + xBI ;

                r = twR * t1a;
                s = twI * t1b;
                t = twI * t1a;
                u = twR * t1b;

                // real(tw * (xA - xB)) = twR * (xAR - xBR) - twI * (xAI - xBI);
                // imag(tw * (xA - xB)) = twI * (xAR - xBR) + twR * (xAI - xBI);
                RFFT_Out[2*i]   = 0.5f * (xAR + xBR - r - s ); //xAR
                RFFT_Out[2*i+1] = 0.5f * (xAI - xBI + t - u ); //xAI
        }
        gap_waitbarrier(0);
        RFFT_Out -= 2;

#ifdef PRINTDEB
if (CoreId==0){
        printf("\nin_ifft = np.array([\n\t"); for (int j=0; j<(int) (N_fft>>1); j++) printf("%f%+fj, ",  RFFT_Out[2*j], RFFT_Out[2*j+1]); printf("])\n");
}
#endif
        FFT_Arg_T FFTArg = (FFT_Arg_T){RFFT_Out, Twiddles, N_fft>>1, 1};
        if (((N_fft >> 1) == 256) || ((N_fft >> 1) == 1024)) {
                Radix4FFT_DIF_Par_f32(&FFTArg);
        } else {
                Radix2FFT_DIF_Par_f32(&FFTArg);
        }
        SwapSamples_Arg_T SwapArg = (SwapSamples_Arg_T){RFFT_Out, SwapTable, N_fft>>1};
        SwapSamples_Par_f32(&SwapArg);

#ifdef PRINTDEB
if (CoreId==0){
        printf("\nout_rfft = np.array([\n\t"); for (int j=0; j<(int) N_fft; j++) printf("%f, ",  RFFT_Out[j]); printf("])\n");
}
#endif
}


void SwapSamples_Seq_f32(float *Data, short int *SwapTable, int Ni)

{
        for (int i = 0; i < Ni; i++) {
                int SwapIndex = SwapTable[i];
                if (i < SwapIndex) {
                        float R = Data[2*i], I = Data[2*i+1];
                        Data[2*i  ] = Data[2*SwapIndex];   Data[2*SwapIndex] = R;
                        Data[2*i+1] = Data[2*SwapIndex+1]; Data[2*SwapIndex+1] = I;
                }
        }
}

void SwapSamples_Par_f32(SwapSamples_Arg_T *Arg)

{
        float *__restrict__ Data = (float *) Arg->Data;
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
                        float R = Data[2*i], I = Data[2*i+1];
                        Data[2*i  ] = Data[2*SwapIndex];   Data[2*SwapIndex] = R;
                        Data[2*i+1] = Data[2*SwapIndex+1]; Data[2*SwapIndex+1] = I;
                }
        }
        // Synchronize all cores for current layer of the trellis
        gap_waitbarrier(0);
        #ifdef PRINTDEB
        if (CoreId==0){
                printf("\nout_swapped_fft = np.array([\n\t"); for (int j=0; j<(int) Ni; j++) printf("%f%+fj, ",  Data[2*j], Data[2*j+1]); printf("])\n");
        }
        #endif
}