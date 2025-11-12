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

void CmplxMagSquaredSeq_f16(f16 * FrameIn, f16 *FrameOut, int N)
{
        for (int i=0; i<N; i++) {
                FrameOut[i] = (FrameIn[2*i] * FrameIn[2*i]) + (FrameIn[2*i+1] * FrameIn[2*i+1]);
        }
}

void CmplxMagSquaredParSeq_f16(CmplxMag_T *Arg) {
        AT_DSP_CPLX_PARSEQ_HEADER(f16);
        for (i=First; i<Last; i++) {
                CmplxMagSquaredSeq_f16(
                        FrameIn + 2*i*N,
                        FrameOut + i*N,
                        N
                );
        }
}

void CmplxMagSquared_f16(CmplxMag_T *Arg)
{
        v2h *__restrict__ FrameIn    = (v2h *) Arg->FrameIn;
        f16 *__restrict__ MagSquared = (f16 *) Arg->FrameOut;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        for (i=First; i<(unsigned int)Last; i++) {
                f16 P = (FrameIn[i][0] * FrameIn[i][0]) + (FrameIn[i][1] * FrameIn[i][1]);
                MagSquared[i] = P;
        }
        gap_waitbarrier(0);

        DumpNpArrayF("out_power", f16, MagSquared, N);
}

void CmplxMagSeq_f16(f16 * FrameIn, f16 *FrameOut, int N)
{
        for (int i=0; i<N; i++) {
                FrameOut[i] = (f16) (Sqrtf16(FrameIn[2*i]*FrameIn[2*i] + FrameIn[2*i+1]*FrameIn[2*i+1]));
        }
}

void CmplxMagParSeq_f16(CmplxMag_T *Arg) {
        AT_DSP_CPLX_PARSEQ_HEADER(f16);
        for (i=First; i<Last; i++) {
                CmplxMagSeq_f16(
                        FrameIn + 2*i*N,
                        FrameOut + i*N,
                        N
                );
        }
}

void CmplxMag_f16(CmplxMag_T *Arg)
{
        f16 *__restrict__ FrameIn = (f16 *) Arg->FrameIn;
        f16 *__restrict__ Mag     = (f16 *) Arg->FrameOut;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        for (i=First; i<(unsigned int)Last; i++) {
                Mag[i] = (f16) (Sqrtf16(FrameIn[2*i]*FrameIn[2*i] + FrameIn[2*i+1]*FrameIn[2*i+1]));
        }
        gap_waitbarrier(0);

        DumpNpArrayF("out_power", f16, Mag, N);
}
