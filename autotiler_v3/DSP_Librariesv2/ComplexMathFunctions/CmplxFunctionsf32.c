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

void CmplxMagSquaredSeq_f32(float * FrameIn, float *FrameOut, int N)
{
        for (int i=0; i<N; i++) {
                float P = (FrameIn[2*i] * FrameIn[2*i]) + (FrameIn[2*i+1] * FrameIn[2*i+1]);
                FrameOut[i] = P;
        }
}

void CmplxMagSquaredParSeq_f32(CmplxMag_T *Arg) {
        AT_DSP_CPLX_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                CmplxMagSquaredSeq_f32(
                        FrameIn + 2*i*N,
                        FrameOut + i*N,
                        N
                );
        }
}

void CmplxMagSquared_f32(CmplxMag_T *Arg)
{
        float *__restrict__ FrameIn    = (float *) Arg->FrameIn;
        float *__restrict__ MagSquared = (float *) Arg->FrameOut;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        for (i=First; i<(unsigned int)Last; i++) {
                float P = (FrameIn[2*i] * FrameIn[2*i]) + (FrameIn[2*i+1] * FrameIn[2*i+1]);
                MagSquared[i] = P;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_power", float, MagSquared, N);
}

void CmplxMagSeq_f32(float * FrameIn, float *FrameOut, int N)
{
        for (int i=0; i<N; i++) {
                FrameOut[i] = (float) Sqrtf32(FrameIn[2*i]*FrameIn[2*i] + FrameIn[2*i+1]*FrameIn[2*i+1]);
        }
}

void CmplxMagParSeq_f32(CmplxMag_T *Arg) {
        AT_DSP_CPLX_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                CmplxMagSeq_f32(
                        FrameIn + 2*i*N,
                        FrameOut + i*N,
                        N
                );
        }
}

void CmplxMag_f32(CmplxMag_T *Arg)
{
        float *__restrict__ FrameIn = (float *) Arg->FrameIn;
        float *__restrict__ Mag     = (float *) Arg->FrameOut;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        for (i=First; i<(unsigned int)Last; i++) {
                Mag[i] = (float) Sqrtf32(FrameIn[2*i]*FrameIn[2*i] + FrameIn[2*i+1]*FrameIn[2*i+1]);
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_mag", float, Mag, N);
}
