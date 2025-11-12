#include "at_api.h"
#include "DspLib.h"

#define SQRT_2_Q15          (0xb504)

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

void CmplxMagSquared_Fix16(CmplxMag_T *Arg)
{
        int          *__restrict__ FrameIn    = (int *)          Arg->FrameIn;
        unsigned int *__restrict__ MagSquared = (unsigned int *) Arg->FrameOut;
        short int                  ExtraQ  = Arg->ExtraQ;
        int                        In_Q    = Arg->Input_QFormat;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        unsigned int P;
        for (i=First; i<(unsigned int)Last; i++) {
                P = (unsigned int) gap_dotp2(((v2s*)FrameIn)[i], ((v2s*)FrameIn)[i]);
                MagSquared[i] = P;
        }
        gap_waitbarrier(0);

        DumpNpArray("out_power", unsigned int, MagSquared, N);
}

void CmplxMagSquared_Fix32_scal(CmplxMag_T *Arg)
{
        int          *__restrict__ FrameIn    = (int *)          Arg->FrameIn;
        unsigned int *__restrict__ MagSquared = (unsigned int *) Arg->FrameOut;
        short int                  ExtraQ  = Arg->ExtraQ;
        int                        In_Q    = Arg->Input_QFormat;
        signed char  *__restrict__ shift_fft  = (signed char *)  Arg->shift_fft;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        unsigned int P;
        for (i=First; i<(unsigned int)Last; i++) {
                P = (unsigned int) ((FrameIn[2*i]>>16) * (FrameIn[2*i]>>16) + (FrameIn[2*i+1]>>16) * (FrameIn[2*i+1]>>16));
                MagSquared[i] = P;
        }
        gap_waitbarrier(0);

        DumpNpArray("out_power", unsigned int, MagSquared, N);
}

void CmplxMag_Fix32(CmplxMag_T *Arg)
{
        int          *__restrict__ FrameIn = (int *)          Arg->FrameIn;
        unsigned int *__restrict__ Mag     = (unsigned int *) Arg->FrameOut;
        short int                  ExtraQ  = Arg->ExtraQ;
        int                        In_Q    = Arg->Input_QFormat;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        unsigned int SqrtP;
        int QP = 2*(In_Q + ExtraQ) - 15;
        int Mul = QP%2?(SQRT_2_Q15>>7):(1<<8);
        int Shift = QP>0?9:8;
        if (QP > 0){
                for (i=First; i<(unsigned int)Last; i++) {
                        SqrtP = usqrt_17_15((unsigned int) gap_dotp2(((v2s*)FrameIn)[i], ((v2s*)FrameIn)[i])) >> (QP/2);
                        Mag[i] = gap_roundnorm_reg(SqrtP*Mul, Shift);
                }
        } else {
                for (i=First; i<(unsigned int)Last; i++) {
                        SqrtP = usqrt_17_15((unsigned int) gap_dotp2(((v2s*)FrameIn)[i], ((v2s*)FrameIn)[i])) << (-QP/2);
                        Mag[i] = gap_roundnorm_reg(SqrtP*Mul, Shift);
                }
        }
        gap_waitbarrier(0);

        DumpNpArray("out_mag", unsigned int, Mag, N);
}

void CmplxMag_Fix32_scal(CmplxMag_T *Arg)
{
        int          *__restrict__ FrameIn = (int *)          Arg->FrameIn;
        unsigned int *__restrict__ Mag     = (unsigned int *) Arg->FrameOut;
        short int                  ExtraQ  = Arg->ExtraQ;
        signed char *__restrict__  shift_fft = Arg->shift_fft;
        int N = Arg->N;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(N);
        First = CoreId*Chunk; Last = Min(First + Chunk, N);

        unsigned int SqrtP;
        int QP, Mul;
        for (i=First; i<(unsigned int)Last; i++) {
                QP = 2*(ExtraQ + shift_fft[i] + 15 - 16) - 15;
                Mul = QP%2?(SQRT_2_Q15>>5):(1<<10);
                if (QP > 0){
                        SqrtP = usqrt_17_15((unsigned int) ((FrameIn[2*i]>>16) * (FrameIn[2*i]>>16) + (FrameIn[2*i+1]>>16) * (FrameIn[2*i+1]>>16))) >> (QP/2);
                        Mag[i] = (SqrtP * Mul) >> 11;
                } else {
                        SqrtP = usqrt_17_15((unsigned int) ((FrameIn[2*i]>>16) * (FrameIn[2*i]>>16) + (FrameIn[2*i+1]>>16) * (FrameIn[2*i+1]>>16))) << (-QP/2);
                        Mag[i] = (SqrtP * Mul) >> 10;
                }
        }
        gap_waitbarrier(0);

        DumpNpArray("out_mag", unsigned int, Mag, N);
}
