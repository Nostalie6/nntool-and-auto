#include "at_api.h"
#include "DspLib.h"
#include "FastFloatApprox16.h"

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

void Log_f16(KerPieceWise_DSP_T *Arg) 
{
        unsigned int i;
        int   Size = Arg->N;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(Size);
        First = CoreId*Chunk; Last = Min(First + Chunk, Size);
        unsigned int Iter = (Last>First)?(Last-First):0;
        v2h *pIn  = (v2h *) (((f16 *) Arg->In) + First);
        v2h *pOut = (v2h *) (((f16 *) Arg->Out) + First);

        f16 LogOffset = ((f16) Arg->ExtraArg0);
        f16 ClipLog   = ((f16) Arg->ExtraArg1);
        v2h LogOffsetV = {LogOffset, LogOffset};
        v2h ClipLogV   = {ClipLog, ClipLog};

        if (LogOffset) {
                for (i=0;i<Iter/2;i++){
                        *(pOut++) = fastlog_v2h(*(pIn++) + LogOffsetV);
                }
                if (Iter & 0x1)
                {
                        *((f16 *)pOut) = fastlog_f16(*((f16 *)pIn) + LogOffset);
                }
        } else if (ClipLog) {
                for (i=0;i<Iter/2;i++){
                        *(pOut++) = fastlog_v2h(Maxv2h(*(pIn++), ClipLogV));
                }
                if (Iter & 0x1)
                {
                        *((f16 *)pOut) = fastlog_f16(Maxf16(*((f16 *)pIn), ClipLog));
                }
        } else {
                for (i=0;i<Iter/2;i++){
                        *(pOut++) = fastlog_v2h(*(pIn++));
                }
                if (Iter & 0x1)
                {
                        *((f16 *)pOut) = fastlog_f16(*((f16 *)pIn));
                }
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_log", f16, Arg->Out, Size);

}


void Log_f16_f32(KerPieceWise_DSP_T *Arg) 
{
        unsigned int i;
        int   Size = Arg->N;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(Size);
        First = CoreId*Chunk; Last = Min(First + Chunk, Size);
        unsigned int Iter = (Last>First)?(Last-First):0;
        f16 *pIn  = ((f16 *) Arg->In) + First;
        f16 *pOut = ((f16 *) Arg->Out) + First;

        float LogOffset = ((float) Arg->ExtraArg0);
        float ClipLog   = ((float) Arg->ExtraArg1);

        if (LogOffset) {
                for (i=0;i<Iter;i++){
                        *(pOut++) = fastlog(((float) *(pIn++)) + LogOffset);
                }
        } else if (ClipLog) {
                for (i=0;i<Iter;i++){
                        *(pOut++) = fastlog(Maxf32(((float) *(pIn++)), ClipLog));
                }
        } else {
                for (i=0;i<Iter;i++){
                        *(pOut++) = fastlog(((float) *(pIn++)));
                }
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_log", f16, Arg->Out, Size);
}

void Db_f16(KerPieceWise_DSP_T *Arg) 
{
        unsigned int i;
        int   Size = Arg->N;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(Size);
        First = CoreId*Chunk; Last = Min(First + Chunk, Size);
        unsigned int Iter = (Last>First)?(Last-First):0;
        v2h *pIn  = (v2h *) (((f16 *) Arg->In) + First);
        v2h *pOut = (v2h *) (((f16 *) Arg->Out) + First);

        f16 LogOffset = ((f16) Arg->ExtraArg0);
        f16 ClipLog   = ((f16) Arg->ExtraArg1);
        v2h LogOffsetV = {LogOffset, LogOffset};
        v2h ClipLogV   = {ClipLog, ClipLog};

        if (LogOffset) {
                for (i=0;i<Iter/2;i++){
                        *(pOut++) = 10*fastlog10_v2h(*(pIn++) + LogOffsetV);
                }
                if (Iter & 0x1)
                {
                        *((f16 *)pOut) = 10*fastlog10_f16(*((f16 *)pIn) + LogOffset);
                }
        } else if (ClipLog) {
                for (i=0;i<Iter/2;i++){
                        *(pOut++) = 10*fastlog10_v2h(Maxv2h(*(pIn++), ClipLogV));
                }
                if (Iter & 0x1)
                {
                        *((f16 *)pOut) = 10*fastlog10_f16(Maxf16(*((f16 *)pIn), ClipLog));
                }
        } else {
                for (i=0;i<Iter/2;i++){
                        *(pOut++) = 10*fastlog10_v2h(*(pIn++));
                }
                if (Iter & 0x1)
                {
                        *((f16 *)pOut) = 10*fastlog10_f16(*((f16 *)pIn));
                }
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_log", f16, Arg->Out, Size);

}

void Db_f16_f32(KerPieceWise_DSP_T *Arg) 
{
        unsigned int i;
        int   Size = Arg->N;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(Size);
        First = CoreId*Chunk; Last = Min(First + Chunk, Size);
        unsigned int Iter = (Last>First)?(Last-First):0;
        f16 *pIn  = ((f16 *) Arg->In) + First;
        f16 *pOut = ((f16 *) Arg->Out) + First;

        float LogOffset = ((float) Arg->ExtraArg0);
        float ClipLog   = ((float) Arg->ExtraArg1);

        if (LogOffset) {
                for (i=0;i<Iter;i++){
                        *(pOut++) = 10*fastlog10(((float) *(pIn++)) + LogOffset);
                }
        } else if (ClipLog) {
                for (i=0;i<Iter;i++){
                        *(pOut++) = 10*fastlog10(Maxf32(((float) *(pIn++)), ClipLog));
                }
        } else {
                for (i=0;i<Iter;i++){
                        *(pOut++) = 10*fastlog10(((float) *(pIn++)));
                }
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_log", f16, Arg->Out, Size);
}
