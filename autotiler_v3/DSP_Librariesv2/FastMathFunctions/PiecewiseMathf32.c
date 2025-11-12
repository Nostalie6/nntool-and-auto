#include "at_api.h"
#include "DspLib.h"
#include "FastFloatApprox.h"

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

void Log_f32(KerPieceWise_DSP_T *Arg) 
{
        unsigned int i;
        int   Size = Arg->N;
        float *In  = (float *) Arg->In;
        float *Out = (float *) Arg->Out;
        float LogOffset = ((float) Arg->ExtraArg0);
        float ClipLog   = ((float) Arg->ExtraArg1);

        unsigned int Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(Size);
        First = CoreId*Chunk; Last = Min(First + Chunk, Size);

        if (LogOffset) {
                for (i=First;i<Last;i++){
                        Out[i] = (float) fastlog((float) In[i] + LogOffset);
                }
        } else if (ClipLog) {
                for (i=First;i<Last;i++){
                        Out[i] = (float) fastlog((float) (Maxf32(In[i], ClipLog)));
                }
        } else {
                for (i=First;i<Last;i++){
                        Out[i] = (float) fastlog(In[i]);
                }
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_log", float, Out, Size);

}

void Db_f32(KerPieceWise_DSP_T *Arg) 
{
        unsigned int i;
        int   Size = Arg->N;
        float *In  = (float *) Arg->In;
        float *Out = (float *) Arg->Out;
        float LogOffset = ((float) Arg->ExtraArg0);
        float ClipLog   = ((float) Arg->ExtraArg1);

        unsigned int Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(Size);
        First = CoreId*Chunk; Last = Min(First + Chunk, Size);

        if (LogOffset) {
                for (i=First;i<Last;i++){
                        Out[i] = (float) 10*fastlog10((float) In[i] + LogOffset);
                }
        } else if (ClipLog) {
                for (i=First;i<Last;i++){
                        Out[i] = (float) 10*fastlog10((float) (Maxf32(In[i], ClipLog)));
                }
        } else {
                for (i=First;i<Last;i++){
                        Out[i] = (float) 10*fastlog10(In[i]);
                }
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_log", float, Out, Size);

}