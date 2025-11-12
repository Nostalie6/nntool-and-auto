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

void PreEmphasis_f32(PreEmphasisF_T *Arg)
{
        float * __restrict__ Frame = (float *__restrict__) Arg->Frame;
        float * __restrict__ Out =   (float *__restrict__) Arg->Out;
        int FrameSize = Arg->FrameSize;
        float PreempFactor = (float) Arg->PreempFactor;
        float S;
        float Sprev;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(FrameSize);
        First = CoreId*Chunk; Last = Min(First + Chunk, FrameSize);

        // Y[n]=X[n]−0.97⋅X[n−1]
        S = CoreId? Frame[First-1] : Arg->Prev;

        for (i=First; i<Last; i++) {
                Sprev = Frame[i];
                Out[i] = Sprev - PreempFactor * S;
                S = Sprev;
        }

        gap_waitbarrier(0);

        if (CoreId==0) Arg->Prev = Frame[FrameSize-1];

        DumpNpArrayF("out_preemph_c", float, Out, FrameSize)
}

void WindowingReal2CmplxSeq_f32(float *Frame, float* OutFrame, float *Window, int WinSize, int FrameSize)
{
        for (int i=0; i<WinSize; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[2*i] = (float) (Frame[i] * Window[i]);
                OutFrame[2*i+1] = 0;
        }
        for (int i=WinSize; i<FrameSize;i++) {
                OutFrame[2*i] = 0;
                OutFrame[2*i+1] = 0;
        }
}

void WindowingReal2CmplxParSeq_f32(Windowing_T *Arg) {
        AT_DSP_PREPROC_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                WindowingReal2CmplxSeq_f32(
                        Frame + i*FrameHop,
                        OutFrame + i*FrameSize,
                        Window,
                        WinSize,
                        FrameSize
                );
        }
}

void WindowingReal2Cmplx_f32(Windowing_T *Arg)
{
        float *__restrict__ Frame     = (float *) Arg->Frame;
        float *__restrict__ OutFrame  = (float *) Arg->OutFrame;
        float *__restrict__ Window    = (float *) Arg->Window;
        int                 WinSize = Arg->WinSize;
        int                 FrameSize   = Arg->FrameSize;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(WinSize);
        First = CoreId*Chunk; Last = Min(First + Chunk, WinSize);

        for (i=First; i<Last; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[2*i] = (float) (Frame[i] * Window[i]);
                OutFrame[2*i+1] = 0;
        }
        // 0 padding
        Chunk = ChunkSize(FrameSize-WinSize);
        First = WinSize + CoreId*Chunk; Last = Min(First + Chunk, FrameSize);
        for (i=First; i<Last;i++) {
                OutFrame[2*i] = 0;
                OutFrame[2*i+1] = 0;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_window_c", float, OutFrame, FrameSize*2);
}

void WindowingReal2CmplxSeq_PadCenter_f32(float *Frame, float* OutFrame, float *Window, int WinSize, int FrameSize)
{
        int PadSize = FrameSize-WinSize;
        for (int i=0; i<(PadSize>>1);i++) {
                OutFrame[2*i] = 0;
                OutFrame[2*i+1] = 0;
        }

        for (int i=(PadSize>>1); i<(PadSize>>1)+WinSize; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[2*i] = (float) (Frame[i] * Window[i-(PadSize>>1)]);
                OutFrame[2*i+1] = 0;
        }

        for (int i=(PadSize>>1)+WinSize; i<FrameSize;i++) {
                OutFrame[2*i] = 0;
                OutFrame[2*i+1] = 0;
        }
}

void WindowingReal2CmplxParSeq_PadCenter_f32(Windowing_T *Arg) {
        AT_DSP_PREPROC_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                WindowingReal2CmplxSeq_PadCenter_f32(
                        Frame + i*FrameHop,
                        OutFrame + i*FrameSize,
                        Window,
                        WinSize,
                        FrameSize
                );
        }
}

void WindowingReal2Cmplx_PadCenter_f32(Windowing_T *Arg)
{
        float *__restrict__ Frame     = (float *) Arg->Frame;
        float *__restrict__ OutFrame  = (float *) Arg->OutFrame;
        float *__restrict__ Window    = (float *) Arg->Window;
        int                 WinSize = Arg->WinSize;
        int                 FrameSize   = Arg->FrameSize;
        int PadSize = FrameSize-WinSize;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();

        // 0 padding
        Chunk = ChunkSize(PadSize>>1);
        First = CoreId*Chunk; Last = Min(First + Chunk, (PadSize>>1));
        for (i=First; i<Last;i++) {
                OutFrame[2*i] = 0;
                OutFrame[2*i+1] = 0;
        }

        Chunk = ChunkSize(WinSize);
        First = (PadSize>>1)+CoreId*Chunk; Last = Min(First + Chunk, (PadSize>>1)+WinSize);
        for (i=First; i<Last; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[2*i] = (float) (Frame[i] * Window[i-(PadSize>>1)]);
                OutFrame[2*i+1] = 0;
        }
        // 0 padding
        Chunk = ChunkSize(PadSize-(PadSize>>1));
        First = (PadSize>>1)+WinSize + CoreId*Chunk; Last = Min(First + Chunk, FrameSize);
        for (i=First; i<Last;i++) {
                OutFrame[2*i] = 0;
                OutFrame[2*i+1] = 0;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_window_c", float, OutFrame, FrameSize*2);
}

void WindowingReal2RealSeq_f32(float *Frame, float* OutFrame, float *Window, int WinSize, int FrameSize)
{
        for (int i=0; i<WinSize; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = (float) (Frame[i] * Window[i]);
        }
        for (int i=WinSize; i<FrameSize;i++) {
                OutFrame[i] = 0;
        }
}

void WindowingReal2RealParSeq_f32(Windowing_T *Arg) {
        AT_DSP_PREPROC_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                WindowingReal2RealSeq_f32(
                        Frame + i*FrameHop,
                        OutFrame + i*FrameSize,
                        Window,
                        WinSize,
                        FrameSize
                );
        }
}

void WindowingReal2Real_f32(Windowing_T *Arg)
{
        float *__restrict__ Frame     = (float *) Arg->Frame;
        float *__restrict__ OutFrame  = (float *) Arg->OutFrame;
        float *__restrict__ Window    = (float *) Arg->Window;
        int                 WinSize = Arg->WinSize;
        int                 FrameSize   = Arg->FrameSize;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(WinSize);
        First = CoreId*Chunk; Last = Min(First + Chunk, WinSize);

        for (i=First; i<Last; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = (float) (Frame[i] * Window[i]);
        }
        // 0 padding
        Chunk = ChunkSize(FrameSize-WinSize);
        First = WinSize + CoreId*Chunk; Last = Min(First + Chunk, FrameSize);
        for (i=First; i<Last;i++) {
                OutFrame[i] = 0;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_window_c", float, OutFrame, FrameSize);
}

void WindowingReal2RealSeq_PadCenter_f32(float *Frame, float* OutFrame, float *Window, int WinSize, int FrameSize)
{
        int PadSize = FrameSize-WinSize;
        for (int i=0; i<(PadSize>>1);i++) {
                OutFrame[i] = 0;
        }

        for (int i=(PadSize>>1); i<(PadSize>>1)+WinSize; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = (float) (Frame[i] * Window[i-(PadSize>>1)]);
        }

        for (int i=(PadSize>>1)+WinSize; i<FrameSize;i++) {
                OutFrame[i] = 0;
        }
}

void WindowingReal2RealParSeq_PadCenter_f32(Windowing_T *Arg) {
        AT_DSP_PREPROC_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                WindowingReal2RealSeq_PadCenter_f32(
                        Frame + i*FrameHop,
                        OutFrame + i*FrameSize,
                        Window,
                        WinSize,
                        FrameSize
                );
        }
}

void WindowingReal2Real_PadCenter_f32(Windowing_T *Arg)
{
        float *__restrict__ Frame     = (float *) Arg->Frame;
        float *__restrict__ OutFrame  = (float *) Arg->OutFrame;
        float *__restrict__ Window    = (float *) Arg->Window;
        int                 WinSize = Arg->WinSize;
        int                 FrameSize   = Arg->FrameSize;
        int PadSize = FrameSize-WinSize;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();

        // 0 padding
        Chunk = ChunkSize(PadSize>>1);
        First = CoreId*Chunk; Last = Min(First + Chunk, (PadSize>>1));
        for (i=First; i<Last;i++) OutFrame[i] = 0;

        Chunk = ChunkSize(WinSize);
        First = (PadSize>>1)+CoreId*Chunk; Last = Min(First + Chunk, (PadSize>>1)+WinSize);
        for (i=First; i<Last; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = (float) (Frame[i] * Window[i-(PadSize>>1)]);
        }
        // 0 padding
        Chunk = ChunkSize(PadSize-(PadSize>>1));
        First = (PadSize>>1)+WinSize + CoreId*Chunk; Last = Min(First + Chunk, FrameSize);
        for (i=First; i<Last;i++) OutFrame[i] = 0;

        gap_waitbarrier(0);
        DumpNpArrayF("out_window_c", float, OutFrame, FrameSize);
}

void ZeroPadSeq_f32(float *Frame, float* OutFrame, int WinSize, int FrameSize)
{
        for (int i=0; i<WinSize; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = (float) (Frame[i]);
        }
        for (int i=WinSize; i<FrameSize;i++) {
                OutFrame[i] = 0;
        }
}

void ZeroPadParSeq_f32(Windowing_T *Arg) {
        AT_DSP_PREPROC_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                ZeroPadSeq_f32(
                        Frame + i*FrameHop,
                        OutFrame + i*FrameSize,
                        WinSize,
                        FrameSize
                );
        }
}

void ZeroPad_f32(Windowing_T *Arg)
{
        float *__restrict__ Frame     = (float *) Arg->Frame;
        float *__restrict__ OutFrame  = (float *) Arg->OutFrame;
        float *__restrict__ Window    = (float *) Arg->Window;
        int                 WinSize = Arg->WinSize;
        int                 FrameSize   = Arg->FrameSize;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();
        Chunk = ChunkSize(WinSize);
        First = CoreId*Chunk; Last = Min(First + Chunk, WinSize);

        for (i=First; i<Last; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = Frame[i];
        }
        // 0 padding
        Chunk = ChunkSize(FrameSize-WinSize);
        First = WinSize + CoreId*Chunk; Last = Min(First + Chunk, FrameSize);
        for (i=First; i<Last;i++) {
                OutFrame[i] = 0;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_window_c", float, OutFrame, FrameSize);
}


void ZeroPadCenterSeq_f32(float *Frame, float* OutFrame, int WinSize, int FrameSize)
{
        int PadSize = FrameSize-WinSize;
        for (int i=0; i<(PadSize>>1);i++) {
                OutFrame[i] = 0;
        }

        for (int i=(PadSize>>1); i<(PadSize>>1)+WinSize; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = (float) (Frame[i]);
        }

        for (int i=(PadSize>>1)+WinSize; i<FrameSize;i++) {
                OutFrame[i] = 0;
        }
}

void ZeroPadCenterParSeq_f32(Windowing_T *Arg) {
        AT_DSP_PREPROC_PARSEQ_HEADER(float);
        for (i=First; i<Last; i++) {
                ZeroPadCenterSeq_f32(
                        Frame + i*FrameHop,
                        OutFrame + i*FrameSize,
                        WinSize,
                        FrameSize
                );
        }
}

void ZeroPadCenter_f32(Windowing_T *Arg)
{
        float *__restrict__ Frame     = (float *) Arg->Frame;
        float *__restrict__ OutFrame  = (float *) Arg->OutFrame;
        float *__restrict__ Window    = (float *) Arg->Window;
        int                 WinSize = Arg->WinSize;
        int                 FrameSize   = Arg->FrameSize;
        int PadSize = FrameSize-WinSize;
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();

        // 0 padding
        Chunk = ChunkSize(PadSize>>1);
        First = WinSize + CoreId*Chunk; Last = Min(First + Chunk, (PadSize>>1));
        for (i=First; i<Last;i++) {
                OutFrame[i] = 0;
        }

        Chunk = ChunkSize(WinSize);
        First = (PadSize>>1)+CoreId*Chunk; Last = Min(First + Chunk, (PadSize>>1)+WinSize);
        for (i=First; i<Last; i++) {
                /* Frame is Q15+shift and Window is Q15 */
                OutFrame[i] = (float) (Frame[i] * Window[i-(PadSize>>1)]);
        }
        // 0 padding
        Chunk = ChunkSize(PadSize-(PadSize>>1));
        First = (PadSize>>1)+WinSize + CoreId*Chunk; Last = Min(First + Chunk, FrameSize);
        for (i=First; i<Last;i++) {
                OutFrame[i] = 0;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_window_c", float, OutFrame, FrameSize);
}