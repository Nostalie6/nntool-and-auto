/*
 * Copyright (C) 2021 GreenWaves Technologies
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpointer-sign"
#pragma GCC diagnostic ignored "-Wsign-compare"
#include <stdio.h>
#include <math.h>
#include "RNN_BasicKernels_NE16_v2.h"
#include "CNN_BasicKernels_NE16.h"

#define B_CLR(x, bits) ((x) & (~((1 << (bits)) - 1)))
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

static inline void Copy(void *__restrict__ To, void *__restrict__ From, unsigned int Size, unsigned int CoreId)

{
        unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
        unsigned int Iter = Last - First;

        int *pFrom = (int *)(From + First), *pTo = (int *)(To + First);
        for (int i = 0; i < Iter / 8; i++)
        {
                int V0 = pFrom[2 * i], V1 = pFrom[2 * i + 1];
                pTo[2 * i] = V0;
                pTo[2 * i + 1] = V1;
        }
        if (Iter & 0x4)
                *((int *)(To + First + B_CLR(Iter, 3))) = *((int *)(From + First + B_CLR(Iter, 3)));
        if (Iter & 0x2)
                *((short int *)(To + First + B_CLR(Iter, 2))) = *((short int *)(From + First + B_CLR(Iter, 2)));
        if (Iter & 0x1)
                *((signed char *)(To + First + Iter - 1)) = *((signed char *)(From + First + Iter - 1));
}

static inline void ZeroBody(void *__restrict__ To, unsigned int Cnt)
{
        int *pTo = (int *)To;
        for (int i = 0; i < Cnt / 8; i++)
        {
                pTo[2 * i] = 0;
                pTo[2 * i + 1] = 0;
        }
        if (Cnt & 0x4)
                *((int *)(To + B_CLR(Cnt, 3))) = 0;
        if (Cnt & 0x2)
                *((short int *)(To + B_CLR(Cnt, 2))) = 0;
        if (Cnt & 0x1)
                *((signed char *)(To + Cnt - 1)) = 0;
}

static inline void Zero(void *__restrict__ To, unsigned int Size, unsigned int CoreId)
{
        unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
        int Iter = Last - First;
        ZeroBody(To + First, Iter);
}

static inline void ZeroState8Body(void *__restrict__ To, unsigned int Cnt)
{
        int *pTo = (int *)To;
        for (int i = 0; i < Cnt / 8; i++)
        {
                pTo[2 * i] = 0x80808080;
                pTo[2 * i + 1] = 0x80808080;
        }
        if (Cnt & 0x4)
                *((int *)(To + B_CLR(Cnt, 3))) = 0x80808080;
        if (Cnt & 0x2)
                *((short int *)(To + B_CLR(Cnt, 2))) = 0x8080;
        if (Cnt & 0x1)
                *((signed char *)(To + Cnt - 1)) = 0x80;
}

static inline void ZeroState16Body(void *__restrict__ To, unsigned int Cnt)
{
        int *pTo = (int *)To;
        for (int i = 0; i < Cnt / 8; i++)
        {
                pTo[2 * i] = 0x80008000;
                pTo[2 * i + 1] = 0x80008000;
        }
        if (Cnt & 0x4)
                *((int *)(To + B_CLR(Cnt, 3))) = 0x80008000;
        if (Cnt & 0x2)
                *((short int *)(To + B_CLR(Cnt, 2))) = 0x8000;
}

static inline void dump_tensor(char * TName, int *Buff, unsigned int Size, unsigned int CoreId) {
        if (CoreId == 0) {
                printf("%s: (%0x)\n", TName, Buff); for (int i=0; i<Size; i++) printf("%6d, ", Buff[i]); printf("\n");
        }
        gap_waitbarrier();
}
static inline void dump_tensor_bias(char * TName, int *Buff, int *Bias, unsigned int Size, unsigned int CoreId) {
        if (CoreId == 0) {
                printf("%s: (%0x)\n", TName, Buff); for (int i=0; i<Size; i++) printf("%6d, ", Buff[i] - Bias[i]); printf("\n");
        }
        gap_waitbarrier();
}

/* -------------------------------------------------------------- LSTM -------------------------------------------------------------- */

void LSTM_ParKerB32_8a_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        signed short *              CStateShort = (signed short *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wfr         = (unsigned char *__restrict__) Arg->Wfr;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wir         = (unsigned char *__restrict__) Arg->Wir;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Wgr         = (unsigned char *__restrict__) Arg->Wgr;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;
        unsigned char *__restrict__ Wor         = (unsigned char *__restrict__) Arg->Wor;
        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState = (signed short *) Arg->State;
        unsigned char *HState = State + 2*DimState;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffF = (int *) Arg->OutBuffer;
        int * OutBuffI = OutBuffF + Nout;
        int * OutBuffG = OutBuffI + Nout;
        int * OutBuffO = OutBuffG + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 16) {
                UsedKI = (DimIn/16+1)*16;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 16) {
                UsedKS = (DimState/16+1)*16;
        }
        unsigned char *InState = HState + UsedKS;
        if (CoreId != 8) {
                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 3*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimState % 16) {
                                for (int i=DimState; i<UsedKS; i++) HState[i] = 0;
                        }
                        if (DimIn % 16) {
                                for (int i=DimIn; i<UsedKI; i++) InState[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS; i++) printf("%6d, ", i) ; printf("\n");
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[i]) ; printf("\n");
                        for (int i=0; i<UsedKS; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                gap_waitbarrier_cc(); // OutBuffF Initialized
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = AT_SCALE(OutBuffF[i], Scale[8*i], ScaleN[8*i]) + Bfi[i];
                }
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                if (Trace) dump_tensor("f_gate_i_scaled", OutBuffF, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = AT_SCALE(OutBuffI[i], Scale[8*i+1], ScaleN[8*i+1]) + Bii[i];
                }
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                if (Trace) dump_tensor("i_gate_i_scaled", OutBuffI, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = AT_SCALE(OutBuffG[i], Scale[8*i+2], ScaleN[8*i+2]) + Bgi[i];
                }
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished
                if (Trace) dump_tensor("g_gate_i_scaled", OutBuffG, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = AT_SCALE(OutBuffO[i], Scale[8*i+3], ScaleN[8*i+3]) + Boi[i];
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffF[i], Scale[8*i+4], ScaleN[8*i+4]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                }
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished
                if (Trace) dump_tensor("o_gate_i_scaled", OutBuffO, DimState, CoreId);
                if (Trace) dump_tensor("cstate_cbar_f",   OutBuffF, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffI[i], Scale[8*i+5], ScaleN[8*i+5]), 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished
                if (Trace) dump_tensor("i_gate_after_act", OutBuffI, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffG[i], Scale[8*i+6], ScaleN[8*i+6]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) CStateShort[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished
                if (Trace) dump_tensor("g_gate_after_act", OutBuffG, DimState, CoreId);
                if (Trace) dump_tensor("c_gate_scratch", OutBuffI, DimState, CoreId);
                if (Trace) dump_tensor("o_gate_post_bias", OutBuffO, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                       AT_SCALE(OutBuffO[i], Scale[8*i+7], ScaleN[8*i+7]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<7);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+2*DimState+i] = Result;
                }
                if (Trace) dump_tensor("o_gate_scratch", OutBuffO, DimState, CoreId);

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;
                /* ----- */

                /* State */
                int Nb_KS  = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS = ((UsedKS % 256) / 16) == 0 ? 0 : (UsedKS % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffF Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input

                // Default_cfg |= (NE16_MASK_NORM_BIAS << NE16_SHIFT_NORM_BIAS);
                Default_cfg |= (NE16_MASK_STREAMIN << NE16_SHIFT_STREAMIN);
                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffO vs Input
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs HState

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wir);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs HState
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgr);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Wor);
                SetNE16_BiasPointer   (Boi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

        }
        gap_waitbarrier_cc();
}

void LSTM_ParKerB32_8a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        signed short *              CStateShort = (signed short *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;

        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState = (signed short *) Arg->State;
        unsigned char *HState = State + 2*DimState;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffF = (int *) Arg->OutBuffer;
        int * OutBuffI = OutBuffF + Nout;
        int * OutBuffG = OutBuffI + Nout;
        int * OutBuffO = OutBuffG + Nout;
        unsigned int CoreId = gap_coreid();

        int DimInState16 = ( ((DimIn+DimState) / 16) + (((DimIn+DimState) % 16)?1:0) ) * 16;
        int UsedKIS      = (DimIn+DimState);
        if ((DimIn+DimState) % 16) {
                UsedKIS = ((DimIn+DimState)/16+1)*16;
        }
        unsigned char *InState = HState + DimState;
        if (CoreId != 8) {
                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 3*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if ((DimIn+DimState) % 16) {
                                for (int i=(DimIn+DimState); i<UsedKIS; i++) HState[i] = 0;
                        }
                }
                gap_waitbarrier_cc(); // Init Finished
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<DimState; i++) printf("%6d, ", CState[i]); printf("\n");
                        for (int i=0; i<DimState; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<DimIn   ; i++) printf("%6d, ", Xin[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                gap_waitbarrier_cc(); // OutBuffF vs Input/State Finished
                if (Trace) dump_tensor("f_gate_r",   OutBuffF, DimState, CoreId);
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffF[i] + Bfi[i], Scale[4*i], ScaleN[4*i]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                }
                gap_waitbarrier_cc(); // OutBuffI vs Input/State Finished
                if (Trace) dump_tensor("cstate_cbar_f",   OutBuffF, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffI[i] + Bii[i], Scale[4*i+1], ScaleN[4*i+1]), 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffG vs Input/State Finished
                if (Trace) dump_tensor("i_gate_after_act", OutBuffI, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffG[i] + Bgi[i], Scale[4*i+2], ScaleN[4*i+2]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) CStateShort[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs Input/State Finished
                if (Trace) dump_tensor("g_gate_after_act", OutBuffG, DimState, CoreId);
                if (Trace) dump_tensor("c_gate_scratch", OutBuffI, DimState, CoreId);
                if (Trace) dump_tensor("o_gate_post_bias", OutBuffO, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                       AT_SCALE(OutBuffO[i] + Boi[i], Scale[4*i+3], ScaleN[4*i+3]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<7);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+2*DimState+i] = Result;
                }
                if (Trace) dump_tensor("o_gate_scratch", OutBuffO, DimState, CoreId);

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input+State */
                int Nb_KIS  = (UsedKIS) / 256 + ((UsedKIS) % 256 ? 1 : 0);
                int Rem_KIS = (((UsedKIS) % 256) / 16) == 0 ? 0 : ((UsedKIS) % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
                gap_waitbarrier_cc(); // Init Finished

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input/State
                gap_waitbarrier_cc(); // OutBuffF vs Input/State Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input/State

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input/State
                gap_waitbarrier_cc(); // OutBuffI vs Input/State Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input/State

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input/State
                gap_waitbarrier_cc(); // OutBuffG vs Input/State Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input/State

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs Input/State Finished

        }
        gap_waitbarrier_cc();
}

void LSTM_ParKerB32_16a_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wfr         = (unsigned char *__restrict__) Arg->Wfr;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wir         = (unsigned char *__restrict__) Arg->Wir;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Wgr         = (unsigned char *__restrict__) Arg->Wgr;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;
        unsigned char *__restrict__ Wor         = (unsigned char *__restrict__) Arg->Wor;
        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;
        int *__restrict__           Bfr         = (int *__restrict__) Arg->Bfr;
        int *__restrict__           Bir         = (int *__restrict__) Arg->Bir;
        int *__restrict__           Bgr         = (int *__restrict__) Arg->Bgr;
        int *__restrict__           Bor         = (int *__restrict__) Arg->Bor;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState = (signed short *) Arg->State;
        unsigned short *HState = State + DimState;

        unsigned short * Hout = Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffF = (int *) Arg->OutBuffer;
        int * OutBuffI = OutBuffF + Nout;
        int * OutBuffG = OutBuffI + Nout;
        int * OutBuffO = OutBuffG + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 128) {
                UsedKI = (DimIn/128+1)*128;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 128) {
                UsedKS = (DimState/128+1)*128;
        }
        unsigned short *InState = HState + UsedKS;
        if (CoreId != 8) {
                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 4*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        if (DimState % 128) {
                                Zero((void *) (HState + DimState), 2*(UsedKS-DimState), CoreId);
                        }
                        // Copy Input After State
                        Copy(InState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimIn % 128) {
                                Zero((void *) (InState + DimIn), 2*(UsedKI-DimIn), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[i]) ; printf("\n");
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i]); printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                // if (Trace) printf("[%d] %d %d\n", CoreId, OutFirst, OutLast);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = Bfi[i];
                }
                gap_waitbarrier_cc(); // OutBuffF Initialized

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = Bii[i];
                }
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                if (Trace) dump_tensor("f_gate_i", OutBuffF, DimState, CoreId);

                unsigned int IFPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_F];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = AT_SCALE(AT_NORM(OutBuffF[i], IFPrenorm), Scale[8*i], ScaleN[8*i]) + Bfr[i];
                        OutBuffG[i] = Bgi[i];
                }
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                if (Trace) dump_tensor_bias("f_gate_i_scaled", OutBuffF, Bfr, DimState, CoreId);

                unsigned int IIPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_I];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = AT_SCALE(AT_NORM(OutBuffI[i], IIPrenorm), Scale[8*i+1], ScaleN[8*i+1]) + Bir[i];
                        OutBuffO[i] = Boi[i];
                }
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished

                unsigned int IGPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_G];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = AT_SCALE(AT_NORM(OutBuffG[i], IGPrenorm), Scale[8*i+2], ScaleN[8*i+2]) + Bgr[i];
                }
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished

                if (Trace) dump_tensor("f_gate_post_bias", OutBuffF, DimState, CoreId);
                unsigned int IOPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_O];
                unsigned int RFPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_F];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = AT_SCALE(AT_NORM(OutBuffO[i], IOPrenorm), Scale[8*i+3], ScaleN[8*i+3]) + Bor[i];
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffF[i], RFPrenorm), Scale[8*i+4], ScaleN[8*i+4]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                }
                if (Trace) {
                        if (CoreId==0) {
                                printf("'cstate_cbar_f':\n"); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffF[i]); printf("\n");
                        }
                }
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished

                unsigned int RIPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_I];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffI[i], RIPrenorm), Scale[8*i+5], ScaleN[8*i+5]), 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished

                unsigned int RGPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_G];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffG[i], RGPrenorm), Scale[8*i+6], ScaleN[8*i+6]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) StateInOut[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

                unsigned int ROPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_O];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffO[i], ROPrenorm), Scale[8*i+7], ScaleN[8*i+7]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<15);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+DimState+i] = Result;
                }
                if (Trace) {
                        gap_waitbarrier();
                        if (CoreId==0) {
                                // printf("[OutBuffF]: "); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffF[i]); printf("\n");
                                // printf("[OutBuffI]: "); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffI[i]); printf("\n");
                                // printf("[OutBuffG]: "); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffG[i]); printf("\n");
                                for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffO[i]); printf("\n");
                                for (int i=0; i<DimState; i++) printf("%6d, ", Hout[i]); printf("\n");
                        }
                }

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
                int Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

                int Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

                int Nb_KI_small  = DimIn16 / 16 + ((DimIn16 % 16) ? 1:0) ;
                int bytes_all_ki =  2 * Nb_KI_small;
                /* ----- */

                /* State */
                int Nb_KS  = (2*UsedKS) / 512 + ((2*UsedKS) % 512 ? 1 : 0);
                int Rem_KS = (((2*UsedKS) % 512) / 16) == 0 ? 0 : ((2*UsedKS) % 512) / 16;

                int Nb_KS_big    = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS_big   = (UsedKS % 256) == 0 ? 256 : (UsedKS % 256);

                int Nb_KS_small  = DimState16 / 16 + ((DimState16 % 16) ? 1:0) ;
                int bytes_all_ks =  2 * Nb_KS_small;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffF Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfr);
                SetNE16_Reminders     (1, 1, Rem_KS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffO vs Input
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs HState

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wir);
                SetNE16_Reminders     (1, 1, Rem_KS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs HState
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgr);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Wor);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

        }
        gap_waitbarrier_cc();
}

void LSTM_ParKerB32_16a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;
        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState   = (signed short *) Arg->State;
        unsigned short *HState = State + DimState;

        unsigned short * Hout = Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int *__restrict__ OutBuffF = (int *__restrict__) Arg->OutBuffer;
        int *__restrict__ OutBuffI = OutBuffF + DimState;
        int *__restrict__ OutBuffG = OutBuffI + DimState;
        int *__restrict__ OutBuffO = OutBuffG + DimState;
        unsigned int CoreId = gap_coreid();
        // if (CoreId == 0) {
        //         for (int i=0; i<Nout; i++) printf("%d %d %d %d\n", Scale[4*i], Scale[4*i+1], Scale[4*i+2], Scale[4*i+3]); printf("\n");
        // }

        int DimInState16 = ( ((DimIn+DimState) / 16) + (((DimIn+DimState) % 16)?1:0) ) * 16;
        int UsedKIS      = (DimIn+DimState);
        if ((DimIn+DimState) % 128) {
                UsedKIS = ((DimIn+DimState)/128+1)*128;
        }
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 4*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(State + 2*DimState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if ((DimIn+DimState) % 128) {
                                Zero((void *) (State + 2*DimState + DimIn), 2*(UsedKIS-(DimIn+DimState)), CoreId);
                                gap_waitbarrier();
                                // for (int i=DimIn; i<UsedKI; i++) ((unsigned short int *) Xin)[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[i]); printf("\n");
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[DimState+i]); printf("\n");
                        for (int i=0; i<DimIn+(UsedKIS-(DimIn+DimState)); i++) printf("%6d, ", State[2*DimState+i]); printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = Bfi[i];
                }
                gap_waitbarrier_cc(); // OutBuffF Initialized

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = Bii[i];
                }
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished

                unsigned int RFPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_F];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffF[i], RFPrenorm), Scale[4*i], ScaleN[4*i]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                        OutBuffG[i] = Bgi[i];
                }
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                if (Trace) dump_tensor("c_state_cbar_f", OutBuffF, DimState, CoreId);

                unsigned int RIPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_I];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffI[i], RIPrenorm), Scale[4*i+1], ScaleN[4*i+1]), 17
                                ), SigmoidLUT);
                        OutBuffO[i] = Boi[i];
                }
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished

                unsigned int RGPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_G];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffG[i], RGPrenorm), Scale[4*i+2], ScaleN[4*i+2]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) StateInOut[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished
                if (Trace) dump_tensor("c_gate_scratch", OutBuffI, DimState, CoreId);

                unsigned int ROPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_O];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffO[i], ROPrenorm), Scale[4*i+3], ScaleN[4*i+3]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<15);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+DimState+i] = Result;
                }

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input+State */
                int Nb_KIS  = (2*UsedKIS) / 512 + ((2*UsedKIS) % 512 ? 1 : 0);
                int Rem_KIS = (((2*UsedKIS) % 512) / 16) == 0 ? 0 : ((2*UsedKIS) % 512) / 16;

                int Nb_KIS_big    = UsedKIS / 256 + (UsedKIS % 256 ? 1 : 0);
                int Rem_KIS_big   = (UsedKIS % 256) == 0 ? 256 : (UsedKIS % 256);

                int Nb_KIS_small  = DimInState16 / 16 + ((DimInState16 % 16) ? 1:0) ;
                int bytes_all_kis =  2 * Nb_KIS_small;
                /* ----- */


                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (1, 1, Rem_KIS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffF Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (1, 1, Rem_KIS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

        }
        gap_waitbarrier_cc();
}

void LSTM_ParKerB32PL_8a_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        signed short *              CStateShort = (signed short *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wfr         = (unsigned char *__restrict__) Arg->Wfr;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wir         = (unsigned char *__restrict__) Arg->Wir;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Wgr         = (unsigned char *__restrict__) Arg->Wgr;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;
        unsigned char *__restrict__ Wor         = (unsigned char *__restrict__) Arg->Wor;
        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState = (signed short *) Arg->State;
        unsigned char *HState = State + 2*DimState;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffF = (int *) Arg->OutBuffer;
        int * OutBuffI = OutBuffF + Nout;
        int * OutBuffG = OutBuffI + Nout;
        int * OutBuffO = OutBuffG + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 16) {
                UsedKI = (DimIn/16+1)*16;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 16) {
                UsedKS = (DimState/16+1)*16;
        }
        unsigned char *InState = HState + UsedKS;
        if (CoreId != 8) {
                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 3*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimState % 16) {
                                for (int i=DimState; i<UsedKS; i++) HState[i] = 0;
                        }
                        if (DimIn % 16) {
                                for (int i=DimIn; i<UsedKI; i++) InState[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS; i++) printf("%6d, ", i) ; printf("\n");
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[i]) ; printf("\n");
                        for (int i=0; i<UsedKS; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                gap_waitbarrier_cc(); // OutBuffF Initialized
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = AT_SCALE(OutBuffF[i], Scale[0], ScaleN[0]) + Bfi[i];
                }
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                if (Trace) dump_tensor("f_gate_i_scaled", OutBuffF, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = AT_SCALE(OutBuffI[i], Scale[1], ScaleN[1]) + Bii[i];
                }
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                if (Trace) dump_tensor("i_gate_i_scaled", OutBuffI, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = AT_SCALE(OutBuffG[i], Scale[2], ScaleN[2]) + Bgi[i];
                }
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished
                if (Trace) dump_tensor("g_gate_i_scaled", OutBuffG, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = AT_SCALE(OutBuffO[i], Scale[3], ScaleN[3]) + Boi[i];
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffF[i], Scale[4], ScaleN[4]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                }
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished
                if (Trace) dump_tensor("o_gate_i_scaled", OutBuffO, DimState, CoreId);
                if (Trace) dump_tensor("cstate_cbar_f",   OutBuffF, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffI[i], Scale[5], ScaleN[5]), 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished
                if (Trace) dump_tensor("i_gate_after_act", OutBuffI, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffG[i], Scale[6], ScaleN[6]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) CStateShort[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished
                if (Trace) dump_tensor("g_gate_after_act", OutBuffG, DimState, CoreId);
                if (Trace) dump_tensor("c_gate_scratch", OutBuffI, DimState, CoreId);
                if (Trace) dump_tensor("o_gate_post_bias", OutBuffO, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                       AT_SCALE(OutBuffO[i], Scale[7], ScaleN[7]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<7);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+2*DimState+i] = Result;
                }
                if (Trace) dump_tensor("o_gate_scratch", OutBuffO, DimState, CoreId);

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;
                /* ----- */

                /* State */
                int Nb_KS  = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS = ((UsedKS % 256) / 16) == 0 ? 0 : (UsedKS % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffF Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input

                // Default_cfg |= (NE16_MASK_NORM_BIAS << NE16_SHIFT_NORM_BIAS);
                Default_cfg |= (NE16_MASK_STREAMIN << NE16_SHIFT_STREAMIN);
                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffO vs Input
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs HState

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wir);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs HState
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgr);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Wor);
                SetNE16_BiasPointer   (Boi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

        }
        gap_waitbarrier_cc();
}

void LSTM_ParKerB32PL_8a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        signed short *              CStateShort = (signed short *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;

        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState = (signed short *) Arg->State;
        unsigned char *HState = State + 2*DimState;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffF = (int *) Arg->OutBuffer;
        int * OutBuffI = OutBuffF + Nout;
        int * OutBuffG = OutBuffI + Nout;
        int * OutBuffO = OutBuffG + Nout;
        unsigned int CoreId = gap_coreid();

        int DimInState16 = ( ((DimIn+DimState) / 16) + (((DimIn+DimState) % 16)?1:0) ) * 16;
        int UsedKIS      = (DimIn+DimState);
        if ((DimIn+DimState) % 16) {
                UsedKIS = ((DimIn+DimState)/16+1)*16;
        }
        unsigned char *InState = HState + DimState;
        if (CoreId != 8) {
                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 3*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if ((DimIn+DimState) % 16) {
                                for (int i=(DimIn+DimState); i<UsedKIS; i++) HState[i] = 0;
                        }
                }
                gap_waitbarrier_cc(); // Init Finished
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<DimState; i++) printf("%6d, ", CState[i]); printf("\n");
                        for (int i=0; i<DimState; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<DimIn   ; i++) printf("%6d, ", Xin[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                gap_waitbarrier_cc(); // OutBuffF vs Input/State Finished
                if (Trace) dump_tensor("f_gate_r",   OutBuffF, DimState, CoreId);
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffF[i] + Bfi[i], Scale[0], ScaleN[0]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                }
                gap_waitbarrier_cc(); // OutBuffI vs Input/State Finished
                if (Trace) dump_tensor("cstate_cbar_f",   OutBuffF, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffI[i] + Bii[i], Scale[1], ScaleN[1]), 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffG vs Input/State Finished
                if (Trace) dump_tensor("i_gate_after_act", OutBuffI, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffG[i] + Bgi[i], Scale[2], ScaleN[2]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) CStateShort[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs Input/State Finished
                if (Trace) dump_tensor("g_gate_after_act", OutBuffG, DimState, CoreId);
                if (Trace) dump_tensor("c_gate_scratch", OutBuffI, DimState, CoreId);
                if (Trace) dump_tensor("o_gate_post_bias", OutBuffO, DimState, CoreId);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                       AT_SCALE(OutBuffO[i] + Boi[i], Scale[3], ScaleN[3]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<7);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+2*DimState+i] = Result;
                }
                if (Trace) dump_tensor("o_gate_scratch", OutBuffO, DimState, CoreId);

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input+State */
                int Nb_KIS  = (UsedKIS) / 256 + ((UsedKIS) % 256 ? 1 : 0);
                int Rem_KIS = (((UsedKIS) % 256) / 16) == 0 ? 0 : ((UsedKIS) % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
                gap_waitbarrier_cc(); // Init Finished

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input/State
                gap_waitbarrier_cc(); // OutBuffF vs Input/State Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input/State

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input/State
                gap_waitbarrier_cc(); // OutBuffI vs Input/State Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input/State

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input/State
                gap_waitbarrier_cc(); // OutBuffG vs Input/State Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input/State

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs Input/State Finished

        }
        gap_waitbarrier_cc();
}

void LSTM_ParKerB32PL_16a_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wfr         = (unsigned char *__restrict__) Arg->Wfr;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wir         = (unsigned char *__restrict__) Arg->Wir;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Wgr         = (unsigned char *__restrict__) Arg->Wgr;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;
        unsigned char *__restrict__ Wor         = (unsigned char *__restrict__) Arg->Wor;
        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;
        int *__restrict__           Bfr         = (int *__restrict__) Arg->Bfr;
        int *__restrict__           Bir         = (int *__restrict__) Arg->Bir;
        int *__restrict__           Bgr         = (int *__restrict__) Arg->Bgr;
        int *__restrict__           Bor         = (int *__restrict__) Arg->Bor;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState = (signed short *) Arg->State;
        unsigned short *HState = State + DimState;

        unsigned short * Hout = Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffF = (int *) Arg->OutBuffer;
        int * OutBuffI = OutBuffF + Nout;
        int * OutBuffG = OutBuffI + Nout;
        int * OutBuffO = OutBuffG + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 128) {
                UsedKI = (DimIn/128+1)*128;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 128) {
                UsedKS = (DimState/128+1)*128;
        }
        unsigned short *InState = HState + UsedKS;
        if (CoreId != 8) {
                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 4*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        if (DimState % 128) {
                                Zero((void *) (HState + DimState), 2*(UsedKS-DimState), CoreId);
                        }
                        // Copy Input After State
                        Copy(InState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimIn % 128) {
                                Zero((void *) (InState + DimIn), 2*(UsedKI-DimIn), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[i]) ; printf("\n");
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i]); printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                // if (Trace) printf("[%d] %d %d\n", CoreId, OutFirst, OutLast);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = Bfi[i];
                }
                gap_waitbarrier_cc(); // OutBuffF Initialized

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = Bii[i];
                }
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                if (Trace) dump_tensor("f_gate_i", OutBuffF, DimState, CoreId);

                unsigned int IFPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_F];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = AT_SCALE(AT_NORM(OutBuffF[i], IFPrenorm), Scale[0], ScaleN[0]) + Bfr[i];
                        OutBuffG[i] = Bgi[i];
                }
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                if (Trace) dump_tensor_bias("f_gate_i_scaled", OutBuffF, Bfr, DimState, CoreId);

                unsigned int IIPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_I];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = AT_SCALE(AT_NORM(OutBuffI[i], IIPrenorm), Scale[1], ScaleN[1]) + Bir[i];
                        OutBuffO[i] = Boi[i];
                }
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished

                unsigned int IGPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_G];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = AT_SCALE(AT_NORM(OutBuffG[i], IGPrenorm), Scale[2], ScaleN[2]) + Bgr[i];
                }
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished

                if (Trace) dump_tensor("f_gate_post_bias", OutBuffF, DimState, CoreId);
                unsigned int IOPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_I_O];
                unsigned int RFPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_F];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = AT_SCALE(AT_NORM(OutBuffO[i], IOPrenorm), Scale[3], ScaleN[3]) + Bor[i];
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffF[i], RFPrenorm), Scale[4], ScaleN[4]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                }
                if (Trace) {
                        if (CoreId==0) {
                                printf("'cstate_cbar_f':\n"); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffF[i]); printf("\n");
                        }
                }
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished

                unsigned int RIPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_I];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffI[i], RIPrenorm), Scale[5], ScaleN[5]), 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished

                unsigned int RGPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_G];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffG[i], RGPrenorm), Scale[6], ScaleN[6]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) StateInOut[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

                unsigned int ROPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_O];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffO[i], ROPrenorm), Scale[7], ScaleN[7]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<15);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+DimState+i] = Result;
                }
                if (Trace) {
                        gap_waitbarrier();
                        if (CoreId==0) {
                                // printf("[OutBuffF]: "); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffF[i]); printf("\n");
                                // printf("[OutBuffI]: "); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffI[i]); printf("\n");
                                // printf("[OutBuffG]: "); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffG[i]); printf("\n");
                                for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffO[i]); printf("\n");
                                for (int i=0; i<DimState; i++) printf("%6d, ", Hout[i]); printf("\n");
                        }
                }

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
                int Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

                int Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

                int Nb_KI_small  = DimIn16 / 16 + ((DimIn16 % 16) ? 1:0) ;
                int bytes_all_ki =  2 * Nb_KI_small;
                /* ----- */

                /* State */
                int Nb_KS  = (2*UsedKS) / 512 + ((2*UsedKS) % 512 ? 1 : 0);
                int Rem_KS = (((2*UsedKS) % 512) / 16) == 0 ? 0 : ((2*UsedKS) % 512) / 16;

                int Nb_KS_big    = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS_big   = (UsedKS % 256) == 0 ? 256 : (UsedKS % 256);

                int Nb_KS_small  = DimState16 / 16 + ((DimState16 % 16) ? 1:0) ;
                int bytes_all_ks =  2 * Nb_KS_small;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffF Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfr);
                SetNE16_Reminders     (1, 1, Rem_KS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffO vs Input
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs HState

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wir);
                SetNE16_Reminders     (1, 1, Rem_KS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs HState
                gap_waitbarrier_cc(); // OutBuffF vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgr);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffI vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Wor);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffG vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

        }
        gap_waitbarrier_cc();
}

void LSTM_ParKerB32PL_16a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wfi         = (unsigned char *__restrict__) Arg->Wfi;
        unsigned char *__restrict__ Wii         = (unsigned char *__restrict__) Arg->Wii;
        unsigned char *__restrict__ Wgi         = (unsigned char *__restrict__) Arg->Wgi;
        unsigned char *__restrict__ Woi         = (unsigned char *__restrict__) Arg->Woi;
        int *__restrict__           Bfi         = (int *__restrict__) Arg->Bfi;
        int *__restrict__           Bii         = (int *__restrict__) Arg->Bii;
        int *__restrict__           Bgi         = (int *__restrict__) Arg->Bgi;
        int *__restrict__           Boi         = (int *__restrict__) Arg->Boi;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        signed short *CState   = (signed short *) Arg->State;
        unsigned short *HState = State + DimState;

        unsigned short * Hout = Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int *__restrict__ OutBuffF = (int *__restrict__) Arg->OutBuffer;
        int *__restrict__ OutBuffI = OutBuffF + DimState;
        int *__restrict__ OutBuffG = OutBuffI + DimState;
        int *__restrict__ OutBuffO = OutBuffG + DimState;
        unsigned int CoreId = gap_coreid();
        // if (CoreId == 0) {
        //         for (int i=0; i<Nout; i++) printf("%d %d %d %d\n", Scale[0], Scale[1], Scale[2], Scale[3]); printf("\n");
        // }

        int DimInState16 = ( ((DimIn+DimState) / 16) + (((DimIn+DimState) % 16)?1:0) ) * 16;
        int UsedKIS      = (DimIn+DimState);
        if ((DimIn+DimState) % 128) {
                UsedKIS = ((DimIn+DimState)/128+1)*128;
        }
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero cell in - cell in is signed
                                ZeroBody(CState + StateFirst, 2*Iter);
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 4*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(State + 2*DimState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if ((DimIn+DimState) % 128) {
                                Zero((void *) (State + 2*DimState + DimIn), 2*(UsedKIS-(DimIn+DimState)), CoreId);
                                gap_waitbarrier();
                                // for (int i=DimIn; i<UsedKI; i++) ((unsigned short int *) Xin)[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[i]); printf("\n");
                        for (int i=0; i<DimState; i++) printf("%6d, ", State[DimState+i]); printf("\n");
                        for (int i=0; i<DimIn+(UsedKIS-(DimIn+DimState)); i++) printf("%6d, ", State[2*DimState+i]); printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = Bfi[i];
                }
                gap_waitbarrier_cc(); // OutBuffF Initialized

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = Bii[i];
                }
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished

                unsigned int RFPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_F];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffF[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffF[i], RFPrenorm), Scale[0], ScaleN[0]), 17
                                ), SigmoidLUT);
                        // cstate_cbar_f = qrec.cache["c_times_f_2_q12"].apply_scales(
                        //         args['c_state'][0].astype(INT_DTYPE) * f_gate_scratch)
                        OutBuffF[i] = AT_SCALE(
                                CState[TileOff+i] * OutBuffF[i],
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12]),
                                *((unsigned char *) &Infos[LSTM_NE16V2_C_F_2_Q12N])
                        );
                        OutBuffG[i] = Bgi[i];
                }
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                if (Trace) dump_tensor("c_state_cbar_f", OutBuffF, DimState, CoreId);

                unsigned int RIPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_I];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffI[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffI[i], RIPrenorm), Scale[1], ScaleN[1]), 17
                                ), SigmoidLUT);
                        OutBuffO[i] = Boi[i];
                }
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished

                unsigned int RGPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_G];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffG[i] = TanhTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffG[i], RGPrenorm), Scale[2], ScaleN[2]), 17
                                ), SigmoidLUT);
                        // cstate_c_i = at_norm(c_gate_scratch * i_gate_scratch, 18)
                        // cstate = cstate_cbar_f + cstate_c_i
                        OutBuffI[i] = AT_NORM(OutBuffG[i] * OutBuffI[i], 18) + OutBuffF[i];
                        // args['c_state'][0] = args['c_state'][1].clip(cstate)
                        OutBuffI[i] = AT_CLIP(OutBuffI[i], 15);
                        /* Write c_state */
                        if (StateInOut) StateInOut[TileOff+i] = OutBuffI[i];

                        // c_gate_scratch = get_activation('tanh', params.hard_act)(cstate, int_qtype)
                        OutBuffI[i] = TanhTableInline(OutBuffI[i], SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished
                if (Trace) dump_tensor("c_gate_scratch", OutBuffI, DimState, CoreId);

                unsigned int ROPrenorm = ((unsigned char *)Infos)[LSTM_NE16V2_PRENORM_R_O];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffO[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffO[i], ROPrenorm), Scale[3], ScaleN[3]), 17
                                ), SigmoidLUT);
                        // o_gate_scratch = at_norm((o_gate_scratch * c_gate_scratch), 15)
                        OutBuffO[i] = AT_NORM(OutBuffO[i] * OutBuffI[i], 15);
                        int Result = AT_SCALE(
                                        OutBuffO[i],
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALE]),
                                        *((unsigned char *) &Infos[LSTM_NE16V2_OUT_H_SCALEN])
                                ) + (1<<15);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+DimState+i] = Result;
                }

        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input+State */
                int Nb_KIS  = (2*UsedKIS) / 512 + ((2*UsedKIS) % 512 ? 1 : 0);
                int Rem_KIS = (((2*UsedKIS) % 512) / 16) == 0 ? 0 : ((2*UsedKIS) % 512) / 16;

                int Nb_KIS_big    = UsedKIS / 256 + (UsedKIS % 256 ? 1 : 0);
                int Rem_KIS_big   = (UsedKIS % 256) == 0 ? 256 : (UsedKIS % 256);

                int Nb_KIS_small  = DimInState16 / 16 + ((DimInState16 % 16) ? 1:0) ;
                int bytes_all_kis =  2 * Nb_KIS_small;
                /* ----- */


                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffF);
                SetNE16_WeightsPointer(Wfi);
                SetNE16_Reminders     (1, 1, Rem_KIS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_F]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffF Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffF vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffI);
                SetNE16_WeightsPointer(Wii);
                SetNE16_Reminders     (1, 1, Rem_KIS, Rem_KO, 1, 1);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_I]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffF vs Input
                gap_waitbarrier_cc(); // OutBuffI Initialized - OutBuffF vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffI vs Input

                SetNE16_OutPointer    (OutBuffG);
                SetNE16_WeightsPointer(Wgi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_G]));

                NE16_BARRIER(); // End computation OutBuffI vs Input
                gap_waitbarrier_cc(); // OutBuffG Initialized - OutBuffI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffG vs Input

                SetNE16_OutPointer    (OutBuffO);
                SetNE16_WeightsPointer(Woi);
                SetNE16_WOffset       (*((signed char *) &Infos[LSTM_NE16V2_WOFFS_O]));

                NE16_BARRIER(); // End computation OutBuffG vs Input
                gap_waitbarrier_cc(); // OutBuffO Initialized - OutBuffG vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffO vs Input

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffO vs HState Finished

        }
        gap_waitbarrier_cc();
}

/* -------------------------------------------------------------- GRU -------------------------------------------------------------- */

void GRU_ParKerB32_8a_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wzr         = (unsigned char *__restrict__) Arg->Wzr;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Wrr         = (unsigned char *__restrict__) Arg->Wrr;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned char *HState = State;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 16) {
                UsedKI = (DimIn/16+1)*16;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 16) {
                UsedKS = (DimState/16+1)*16;
        }
        unsigned char *InState = HState + UsedKS;
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        if (Arg->FirstCell && Arg->Reset) {
                                unsigned int ChunkCell = ChunkSize(DimState);
                                unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                                unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimState % 16) {
                                for (int i=DimState; i<UsedKS; i++) HState[i] = 0;
                        }
                        if (DimIn % 16) {
                                for (int i=DimIn; i<UsedKI; i++) InState[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                gap_waitbarrier_cc(); // OutBuffZ Initialized
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffZ[i] = AT_SCALE(OutBuffZ[i], Scale[6*i], ScaleN[6*i]) + Bzi[i];
                }
                if (Trace) dump_tensor_bias("z_gate_i_scaled", OutBuffZ, Bzi, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI Initialized - OutBuffR vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = AT_SCALE(OutBuffR[i], Scale[6*i+1], ScaleN[6*i+1]) + Bri[i];
                }
                if (Trace) dump_tensor_bias("r_gate_i_scaled", OutBuffR, Bri, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(OutBuffHI[i] + Bhi[i], Scale[6*i+2], ScaleN[6*i+2]);
                }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(OutBuffHR[i] + Bhr[i], Scale[6*i+5], ScaleN[6*i+5]);
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffR[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffR[i], Scale[6*i+4], ScaleN[6*i+4])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i], Scale[6*i+4], ScaleN[6*i+4]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffR[i], Scale[6*i+4], ScaleN[6*i+4]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * OutBuffR[i], 15);
                        if (Trace) OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, Nout, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, Nout, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("z_gate:\n");           for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffZ[i], Scale[6*i+3], ScaleN[6*i+3])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i], Scale[6*i+3], ScaleN[6*i+3]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<Nout; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i], Scale[6*i+3], ScaleN[6*i+3]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<7), 8);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffZ[i], Scale[6*i+3], ScaleN[6*i+3]), 17
                                ), SigmoidLUT);
                        int HGateScaled  = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<7), 8);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;
                /* ----- */

                /* State */
                int Nb_KS  = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS = ((UsedKS % 256) / 16) == 0 ? 0 : (UsedKS % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffZ Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffZ vs Input
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs Input

                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));

                NE16_BARRIER(); // End computation OutBuffR vs Input
                gap_waitbarrier_cc(); // OutBuffH Initialized - OutBuffR vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHI vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffH vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs HState

                Default_cfg |= (NE16_MASK_STREAMIN << NE16_SHIFT_STREAMIN);
                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wrr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzr);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished

        }
        gap_waitbarrier_cc();
}

void GRU_ParKerB32_8a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned char *HState = State;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 16) {
                UsedKI = (DimIn/16+1)*16;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 16) {
                UsedKS = (DimState/16+1)*16;
        }
        unsigned char *InState = HState + UsedKS;
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimState % 16) {
                                for (int i=DimState; i<UsedKS; i++) HState[i] = 0;
                        }
                        if (DimIn % 16) {
                                for (int i=DimIn; i<UsedKI; i++) InState[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                gap_waitbarrier_cc(); // Initialized

                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(OutBuffHI[i] + Bhi[i], Scale[4*i], ScaleN[4*i]);
                }
                // if (Trace && (CoreId == 0)) {
                //         printf("scale hi:\n"); for (int i=0; i<DimState; i++) printf("%3d, ", Scale[4*i]); printf("\n");
                // }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(OutBuffHR[i] + Bhr[i], Scale[4*i+3], ScaleN[4*i+3]);
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffR[i] + Bri[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffR[i] + Bri[i], Scale[4*i+2], ScaleN[4*i+2])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i] + Bri[i], Scale[4*i+2], ScaleN[4*i+2]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int RGateAfterAct = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffR[i] + Bri[i], Scale[4*i+2], ScaleN[4*i+2]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * RGateAfterAct, 15);
                        // OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, Nout, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, Nout, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("z_gate:\n");           for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[4*i+1], ScaleN[4*i+1])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[4*i+1], ScaleN[4*i+1]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<Nout; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[4*i+1], ScaleN[4*i+1]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                                        int Result = HGateScaled + HGatePrev + (1<<7);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[4*i+1], ScaleN[4*i+1]), 17
                                ), SigmoidLUT);
                        int HGateScaled = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<7), 8);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;
                /* ----- */

                /* State */
                int Nb_KS  = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS = ((UsedKS % 256) / 16) == 0 ? 0 : (UsedKS % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation BuffHI vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHI vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHR vs HState

                /* In+State */
                int UsedKIS      = (DimIn+DimState);
                if ((DimIn+DimState) % 16) {
                        UsedKIS = ((DimIn+DimState)/16+1)*16;
                }
                int Nb_KIS  = UsedKIS / 256 + (UsedKIS % 256 ? 1 : 0);
                int Rem_KIS = ((UsedKIS % 256) / 16) == 0 ? 0 : (UsedKIS % 256) / 16;
                /* ----- */

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs State/Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));

                NE16_BARRIER(); // End computation OutBuffR vs State/Input
                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs State/Input

                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished

        }
        gap_waitbarrier_cc();
}

void GRU_ParKerB32_16a_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wzr         = (unsigned char *__restrict__) Arg->Wzr;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Wrr         = (unsigned char *__restrict__) Arg->Wrr;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bzr         = (int *__restrict__) Arg->Bzr;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Brr         = (int *__restrict__) Arg->Brr;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned short *HState = State;

        unsigned short * Hout = (unsigned short *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 128) {
                UsedKI = (DimIn/128+1)*128;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 128) {
                UsedKS = (DimState/128+1)*128;
        }
        unsigned short *InState = HState + UsedKS;
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 2*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        if (DimState % 128) {
                                Zero((void *) (HState + DimState), 2*(UsedKS-DimState), CoreId);
                        }
                        // Copy Input After State
                        Copy(InState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimIn % 128) {
                                Zero((void *) (InState + DimIn), 2*(UsedKI-DimIn), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffZ[i] = Bzi[i];
                }
                gap_waitbarrier_cc(); // OutBuffZ Initialized

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = Bri[i];
                }
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished

                unsigned int IZPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_Z];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = Bhi[i];
                        OutBuffZ[i] = AT_SCALE(AT_NORM(OutBuffZ[i], IZPrenorm), Scale[6*i], ScaleN[6*i]) + Bzr[i];
                }
                if (Trace) dump_tensor_bias("z_gate_i_scaled", OutBuffZ, Bzr, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI Initialized - OutBuffR vs Input Finished

                unsigned int IRPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_R];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = Bhr[i];
                        OutBuffR[i] = AT_SCALE(AT_NORM(OutBuffR[i], IRPrenorm), Scale[6*i+1], ScaleN[6*i+1]) + Brr[i];
                }
                if (Trace) dump_tensor_bias("r_gate_i_scaled", OutBuffR, Brr, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished

                unsigned int IHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(AT_NORM(OutBuffHI[i], IHPrenorm), Scale[6*i+2], ScaleN[6*i+2]);
                }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished

                unsigned int RHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(AT_NORM(OutBuffHR[i], RHPrenorm), Scale[6*i+5], ScaleN[6*i+5]);
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffR[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<DimState; i++) printf("%6d, ", AT_SCALE(OutBuffR[i], Scale[6*i+4], ScaleN[6*i+4])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<DimState; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i], Scale[6*i+4], ScaleN[6*i+4]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                unsigned int RRPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_R];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffR[i], RRPrenorm), Scale[6*i+4], ScaleN[6*i+4]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * OutBuffR[i], 15);
                        // OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);
                unsigned int RZPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_Z];

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, DimState, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, DimState, CoreId);
                if (Trace) dump_tensor("z_gate_prescale", OutBuffZ, DimState, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("Prenor: %d\n", RZPrenorm);
                                printf("z_gate:\n");           for (int i=0; i<DimState; i++) printf("%6d, ", AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[6*i+3], ScaleN[6*i+3])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<DimState; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[6*i+3], ScaleN[6*i+3]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<DimState; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[6*i+3], ScaleN[6*i+3]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                                        int Result = HGateScaled + HGatePrev + (1<<15);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[6*i+3], ScaleN[6*i+3]), 17
                                ), SigmoidLUT);
                        int HGateScaled  = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<15), 16);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
                int Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

                int Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

                int Nb_KI_small  = DimIn16 / 16 + ((DimIn16 % 16) ? 1:0) ;
                int bytes_all_ki =  2 * Nb_KI_small;
                /* ----- */

                /* State */
                int Nb_KS  = (2*UsedKS) / 512 + ((2*UsedKS) % 512 ? 1 : 0);
                int Rem_KS = (((2*UsedKS) % 512) / 16) == 0 ? 0 : ((2*UsedKS) % 512) / 16;

                int Nb_KS_big    = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS_big   = (UsedKS % 256) == 0 ? 256 : (UsedKS % 256);

                int Nb_KS_small  = DimState16 / 16 + ((DimState16 % 16) ? 1:0) ;
                int bytes_all_ks =  2 * Nb_KS_small;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffZ Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffZ vs Input
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs Input

                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));

                NE16_BARRIER(); // End computation OutBuffR vs Input
                gap_waitbarrier_cc(); // OutBuffH Initialized - OutBuffR vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHI vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffH vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs HState

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wrr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzr);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished

        }
        gap_waitbarrier_cc();
}

void GRU_ParKerB32_16a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            XinBuff     = (unsigned short *) Arg->XinBuff;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned short *HState = State;

        unsigned short * Hout = (unsigned short *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 128) {
                UsedKI = (DimIn/128+1)*128;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 128) {
                UsedKS = (DimState/128+1)*128;
        }
        int DimInState16 = ( ((DimIn+DimState) / 16) + (((DimIn+DimState) % 16)?1:0) ) * 16;
        int UsedKIS      = (DimIn+DimState);
        if ((DimIn+DimState) % 128) {
                UsedKIS = ((DimIn+DimState)/128+1)*128;
        }
        unsigned short *InState = HState + UsedKS;
        if (CoreId != 8) {

                unsigned int ChunkCell = ChunkSize(DimState);
                unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                if (Arg->FirstOut) {
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 2*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        if (DimState % 128) {
                                Zero((void *) (HState + DimState), 2*(UsedKS-DimState), CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After Padded State
                        Copy(InState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimIn % 128) {
                                Zero((void *) (InState + DimIn), 2*(UsedKI-DimIn), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = Bhi[i];
                }
                gap_waitbarrier_cc(); // Initialized
                // Init Xinbuff
                if (Arg->FirstOut) {
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState16Body(XinBuff + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(XinBuff, StateInOut, 2*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After Padded State
                        Copy(XinBuff + DimState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if ((DimState+DimIn) % 128) {
                                Zero((void *) (XinBuff + (DimState+DimIn)), 2*(UsedKIS-(DimState+DimIn)), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKIS; i++) printf("%6d, ", XinBuff[i]); printf("\n");
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = Bhr[i];
                }
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished

                unsigned int IHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(AT_NORM(OutBuffHI[i], IHPrenorm), Scale[4*i], ScaleN[4*i]);
                        OutBuffR[i] = Bri[i];
                }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                unsigned int RHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(AT_NORM(OutBuffHR[i], RHPrenorm), Scale[4*i+3], ScaleN[4*i+3]);
                        OutBuffZ[i] = Bzi[i];
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, Nout, CoreId);
                if (Trace) dump_tensor("bzi", OutBuffZ, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffR[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffR[i], Scale[4*i+2], ScaleN[4*i+2])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i] + Bri[i], Scale[4*i+2], ScaleN[4*i+2]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                unsigned int RRPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_R];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int RGateAfterAct = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffR[i], RRPrenorm), Scale[4*i+2], ScaleN[4*i+2]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * RGateAfterAct, 15);
                        // OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);
                unsigned int RZPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_Z];

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, Nout, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, Nout, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("z_gate_prescale:\n");  for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffZ[i]); printf("\n");
                                printf("z_gate:\n");           for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[4*i+1], ScaleN[4*i+1])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[4*i+1], ScaleN[4*i+1]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<Nout; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[4*i+1], ScaleN[4*i+1]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                                        int Result = HGateScaled + HGatePrev + (1<<15);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[4*i+1], ScaleN[4*i+1]), 17
                                ), SigmoidLUT);
                        int HGateScaled = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<15), 16);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
                int Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

                int Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

                int Nb_KI_small  = DimIn16 / 16 + ((DimIn16 % 16) ? 1:0) ;
                int bytes_all_ki =  2 * Nb_KI_small;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation BuffHI vs Input

                /* State */
                int Nb_KS  = (2*UsedKS) / 512 + ((2*UsedKS) % 512 ? 1 : 0);
                int Rem_KS = (((2*UsedKS) % 512) / 16) == 0 ? 0 : ((2*UsedKS) % 512) / 16;

                int Nb_KS_big    = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS_big   = (UsedKS % 256) == 0 ? 256 : (UsedKS % 256);

                int Nb_KS_small  = DimState16 / 16 + ((DimState16 % 16) ? 1:0) ;
                int bytes_all_ks =  2 * Nb_KS_small;
                /* ----- */

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHI vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHR vs HState

                /* In+State */
                int Nb_KIS  = (2*UsedKIS) / 512 + ((2*UsedKIS) % 512 ? 1 : 0);
                int Rem_KIS = (((2*UsedKIS) % 512) / 16) == 0 ? 0 : ((2*UsedKIS) % 512) / 16;

                int Nb_KIS_big    = UsedKIS / 256 + (UsedKIS % 256 ? 1 : 0);
                int Rem_KIS_big   = (UsedKIS % 256) == 0 ? 256 : (UsedKIS % 256);

                int Nb_KIS_small  = DimInState16 / 16 + ((DimInState16 % 16) ? 1:0) ;
                int bytes_all_kis =  2 * Nb_KIS_small;
                /* ----- */

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (XinBuff);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs State/Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (XinBuff);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));

                NE16_BARRIER(); // End computation OutBuffR vs State/Input
                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs State/Input

                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished
                // set priority to core side
                NE16_SETPRIORITY_CORE();

        }
        gap_waitbarrier_cc();
}

/* This functions are the exact copy of the others above but address the Scale/ScaleN as single elements per gate before it was per Channel */

void GRU_ParKerB32PL_8a_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wzr         = (unsigned char *__restrict__) Arg->Wzr;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Wrr         = (unsigned char *__restrict__) Arg->Wrr;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned char *HState = State;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 16) {
                UsedKI = (DimIn/16+1)*16;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 16) {
                UsedKS = (DimState/16+1)*16;
        }
        unsigned char *InState = HState + UsedKS;
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        if (Arg->FirstCell && Arg->Reset) {
                                unsigned int ChunkCell = ChunkSize(DimState);
                                unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                                unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimState % 16) {
                                for (int i=DimState; i<UsedKS; i++) HState[i] = 0;
                        }
                        if (DimIn % 16) {
                                for (int i=DimIn; i<UsedKI; i++) InState[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                gap_waitbarrier_cc(); // OutBuffZ Initialized
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffZ[i] = AT_SCALE(OutBuffZ[i], Scale[0], ScaleN[0]) + Bzi[i];
                }
                if (Trace) dump_tensor_bias("z_gate_i_scaled", OutBuffZ, Bzi, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI Initialized - OutBuffR vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = AT_SCALE(OutBuffR[i], Scale[1], ScaleN[1]) + Bri[i];
                }
                if (Trace) dump_tensor_bias("r_gate_i_scaled", OutBuffR, Bri, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(OutBuffHI[i] + Bhi[i], Scale[2], ScaleN[2]);
                }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(OutBuffHR[i] + Bhr[i], Scale[5], ScaleN[5]);
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, Nout, CoreId);
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffR[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffR[i], Scale[6*i+4], ScaleN[6*i+4])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i], Scale[6*i+4], ScaleN[6*i+4]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffR[i], Scale[4], ScaleN[4]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * OutBuffR[i], 15);
                        if (Trace) OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, Nout, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, Nout, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("z_gate:\n");           for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffZ[i], Scale[3], ScaleN[3])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i], Scale[3], ScaleN[3]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<Nout; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i], Scale[3], ScaleN[3]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<7), 8);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffZ[i], Scale[3], ScaleN[3]), 17
                                ), SigmoidLUT);
                        int HGateScaled  = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<7), 8);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;
                /* ----- */

                /* State */
                int Nb_KS  = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS = ((UsedKS % 256) / 16) == 0 ? 0 : (UsedKS % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffZ Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffZ vs Input
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs Input

                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));

                NE16_BARRIER(); // End computation OutBuffR vs Input
                gap_waitbarrier_cc(); // OutBuffH Initialized - OutBuffR vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHI vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffH vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs HState

                Default_cfg |= (NE16_MASK_STREAMIN << NE16_SHIFT_STREAMIN);
                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wrr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzr);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished

        }
        gap_waitbarrier_cc();
}

void GRU_ParKerB32PL_8a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned char *             StateInOut  = (unsigned char *) Arg->StateInOut;
        unsigned char *             State       = (unsigned char *) Arg->State;
        unsigned char *             Xin         = (unsigned char *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned char *HState = State;

        unsigned char * Hout = (unsigned char *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 16) {
                UsedKI = (DimIn/16+1)*16;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 16) {
                UsedKS = (DimState/16+1)*16;
        }
        unsigned char *InState = HState + UsedKS;
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState8Body(HState + StateFirst, Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After State
                        Copy(InState, Xin, DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimState % 16) {
                                for (int i=DimState; i<UsedKS; i++) HState[i] = 0;
                        }
                        if (DimIn % 16) {
                                for (int i=DimIn; i<UsedKI; i++) InState[i] = 0;
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);
                gap_waitbarrier_cc(); // Initialized

                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(OutBuffHI[i] + Bhi[i], Scale[0], ScaleN[0]);
                }
                // if (Trace && (CoreId == 0)) {
                //         printf("scale hi:\n"); for (int i=0; i<DimState; i++) printf("%3d, ", Scale[); printf("\n");
                // }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(OutBuffHR[i] + Bhr[i], Scale[3], ScaleN[3]);
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffR[i] + Bri[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffR[i] + Bri[i], Scale[2], ScaleN[2])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i] + Bri[i], Scale[2], ScaleN[2]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int RGateAfterAct = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffR[i] + Bri[i], Scale[2], ScaleN[2]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * RGateAfterAct, 15);
                        // OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, Nout, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, Nout, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("z_gate:\n");           for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[1], ScaleN[1])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[1], ScaleN[1]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<Nout; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[1], ScaleN[1]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                                        int Result = HGateScaled + HGatePrev + (1<<7);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(OutBuffZ[i] + Bzi[i], Scale[1], ScaleN[1]), 17
                                ), SigmoidLUT);
                        int HGateScaled = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<7)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<7), 8);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;
                /* ----- */

                /* State */
                int Nb_KS  = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS = ((UsedKS % 256) / 16) == 0 ? 0 : (UsedKS % 256) / 16;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKI*2/16, Qw*UsedKI*2/16, Qw*2*UsedKI*2);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation BuffHI vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKS*2/16, Qw*UsedKS*2/16, Qw*2*UsedKS*2);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHI vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHR vs HState

                /* In+State */
                int UsedKIS      = (DimIn+DimState);
                if ((DimIn+DimState) % 16) {
                        UsedKIS = ((DimIn+DimState)/16+1)*16;
                }
                int Nb_KIS  = UsedKIS / 256 + (UsedKIS % 256 ? 1 : 0);
                int Rem_KIS = ((UsedKIS % 256) / 16) == 0 ? 0 : (UsedKIS % 256) / 16;
                /* ----- */

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs State/Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 0, 0,
                                       Out_Stride0, 0, 0,
                                       UsedKIS*2/16, Qw*UsedKIS*2/16, Qw*2*UsedKIS*2);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));

                NE16_BARRIER(); // End computation OutBuffR vs State/Input
                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs State/Input

                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished

        }
        gap_waitbarrier_cc();
}

void GRU_ParKerB32PL_16a_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wzr         = (unsigned char *__restrict__) Arg->Wzr;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Wrr         = (unsigned char *__restrict__) Arg->Wrr;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bzr         = (int *__restrict__) Arg->Bzr;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Brr         = (int *__restrict__) Arg->Brr;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned short *HState = State;

        unsigned short * Hout = (unsigned short *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 128) {
                UsedKI = (DimIn/128+1)*128;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 128) {
                UsedKS = (DimState/128+1)*128;
        }
        unsigned short *InState = HState + UsedKS;
        if (CoreId != 8) {

                if (Arg->FirstOut) {
                        unsigned int ChunkCell = ChunkSize(DimState);
                        unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                        unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 2*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        if (DimState % 128) {
                                Zero((void *) (HState + DimState), 2*(UsedKS-DimState), CoreId);
                        }
                        // Copy Input After State
                        Copy(InState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimIn % 128) {
                                Zero((void *) (InState + DimIn), 2*(UsedKI-DimIn), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                unsigned int ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffZ[i] = Bzi[i];
                }
                gap_waitbarrier_cc(); // OutBuffZ Initialized

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = Bri[i];
                }
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished

                unsigned int IZPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_Z];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = Bhi[i];
                        OutBuffZ[i] = AT_SCALE(AT_NORM(OutBuffZ[i], IZPrenorm), Scale[0], ScaleN[0]) + Bzr[i];
                }
                if (Trace) dump_tensor_bias("z_gate_i_scaled", OutBuffZ, Bzr, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI Initialized - OutBuffR vs Input Finished

                unsigned int IRPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_R];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = Bhr[i];
                        OutBuffR[i] = AT_SCALE(AT_NORM(OutBuffR[i], IRPrenorm), Scale[1], ScaleN[1]) + Brr[i];
                }
                if (Trace) dump_tensor_bias("r_gate_i_scaled", OutBuffR, Brr, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished

                unsigned int IHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(AT_NORM(OutBuffHI[i], IHPrenorm), Scale[2], ScaleN[2]);
                }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished

                unsigned int RHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(AT_NORM(OutBuffHR[i], RHPrenorm), Scale[5], ScaleN[5]);
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, DimState, CoreId);
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<DimState; i++) printf("%6d, ", OutBuffR[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<DimState; i++) printf("%6d, ", AT_SCALE(OutBuffR[i], Scale[4], ScaleN[4])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<DimState; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i], Scale[4], ScaleN[4]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                unsigned int RRPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_R];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffR[i] = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffR[i], RRPrenorm), Scale[4], ScaleN[4]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * OutBuffR[i], 15);
                        // OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);
                unsigned int RZPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_Z];

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, DimState, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, DimState, CoreId);
                if (Trace) dump_tensor("z_gate_prescale", OutBuffZ, DimState, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("Prenor: %d\n", RZPrenorm);
                                printf("z_gate:\n");           for (int i=0; i<DimState; i++) printf("%6d, ", AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[3], ScaleN[3])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<DimState; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[3], ScaleN[3]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<DimState; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[3], ScaleN[3]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                                        int Result = HGateScaled + HGatePrev + (1<<15);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[3], ScaleN[3]), 17
                                ), SigmoidLUT);
                        int HGateScaled  = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<15), 16);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
                int Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

                int Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

                int Nb_KI_small  = DimIn16 / 16 + ((DimIn16 % 16) ? 1:0) ;
                int bytes_all_ki =  2 * Nb_KI_small;
                /* ----- */

                /* State */
                int Nb_KS  = (2*UsedKS) / 512 + ((2*UsedKS) % 512 ? 1 : 0);
                int Rem_KS = (((2*UsedKS) % 512) / 16) == 0 ? 0 : ((2*UsedKS) % 512) / 16;

                int Nb_KS_big    = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS_big   = (UsedKS % 256) == 0 ? 256 : (UsedKS % 256);

                int Nb_KS_small  = DimState16 / 16 + ((DimState16 % 16) ? 1:0) ;
                int bytes_all_ks =  2 * Nb_KS_small;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // OutBuffZ Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffZ vs Input
                gap_waitbarrier_cc(); // OutBuffR Initialized - OutBuffZ vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs Input

                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));

                NE16_BARRIER(); // End computation OutBuffR vs Input
                gap_waitbarrier_cc(); // OutBuffH Initialized - OutBuffR vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHI vs Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffH vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs HState

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wrr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzr);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));
                SetNE16_GenConfig     (Default_cfg);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffR vs HState Finished

                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs HState Finished

        }
        gap_waitbarrier_cc();
}

void GRU_ParKerB32PL_16a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg)

{
        int Trace = 0, TraceIn = 0;
        unsigned short *            StateInOut  = (unsigned short *) Arg->StateInOut;
        unsigned short *            State       = (unsigned short *) Arg->State;
        unsigned short *            XinBuff     = (unsigned short *) Arg->XinBuff;
        unsigned short *            Xin         = (unsigned short *) Arg->Xin;
        unsigned char *__restrict__ Wzi         = (unsigned char *__restrict__) Arg->Wzi;
        unsigned char *__restrict__ Wri         = (unsigned char *__restrict__) Arg->Wri;
        unsigned char *__restrict__ Whi         = (unsigned char *__restrict__) Arg->Whi;
        unsigned char *__restrict__ Whr         = (unsigned char *__restrict__) Arg->Whr;
        int *__restrict__           Bzi         = (int *__restrict__) Arg->Bzi;
        int *__restrict__           Bri         = (int *__restrict__) Arg->Bri;
        int *__restrict__           Bhi         = (int *__restrict__) Arg->Bhi;
        int *__restrict__           Bhr         = (int *__restrict__) Arg->Bhr;

        unsigned char *__restrict__ Scale       = (unsigned char *__restrict__) Arg->Scale;
        unsigned char *__restrict__ ScaleN      = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned short *__restrict__ SigmoidLUT = Arg->SigmoidLUT;
        int Qw = Arg->FilterDataSizeBits;

        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        unsigned short *HState = State;

        unsigned short * Hout = (unsigned short *) Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        unsigned char *__restrict__ Infos = Arg->Infos;
        int TileOff = Arg->TileOffset;
        int * OutBuffZ  = (int *) Arg->OutBuffer;
        int * OutBuffR  = OutBuffZ  + Nout;
        int * OutBuffHI = OutBuffR  + Nout;
        int * OutBuffHR = OutBuffHI + Nout;
        unsigned int CoreId = gap_coreid();

        int DimIn16 = ( (DimIn / 16) + ((DimIn % 16)?1:0) ) * 16;
        int UsedKI  = DimIn;
        if (DimIn % 128) {
                UsedKI = (DimIn/128+1)*128;
        }
        int DimState16 = ( (DimState / 16) + ((DimState % 16)?1:0) ) * 16;
        int UsedKS  = DimState;
        if (DimState % 128) {
                UsedKS = (DimState/128+1)*128;
        }
        int DimInState16 = ( ((DimIn+DimState) / 16) + (((DimIn+DimState) % 16)?1:0) ) * 16;
        int UsedKIS      = (DimIn+DimState);
        if ((DimIn+DimState) % 128) {
                UsedKIS = ((DimIn+DimState)/128+1)*128;
        }
        unsigned short *InState = HState + UsedKS;
        if (CoreId != 8) {

                unsigned int ChunkCell = ChunkSize(DimState);
                unsigned int StateFirst = Min(CoreId * ChunkCell, DimState);
                unsigned int StateLast = Min(StateFirst + ChunkCell, DimState);
                if (Arg->FirstOut) {
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState16Body(HState + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(State, StateInOut, 2*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        if (DimState % 128) {
                                Zero((void *) (HState + DimState), 2*(UsedKS-DimState), CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After Padded State
                        Copy(InState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if (DimIn % 128) {
                                Zero((void *) (InState + DimIn), 2*(UsedKI-DimIn), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKS  ; i++) printf("%6d, ", HState[i]); printf("\n");
                        for (int i=0; i<UsedKI  ; i++) printf("%6d, ", InState[i])   ; printf("\n");
                }
                ChunkCell = ChunkSize(Nout);
                unsigned int OutFirst = CoreId * ChunkCell;
                unsigned int OutLast = Min(OutFirst + ChunkCell, Nout);

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = Bhi[i];
                }
                gap_waitbarrier_cc(); // Initialized
                // Init Xinbuff
                if (Arg->FirstOut) {
                        if (Arg->FirstCell && Arg->Reset) {
                                int Iter = StateLast - StateFirst;
                                // Zero h state - h state is unsigned
                                ZeroState16Body(XinBuff + StateFirst, 2*Iter);
                                gap_waitbarrier();
                        } else {
                                Copy(XinBuff, StateInOut, 2*DimState, CoreId);
                                gap_waitbarrier();
                        }
                        // Copy Input After Padded State
                        Copy(XinBuff + DimState, Xin, 2*DimIn, CoreId);
                        gap_waitbarrier();
                        if ((DimState+DimIn) % 128) {
                                Zero((void *) (XinBuff + (DimState+DimIn)), 2*(UsedKIS-(DimState+DimIn)), CoreId);
                                gap_waitbarrier();
                        }
                }
                if (CoreId == 0 && TraceIn) {
                        for (int i=0; i<UsedKIS; i++) printf("%6d, ", XinBuff[i]); printf("\n");
                }

                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = Bhr[i];
                }
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished

                unsigned int IHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_W_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHI[i] = AT_SCALE(AT_NORM(OutBuffHI[i], IHPrenorm), Scale[0], ScaleN[0]);
                        OutBuffR[i] = Bri[i];
                }
                if (Trace) dump_tensor("h_gate_inp_scaled", OutBuffHI, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                unsigned int RHPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_H];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        OutBuffHR[i] = AT_SCALE(AT_NORM(OutBuffHR[i], RHPrenorm), Scale[3], ScaleN[3]);
                        OutBuffZ[i] = Bzi[i];
                }
                if (Trace) dump_tensor("h_gate_state_scaled", OutBuffHR, Nout, CoreId);
                if (Trace) dump_tensor("bzi", OutBuffZ, Nout, CoreId);

                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                if (Trace) {
                        if (CoreId == 0) {
                                printf("r_gate_prescale: (%0x)\n", OutBuffR); for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffR[i]); printf("\n");
                                printf("r_gate:\n");                          for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(OutBuffR[i], Scale[2], ScaleN[2])); printf("\n");
                                printf("r_gate_after_act:\n");                for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(OutBuffR[i] + Bri[i], Scale[2], ScaleN[2]), 17), SigmoidLUT)); printf("\n");
                        }
                        gap_waitbarrier();
                }

                unsigned int RRPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_R];
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int RGateAfterAct = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffR[i], RRPrenorm), Scale[2], ScaleN[2]), 17
                                ), SigmoidLUT);
                        int HadamardHR = AT_NORM(OutBuffHR[i] * RGateAfterAct, 15);
                        // OutBuffHR[i] = HadamardHR;
                        OutBuffHI[i] = TanhTableInline(
                                AT_CLIP(
                                        HadamardHR + OutBuffHI[i], 17
                                ), SigmoidLUT);
                }
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished
                unsigned char ScaleOut  = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALE]);
                unsigned char ScaleOutN = *((unsigned char *) &Infos[GRU_NE16V2_STATE_OUT_SCALEN]);
                unsigned int RZPrenorm = ((unsigned char *)Infos)[GRU_NE16V2_PRENORM_R_Z];

                if (Trace) dump_tensor("h_gate_after_act", OutBuffHI, Nout, CoreId);
                if (Trace) dump_tensor("hr_hadamard", OutBuffHR, Nout, CoreId);
                if (Trace) {
                        if (CoreId == 0) {
                                printf("z_gate_prescale:\n");  for (int i=0; i<Nout; i++) printf("%6d, ", OutBuffZ[i]); printf("\n");
                                printf("z_gate:\n");           for (int i=0; i<Nout; i++) printf("%6d, ", AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[1], ScaleN[1])); printf("\n");
                                printf("z_gate_after_act:\n"); for (int i=0; i<Nout; i++) printf("%6d, ", SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[1], ScaleN[1]), 17), SigmoidLUT)); printf("\n");
                                printf("1_minus_z_times_h: (%d %d)\n", ScaleOut, ScaleOutN);
                                for (int i=0; i<Nout; i++) {
                                        int Zgate = SigmoidTableInline(AT_CLIP(AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[1], ScaleN[1]), 17), SigmoidLUT);
                                        int HGateNew  = AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15);
                                        int HGateScaled = AT_SCALE(HGateNew, ScaleOut, ScaleOutN);
                                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                                        int Result = HGateScaled + HGatePrev + (1<<15);
                                        printf("%6d, ", Result);
                                }
                                printf("\n");
                        }
                        gap_waitbarrier();
                }
                for (unsigned int i=OutFirst; i<OutLast; i++) {
                        int Zgate = SigmoidTableInline(
                                AT_CLIP(
                                        AT_SCALE(AT_NORM(OutBuffZ[i], RZPrenorm), Scale[1], ScaleN[1]), 17
                                ), SigmoidLUT);
                        int HGateScaled = AT_SCALE(AT_NORM(((1<<15) - Zgate) * OutBuffHI[i], 15), ScaleOut, ScaleOutN);
                        int HGatePrev = AT_NORM(Zgate * (((int) HState[TileOff+i]) - (1<<15)), 15);
                        int Result = AT_CLIP_POS_IMM(HGateScaled + HGatePrev + (1<<15), 16);
                        if (Hout) Hout[TileOff+i] = Result;
                        if (StateInOut) StateInOut[TileOff+i] = Result;
                }


        } else {
                int Nb_KO	= Nout/32 + (Nout%32?1:0);
                int Rem_KO	= Nout%32?Nout%32:0; // Check different wrt simulator
                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

                /* Input */
                int Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
                int Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

                int Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

                int Nb_KI_small  = DimIn16 / 16 + ((DimIn16 % 16) ? 1:0) ;
                int bytes_all_ki =  2 * Nb_KI_small;
                /* ----- */

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHI);
                SetNE16_WeightsPointer(Whi);
                SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
                SetNE16_InPointer     (InState);
                SetNE16_Strides       (16, 2*UsedKI, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ki, bytes_all_ki*Qw, bytes_all_ki*Qw*32);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                gap_waitbarrier_cc(); // Initialized
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation BuffHI vs Input

                /* State */
                int Nb_KS  = (2*UsedKS) / 512 + ((2*UsedKS) % 512 ? 1 : 0);
                int Rem_KS = (((2*UsedKS) % 512) / 16) == 0 ? 0 : ((2*UsedKS) % 512) / 16;

                int Nb_KS_big    = UsedKS / 256 + (UsedKS % 256 ? 1 : 0);
                int Rem_KS_big   = (UsedKS % 256) == 0 ? 256 : (UsedKS % 256);

                int Nb_KS_small  = DimState16 / 16 + ((DimState16 % 16) ? 1:0) ;
                int bytes_all_ks =  2 * Nb_KS_small;
                /* ----- */

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffHR);
                SetNE16_WeightsPointer(Whr);
                SetNE16_Reminders     (0, 0, Rem_KS, Rem_KO, 0, 0);
                SetNE16_InPointer     (HState);
                SetNE16_Strides       (16, 2*UsedKS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_ks, bytes_all_ks*Qw, bytes_all_ks*Qw*32);
                SetNE16_Dim           (Nb_KS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_H]));
                SetNE16_GenConfig     (Default_cfg);

                NE16_BARRIER(); // End computation OutBuffHI vs Input
                gap_waitbarrier_cc(); // OutBuffHI vs Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffHR vs HState

                /* In+State */
                int Nb_KIS  = (2*UsedKIS) / 512 + ((2*UsedKIS) % 512 ? 1 : 0);
                int Rem_KIS = (((2*UsedKIS) % 512) / 16) == 0 ? 0 : ((2*UsedKIS) % 512) / 16;

                int Nb_KIS_big    = UsedKIS / 256 + (UsedKIS % 256 ? 1 : 0);
                int Rem_KIS_big   = (UsedKIS % 256) == 0 ? 256 : (UsedKIS % 256);

                int Nb_KIS_small  = DimInState16 / 16 + ((DimInState16 % 16) ? 1:0) ;
                int bytes_all_kis =  2 * Nb_KIS_small;
                /* ----- */

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffR);
                SetNE16_WeightsPointer(Wri);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (XinBuff);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_R]));

                NE16_BARRIER(); // End computation OutBuffHR vs HState
                gap_waitbarrier_cc(); // OutBuffHR vs HState Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffR vs State/Input

                // load configuration for the layer
                SetNE16_OutPointer    (OutBuffZ);
                SetNE16_WeightsPointer(Wzi);
                SetNE16_Reminders     (0, 0, Rem_KIS, Rem_KO, 0, 0);
                SetNE16_InPointer     (XinBuff);
                SetNE16_Strides       (16, 2*UsedKIS, 0,
                                       Out_Stride0, OutBytes*DimState, OutBytes*DimState,
                                       bytes_all_kis, bytes_all_kis*Qw, bytes_all_kis*Qw*32);
                SetNE16_Dim           (Nb_KIS, Nb_KO, 1, 1);
                SetNE16_WOffset       (*((signed char *) &Infos[GRU_NE16V2_WOFFS_Z]));

                NE16_BARRIER(); // End computation OutBuffR vs State/Input
                gap_waitbarrier_cc(); // OutBuffR vs State/Input Finished
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD); // Start computation OutBuffZ vs State/Input

                NE16_BARRIER();
                gap_waitbarrier_cc(); // OutBuffZ vs State/Input Finished
                // set priority to core side
                NE16_SETPRIORITY_CORE();

        }
        gap_waitbarrier_cc();
}
