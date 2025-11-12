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

#ifndef __NE16_HELPERS_H__
#define __NE16_HELPERS_H__

#include "at_api.h"
#include "hal_ne16.h"


static inline void PrintNE16_GenConfig(unsigned int Cfg)
{
#ifdef DEBUG_NE16
        int Qw = ((Cfg >> NE16_SHIFT_WBITS_M1) & NE16_MASK_WBITS_M1) + 1;
        int Mode16 = ((Cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16);
        int StreamoutMode = ((Cfg >> NE16_SHIFT_OUTQUANT) & NE16_MASK_OUTQUANT);
        int FilterMode = ((Cfg >> NE16_SHIFT_FILTER_MODE) & NE16_MASK_FILTER_MODE);
        int LinearMode = ((Cfg >> NE16_SHIFT_LINEAR_MODE) & NE16_MASK_LINEAR_MODE);
        int StridedMode = ((Cfg >> NE16_SHIFT_STRIDED_MODE) & NE16_MASK_STRIDED_MODE);
        int NormBits = ((Cfg >> NE16_SHIFT_NORM_BITS) & NE16_MASK_NORM_BITS);
        int Streamin = ((Cfg >> NE16_SHIFT_STREAMIN) & NE16_MASK_STREAMIN);
        int WOffsetCfg = ((Cfg >> NE16_SHIFT_WEIGHT_OFFSET_CFG) & NE16_MASK_WEIGHT_OFFSET_CFG);
        int QuantRightShift = ((Cfg >> NE16_SHIFT_QUANT_RIGHT_SHIFT) & NE16_MASK_QUANT_RIGHT_SHIFT);
        int QuantBits = ((Cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS);
        int QuantNoRect = ((Cfg >> NE16_SHIFT_QUANT_NORECT) & NE16_MASK_QUANT_NORECT);
        int NormShift = ((Cfg >> NE16_SHIFT_NORM_SHIFT) & NE16_MASK_NORM_SHIFT);
        int NormBias = ((Cfg >> NE16_SHIFT_NORM_BIAS) & NE16_MASK_NORM_BIAS);
        printf("General config: %d\n\tQw: %d Mode16: %d StreamoutMode: %d FilterMode: %d LinearMode: %d\n\tStridedMode: %d NormBits: %d Streamin: %d WOffsetCfg: %d\n\tQuantRightShift: %d QuantBits: %d QuantNoRect: %d NormShift: %d\n\tNormBias %d\n", Cfg, Qw, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);
#endif
}


static inline void CalcNumIn(int cfg, int Nin, int *Rem_KI, int *Nb_KI)
{
        // int KiTileBig = Nin / 256;
        // int KiTileBigRem = KiTileBig % 256;
        // int KiTileSmall = (KiTileBigRem?KiTileBigRem/16 : 0);
        // if (KiTileSmall % 16) printf("WARNING!!! - Nin must be divisible by 16");
        // *Rem_KI = KiTileSmall;
        // *Nb_KI = KiTileBig + (KiTileSmall ? 1 : 0);
        int divisor = ((cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16 ? 512 : 256);
        *Rem_KI = ((Nin % divisor) / 16) == 0 ? 16 : (Nin % divisor) / 16;
        *Nb_KI = Nin / divisor + (Nin % divisor ? 1 : 0);
}

static inline int GetJobId()
{
        volatile int job_id;
        // printf("cfg: %x\n", cfg);
        // acquire job
        NE16_BARRIER_ACQUIRE(job_id);
        return job_id;
}

static inline void SetupNE16Job(
        int Cfg,
        void * __restrict__ pIn,
        volatile void * __restrict__ pOut,
        void * __restrict__ pWeights,
        void * __restrict__ pBias,
        int OutBytes,
        int NumIn,
        int NumOut,
        int NumTileOut,
        int RemOut,
        int NumWOut,
        int NumHOut,
        int Qw,
        void * __restrict__ pScale,
        void * __restrict__ pScaleN,
        int WOff)
{

        int Rem_KI = 0, Nb_KI = 0;
        CalcNumIn(Cfg, NumIn, &Rem_KI, &Nb_KI);
        // printf("Nin %d, Rem_KI %d, Nb_KI %d\n", DimIn, Rem_KI, Nb_KI);

        if (pBias)
        {
                Cfg |= (NE16_MASK_NORM_BIAS << NE16_SHIFT_NORM_BIAS);
        }
        else
        {
                Cfg &= ~(NE16_MASK_NORM_BIAS << NE16_SHIFT_NORM_BIAS);
        }

        // load configuration for the layer - input only
        SetNE16_InPointer(pIn);
        SetNE16_OutPointer(pOut);
        SetNE16_WeightsPointer(pWeights);
        SetNE16_BiasPointer(pBias);
        SetNE16_ScalePointer(pScale);
        SetNE16_ScaleNPointer(pScaleN);
        SetNE16_Strides(16, 0, 0,                                           // In_D0, In_D1 - unused, In_D2 - unused
                        OutBytes * 8, OutBytes * NumOut, OutBytes * NumOut, // Out_D0, Out_D1 - unused, Out_D2 - unused
                        // OutBytes * 8, 0, 0,                                   // Out_D0, Out_D1 - unused, Out_D2 - unused
                        NumIn * 2 / 16, Qw * NumIn * 2 / 16, Qw * NumIn * 2); // Weights_D0, Weights_D1, Weights_D2
        SetNE16_Reminders(0, 0, Rem_KI, RemOut, 1, 1);
        SetNE16_Dim(Nb_KI, NumTileOut, 1, 1);
        SetNE16_WOffset(WOff);
        SetNE16_ConfigPad((v4s){0, 0, 0, 0}, 0);
        SetNE16_ConfigFMask((v4s){0, 0, 0, 0});
        SetNE16_GenConfig(Cfg);
}

static inline void TriggerNE16Job(int Cfg, void *pIn, void *pOut, void *pWeights, void *pBias, int OutBytes, int NumIn, int NumOut, int NumTileOut, int RemOut, int NumWOut, int NumHOut, int Qw, void *pScale, void *pScaleN, int WOff)
{
        GetJobId();
        SetupNE16Job(Cfg, pIn, pOut, pWeights, pBias, OutBytes, NumIn, NumOut, NumTileOut, RemOut, NumWOut, NumHOut, Qw, pScale, pScaleN, WOff);
        // commit and trigger NE16 computation
        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
}

#endif
