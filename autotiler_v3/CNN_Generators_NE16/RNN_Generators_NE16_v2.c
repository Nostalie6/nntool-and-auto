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

#include <stdint.h>
#include <stdio.h>

#include "at_api.h"
#include "RNN_Generators_NE16.h"
#include "CNN_Generators_NE16.h"
#include "RNN_BasicKernels_NE16_v2.h"

#define D0      KER_ITER_D0
#define D1      KER_ITER_D1
#define D2      KER_ITER_D2
#define D3      KER_ITER_D3
#define T0      KER_ITER_TILE0
#define T1      KER_ITER_TILE1
#define T2      KER_ITER_TILE2

static int LoadedRNN_NE16v2 = 0;

void Load_RNN_NE16v2_Library()

{
        if (LoadedRNN_NE16v2) return;
        LoadedRNN_NE16v2 = 1;

        LibKernelTemplate("KerLSTM_NE16v2_T",
                  CArgs(34,
                        TCArg("void *__restrict__", "StateInOut"),
                        TCArg("void *__restrict__", "State"),
                        TCArg("int *__restrict__", "OutBuffer"),
                        TCArg("void *__restrict__", "Xin"),
                        TCArg("unsigned short int", "DimState"),
                        TCArg("unsigned short int", "DimIn"),
                        TCArg("unsigned char *__restrict__", "Wfi"),
                        TCArg("unsigned char *__restrict__", "Wfr"),
                        TCArg("int * __restrict__", "Bfi"),
                        TCArg("int * __restrict__", "Bfr"),
                        TCArg("unsigned char *__restrict__", "Wii"),
                        TCArg("unsigned char *__restrict__", "Wir"),
                        TCArg("int * __restrict__", "Bii"),
                        TCArg("int * __restrict__", "Bir"),
                        TCArg("unsigned char *__restrict__", "Wgi"),
                        TCArg("unsigned char *__restrict__", "Wgr"),
                        TCArg("int * __restrict__", "Bgi"),
                        TCArg("int * __restrict__", "Bgr"),
                        TCArg("unsigned char *__restrict__", "Woi"),
                        TCArg("unsigned char *__restrict__", "Wor"),
                        TCArg("int * __restrict__", "Boi"),
                        TCArg("int * __restrict__", "Bor"),
                        TCArg("unsigned char *__restrict__", "Scale"),
                        TCArg("unsigned char *__restrict__", "ScaleN"),
                        TCArg("void *__restrict__", "Hout"),
                        TCArg("unsigned short int", "Nout"),
                        TCArg("signed char *__restrict__", "Infos"),
                        TCArg("char", "FirstCell"),
                        TCArg("char", "FirstOut"),
                        TCArg("int", "TileOffset"),
                        TCArg("char", "FilterDataSizeBits"),
                        TCArg("unsigned int", "Default_NE16_Job_Cfg"),
                        TCArg("char", "Reset"),
			TCArg("unsigned short *__restrict__", "SigmoidLUT")
                       )
        );

        LibKernelTemplate("KerGRU_NE16v2_T",
                  CArgs(31,
                        TCArg("void *__restrict__", "StateInOut"),
                        TCArg("void *__restrict__", "State"),
                        TCArg("void *__restrict__", "XinBuff"),
                        TCArg("int *__restrict__", "OutBuffer"),
                        TCArg("void *__restrict__", "Xin"),
                        TCArg("unsigned short int", "DimState"),
                        TCArg("unsigned short int", "DimIn"),
                        TCArg("unsigned char *__restrict__", "Wzi"),
                        TCArg("unsigned char *__restrict__", "Wzr"),
                        TCArg("int * __restrict__", "Bzi"),
                        TCArg("int * __restrict__", "Bzr"),
                        TCArg("unsigned char *__restrict__", "Wri"),
                        TCArg("unsigned char *__restrict__", "Wrr"),
                        TCArg("int * __restrict__", "Bri"),
                        TCArg("int * __restrict__", "Brr"),
                        TCArg("unsigned char *__restrict__", "Whi"),
                        TCArg("unsigned char *__restrict__", "Whr"),
                        TCArg("int * __restrict__", "Bhi"),
                        TCArg("int * __restrict__", "Bhr"),
                        TCArg("unsigned char *__restrict__", "Scale"),
                        TCArg("unsigned char *__restrict__", "ScaleN"),
                        TCArg("void *__restrict__", "Hout"),
                        TCArg("unsigned short int", "Nout"),
                        TCArg("signed char *__restrict__", "Infos"),
                        TCArg("char", "FirstCell"),
                        TCArg("char", "FirstOut"),
                        TCArg("int", "TileOffset"),
                        TCArg("char", "FilterDataSizeBits"),
                        TCArg("unsigned int", "Default_NE16_Job_Cfg"),
                        TCArg("char", "Reset"),
			TCArg("unsigned short *__restrict__", "SigmoidLUT")
                       )
        );

        LibKernel("LSTM_ParKerB32_8a_NE16v2",                   CALL_PARALLEL_CC, 0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-1,0,0,0,-1), 0,0,0,0,1,1));
        LibKernel("LSTM_ParKerB32_16a_NE16v2",                  CALL_PARALLEL_CC, 0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-2,0,0,0,-2), 0,0,0,0,1,1));
        LibKernel("LSTM_ParKerB32_8a_SameInStateScale_NE16v2",  CALL_PARALLEL_CC, 0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-1,0,0,0,-1), 0,0,0,0,1,1));
        LibKernel("LSTM_ParKerB32_16a_SameInStateScale_NE16v2", CALL_PARALLEL_CC, 0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-2,0,0,0,-2), 0,0,0,0,1,1));

        LibKernel("LSTM_ParKerB32PL_8a_NE16v2",                  CALL_PARALLEL_CC,0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-1,0,0,0,-1), 0,0,0,0,2,2));
        LibKernel("LSTM_ParKerB32PL_16a_NE16v2",                 CALL_PARALLEL_CC,0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-2,0,0,0,-2), 0,0,0,0,2,2));
        LibKernel("LSTM_ParKerB32PL_8a_SameInStateScale_NE16v2", CALL_PARALLEL_CC,0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-1,0,0,0,-1), 0,0,0,0,2,2));
        LibKernel("LSTM_ParKerB32PL_16a_SameInStateScale_NE16v2",CALL_PARALLEL_CC,0, "KerLSTM_NE16v2_T", CNN_Match(CNN_OperList(1, KOP_LSTM), CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-2,0,0,0,-2), 0,0,0,0,2,2));

        LibKernel("GRU_ParKerB32_8a_NE16v2",                    CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-1,0,0,0,-1), 0,0,0,0,1,1));
        LibKernel("GRU_ParKerB32_16a_NE16v2",                   CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-2,0,0,0,-2), 0,0,0,0,1,1));
        LibKernel("GRU_ParKerB32_8a_SameInStateScale_NE16v2",   CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-1,0,0,0,-1), 0,0,0,0,1,1));
        LibKernel("GRU_ParKerB32_16a_SameInStateScale_NE16v2",  CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-2,0,0,0,-2), 0,0,0,0,1,1));

        LibKernel("GRU_ParKerB32PL_8a_NE16v2",                  CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-1,0,0,0,-1), 0,0,0,0,2,2));
        LibKernel("GRU_ParKerB32PL_16a_NE16v2",                 CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_HWC_KER,               CNN_Type(-2,0,0,0,-2), 0,0,0,0,2,2));
        LibKernel("GRU_ParKerB32PL_8a_SameInStateScale_NE16v2", CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-1,0,0,0,-1), 0,0,0,0,2,2));
        LibKernel("GRU_ParKerB32PL_16a_SameInStateScale_NE16v2",CALL_PARALLEL_CC, 0, "KerGRU_NE16v2_T",  CNN_Match(CNN_OperList(1, KOP_GRU),  CNN_OperList(1, KOP_SIGMOID), CALL_PARALLEL|CALL_HWC_KER, CNN_Type(-2,0,0,0,-2), 0,0,0,0,2,2));

}

/* =======================================================================
================ ██      ███████ ████████ ███    ███ =====================
================ ██      ██         ██    ████  ████ =====================
================ ██      ███████    ██    ██ ████ ██ =====================
================ ██           ██    ██    ██  ██  ██ =====================
================ ███████ ███████    ██    ██      ██ =====================
==========================================================================
*/

static int LSTM_Stack_Seq_NE16_v2_Internal(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *LSTMKerName,

	int BiasDataSize,
	int FeatDataSize,
        int FilterDataSizeBits,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic,
        int PerChannelQuant
	)

{
	/*      Sequences
		In:     DimIn!=0, ExposeSequence==0
		InOut:  DimIn!=0, ExposeSequence!=0
		None:   DimIn==0, ExposeSequence==0
		Out:    DimIn==0, ExposeSequence!=0
	*/
	int RD0 = Revert?SPACE_PROP(D0, SPACE_PROP_REVERT):D0;
	int ParFeat = 2;
	int PerCell = 0;
        int Fs = Abs(FeatDataSize);
        int Mode16 = (Fs == 2);

	int TileCons=1;
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

	unsigned int Si_Attr = O_IN|((!FirstSeq||AlwaysReset)?O_NO_LOAD:0);
	unsigned int So_Attr = O_OUT|((!LastSeq||AlwaysReset)?O_NO_STORE:0);
        KernelIteratorT SDim = (PerChannelQuant ? D1 : T0);

	if (Dynamic && (Si_Attr==O_IN)) Si_Attr |= O_ALWAYS_LOAD;
	int SameInStateScales = 1;
	if (Ctrl) {
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
		if (Ctrl->RNNSameInStateScales != -1) SameInStateScales = Ctrl->RNNSameInStateScales;
	}
	if (ParFeat==2)
                TileCons = 32;
        else if (ParFeat == 1)
                TileCons = 8;
        else
                TileCons = 1;

        unsigned long int Wa = 0;
        int Ws = FilterDataSizeBits;
        if (((FilterDataSizeBits%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        Wa |= O_NE16_LIN;
        if (Mode16) Wa |= O_NE16_MODE16;

        int StreamoutMode   = 0;
        int Streamin        = Mode16; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        int FilterMode      = 3;
        int LinearMode      = 1;
        int StridedMode     = 0;
        int NormBits        = 0;
        int WOffsetCfg      = 1;
        int QuantRightShift = 0;
        // int QuantBits       = Mode16?2:0; // 00: 8bit, 01: 16bit, 10: 32bit
        int QuantBits       = 2; // 00: 8bit, 01: 16bit, 10: 32bit
        int QuantNoRect     = 1;
        // int NormBias        = !Mode16;
        int NormBias        = 0;
        int NormShift       = 0;
        unsigned int DEFAULT_NE16_JOB_CFG = NE16_DefaultConfig(FilterDataSizeBits, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, \
                                                               WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);

        int DimW = PAD(SameInStateScales?(DimIn+DimState):DimIn, 16);
        int DimState16 = PAD(DimState, 16);
	int DimOut = PerCell?NCells:1;
        int PaddedFeat = PAD(DimIn, 128); 
        v4s PadInF = {0, PaddedFeat-DimIn, 0, 0};
        int PadTo = Mode16?128:16;
        int DimStateBuffer = 2*DimState + Fs * (PAD(DimState, PadTo) + PAD(DimIn, PadTo));
        if (SameInStateScales) {
                DimStateBuffer = 2*DimState + Fs * PAD((DimState+DimIn), PadTo);
        }

	LayerOp = NCells*((DimState + (UseIn?DimIn:0))*DimState*4 + DimState*4 + DimState*4);
	LayerBandwidth = NCells*((DimState + DimIn) + 4*(DimState + DimIn)*DimState*1 + 4*(DimState)*BiasDataSize + DimState);
	LayerBandwidth += LSTM_NE16V2_CELL_INFOS + 256*2;
        LayerBandwidth += 1*((ExposeSequence?DimState:0) + ((!FirstSeq||AlwaysReset)?0:DimState) + ((!LastSeq||AlwaysReset)?0:DimState));

	Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(3, Dynamic?IterFixedSpaceDynBound(D0, NCells, "NCells"):IterFixedSpace(D0, NCells), IterParSpace(D1, DimState, TileCons), IterTiledSpace(T0)),
		TILE_HOR,
		CArgs(28,
		      (Dynamic)?                  TCArg(CNN_ArgDataType   (4,0,0),            "NCells"):AT_NO_C_ARG,
		      (!(FirstSeq&&AlwaysReset))? TCArg(CNN_ArgDataType   (2,1,1),            "SCin"):AT_NO_C_ARG,
		      (!(FirstSeq&&AlwaysReset))? TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "SHin"):AT_NO_C_ARG,
		      (!(LastSeq&&AlwaysReset))?  TCArg(CNN_ArgDataType   (2,1,1),            "SCout"):AT_NO_C_ARG,
		      (!(LastSeq&&AlwaysReset))?  TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "SHout"):AT_NO_C_ARG,
		      (UseIn)?  		  TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Xin"):AT_NO_C_ARG,

		      				  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wfi"),
		      (!SameInStateScales)?       TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wfr"):AT_NO_C_ARG,
		      				  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bfi"),
		      (!SameInStateScales && Mode16)?
                                                  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bfr"):AT_NO_C_ARG,

		      				  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wii"),
		      (!SameInStateScales)?       TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wir"):AT_NO_C_ARG,
		      				  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bii"),
		      (!SameInStateScales && Mode16)?
                                                  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bir"):AT_NO_C_ARG,

		      				  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wgi"),
		      (!SameInStateScales)?       TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wgr"):AT_NO_C_ARG,
		      				  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bgi"),
		      (!SameInStateScales && Mode16)?
                                                  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bgr"):AT_NO_C_ARG,

		      				  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Woi"),
		      (!SameInStateScales)?       TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wor"):AT_NO_C_ARG,
		      				  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Boi"),
		      (!SameInStateScales && Mode16)?
                                                  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bor"):AT_NO_C_ARG,

		      (ExposeSequence)?		  TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Hout"):AT_NO_C_ARG,
		                                  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Scale"),
		                                  TCArg(CNN_ArgDataType   (1,1,1),            "ScaleN"),
		      				  TCArg(CNN_ArgDataType   (1,1,1),            "Infos"),
		      (AlwaysReset==0)?		  TCArg(CNN_ArgDataType   (1,0,0),            "Reset"):AT_NO_C_ARG,
		                                  TCArg(CNN_ArgDataTypeUns(2,1,1),            "SigmoidLUT")
		),
		Calls(4,
                        Call("NE16_Enable", LOC_PROLOG, Bindings(0)),
                        Call("NE16_SoftReset", LOC_PROLOG, Bindings(0)),
			Call(LSTMKerName, LOC_LOOP,
				Bindings(34,
					(!(FirstSeq&&AlwaysReset))?K_Arg("SCin",  KER_ARG_TILE):((!(LastSeq&&AlwaysReset))?K_Arg("SCout",  KER_ARG_TILE):Imm(0)),
					K_Arg("State",  KER_ARG_TILE),
                                        K_Arg("OutBuffer", KER_ARG_TILE),
					UseIn?K_Arg("Xin",  KER_ARG_TILE):Imm(0),
					Imm(DimState), Imm(DimIn),
					K_Arg("Wfi",  KER_ARG_TILE), (!SameInStateScales)?          K_Arg("Wfr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING, 
                                        K_Arg("Bfi",  KER_ARG_TILE), (!SameInStateScales && Mode16)?K_Arg("Bfr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("Wii",  KER_ARG_TILE), (!SameInStateScales)?          K_Arg("Wir",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING, 
                                        K_Arg("Bii",  KER_ARG_TILE), (!SameInStateScales && Mode16)?K_Arg("Bir",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("Wgi",  KER_ARG_TILE), (!SameInStateScales)?          K_Arg("Wgr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING, 
                                        K_Arg("Bgi",  KER_ARG_TILE), (!SameInStateScales && Mode16)?K_Arg("Bgr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("Woi",  KER_ARG_TILE), (!SameInStateScales)?          K_Arg("Wor",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING, 
                                        K_Arg("Boi",  KER_ARG_TILE), (!SameInStateScales && Mode16)?K_Arg("Bor",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
                                        K_Arg("Scale",  KER_ARG_TILE),
                                        K_Arg("ScaleN", KER_ARG_TILE),
					(ExposeSequence)?K_Arg("Hout", KER_ARG_TILE):Imm(0),
					//K_Arg("Boi", KER_ARG_TILE_H),
                                        K_ArgPar("Boi", KER_ARG_PARTILE_SIZE, D1),
					K_Arg("Infos", KER_ARG_TILE),
					K_ArgPred("Wfi", KER_ARG_TILEFIRST, D0),
					K_ArgPred("Wfi", KER_ARG_TILEFIRST, D1),
					BindKExpr("KArg(Boi, TileBase, D1)"),
                                        Imm(FilterDataSizeBits),
                                        Imm(DEFAULT_NE16_JOB_CFG),
					AlwaysReset?(FirstSeq?Imm(1):Imm(0)):C_Arg("Reset"),
					K_Arg("SigmoidLUT", KER_ARG_TILE)
					)
			),
                        Call("NE16_Disable", LOC_EPILOG, Bindings(0))
		),
		KerArgs(28,
			KerArg("State",   KerArgSpace(1,T0),    O_BUFF|O_NTILED,              		   DimStateBuffer,   1,         1,           0, 0, 0, ""),

			(!(FirstSeq&&AlwaysReset))?
			KerArg("SCin",    KerArgSpace(1,T0),    Si_Attr|O_BUFF|O_NTILED,   		   DimState,         1,        2,            0, 0, 0, "SCin"):AT_NO_KER_ARG,
			(!(FirstSeq&&AlwaysReset))?
			KerArg("SHin",    KerArgSpace(1,T0),    Si_Attr|O_BUFF|O_NTILED|O_STACK_PRED,      DimState,         1,        Fs,           0, 0, 0, "SHin"):AT_NO_KER_ARG,

			(!(LastSeq&&AlwaysReset))?
			((!(FirstSeq&&AlwaysReset))?
		 KerArgAliased("SCout",   KerArgSpace(1,T0), 1, So_Attr|O_BUFF|O_NTILED,	   	   DimState,         1,        2,            0, 0, 0, "SCout"):
			KerArg("SCout",   KerArgSpace(1,T0),    So_Attr|O_BUFF|O_NTILED,	   	   DimState,         1,        2,            0, 0, 0, "SCout")):AT_NO_KER_ARG,

			(!(LastSeq&&AlwaysReset))?
			((!(FirstSeq&&AlwaysReset))?
		 KerArgAliased("SHout",   KerArgSpace(1,T0), 2, So_Attr|O_BUFF|O_NTILED,	   	   DimState,         1,        Fs,           0, 0, 0, "SHout"):
			KerArg("SHout",   KerArgSpace(1,T0),    So_Attr|O_BUFF|O_NTILED,	   	   DimState,         1,        Fs,           0, 0, 0, "SHout")):AT_NO_KER_ARG,

                        KerArg("OutBuffer",KerArgSpace(1,D1),   O_BUFF|O_ONETILE,        	   	          1,         4,        4,            0, 0, 0, ""),
			(UseIn)?(
                        // ((Fs == 2) && (!SameInStateScales))?
			// KerArgP("Xin",    KerArgSpace(1,RD0),   O_IN|O_DB,                  PaddedFeat, 1, DimIn, 1, PadInF, PadInF,   Fs,           0, 0, 0, "Xin"):
			KerArg ("Xin",    KerArgSpace(1,RD0),   O_IN|O_DB,                    		   DimIn,            1,        Fs,           0, 0, 0, "Xin")
                        ):AT_NO_KER_ARG,
			KerArg ("Wfi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,   		   DimW,             1,        Ws,           0, 0, 0, "Wfi"),
                        (!SameInStateScales)?
                        KerArg ("Wfr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,   		   DimState16,       1,        Ws,           0, 0, 0, "Wfr"):AT_NO_KER_ARG,
			KerArg ("Wii",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,                  	   DimW,             1,        Ws,           0, 0, 0, "Wii"),
                        (!SameInStateScales)?
                        KerArg ("Wir",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,          	           DimState16,       1,        Ws,           0, 0, 0, "Wir"):AT_NO_KER_ARG,
			KerArg ("Wgi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,           	   DimW,             1,        Ws,           0, 0, 0, "Wgi"),
                        (!SameInStateScales)?
                        KerArg ("Wgr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,           	   DimState16,       1,        Ws,           0, 0, 0, "Wgr"):AT_NO_KER_ARG,
			KerArg ("Woi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,   		   DimW,             1,        Ws,           0, 0, 0, "Woi"),
                        (!SameInStateScales)?
                        KerArg ("Wor",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,   		   DimState16,       1,        Ws,           0, 0, 0, "Wor"):AT_NO_KER_ARG,

			KerArg ("Bfi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bfi"),
                        (!SameInStateScales && Mode16)?
			KerArg ("Bfr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bfr"):AT_NO_KER_ARG,
			KerArg ("Bii",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bii"),
                        (!SameInStateScales && Mode16)?
			KerArg ("Bir",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bir"):AT_NO_KER_ARG,
			KerArg ("Bgi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bgi"),
                        (!SameInStateScales && Mode16)?
			KerArg ("Bgr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bgr"):AT_NO_KER_ARG,
			KerArg ("Boi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Boi"),
                        (!SameInStateScales && Mode16)?
			KerArg ("Bor",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bor"):AT_NO_KER_ARG,

			KerArg ("Scale",  KerArgSpace(1,SDim),  O_IN|O_DB|O_CONST,            		   1, (SameInStateScales?4:8), 1,            0, 0, 0, "Scale"),
			KerArg ("ScaleN", KerArgSpace(1,SDim),  O_IN|O_DB|O_CONST,            		   1, (SameInStateScales?4:8), 1,            0, 0, 0, "ScaleN"),
			(ExposeSequence)?
			KerArg ("Hout",   KerArgSpace(2,RD0,T0),O_OUT|O_DB,                   		   1,                DimState, Fs,           0, 0, 0, "Hout"):AT_NO_KER_ARG,
			KerArg ("Infos",  KerArgSpace(1,T0),    O_IN|O_BUFF|O_NTILED|O_CONST|O_NOREORG,    LSTM_NE16V2_CELL_INFOS,  1, 1,            0, 0, 0, "Infos"),
			KerArg ("SigmoidLUT", KerArgSpace(1,T0),O_IN|O_BUFF|O_NTILED|O_CONST,              256,              1,        2,            0, 0, 0, "SigmoidLUT")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		if (!(FirstSeq&&AlwaysReset))	AddKernelArgDim(Name, "SCin",  2, DimState, 2);
		if (!(FirstSeq&&AlwaysReset))	AddKernelArgDim(Name, "SHin",  2, DimState, Fs);
		if (!(LastSeq&&AlwaysReset))	AddKernelArgDim(Name, "SCout", 2, DimState, Fs);
		if (!(LastSeq&&AlwaysReset))	AddKernelArgDim(Name, "SHout", 2, DimState, Fs);
		if (UseIn)			AddKernelArgDim(Name, "Xin",   3, NCells, DimIn, Fs);
						AddKernelArgDim(Name, "Wfi",   4, DimOut, DimState, DimW, 1);
                if (!SameInStateScales)         AddKernelArgDim(Name, "Wfr",   4, DimOut, DimState, DimState16, 1);
						AddKernelArgDim(Name, "Bfi",   3, DimOut, DimState, BiasDataSize);
                if (!SameInStateScales && Mode16)
                                                AddKernelArgDim(Name, "Bfr",   3, DimOut, DimState, BiasDataSize);
						AddKernelArgDim(Name, "Wii",   4, DimOut, DimState, DimW, 1);
                if (!SameInStateScales)         AddKernelArgDim(Name, "Wir",   4, DimOut, DimState, DimState16, 1);
						AddKernelArgDim(Name, "Bii",   3, DimOut, DimState, BiasDataSize);
                if (!SameInStateScales && Mode16)
                                                AddKernelArgDim(Name, "Bir",   3, DimOut, DimState, BiasDataSize);
						AddKernelArgDim(Name, "Wgi",   4, DimOut, DimState, DimW, 1);
                if (!SameInStateScales)         AddKernelArgDim(Name, "Wgr",   4, DimOut, DimState, DimState16, 1);
						AddKernelArgDim(Name, "Bgi",   3, DimOut, DimState, BiasDataSize);
                if (!SameInStateScales && Mode16)
                                                AddKernelArgDim(Name, "Bgr",   3, DimOut, DimState, BiasDataSize);
						AddKernelArgDim(Name, "Woi",   4, DimOut, DimState, DimW, 1);
                if (!SameInStateScales)         AddKernelArgDim(Name, "Wor",   4, DimOut, DimState, DimState16, 1);
						AddKernelArgDim(Name, "Boi",   3, DimOut, DimState, BiasDataSize);
                if (!SameInStateScales && Mode16)
                                                AddKernelArgDim(Name, "Bor",   3, DimOut, DimState, BiasDataSize);
						AddKernelArgDim(Name, "Scale", 3, 8, PerChannelQuant ? DimState : 1, 1);
						AddKernelArgDim(Name, "ScaleN",3, 8, PerChannelQuant ? DimState : 1, 1);
		if (ExposeSequence)		AddKernelArgDim(Name, "Hout",  3, NCells, DimState, Fs);
						AddKernelArgDim(Name, "Infos", 3, DimOut, LSTM_NE16V2_CELL_INFOS, 1);
		                		AddKernelArgDim(Name, "SigmoidLUT", 2, 256, 2);
	}

	return (Kernel!=0);
}

static int LSTM_Stack_Seq_NE16_v2(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *LSTMKerName,

	int BiasDataSize,
	int FeatDataSize,
        int FilterDataSizeBits,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic,
        int PerChannelQuant
	)
{
	int Ker = 0;

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	Ker = LSTM_Stack_Seq_NE16_v2_Internal(Name, Ctrl, LSTMKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic, PerChannelQuant);
	if (Ker) return 1;
	GenTilingDebug("\n\n=============================== Solution not found for %s: Trying PARALLELFEATURES=1 (TileCons=8) ===============================\n\n", Name);
	/* If solution not found try with ParallelFeature = 0 */
	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;

    	CNN_SetGenCtrl(&InternalCtrl, "PARALLELFEATURES", AT_OPT_VAL(1));
    	Ker = LSTM_Stack_Seq_NE16_v2_Internal(Name, &InternalCtrl, LSTMKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic, PerChannelQuant);

	if (Ker) return 1;
	GenTilingDebug("\n\n=============================== Solution not found for %s: Trying PARALLELFEATURES=0 (TileCons=1) ===============================\n\n", Name);
	/* If solution not found try with ParallelFeature = 0 */
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
    	CNN_SetGenCtrl(&InternalCtrl, "PARALLELFEATURES", AT_OPT_VAL(0));
    	Ker = LSTM_Stack_Seq_NE16_v2_Internal(Name, &InternalCtrl, LSTMKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic, PerChannelQuant);
    	return Ker;
}


int LSTM_Stack_NE16_v2(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int BiasDataSize,
	int FeatDataSize,

        int FilterDataSizeBits,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert,
        int PerChannelQuant

	)

{
	int Log = 1;
        int Fs = Abs(FeatDataSize);
        int Mode16 = (Fs == 2);

        unsigned long int Wa = 0;
        int Ws = FilterDataSizeBits;
        if (((FilterDataSizeBits%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        Wa |= O_NE16_LIN;
        if (Mode16) Wa |= O_NE16_MODE16;

	if (K0<1) GenTilingError("LSTM_Stack_SQ8, %s, K0, At least one input is expected\n", Name, K0);
	if (K1<1) GenTilingError("LSTM_Stack_SQ8, %s, K1, At least one output is expected\n", Name, K1);
	if (K0>NCells) GenTilingError("LSTM_Stack_SQ8, %s, K0, Number of input should be in [1,NCells]\n", Name, K0);
	if (K1>NCells) GenTilingError("LSTM_Stack_SQ8, %s, K1, Number of ouput should be in [1,NCells]\n", Name, K1);

	int PerCell = 0;

	int SameInStateScales = 1;
	int Dynamic = 0;
	if (Ctrl) {
		if (Ctrl->RNNSameInStateScales != -1) SameInStateScales = Ctrl->RNNSameInStateScales;
		if (Ctrl->DynamicIter) Dynamic = 1;
	}
        int DimW = PAD(SameInStateScales?(DimIn+DimState):DimIn, 16);
        int DimState16 = PAD(DimState, 16);

        /* Use the sride argument of CNN_Type to match PerLayer / PerChannel kernels */
        int Stride = PerChannelQuant ? 1 : 2;
	char *LSTMKerName = CNN_FindMatchingKernel(
                KOP_LSTM, KOP_SIGMOID, (SameInStateScales?CALL_PARALLEL:0) | CALL_HWC_KER,
                FeatDataSize, 0, 0, 0, FeatDataSize, 0,0,0,0,Stride,Stride,    0,0,0,0,0,0,0);
        if (!LSTMKerName) GenTilingError("RNN_Stack_NE16 Kernel: %s, Can't find a matching basic kernel", Name);

	char *G1_Name=0, *G2_Name=0, *G3_Name=0;
	int N1, N2, N3, N2_IO, Seq = RNN_Sequence_NE16(NCells, K0, K1, &N1, &N2, &N3, &N2_IO);
	int DimOut = PerCell?NCells:1;

	if (Log) {
		GenTilingDebug("\tLSTM, %d Cells%s, DimState: %d, DimIn: %d, Input Cells: %d, Output Cells: %d\n",
			NCells, Dynamic?" Dynamic":"", DimState, DimIn, K0, K1);
		GenTilingDebug("\tBasic Kernel: %s (PerChannelQuant: %d)\n", LSTMKerName, PerChannelQuant);
		GenTilingDebug("\tIn Seq: %d, %s Seq: %d, Out Seq: %d\n", N1, N2_IO?"In/Out":"void", N2, N3);
	}
	int Ok = 1;
	if (Dynamic && !((NCells==K0 && NCells==K1) || (NCells==K0 && K1==1))) GenTilingError("LSTM with dynamic cell count is valid only for NC=K0=K1 (all in and out) or NC=K0,K1=1 (all in, single out)");
	OpenKernelGroup(Name);
	if (Dynamic) UserSymbols(3, US_Int("Revert", Revert), US_Int("DimIn", DimIn), US_Type("pFeatType", CNN_ArgDataType(FeatDataSize,1,1)));

	if (N1>0) Ok = Ok && LSTM_Stack_Seq_NE16_v2(G1_Name = AppendNames(Name, "G1"), Ctrl, LSTMKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, N1, DimState, DimIn, 1,     0,
						    1, 0, Revert, Dynamic, PerChannelQuant);
	if (N2>0) Ok = Ok && LSTM_Stack_Seq_NE16_v2(G2_Name = AppendNames(Name, "G2"), Ctrl, LSTMKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, N2, DimState, DimIn, N2_IO, N2_IO,
						    (N1==0), (N3==0), Revert, Dynamic && (N1==0), PerChannelQuant);
	if (N3>0) Ok = Ok && LSTM_Stack_Seq_NE16_v2(G3_Name = AppendNames(Name, "G3"), Ctrl, LSTMKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, N3, DimState, DimIn, 0,     1,
						    0, 1, Revert, 0, PerChannelQuant);
	CloseKernelGroupNoMerge();
	if (Ok==0) return 0;

	CKernel_Arg_T **GroupCArgs;
	CKernelCall_T **GroupCCalls;
	Object_T **GroupKerArgs;

	int GroupCArgsCount = 12 + (SameInStateScales?0:8) + (Dynamic!=0) + 3*(AlwaysReset==0) + 2*(N1!=0) + 2*(N2!=0 && N3!=0) + 2*(PerChannelQuant!=0);
	// printf("GroupCArgsCount: %d\n", GroupCArgsCount);
	GroupCArgs = AllocateCArgs(GroupCArgsCount);
	int A= 0;
	if (Dynamic)			GroupCArgs[A++] = TCArg(CNN_ArgDataType   (4,0,0),            "NCells");
	if (!AlwaysReset)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (2,1,1),            "Cinout");
	if (!AlwaysReset)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Hinout");
	if (N1!=0)			GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "G1O0");
	if (N1!=0)			GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "G1O1");
	if (N2!=0 && N3!=0)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "G2O0");
	if (N2!=0 && N3!=0)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "G2O1");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Xin");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wfi");
        if (!SameInStateScales)         GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wfr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bfi");
        if (!SameInStateScales&&Mode16) GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bfr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wii");
        if (!SameInStateScales)         GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wir");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bii");
        if (!SameInStateScales&&Mode16) GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bir");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wgi");
        if (!SameInStateScales)         GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wgr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bgi");
        if (!SameInStateScales&&Mode16) GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bgr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Woi");
        if (!SameInStateScales)         GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wor");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Boi");
        if (!SameInStateScales&&Mode16) GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bor");
	                        	GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,0,0),            "Scale");
	                        	GroupCArgs[A++] = TCArg(CNN_ArgDataType   (1,0,0),            "ScaleN");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Hout");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (1,1,1),            "Infos");
	if (AlwaysReset==0)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (1,0,0),            "Reset");
                                        GroupCArgs[A++]	= TCArg(CNN_ArgDataTypeUns(2,1,1),            "SigmoidLUT");

	GroupCCalls = AllocateCalls((N1!=0)+(N2!=0)+(N3!=0));
	A=0;
	if (Dynamic) {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(27,
							BindKGExpr("CArg(NCells)-1"),
							(!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING,
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							C_Arg("G1O0"), C_Arg("G1O1"),
							BindKGExpr("((pFeatType)CArg(Xin))+(Revert?(DimIn*(CArg(NCells)-1)):0)"),
							C_Arg("Wfi"), (!SameInStateScales)?          C_Arg("Wfr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bfi"), (!SameInStateScales && Mode16)?C_Arg("Bfr"):AT_NO_ARG_BINDING,
							C_Arg("Wii"), (!SameInStateScales)?          C_Arg("Wir"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bii"), (!SameInStateScales && Mode16)?C_Arg("Bir"):AT_NO_ARG_BINDING,
							C_Arg("Wgi"), (!SameInStateScales)?          C_Arg("Wgr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bgi"), (!SameInStateScales && Mode16)?C_Arg("Bgr"):AT_NO_ARG_BINDING,
							C_Arg("Woi"), (!SameInStateScales)?          C_Arg("Wor"):AT_NO_ARG_BINDING,
                                                        C_Arg("Boi"), (!SameInStateScales && Mode16)?C_Arg("Bor"):AT_NO_ARG_BINDING,
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							C_Arg("Infos"),
							(!AlwaysReset)?C_Arg("Reset"):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(28,
							(N1==0)?BindKGExpr("CArg(NCells)"):AT_NO_ARG_BINDING,
							(N1)?C_Arg("G1O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							(N1)?C_Arg("G1O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							BindKGExpr("((pFeatType)CArg(Xin))+(Revert?0:(DimIn*(CArg(NCells)-1)))"),
							KG_ArgOper("Wfi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wfr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bfi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bfr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wii",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wir",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bii",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bir",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wgi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wgr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bgi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bgr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Woi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wor",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Boi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bor",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							C_Arg("Hout"),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*N1*LSTM_NE16V2_CELL_INFOS),
							(!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
	} else {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(26,
							(!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING,
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							C_Arg("G1O0"), C_Arg("G1O1"),
							Revert?KG_ArgOper("Xin",   '+', (N2_IO?N2:0)*DimIn):C_Arg("Xin"),
							C_Arg("Wfi"), (!SameInStateScales)?          C_Arg("Wfr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bfi"), (!SameInStateScales && Mode16)?C_Arg("Bfr"):AT_NO_ARG_BINDING,
							C_Arg("Wii"), (!SameInStateScales)?          C_Arg("Wir"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bii"), (!SameInStateScales && Mode16)?C_Arg("Bir"):AT_NO_ARG_BINDING,
							C_Arg("Wgi"), (!SameInStateScales)?          C_Arg("Wgr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bgi"), (!SameInStateScales && Mode16)?C_Arg("Bgr"):AT_NO_ARG_BINDING,
							C_Arg("Woi"), (!SameInStateScales)?          C_Arg("Wor"):AT_NO_ARG_BINDING,
                                                        C_Arg("Boi"), (!SameInStateScales && Mode16)?C_Arg("Bor"):AT_NO_ARG_BINDING,
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							C_Arg("Infos"),
							(!AlwaysReset)?C_Arg("Reset"):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(27,
							(N1)?C_Arg("G1O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							(N1)?C_Arg("G1O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							Revert?C_Arg("Xin"):KG_ArgOper("Xin",   '+', N1*DimIn),
							KG_ArgOper("Wfi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wfr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bfi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bfr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wii",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wir",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bii",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bir",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wgi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wgr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bgi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bgr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Woi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wor",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Boi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bor",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							C_Arg("Hout"),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*N1*LSTM_NE16V2_CELL_INFOS),
							(!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N2>0&&!N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(25,
							C_Arg("G1O0"), C_Arg("G1O1"),
							C_Arg("G2O0"), C_Arg("G2O1"),
							KG_ArgOper("Wfi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wfr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bfi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bfr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wii",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wir",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bii",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bir",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wgi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wgr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bgi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bgr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Woi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wor",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Boi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bor",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*N1*LSTM_NE16V2_CELL_INFOS),
							(AlwaysReset==0)?Imm(0):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N3>0)
			GroupCCalls[A++] = UserKernelCall(G3_Name, LOC_GROUP,
						Bindings(26,
							(N2)?C_Arg("G2O0"):C_Arg("G1O0"),
							(N2)?C_Arg("G2O1"):C_Arg("G1O1"),
						       	(!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING,
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							KG_ArgOper("Wfi",   '+', PerCell*(N1+N2)*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wfr",   '+', PerCell*(N1+N2)*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bfi",   '+', PerCell*(N1+N2)*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bfr",   '+', PerCell*(N1+N2)*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wii",   '+', PerCell*(N1+N2)*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wir",   '+', PerCell*(N1+N2)*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bii",   '+', PerCell*(N1+N2)*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bir",   '+', PerCell*(N1+N2)*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wgi",   '+', PerCell*(N1+N2)*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wgr",   '+', PerCell*(N1+N2)*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bgi",   '+', PerCell*(N1+N2)*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bgr",   '+', PerCell*(N1+N2)*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Woi",   '+', PerCell*(N1+N2)*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wor",   '+', PerCell*(N1+N2)*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Boi",   '+', PerCell*(N1+N2)*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bor",   '+', PerCell*(N1+N2)*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Hout",  '+', N2_IO?N2*DimState:0),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*(N1+N2)*LSTM_NE16V2_CELL_INFOS),
							(!AlwaysReset)?Imm(0):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
	}

	int GroupKerArgsCount = 12 + (SameInStateScales?0:8) + (Dynamic!=0) + 3*(AlwaysReset==0) + 2*(N1!=0) + 2*(N2!=0 && N3!=0) + 2;
        int DimScale = PerChannelQuant ? DimState : 1;
	// printf("GroupKerArgsCount: %d\n", GroupKerArgsCount);
	GroupKerArgs = AllocateKerArgs(GroupKerArgsCount);
	A = 0;
	if (Dynamic)            GroupKerArgs[A++] = KerGroupArg("NCells", O_IN,              1,                                  4,            "NCells");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Cinout", O_IN|O_OUT,        DimState,                           2,            "Cinout");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Hinout", O_IN|O_OUT,        DimState,                           Fs,           "Hinout");
	if (N1!=0)		GroupKerArgs[A++] = KerGroupArg("G1O0",   O_IN|O_OUT|O_BUFF, DimState,                           Fs,           "G1O0");
	if (N1!=0)		GroupKerArgs[A++] = KerGroupArg("G1O1",   O_IN|O_OUT|O_BUFF, DimState,                           Fs,           "G1O1");
	if (N2!=0 && N3!=0)	GroupKerArgs[A++] = KerGroupArg("G2O0",   O_IN|O_OUT|O_BUFF, DimState,                           Fs,           "G2O0");
	if (N2!=0 && N3!=0)	GroupKerArgs[A++] = KerGroupArg("G2O1",   O_IN|O_OUT|O_BUFF, DimState,                           Fs,           "G2O1");
				GroupKerArgs[A++] = KerGroupArg("Xin",    O_IN,              DimIn*K0,                           Fs,           "Xin");
				GroupKerArgs[A++] = KerGroupArg("Wfi",    O_IN|Wa,           DimOut*DimW*DimState,               Ws,           "Wfi");
        if (!SameInStateScales) GroupKerArgs[A++] = KerGroupArg("Wfr",    O_IN|Wa,           DimOut*DimState16*DimState,         Ws,           "Wfr");
				GroupKerArgs[A++] = KerGroupArg("Bfi",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bfi");
        if (!SameInStateScales && Mode16)
                                GroupKerArgs[A++] = KerGroupArg("Bfr",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bfr");
				GroupKerArgs[A++] = KerGroupArg("Wii",    O_IN|Wa,           DimOut*DimW*DimState,               Ws,           "Wii");
        if (!SameInStateScales) GroupKerArgs[A++] = KerGroupArg("Wir",    O_IN|Wa,           DimOut*DimState16*DimState,         Ws,           "Wir");
				GroupKerArgs[A++] = KerGroupArg("Bii",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bii");
        if (!SameInStateScales && Mode16)
                                GroupKerArgs[A++] = KerGroupArg("Bir",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bir");
				GroupKerArgs[A++] = KerGroupArg("Wgi",    O_IN|Wa,           DimOut*DimW*DimState,               Ws,           "Wgi");
        if (!SameInStateScales) GroupKerArgs[A++] = KerGroupArg("Wgr",    O_IN|Wa,           DimOut*DimState16*DimState,         Ws,           "Wgr");
				GroupKerArgs[A++] = KerGroupArg("Bgi",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bgi");
        if (!SameInStateScales && Mode16)
                                GroupKerArgs[A++] = KerGroupArg("Bgr",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bgr");
				GroupKerArgs[A++] = KerGroupArg("Woi",    O_IN|Wa,           DimOut*DimW*DimState,               Ws,           "Woi");
        if (!SameInStateScales) GroupKerArgs[A++] = KerGroupArg("Wor",    O_IN|Wa,           DimOut*DimState16*DimState,         Ws,           "Wor");
				GroupKerArgs[A++] = KerGroupArg("Boi",    O_IN,              DimOut*DimState,                    BiasDataSize, "Boi");
        if (!SameInStateScales && Mode16)
                                GroupKerArgs[A++] = KerGroupArg("Bor",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bor");
	                        GroupKerArgs[A++] = KerGroupArg("Scale",  O_IN,              (SameInStateScales?4:8)*DimScale,   1,            "Scale");
	                        GroupKerArgs[A++] = KerGroupArg("ScaleN", O_IN,              (SameInStateScales?4:8)*DimScale,   1,            "ScaleN");
				GroupKerArgs[A++] = KerGroupArg("Hout",   O_OUT,             K1*DimState,                        Fs,           "Hout");
				GroupKerArgs[A++] = KerGroupArg("Infos",  O_IN,              DimOut*LSTM_NE16V2_CELL_INFOS,      1,            "Infos");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Reset",  O_IN,              1,                                  1,            "Reset");
	                	GroupKerArgs[A++] = KerGroupArg("SigmoidLUT",O_IN,   	     256,                                2,            "SigmoidLUT");

	KernelGroup_T *UKGroup = UserKernelGroupK(
		Name,
		1,
		GroupCArgs,
		0,
		GroupCCalls,
		GroupKerArgs
	);
	return (UKGroup!=0);
}

/* =======================================================
===============  ██████  ██████  ██    ██ ================
=============== ██       ██   ██ ██    ██ ================
=============== ██   ███ ██████  ██    ██ ================
=============== ██    ██ ██   ██ ██    ██ ================
===============  ██████  ██   ██  ██████  ================
 ========================================================= */

static int GRU_Stack_Seq_NE16_v2_Internal(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *GRUKerName,

	int BiasDataSize,
	int FeatDataSize,
        int FilterDataSizeBits,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic,
        int PerChannelQuant
	)

{
	/*      Sequences
		In:     DimIn!=0, ExposeSequence==0
		InOut:  DimIn!=0, ExposeSequence!=0
		None:   DimIn==0, ExposeSequence==0
		Out:    DimIn==0, ExposeSequence!=0
	*/
	int RD0 = Revert?SPACE_PROP(D0, SPACE_PROP_REVERT):D0;
	int ParFeat = 2;
	int PerCell = 0;
        int Fs = Abs(FeatDataSize);
        int Mode16 = (Fs == 2);

	int TileCons=1;
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

	unsigned int Si_Attr = O_IN|((!FirstSeq||AlwaysReset)?O_NO_LOAD:0);
	unsigned int So_Attr = O_OUT|((!LastSeq||AlwaysReset)?O_NO_STORE:0);
        KernelIteratorT SDim = (PerChannelQuant ? D1 : T0);

	if (Dynamic && (Si_Attr==O_IN)) Si_Attr |= O_ALWAYS_LOAD;
	int SameInStateScales = 1;
	if (Ctrl) {
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
		if (Ctrl->RNNSameInStateScales != -1) SameInStateScales = Ctrl->RNNSameInStateScales;
	}
	if (ParFeat==2)
                TileCons = 32;
        else if (ParFeat == 1)
                TileCons = 8;
        else
                TileCons = 1;

        unsigned long int Wa = 0;
        int Ws = FilterDataSizeBits;
        if (((FilterDataSizeBits%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        Wa |= O_NE16_LIN;
        if (Mode16) Wa |= O_NE16_MODE16;

        int StreamoutMode   = 0;
        int Streamin        = Mode16; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        int FilterMode      = 3;
        int LinearMode      = 1;
        int StridedMode     = 0;
        int NormBits        = 0;
        int WOffsetCfg      = 1;
        int QuantRightShift = 0;
        // int QuantBits       = Mode16?2:0; // 00: 8bit, 01: 16bit, 10: 32bit
        int QuantBits       = 2; // 00: 8bit, 01: 16bit, 10: 32bit
        int QuantNoRect     = 1;
        // int NormBias        = !Mode16;
        int NormBias        = 0;
        int NormShift       = 0;
        unsigned int DEFAULT_NE16_JOB_CFG = NE16_DefaultConfig(FilterDataSizeBits, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, \
                                                               WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);

        int DimW = PAD(SameInStateScales?(DimIn+DimState):DimIn, 16);
        int DimIn16 = PAD(DimIn, 16);
        int DimState16 = PAD(DimState, 16);

	int DimOut = PerCell?NCells:1;
        int PaddedFeat = PAD(DimIn, 128); 
        v4s PadInF = {0, PaddedFeat-DimIn, 0, 0};
        int PadTo = Mode16?128:16;
        // Even in SameInStateScale you need a separate padded buff for state and for in because H gate needs both anyway
        int DimStateBuffer   = Fs * (PAD(DimState, PadTo) + PAD(DimIn, PadTo));
        // In mode16 you need to pad to 128 so it is better to have a separate buffer to copy state-input
        int DimInStateBuffer = (SameInStateScales && Mode16)?(Fs * PAD((DimState+DimIn), PadTo)):0;

	LayerOp = NCells*((DimState + (UseIn?DimIn:0))*DimState*3 + DimState*3 + DimState*3);
	LayerBandwidth = NCells*((DimState + DimIn) + 3*(DimState + DimIn)*DimState*1 + 3*(DimState)*BiasDataSize + DimState);
	LayerBandwidth += GRU_NE16V2_CELL_INFOS + 256*2;
        LayerBandwidth += 1*((ExposeSequence?DimState:0) + ((!FirstSeq||AlwaysReset)?0:DimState) + ((!LastSeq||AlwaysReset)?0:DimState));

	Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(3, Dynamic?IterFixedSpaceDynBound(D0, NCells, "NCells"):IterFixedSpace(D0, NCells), IterParSpace(D1, DimState, TileCons), IterTiledSpace(T0)),
		TILE_HOR,
		CArgs(22,
		      (Dynamic)?                  TCArg(CNN_ArgDataType   (4,0,0),            "NCells"):AT_NO_C_ARG,
		      (!(FirstSeq&&AlwaysReset))? TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "SHin"):AT_NO_C_ARG,
		      (!(LastSeq&&AlwaysReset))?  TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "SHout"):AT_NO_C_ARG,
		      (UseIn)?  		  TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Xin"):AT_NO_C_ARG,

		      				  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wzi"),
		      (!SameInStateScales)?       TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wzr"):AT_NO_C_ARG,
		      				  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bzi"),
		      (!SameInStateScales && Mode16)?
                                                  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bzr"):AT_NO_C_ARG,

		      				  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wri"),
		      (!SameInStateScales)?       TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wrr"):AT_NO_C_ARG,
		      				  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bri"),
		      (!SameInStateScales && Mode16)?
                                                  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Brr"):AT_NO_C_ARG,

		      				  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Whi"),
		                                  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Whr"),

		      				  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bhi"),
                                                  TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bhr"),

		      (ExposeSequence)?		  TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Hout"):AT_NO_C_ARG,
		                                  TCArg(CNN_ArgDataTypeUns(1,1,1),            "Scale"),
		                                  TCArg(CNN_ArgDataType   (1,1,1),            "ScaleN"),
		      				  TCArg(CNN_ArgDataType   (1,1,1),            "Infos"),
		      (AlwaysReset==0)?		  TCArg(CNN_ArgDataType   (1,0,0),            "Reset"):AT_NO_C_ARG,
		                                  TCArg(CNN_ArgDataTypeUns(2,1,1),            "SigmoidLUT")
		),
		Calls(4,
                        Call("NE16_Enable", LOC_PROLOG, Bindings(0)),
                        Call("NE16_SoftReset", LOC_PROLOG, Bindings(0)),
			Call(GRUKerName, LOC_LOOP,
				Bindings(31,
					(!(FirstSeq&&AlwaysReset))?K_Arg("SHin",  KER_ARG_TILE):((!(LastSeq&&AlwaysReset))?K_Arg("SHout",  KER_ARG_TILE):Imm(0)),
					K_Arg("State",  KER_ARG_TILE),
					DimInStateBuffer?K_Arg("XinBuff",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
                                        K_Arg("OutBuffer", KER_ARG_TILE),
					UseIn?K_Arg("Xin",  KER_ARG_TILE):Imm(0),
					Imm(DimState), Imm(DimIn),
					K_Arg("Wzi",  KER_ARG_TILE), (!SameInStateScales)?          K_Arg("Wzr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING, 
                                        K_Arg("Bzi",  KER_ARG_TILE), (!SameInStateScales && Mode16)?K_Arg("Bzr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("Wri",  KER_ARG_TILE), (!SameInStateScales)?          K_Arg("Wrr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING, 
                                        K_Arg("Bri",  KER_ARG_TILE), (!SameInStateScales && Mode16)?K_Arg("Brr",  KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("Whi",  KER_ARG_TILE), K_Arg("Whr",  KER_ARG_TILE), 
                                        K_Arg("Bhi",  KER_ARG_TILE), K_Arg("Bhr",  KER_ARG_TILE),
                                        K_Arg("Scale",  KER_ARG_TILE),
                                        K_Arg("ScaleN", KER_ARG_TILE),
					(ExposeSequence)?K_Arg("Hout", KER_ARG_TILE):Imm(0),
					//K_Arg("Bhi", KER_ARG_TILE_H),
                                        K_ArgPar("Bhi", KER_ARG_PARTILE_SIZE, D1),
					K_Arg("Infos", KER_ARG_TILE),
					K_ArgPred("Wzi", KER_ARG_TILEFIRST, D0),
					K_ArgPred("Wzi", KER_ARG_TILEFIRST, D1),
					BindKExpr("KArg(Bhi, TileBase, D1)"),
                                        Imm(FilterDataSizeBits),
                                        Imm(DEFAULT_NE16_JOB_CFG),
					AlwaysReset?(FirstSeq?Imm(1):Imm(0)):C_Arg("Reset"),
					K_Arg("SigmoidLUT", KER_ARG_TILE)
					)
			),
                        Call("NE16_Disable", LOC_EPILOG, Bindings(0))
		),
		KerArgs(23,
			KerArg("State",   KerArgSpace(1,T0),    O_BUFF|O_NTILED,              		   DimStateBuffer,   1,         1,           0, 0, 0, ""),

			(!(FirstSeq&&AlwaysReset))?
			KerArg("SHin",    KerArgSpace(1,T0),    Si_Attr|O_BUFF|O_NTILED|O_STACK_PRED,      DimState,         1,        Fs,           0, 0, 0, "SHin"):AT_NO_KER_ARG,

			(!(LastSeq&&AlwaysReset))?
			((!(FirstSeq&&AlwaysReset))?
		 KerArgAliased("SHout",   KerArgSpace(1,T0), 1, So_Attr|O_BUFF|O_NTILED,	   	   DimState,         1,        Fs,           0, 0, 0, "SHout"):
			KerArg("SHout",   KerArgSpace(1,T0),    So_Attr|O_BUFF|O_NTILED,	   	   DimState,         1,        Fs,           0, 0, 0, "SHout")):AT_NO_KER_ARG,

			DimInStateBuffer?
                        KerArg("XinBuff", KerArgSpace(1,T0),    O_BUFF|O_NTILED,              		   DimInStateBuffer, 1,         1,           0, 0, 0, ""):AT_NO_KER_ARG,

                        KerArg("OutBuffer",KerArgSpace(1,D1),   O_BUFF|O_ONETILE,        	   	          1,         4,        4,            0, 0, 0, ""),
			(UseIn)?(
			KerArg ("Xin",    KerArgSpace(1,RD0),   O_IN|O_DB,                    		   DimIn,            1,        Fs,           0, 0, 0, "Xin")
                        ):AT_NO_KER_ARG,
			KerArg ("Wzi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,   		   DimW,             1,        Ws,           0, 0, 0, "Wzi"),
                        (!SameInStateScales)?
                        KerArg ("Wzr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,   		   DimState16,       1,        Ws,           0, 0, 0, "Wzr"):AT_NO_KER_ARG,
			KerArg ("Wri",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,                  	   DimW,             1,        Ws,           0, 0, 0, "Wri"),
                        (!SameInStateScales)?
                        KerArg ("Wrr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,          	           DimState16,       1,        Ws,           0, 0, 0, "Wrr"):AT_NO_KER_ARG,

			KerArg ("Whi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,           	   DimIn16,          1,        Ws,           0, 0, 0, "Whi"),
                        KerArg ("Whr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST|Wa,           	   DimState16,       1,        Ws,           0, 0, 0, "Whr"),

			KerArg ("Bzi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bzi"),
                        (!SameInStateScales && Mode16)?
			KerArg ("Bzr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bzr"):AT_NO_KER_ARG,
			KerArg ("Bri",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bri"),
                        (!SameInStateScales && Mode16)?
			KerArg ("Brr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Brr"):AT_NO_KER_ARG,
                        // H gate always have 2 sets of biases
			KerArg ("Bhi",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bhi"),
			KerArg ("Bhr",    KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,            		   1,                1,        BiasDataSize, 0, 0, 0, "Bhr"),

			KerArg ("Scale",  KerArgSpace(1,SDim),  O_IN|O_DB|O_CONST,            		   1, (SameInStateScales?4:6), 1,            0, 0, 0, "Scale"),
			KerArg ("ScaleN", KerArgSpace(1,SDim),  O_IN|O_DB|O_CONST,            		   1, (SameInStateScales?4:6), 1,            0, 0, 0, "ScaleN"),
			(ExposeSequence)?
			KerArg ("Hout",   KerArgSpace(2,RD0,T0),O_OUT|O_DB,                   		   1,                DimState, Fs,           0, 0, 0, "Hout"):AT_NO_KER_ARG,
			KerArg ("Infos",  KerArgSpace(1,T0),    O_IN|O_BUFF|O_NTILED|O_CONST|O_NOREORG,    GRU_NE16V2_CELL_INFOS,   1, 1,            0, 0, 0, "Infos"),
			KerArg ("SigmoidLUT", KerArgSpace(1,T0),O_IN|O_BUFF|O_NTILED|O_CONST,              256,              1,        2,            0, 0, 0, "SigmoidLUT")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		if (!(FirstSeq&&AlwaysReset))	AddKernelArgDim(Name, "SHin",  2, DimState, Fs);
		if (!(LastSeq&&AlwaysReset))	AddKernelArgDim(Name, "SHout", 2, DimState, Fs);
		if (UseIn)			AddKernelArgDim(Name, "Xin",   3, NCells, DimIn, Fs);

						AddKernelArgDim(Name, "Wzi",   4, DimOut, DimState, DimW, 1);
                if (!SameInStateScales)         AddKernelArgDim(Name, "Wzr",   4, DimOut, DimState, DimState16, 1);
						AddKernelArgDim(Name, "Bzi",   3, DimOut, DimState, BiasDataSize);
                if (!SameInStateScales && Mode16)
                                                AddKernelArgDim(Name, "Bzr",   3, DimOut, DimState, BiasDataSize);
						AddKernelArgDim(Name, "Wri",   4, DimOut, DimState, DimW, 1);
                if (!SameInStateScales)         AddKernelArgDim(Name, "Wrr",   4, DimOut, DimState, DimState16, 1);
						AddKernelArgDim(Name, "Bri",   3, DimOut, DimState, BiasDataSize);
                if (!SameInStateScales && Mode16)
                                                AddKernelArgDim(Name, "Brr",   3, DimOut, DimState, BiasDataSize);

						AddKernelArgDim(Name, "Whi",   4, DimOut, DimState, DimIn16, 1);
                                                AddKernelArgDim(Name, "Whr",   4, DimOut, DimState, DimState16, 1);
						AddKernelArgDim(Name, "Bhi",   3, DimOut, DimState, BiasDataSize);
                                                AddKernelArgDim(Name, "Bhr",   3, DimOut, DimState, BiasDataSize);

						AddKernelArgDim(Name, "Scale", 3, (SameInStateScales?4:6), PerChannelQuant ? DimState : 1, 1);
						AddKernelArgDim(Name, "ScaleN",3, (SameInStateScales?4:6), PerChannelQuant ? DimState : 1, 1);
		if (ExposeSequence)		AddKernelArgDim(Name, "Hout",  3, NCells, DimState, Fs);
						AddKernelArgDim(Name, "Infos", 3, DimOut, GRU_NE16V2_CELL_INFOS, 1);
		                		AddKernelArgDim(Name, "SigmoidLUT", 2, 256, 2);
	}
	return (Kernel!=0);
}

static int GRU_Stack_Seq_NE16_v2(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *GRUKerName,

	int BiasDataSize,
	int FeatDataSize,
        int FilterDataSizeBits,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic,
        int PerChannelQuant
	)
{
	int Ker = 0;

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	Ker = GRU_Stack_Seq_NE16_v2_Internal(Name, Ctrl, GRUKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic, PerChannelQuant);
	if (Ker) return 1;
	GenTilingDebug("\n\n=============================== Solution not found for %s: Trying PARALLELFEATURES=1 (TileCons=8) ===============================\n\n", Name);
	/* If solution not found try with ParallelFeature = 0 */
	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;

    	CNN_SetGenCtrl(&InternalCtrl, "PARALLELFEATURES", AT_OPT_VAL(1));
    	Ker = GRU_Stack_Seq_NE16_v2_Internal(Name, &InternalCtrl, GRUKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic, PerChannelQuant);

	if (Ker) return 1;
	GenTilingDebug("\n\n=============================== Solution not found for %s: Trying PARALLELFEATURES=0 (TileCons=1) ===============================\n\n", Name);
	/* If solution not found try with ParallelFeature = 0 */
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
    	CNN_SetGenCtrl(&InternalCtrl, "PARALLELFEATURES", AT_OPT_VAL(0));
    	Ker = GRU_Stack_Seq_NE16_v2_Internal(Name, &InternalCtrl, GRUKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic, PerChannelQuant);
    	return Ker;
}


int GRU_Stack_NE16_v2(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int BiasDataSize,
	int FeatDataSize,

        int FilterDataSizeBits,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert,
        int PerChannelQuant

	)

{
	int Log = 1;
        int Fs = Abs(FeatDataSize);
        int Mode16 = (Fs == 2);

        unsigned long int Wa = 0;
        int Ws = FilterDataSizeBits;
        if (((FilterDataSizeBits%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        Wa |= O_NE16_LIN;
        if (Mode16) Wa |= O_NE16_MODE16;

	if (K0<1) GenTilingError("GRU_Stack_SQ8, %s, K0, At least one input is expected\n", Name, K0);
	if (K1<1) GenTilingError("GRU_Stack_SQ8, %s, K1, At least one output is expected\n", Name, K1);
	if (K0>NCells) GenTilingError("GRU_Stack_SQ8, %s, K0, Number of input should be in [1,NCells]\n", Name, K0);
	if (K1>NCells) GenTilingError("GRU_Stack_SQ8, %s, K1, Number of ouput should be in [1,NCells]\n", Name, K1);

	int ParFeat = 1;
	int PerCell = 0;

	int SameInStateScales = 1;
	int Dynamic = 0;
	if (Ctrl) {
		if (Ctrl->RNNSameInStateScales != -1) SameInStateScales = Ctrl->RNNSameInStateScales;
		if (Ctrl->DynamicIter) Dynamic = 1;
	}
        int DimW = PAD(SameInStateScales?(DimIn+DimState):DimIn, 16);
        int DimIn16 = PAD(DimIn, 16);
        int DimState16 = PAD(DimState, 16);

        int Stride = PerChannelQuant ? 1 : 2;
	char *GRUKerName = CNN_FindMatchingKernel(
                KOP_GRU, KOP_SIGMOID, (SameInStateScales?CALL_PARALLEL:0) | CALL_HWC_KER,
                FeatDataSize, 0, 0, 0, FeatDataSize, 0,0,0,0,Stride,Stride,    0,0,0,0,0,0,0);
        if (!GRUKerName) GenTilingError("RNN_Stack_NE16 Kernel: %s, Can't find a matching basic kernel", Name);

	char *G1_Name=0, *G2_Name=0, *G3_Name=0;
	int N1, N2, N3, N2_IO, Seq = RNN_Sequence_NE16(NCells, K0, K1, &N1, &N2, &N3, &N2_IO);
	int DimOut = PerCell?NCells:1;

	if (Log) {
		GenTilingDebug("\tGRU, %d Cells%s, DimState: %d, DimIn: %d, Input Cells: %d, Output Cells: %d\n",
			NCells, Dynamic?" Dynamic":"", DimState, DimIn, K0, K1);
		GenTilingDebug("\tBasic Kernel: %s (PerChannelQuant: %d)\n", GRUKerName, PerChannelQuant);
		GenTilingDebug("\tIn Seq: %d, %s Seq: %d, Out Seq: %d\n", N1, N2_IO?"In/Out":"void", N2, N3);
	}
	int Ok = 1;
	if (Dynamic && !((NCells==K0 && NCells==K1) || (NCells==K0 && K1==1))) GenTilingError("GRU with dynamic cell count is valid only for NC=K0=K1 (all in and out) or NC=K0,K1=1 (all in, single out)");
	OpenKernelGroup(Name);
	if (Dynamic) UserSymbols(3, US_Int("Revert", Revert), US_Int("DimIn", DimIn), US_Type("pFeatType", CNN_ArgDataType(FeatDataSize,1,1)));

	if (N1>0) Ok = Ok && GRU_Stack_Seq_NE16_v2(G1_Name = AppendNames(Name, "G1"), Ctrl, GRUKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, N1, DimState, DimIn, 1,     0,
						    1, 0, Revert, Dynamic, PerChannelQuant);
	if (N2>0) Ok = Ok && GRU_Stack_Seq_NE16_v2(G2_Name = AppendNames(Name, "G2"), Ctrl, GRUKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, N2, DimState, DimIn, N2_IO, N2_IO,
						    (N1==0), (N3==0), Revert, Dynamic && (N1==0), PerChannelQuant);
	if (N3>0) Ok = Ok && GRU_Stack_Seq_NE16_v2(G3_Name = AppendNames(Name, "G3"), Ctrl, GRUKerName, BiasDataSize, FeatDataSize, FilterDataSizeBits, AlwaysReset, N3, DimState, DimIn, 0,     1,
						    0, 1, Revert, 0, PerChannelQuant);
	CloseKernelGroupNoMerge();
	if (Ok==0) return 0;

	CKernel_Arg_T **GroupCArgs;
	CKernelCall_T **GroupCCalls;
	Object_T **GroupKerArgs;

	int GroupCArgsCount = 12 + (!SameInStateScales?2:0) + ((!SameInStateScales&&Mode16)?2:0) + (Dynamic!=0) + 2*(AlwaysReset==0) + 1*(N1!=0) + 1*(N2!=0 && N3!=0) + 2;
	// printf("GroupCArgsCount: %d\n", GroupCArgsCount);
	GroupCArgs = AllocateCArgs(GroupCArgsCount);
	int A= 0;
	if (Dynamic)			GroupCArgs[A++] = TCArg(CNN_ArgDataType   (4,0,0),            "NCells");
	if (!AlwaysReset)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Hinout");
	if (N1!=0)			GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "G1O");
	if (N2!=0 && N3!=0)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "G2O");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Xin");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wzi");
        if (!SameInStateScales)         GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wzr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bzi");
        if (!SameInStateScales&&Mode16) GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bzr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wri");
        if (!SameInStateScales)         GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Wrr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bri");
        if (!SameInStateScales&&Mode16) GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Brr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Whi");
                                        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),            "Whr");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bhi");
                                        GroupCArgs[A++] = TCArg(CNN_ArgDataType   (BiasDataSize,1,1), "Bhr");
                                        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,0,0),            "Scale");
                                        GroupCArgs[A++] = TCArg(CNN_ArgDataType   (1,0,0),            "ScaleN");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (FeatDataSize,1,1), "Hout");
					GroupCArgs[A++] = TCArg(CNN_ArgDataType   (1,1,1),            "Infos");
	if (AlwaysReset==0)		GroupCArgs[A++] = TCArg(CNN_ArgDataType   (1,0,0),            "Reset");
                                        GroupCArgs[A++]	= TCArg(CNN_ArgDataTypeUns(2,1,1),            "SigmoidLUT");

	GroupCCalls = AllocateCalls((N1!=0)+(N2!=0)+(N3!=0));
	A=0;
	if (Dynamic) {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(21,
							BindKGExpr("CArg(NCells)-1"),
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							C_Arg("G1O"),
							BindKGExpr("((pFeatType)CArg(Xin))+(Revert?(DimIn*(CArg(NCells)-1)):0)"),
							C_Arg("Wzi"), (!SameInStateScales)?          C_Arg("Wzr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bzi"), (!SameInStateScales && Mode16)?C_Arg("Bzr"):AT_NO_ARG_BINDING,
							C_Arg("Wri"), (!SameInStateScales)?          C_Arg("Wrr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bri"), (!SameInStateScales && Mode16)?C_Arg("Brr"):AT_NO_ARG_BINDING,
							C_Arg("Whi"), C_Arg("Whr"),
                                                        C_Arg("Bhi"), C_Arg("Bhr"),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							C_Arg("Infos"),
							(!AlwaysReset)?C_Arg("Reset"):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(22,
							(N1==0)?BindKGExpr("CArg(NCells)"):AT_NO_ARG_BINDING,
							(N1)?C_Arg("G1O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							BindKGExpr("((pFeatType)CArg(Xin))+(Revert?0:(DimIn*(CArg(NCells)-1)))"),
							KG_ArgOper("Wzi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wzr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bzi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bzr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wri",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wrr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bri",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Brr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Whi",   '+', PerCell*N1*DimIn16*DimState),
				                        KG_ArgOper("Whr",   '+', PerCell*N1*DimState16*DimState),
							KG_ArgOper("Bhi",   '+', PerCell*N1*DimState),
                                                        KG_ArgOper("Bhr",   '+', PerCell*N1*DimState),
							C_Arg("Hout"),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*N1*GRU_NE16V2_CELL_INFOS),
							(!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
	} else {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(20,
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							C_Arg("G1O"),
							Revert?KG_ArgOper("Xin",   '+', (N2_IO?N2:0)*DimIn):C_Arg("Xin"),
							C_Arg("Wzi"), (!SameInStateScales)?          C_Arg("Wzr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bzi"), (!SameInStateScales && Mode16)?C_Arg("Bzr"):AT_NO_ARG_BINDING,
							C_Arg("Wri"), (!SameInStateScales)?          C_Arg("Wrr"):AT_NO_ARG_BINDING,
                                                        C_Arg("Bri"), (!SameInStateScales && Mode16)?C_Arg("Brr"):AT_NO_ARG_BINDING,
							C_Arg("Whi"), C_Arg("Whr"),
                                                        C_Arg("Bhi"), C_Arg("Bhr"),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							C_Arg("Infos"),
							(!AlwaysReset)?C_Arg("Reset"):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(21,
							(N1)?C_Arg("G1O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							Revert?C_Arg("Xin"):KG_ArgOper("Xin",   '+', N1*DimIn),
							KG_ArgOper("Wzi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wzr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bzi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bzr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wri",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wrr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bri",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Brr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Whi",   '+', PerCell*N1*DimIn16*DimState),
				                        KG_ArgOper("Whr",   '+', PerCell*N1*DimState16*DimState),
							KG_ArgOper("Bhi",   '+', PerCell*N1*DimState),
                                                        KG_ArgOper("Bhr",   '+', PerCell*N1*DimState),
							C_Arg("Hout"),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*N1*GRU_NE16V2_CELL_INFOS),
							(!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N2>0&&!N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(19,
							C_Arg("G1O"),
							C_Arg("G2O"),
							KG_ArgOper("Wzi",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wzr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bzi",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bzr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wri",   '+', PerCell*N1*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wrr",   '+', PerCell*N1*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bri",   '+', PerCell*N1*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Brr",   '+', PerCell*N1*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Whi",   '+', PerCell*N1*DimIn16*DimState),
				                        KG_ArgOper("Whr",   '+', PerCell*N1*DimState16*DimState),
							KG_ArgOper("Bhi",   '+', PerCell*N1*DimState),
                                                        KG_ArgOper("Bhr",   '+', PerCell*N1*DimState),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*N1*GRU_NE16V2_CELL_INFOS),
							(AlwaysReset==0)?Imm(0):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
		if (N3>0)
			GroupCCalls[A++] = UserKernelCall(G3_Name, LOC_GROUP,
						Bindings(20,
							(N2)?C_Arg("G2O"):C_Arg("G1O"),
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							KG_ArgOper("Wzi",   '+', PerCell*(N1+N2)*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wzr",   '+', PerCell*(N1+N2)*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bzi",   '+', PerCell*(N1+N2)*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Bzr",   '+', PerCell*(N1+N2)*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Wri",   '+', PerCell*(N1+N2)*DimW*DimState),
				   (!SameInStateScales)?KG_ArgOper("Wrr",   '+', PerCell*(N1+N2)*DimState16*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Bri",   '+', PerCell*(N1+N2)*DimState),
                         (!SameInStateScales && Mode16)?KG_ArgOper("Brr",   '+', PerCell*(N1+N2)*DimState):AT_NO_ARG_BINDING,
							KG_ArgOper("Whi",   '+', PerCell*(N1+N2)*DimIn16*DimState),
				                        KG_ArgOper("Whr",   '+', PerCell*(N1+N2)*DimState16*DimState),
							KG_ArgOper("Bhi",   '+', PerCell*(N1+N2)*DimState),
                                                        KG_ArgOper("Bhr",   '+', PerCell*(N1+N2)*DimState),
							KG_ArgOper("Hout",  '+', N2_IO?N2*DimState:0),
							C_Arg("Scale"),
                                                        C_Arg("ScaleN"),
							KG_ArgOper("Infos", '+', PerCell*(N1+N2)*GRU_NE16V2_CELL_INFOS),
							(!AlwaysReset)?Imm(0):AT_NO_ARG_BINDING,
							C_Arg("SigmoidLUT")
							)
						);
	}

	int GroupKerArgsCount = 14 + (!SameInStateScales?2:0) + ((!SameInStateScales&&Mode16)?2:0) + (Dynamic!=0) + 2*(AlwaysReset==0) + 1*(N1!=0) + 1*(N2!=0 && N3!=0);
        int DimScale = (PerChannelQuant ? DimState : 1);
	// printf("GroupKerArgsCount: %d\n", GroupKerArgsCount);
	GroupKerArgs = AllocateKerArgs(GroupKerArgsCount);
	A = 0;
	if (Dynamic)            GroupKerArgs[A++] = KerGroupArg("NCells", O_IN,              1,                                  4,            "NCells");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Hinout", O_IN|O_OUT,        DimState,                           Fs,           "Hinout");
	if (N1!=0)		GroupKerArgs[A++] = KerGroupArg("G1O",    O_IN|O_OUT|O_BUFF, DimState,                           Fs,           "G1O");
	if (N2!=0 && N3!=0)	GroupKerArgs[A++] = KerGroupArg("G2O",    O_IN|O_OUT|O_BUFF, DimState,                           Fs,           "G2O");
				GroupKerArgs[A++] = KerGroupArg("Xin",    O_IN,              DimIn*K0,                           Fs,           "Xin");
				GroupKerArgs[A++] = KerGroupArg("Wzi",    O_IN|Wa,           DimOut*DimW*DimState,               Ws,           "Wzi");
        if (!SameInStateScales) GroupKerArgs[A++] = KerGroupArg("Wzr",    O_IN|Wa,           DimOut*DimState16*DimState,         Ws,           "Wzr");
				GroupKerArgs[A++] = KerGroupArg("Bzi",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bzi");
        if (!SameInStateScales && Mode16)
                                GroupKerArgs[A++] = KerGroupArg("Bzr",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bzr");
				GroupKerArgs[A++] = KerGroupArg("Wri",    O_IN|Wa,           DimOut*DimW*DimState,               Ws,           "Wri");
        if (!SameInStateScales) GroupKerArgs[A++] = KerGroupArg("Wrr",    O_IN|Wa,           DimOut*DimState16*DimState,         Ws,           "Wrr");
				GroupKerArgs[A++] = KerGroupArg("Bri",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bri");
        if (!SameInStateScales && Mode16)
                                GroupKerArgs[A++] = KerGroupArg("Brr",    O_IN,              DimOut*DimState,                    BiasDataSize, "Brr");
				GroupKerArgs[A++] = KerGroupArg("Whi",    O_IN|Wa,           DimOut*DimIn16*DimState,            Ws,           "Whi");
                                GroupKerArgs[A++] = KerGroupArg("Whr",    O_IN|Wa,           DimOut*DimState16*DimState,         Ws,           "Whr");
                                // H gate always have 2 sets of biases
				GroupKerArgs[A++] = KerGroupArg("Bhi",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bhi");
                                GroupKerArgs[A++] = KerGroupArg("Bhr",    O_IN,              DimOut*DimState,                    BiasDataSize, "Bhr");

	                        GroupKerArgs[A++] = KerGroupArg("Scale",  O_IN,              (SameInStateScales?4:6)*DimScale,   1,            "Scale");
	                        GroupKerArgs[A++] = KerGroupArg("ScaleN", O_IN,              (SameInStateScales?4:6)*DimScale,   1,            "ScaleN");
				GroupKerArgs[A++] = KerGroupArg("Hout",   O_OUT,             K1*DimState,                        Fs,           "Hout");
				GroupKerArgs[A++] = KerGroupArg("Infos",  O_IN,              DimOut*GRU_NE16V2_CELL_INFOS,       1,            "Infos");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Reset",  O_IN,              1,                                  1,            "Reset");
	                	GroupKerArgs[A++] = KerGroupArg("SigmoidLUT",O_IN,   	     256,                                2,            "SigmoidLUT");

	KernelGroup_T *UKGroup = UserKernelGroupK(
		Name,
		1,
		GroupCArgs,
		0,
		GroupCCalls,
		GroupKerArgs
	);
	return (UKGroup!=0);
}
