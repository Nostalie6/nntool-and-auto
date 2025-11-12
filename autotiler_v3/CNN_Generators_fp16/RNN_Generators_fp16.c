#include <stdint.h>
#include <string.h>
#include <stdarg.h>
#include <stdio.h>
#include "AutoTilerLib.h"
#include "at_api.h"
#include "RNN_Generators_fp16.h"

#define D0      KER_ITER_D0
#define D1      KER_ITER_D1
#define D2      KER_ITER_D2
#define D3      KER_ITER_D3
#define T0      KER_ITER_TILE0
#define T1      KER_ITER_TILE1
#define T2      KER_ITER_TILE2

static char * FStr(char const *fmt, ...) {
        va_list arg;
        int length;
        va_start(arg, fmt);

        static char GlobalString[100];
        vsprintf(GlobalString, fmt, arg);

        va_end(arg);
        return strdup(GlobalString);
}

static void LoadRNN_fp16_Library_internal(int F16Type)
{
	char DTypeStr[6];
	char PStr[5];
        KernelCallTypeT FAttr = CALL_FLOAT_KER;
        int Ds;
        switch (F16Type) {
                case 0:
                        Ds = 2;
                        FAttr = CALL_FLOAT_KER|CALL_GENERIC_F16;
                        strcpy(PStr, "fp16");
                        strcpy(DTypeStr, "F16");
                        break;
                case 1:
                        Ds = 2;
                        FAttr = CALL_FLOAT_KER;
                        strcpy(PStr, "f16");
                        strcpy(DTypeStr, "f16");
                        break;
                case 2:
                        Ds = -2;
                        FAttr = CALL_FLOAT_KER;
                        strcpy(PStr, "f16a");
                        strcpy(DTypeStr, "f16a");
                        break;
                case 3:
                        Ds = 4;
                        FAttr = CALL_FLOAT_KER;
                        strcpy(PStr, "fp32");
                        strcpy(DTypeStr, "float");
                        break;
        }

	char PtrStr[80];
	sprintf(PtrStr, "%s * __restrict__", DTypeStr);

        LibKernelTemplate(FStr("KerRNN_%s_T", PStr),
                  CArgs(13,
                        TCArg(PtrStr, "StateInOut"),
                        TCArg(PtrStr, "State"),
                        TCArg(PtrStr, "Xin"),
                        TCArg("unsigned short int", "DimState"),
                        TCArg("unsigned short int", "DimIn"),
                        TCArg(PtrStr, "Wf"),
                        TCArg(PtrStr, "Bf"),
                        TCArg(PtrStr, "Hout"),
                        TCArg("unsigned short int", "Nout"),
                        TCArg("unsigned short int", "OutBase"),
			TCArg("char", "FirstCell"),
			TCArg("char", "FirstOut"),
			TCArg("char", "Reset")
		       )
        );

        LibKernelTemplate(FStr("KerLSTM_%s_T", PStr),
                  CArgs(22,
                        TCArg(PtrStr, "StateInOut"),
                        TCArg(PtrStr, "State"),
                        TCArg(PtrStr, "Xin"),
                        TCArg("unsigned short int", "DimBatch"),
                        TCArg("unsigned short int", "NBatch"),
                        TCArg("unsigned short int", "DimState"),
                        TCArg("unsigned short int", "DimIn"),
                        TCArg(PtrStr, "Wf"),
                        TCArg(PtrStr, "Bf"),
                        TCArg(PtrStr, "Wi"),
                        TCArg(PtrStr, "Bi"),
                        TCArg(PtrStr, "Wg"),
                        TCArg(PtrStr, "Bg"),
                        TCArg(PtrStr, "Wo"),
                        TCArg(PtrStr, "Bo"),
                        TCArg(PtrStr, "Hout"),
                        TCArg("unsigned short int", "Nout"),
                        TCArg("unsigned short int", "OutBase"),
			TCArg("char", "FirstCell"),
			TCArg("char", "FirstOut"),
			TCArg("char", "Reset"),
			TCArg("float *__restrict__", "WScales")
		       )
        );

        LibKernelTemplate(FStr("KerGRU_%s_T", PStr),
                  CArgs(19,
			TCArg(PtrStr, "StateInOut"),
                        TCArg(PtrStr, "State"),
                        TCArg(PtrStr, "Xin"),
			TCArg("unsigned short int", "DimState"),
			TCArg("unsigned short int", "DimIn"),
			TCArg(PtrStr, "Wr"),
			TCArg(PtrStr, "Br"),
			TCArg(PtrStr, "Wz"),
			TCArg(PtrStr, "Bz"),
			TCArg(PtrStr, "Wh"),
			TCArg(PtrStr, "Bwh"),
			TCArg(PtrStr, "Brh"),
			TCArg(PtrStr, "Hout"),
			TCArg("unsigned short int", "Nout"),
                        TCArg("unsigned short int", "OutBase"),
			TCArg("char", "FirstCell"),
			TCArg("char", "FirstOut"),
			TCArg("char", "Reset"),
			TCArg("float *__restrict__", "WScales")
		       )
	);

        LibKernel(FStr("KerParRNN_%s",         PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerRNN_%s_T",  PStr), CNN_Match(CNN_OperList(1, KOP_RNN),  0, 1, CNN_Type(Ds,0,0,Ds,Ds), 0,0,0,0,0,0));

        if (F16Type != 3) // only fp16/f16/f16a versions
        LibKernel(FStr("KerParLSTM_Actf32_%s", PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerLSTM_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_LSTM), 0, 1, CNN_Type(Ds,Ds,0, 4,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParLSTM_%s",        PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerLSTM_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_LSTM), 0, 1, CNN_Type(Ds,Ds,0,Ds,Ds), 0,0,0,0,0,0));

        if (F16Type != 3) // only fp16/f16/f16a versions
        LibKernel(FStr("KerParGRU_Actf32_%s",  PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerGRU_%s_T",  PStr), CNN_Match(CNN_OperList(1, KOP_GRU),  0, 1, CNN_Type(Ds,Ds,0, 4,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParGRU_%s",         PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerGRU_%s_T",  PStr), CNN_Match(CNN_OperList(1, KOP_GRU),  0, 1, CNN_Type(Ds,Ds,0,Ds,Ds), 0,0,0,0,0,0));

        if (F16Type == 3) {
                // Only fp32 versions
        LibKernel(FStr("KerParGRUDynQ_%s",  PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerGRU_%s_T",  PStr), CNN_Match(CNN_OperList(1, KOP_GRU),  0, 1, CNN_Type(Ds,1,0,Ds,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParLSTMDynQ_%s", PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerLSTM_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_LSTM), 0, 1, CNN_Type(Ds,1,0,Ds,Ds), 0,0,0,0,0,0));
        }
}

void LoadRNN_fp16_Library()

{
	LoadCNN_Copy_Library();
        LoadRNN_fp16_Library_internal(0);
        LoadRNN_fp16_Library_internal(1);
        LoadRNN_fp16_Library_internal(2);
        LoadRNN_fp16_Library_internal(3);
}

int RNN_Sequence_fp16(int Nc, int K0, int K1, int *n1, int *n2, int *n3, int *n2_io)

{
	int N1 = Min(K0, Nc-K1);
	int N3 = Nc - Max(K0, Nc-K1);
	int N2 = Nc - (N1 + N3);
	int N2_IO = ((N2>0)&&(K0+K1>=Nc));

	if (n1) *n1 = N1;
	if (n2) *n2 = N2;
	if (n3) *n3 = N3;
	if (n2_io) *n2_io = N2_IO;

	return ((N1!=0) + (N2!=0) + (N3!=0));
}

static int RNN_Stack_Seq_fp16_Internal(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *RNNKerName,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int Buffer,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic
	)

{
	/*      Sequences
                In:     DimIn!=0, ExposeSequence==0
                InOut:  DimIn!=0, ExposeSequence!=0
                None:   DimIn==0, ExposeSequence==0
                Out:    DimIn==0, ExposeSequence!=0
	*/
	int BiasDataSize = 2;
	int FeatDataSize = 2;
	int ParFeat = 1;
	int PerCell = 0;
	int PerChanQuant = 0;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int TileCons=0;
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
	unsigned int Si_Attr = O_IN|((!FirstSeq||AlwaysReset)?O_NO_LOAD:0);
	unsigned int So_Attr = O_OUT|((!LastSeq||AlwaysReset)?O_NO_STORE:0);
	int RD0 = Revert?SPACE_PROP(D0, SPACE_PROP_REVERT):D0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
        ArgType_T ArgDType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) ArgDType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
	}
	if (ParFeat) TileCons = 8;

	int Din = UseIn?DimIn:0;
	int DimOut = PerCell?NCells:1;

	LayerOp = NCells*((DimState + (UseIn?DimIn:0))*DimState + DimState);
	LayerBandwidth = 2*NCells*((DimState + DimIn) + (DimState + DimIn)*DimState*1 + (DimState)*BiasDataSize + DimState);
        LayerBandwidth += 2*(ExposeSequence?DimState:0 + ((!FirstSeq||AlwaysReset)?0:DimState) + ((!LastSeq||AlwaysReset)?0:DimState));

	KerArgLUT_T * ILUT = 0;
	if (Compressed[1]) {
		GenTilingDebug("Adding LUT compressed\n");
		ILUT = LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80);
	}
        Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(2, Dynamic?IterFixedSpaceDynBound(D0, NCells, "NCells"):IterFixedSpace(D0, NCells), IterTiledSpace(T0)),
                TileOrientation,
                CArgs(8,
		      (Dynamic)?                  TCArg(CNN_ArgDataType        (4,0,0),	                    "NCells"):AT_NO_C_ARG,
		      (!(FirstSeq&&AlwaysReset))? TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "Sin"):AT_NO_C_ARG,
		      (!(LastSeq&&AlwaysReset))?  TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "Sout"):AT_NO_C_ARG,
		      (UseIn)?			  TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "Xin"):AT_NO_C_ARG,
                      				  TCArg(CNN_ArgDataTypeExplicit(2,1,1,ArgDType),            "Wf"),
                      				  TCArg(CNN_ArgDataTypeExplicit(BiasDataSize,1,1,ArgDType), "Bf"),
		      (ExposeSequence)?		  TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "Hout"):AT_NO_C_ARG,
		      (!AlwaysReset)?		  TCArg(CNN_ArgDataType        (1,0,0),                     "Reset"):AT_NO_C_ARG
                ),
		Calls(1,
			Call(RNNKerName, LOC_LOOP,
				Bindings(13,
					(!(FirstSeq&&AlwaysReset))?K_Arg("Sin",  KER_ARG_TILE):((!(LastSeq&&AlwaysReset))?K_Arg("Sout",  KER_ARG_TILE):Imm(0)),
					K_Arg("State",  KER_ARG_TILE),
					UseIn?K_Arg("Xin", KER_ARG_TILE):Imm(0),
					Imm(DimState), Imm(DimIn),
					K_Arg("Wf",  KER_ARG_TILE), K_Arg("Bf",  KER_ARG_TILE),
					(ExposeSequence)?K_Arg("Hout", KER_ARG_TILE):Imm(0),
					K_Arg("Bf", KER_ARG_TILE_H),
					K_Arg("Bf", KER_ARG_TILE_BASE),
					K_ArgPred("Wf", KER_ARG_TILEFIRST, D0),
					K_ArgPred("Wf", KER_ARG_TILEFIRST, T0),
					AlwaysReset?(FirstSeq?Imm(1):Imm(0)):C_Arg("Reset")
					)
			)
		),
		KerArgs(7,
                        KerArg("State",   KerArgSpace(1,T0),    O_BUFF|O_NTILED,      	      DimState+DimIn, 1,        FeatDataSize, 0, 0, 0, ""),
			(!(FirstSeq&&AlwaysReset))?
                        KerArg("Sin",     KerArgSpace(1,T0),    Si_Attr|O_BUFF|O_NTILED,      DimState,       1,        FeatDataSize, 0, 0, 0, "Sin"):AT_NO_KER_ARG,
			(!(LastSeq&&AlwaysReset))?
			((!(FirstSeq&&AlwaysReset))?
                 KerArgAliased("Sout",    KerArgSpace(1,T0),1,  So_Attr|O_BUFF|O_NTILED,      DimState,       1,        FeatDataSize, 0, 0, 0, "Sout"):
                        KerArg("Sout",    KerArgSpace(1,T0),    So_Attr|O_BUFF|O_NTILED,      DimState,       1,        FeatDataSize, 0, 0, 0, "Sout")):AT_NO_KER_ARG,

			(UseIn)?
                        KerArg("Xin",     KerArgSpace(1,RD0),   O_IN|O_DB,                    DimIn,          1,        FeatDataSize, 0, 0, 0, "Xin"):AT_NO_KER_ARG,
			(Compressed[1])?
			KerArgC("Wf",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|Buffer|O_NOREORG,DimIn+DimState, DimState, 2, ILUT, 0, 0, TileCons, "Wf"):
			KerArg ("Wf",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|Buffer,     DimIn+DimState, DimState, 2,            0, 0, TileCons, "Wf"),
			KerArg ("Bf",      KerArgSpace(1,T0),   O_IN|O_DB|O_CONST|Buffer,     1,              DimState, BiasDataSize, 0, 0, 0, "Bf"),
			(ExposeSequence)?
                        KerArg("Hout",    KerArgSpace(2,RD0,T0),O_OUT|O_DB,                   1,              DimState, FeatDataSize, 0, 0, 0, "Hout"):AT_NO_KER_ARG
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		if (!(FirstSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "Sin", ArgDType,   2, DimState, FeatDataSize);
		if (!(LastSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "Sout", ArgDType,  2, DimState, FeatDataSize);
		if (UseIn)			AddKernelArgDimExplicit(Name, "Xin", ArgDType,   3, NCells, DimIn, FeatDataSize);
						AddKernelArgDimExplicit(Name, "Wf", ArgDType,    4, DimOut, DimState, DimIn+DimState, 2);
						AddKernelArgDimExplicit(Name, "Bf", ArgDType,    3, DimOut, DimState, BiasDataSize);
		if (ExposeSequence)		AddKernelArgDimExplicit(Name, "Hout", ArgDType,  3, NCells, DimState, FeatDataSize);
	}

	return (Kernel!=0);
}

static int RNN_Stack_Seq_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *RNNKerName,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int Buffer,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic)
{
	int Ker = 0;

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	Ker = RNN_Stack_Seq_fp16_Internal(Name, Ctrl, RNNKerName, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, Buffer, FirstSeq, LastSeq, Revert, Dynamic);
	if (Ker) return 1;
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);

	GenTilingDebug("\n\n=============================== Solution not found for %s: Trying PARALLELFEATURES=0 ===============================\n\n", Name);
	/* If solution not found try with ParallelFeature = 0 */
	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;
    	CNN_SetGenCtrl(&InternalCtrl, "PARALLELFEATURES", AT_OPT_VAL(0));
    	Ker = RNN_Stack_Seq_fp16_Internal(Name, &InternalCtrl, RNNKerName, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, Buffer, FirstSeq, LastSeq, Revert, Dynamic);
    	return Ker;
}

int RNN_Stack_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)

{
	int Log = 1;
	int BiasDataSize = 2;
	int FeatDataSize = 2;

	if (K0<1) GenTilingError("RNN_Stack_fp16, %s, K0, At least one input is expected\n", Name, K0);
	if (K1<1) GenTilingError("RNN_Stack_fp16, %s, K1, At least one output is expected\n", Name, K1);
	if (K0>NCells) GenTilingError("RNN_Stack_fp16, %s, K0, Number of input should be in [1,NCells]\n", Name, K0);
	if (K1>NCells) GenTilingError("RNN_Stack_fp16, %s, K1, Number of ouput should be in [1,NCells]\n", Name, K1);

	int ParFeat = 1;
	int PerCell = 0;
	int PerChanQuant = 0;
	unsigned S_Attr = 0 | ((!AlwaysReset)?O_IN:0) | ((!AlwaysReset)?O_OUT:0);

	char *G1_Name=0, *G2_Name=0, *G3_Name=0;
	int N1, N2, N3, N2_IO, Seq = RNN_Sequence_fp16(NCells, K0, K1, &N1, &N2, &N3, &N2_IO);
	int DimOut = PerCell?NCells:1;
        /*
                If dynamic cell count we accept only
                        All IN all OUT e.g NC=K0=K1             => N1=N3=0,  N2=NC => Single sequence
                        All IN single OUT e.g NC=K0, K1=1       => N1=NC-1,  N2=1  => Two sequences
        */
        int Dynamic = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
        int IDs = 0;
        ArgType_T ArgDType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) ArgDType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
                if (Ctrl->DynamicIter) Dynamic = 1;
                if (Ctrl->InternalDataSize) IDs = Ctrl->InternalDataSize;
        }
        int FAttr = CALL_FLOAT_KER|((ArgDType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = ((ArgDType == ARG_IEEE16) || (ArgDType == ARG_FLOAT))?2:-2;
        IDs = IDs ? IDs : Ds;
	char *RNNKerName = CNN_FindMatchingKernelAttr(KOP_RNN, 0, ParFeat, FAttr, Ds,0,0,IDs,Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
        if (RNNKerName == 0) GenTilingError("Could not find a matching basic kernel for %s with ParFeat=%d Ds=%d IDs=%d\n", Name, ParFeat, Ds, IDs);

	if (Log) {
		GenTilingDebug("RNN, %d Cells%s, DimState: %d, DimIn: %d, Input Cells: %d, Output Cells: %d, Order: %s\n",
			NCells, Dynamic?" Dynamic":"", DimState, DimIn, K0, K1, Revert?"Reverse":"Regular");
		GenTilingDebug("Basic Kernel: %s\n", RNNKerName);
		GenTilingDebug("In Seq: %d, %s Seq: %d, Out Seq: %d\n", N1, N2_IO?"In/Out":"void", N2, N3);
	}
	int Ok = 1;
	if (Dynamic && !((NCells==K0 && NCells==K1) || (NCells==K0 && K1==1))) GenTilingError("RNN with dynamic cell count is valid only for NC=K0=K1 (all in and out) or NC=K0,K1=1 (all in, single out)");

	OpenKernelGroup(Name);
	if (Dynamic) UserSymbols(3, US_Int("Revert", Revert), US_Int("DimIn", DimIn), US_Type("pFeatType", CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType)));
	if (N1==0 && N3==0) {
		AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
		Ok = Ok && RNN_Stack_Seq_fp16(G2_Name = AppendNames(Name, "G2"), Ctrl, RNNKerName, AlwaysReset, N2, DimState, DimIn, N2_IO, N2_IO, O_BUFF, 1, 1, Revert, Dynamic);
		AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
		if (Ok==0) {
			if (Log) GenTilingDebug("Failed to map with all coeffs promoted to buffer, reverting to tile based\n");
			Ok = 1;
			Ok = Ok && RNN_Stack_Seq_fp16(G2_Name = AppendNames(Name, "G2"), Ctrl, RNNKerName, AlwaysReset, N2, DimState, DimIn, N2_IO, N2_IO, 0, 1, 1, Revert, Dynamic);
		}
	} else {
		if (N1>0) Ok = Ok && RNN_Stack_Seq_fp16(G1_Name = AppendNames(Name, "G1"), Ctrl, RNNKerName, AlwaysReset, N1, DimState, DimIn, 1,     0,
									      0, 1, 0, Revert, Dynamic);
		if (N2>0) Ok = Ok && RNN_Stack_Seq_fp16(G2_Name = AppendNames(Name, "G2"), Ctrl, RNNKerName, AlwaysReset, N2, DimState, DimIn, N2_IO, N2_IO,
									      0, (N1==0), (N3==0), Revert, Dynamic && (N1==0));
		if (N3>0) Ok = Ok && RNN_Stack_Seq_fp16(G3_Name = AppendNames(Name, "G3"), Ctrl, RNNKerName, AlwaysReset, N3, DimState, DimIn, 0,     1,
									      0, 0, 1, Revert, 0);
	}
	CloseKernelGroupNoMerge();
	if (Ok==0) return 0;

        CKernel_Arg_T **GroupCArgs;
        CKernelCall_T **GroupCCalls;
        Object_T **GroupKerArgs;

	GroupCArgs = AllocateCArgs(4 + 2*(AlwaysReset==0) + (N1!=0) + (N2!=0 && N3!=0) + (Dynamic!=0));
	int A= 0;

	if (Dynamic)            GroupCArgs[A++] = TCArg(CNN_ArgDataType        (4,0,0),                     "NCells");
	if (!AlwaysReset) 	GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "Hinout");
	if (N1!=0) 	   	GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "G1O");
	if (N2!=0 && N3!=0)	GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "G2O");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "Xin");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(2,1,1,ArgDType),            "Wf");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(BiasDataSize,1,1,ArgDType), "Bf");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(FeatDataSize,1,1,ArgDType), "Hout");
	if (!AlwaysReset)	GroupCArgs[A++] = TCArg(CNN_ArgDataType        (1,0,0),                     "Reset");

	GroupCCalls = AllocateCalls((N1!=0)+(N2!=0)+(N3!=0));
	A=0;
	if (Dynamic) {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(7,
							BindKGExpr("CArg(NCells)-1"),
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							C_Arg("G1O"),
							BindKGExpr("((pFeatType)CArg(Xin))+(Revert?(DimIn*(CArg(NCells)-1)):0)"),
							C_Arg("Wf"), C_Arg("Bf"), (AlwaysReset==0)?C_Arg("Reset"):AT_NO_ARG_BINDING
							)
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(8,
							(N1==0)?BindKGExpr("CArg(NCells)"):AT_NO_ARG_BINDING,
							(N1)?C_Arg("G1O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							BindKGExpr("((pFeatType)CArg(Xin))+(Revert?0:(DimIn*(CArg(NCells)-1)))"),
							KG_ArgOper("Wf",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							KG_ArgOper("Bf",    '+', PerCell*N1*DimState),
							C_Arg("Hout"),
							(!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING
							)
						);
	} else {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(6,
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							C_Arg("G1O"),
							Revert?KG_ArgOper("Xin",   '+', (N2_IO?N2:0)*DimIn):C_Arg("Xin"),
							C_Arg("Wf"), C_Arg("Bf"), (AlwaysReset==0)?C_Arg("Reset"):AT_NO_ARG_BINDING
							)
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(7,
							(N1)?C_Arg("G1O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							(N3)?C_Arg("G2O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							Revert?C_Arg("Xin"):KG_ArgOper("Xin",   '+', N1*DimIn),
							KG_ArgOper("Wf",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							KG_ArgOper("Bf",    '+', PerCell*N1*DimState),
							C_Arg("Hout"),
							(!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING
							)
						);
		if (N2>0&&!N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(5,
							C_Arg("G1O"),
							C_Arg("G2O"),
							KG_ArgOper("Wf",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							KG_ArgOper("Bf",    '+', PerCell*N1*DimState),
							(!AlwaysReset)?Imm(0):AT_NO_ARG_BINDING
							)
						);
		if (N3>0)
			GroupCCalls[A++] = UserKernelCall(G3_Name, LOC_GROUP,
						Bindings(6,
							(N2)?C_Arg("G2O"):C_Arg("G1O"),
							(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							KG_ArgOper("Wf",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							KG_ArgOper("Bf",    '+', PerCell*(N1+N2)*DimState),
							KG_ArgOper("Hout",  '+', N2_IO?(N2*DimState):0),
							(!AlwaysReset)?Imm(0):AT_NO_ARG_BINDING
							)
						);
	}

	GroupKerArgs = AllocateKerArgs(4+ (Dynamic!=0) + (N1!=0) + (N2!=0 && N3!=0)+ 2*(AlwaysReset==0));
	A = 0;
	if (Dynamic)            GroupKerArgs[A++] = KerGroupArg("NCells", O_IN,              1,                                  4,            "NCells");
	if (AlwaysReset==0) 	GroupKerArgs[A++] = KerGroupArg("Hinout", O_IN|O_OUT,        DimState,                           FeatDataSize, "Hinout");
	if (N1!=0)		GroupKerArgs[A++] = KerGroupArg("G1O",    O_IN|O_OUT|O_BUFF, DimState,                           FeatDataSize, "G1O");
	if (N2!=0 && N3!=0)	GroupKerArgs[A++] = KerGroupArg("G2O",    O_IN|O_OUT|O_BUFF, DimState,                           FeatDataSize, "G2O");
				GroupKerArgs[A++] = KerGroupArg("Xin",    O_IN,   	     DimIn*K0,                           FeatDataSize, "Xin");
				GroupKerArgs[A++] = KerGroupArg("Wf",     O_IN,   	     DimOut*(DimState + DimIn)*DimState, 2,            "Wf");
				GroupKerArgs[A++] = KerGroupArg("Bf",     O_IN,   	     DimOut*DimState,                    BiasDataSize, "Bf");
				GroupKerArgs[A++] = KerGroupArg("Hout",   O_OUT,  	     DimState*K1,                        FeatDataSize, "Hout");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Reset",  O_IN,   	     1,                                  1,            "Reset");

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


static int LSTM_Stack_Seq_fp16_Internal(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *LSTMKerName,

        int Ds,
        int Fs,
        ArgType_T ArgDType,
        int DynamicQuantization,

	int AlwaysReset,
	int NBatch,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic
	)

{
        ArgType_T FilterDType = DynamicQuantization ? ARG_INT : ArgDType;
	/*      Sequences
                In:     DimIn!=0, ExposeSequence==0
                InOut:  DimIn!=0, ExposeSequence!=0
                None:   DimIn==0, ExposeSequence==0
                Out:    DimIn==0, ExposeSequence!=0
	*/
	int RD0 = Revert?SPACE_PROP(D0, SPACE_PROP_REVERT):D0;
	int ParFeat = 1;
	int PerCell = 0;
	int PerChanQuant = 0;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int TileCons=0;
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;

        unsigned int Si_Attr = O_IN|((!FirstSeq||AlwaysReset)?O_NO_LOAD:0);
        unsigned int So_Attr = O_OUT|((!LastSeq||AlwaysReset)?O_NO_STORE:0);

	unsigned char Compressed[4] = {0, 0, 0, 0};
	if (Dynamic && (Si_Attr==O_IN)) Si_Attr |= O_ALWAYS_LOAD;
	if (Ctrl) {
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
	}
	if (ParFeat) TileCons = 8;

	int Din = UseIn?DimIn:0;
	int DimOut = PerCell?NCells:1;

	LayerOp = NBatch*NCells*((DimState + (UseIn?DimIn:0))*DimState*4 + DimState*4 + DimState*4);
	LayerBandwidth = NBatch*NCells*(Abs(Ds)*(DimState + DimIn) + Abs(Fs)*4*(DimState + DimIn)*DimState*1 + Abs(Ds)*4*DimState);
        LayerBandwidth += Abs(Ds)*((ExposeSequence?DimState:0) + ((!FirstSeq||AlwaysReset)?0:DimState) + ((!LastSeq||AlwaysReset)?0:DimState));

	KerArgLUT_T * ILUT = 0;
	if (Compressed[1]) {
		GenTilingDebug("Adding LUT compressed\n");
		ILUT = LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80);
	}
        Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(3, Dynamic?IterFixedSpaceDynBound(D0, NCells, "NCells"):IterFixedSpace(D0, NCells), IterFixedSpace(D1, NBatch), IterTiledSpace(T0)),
                TileOrientation,
                CArgs(17,
		      (Dynamic)?                  TCArg(CNN_ArgDataType        (4,0,0),                   "NCells"):AT_NO_C_ARG,
                      (!(FirstSeq&&AlwaysReset))? TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "SCin"):AT_NO_C_ARG,
                      (!(FirstSeq&&AlwaysReset))? TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "SHin"):AT_NO_C_ARG,
                      (!(LastSeq&&AlwaysReset))?  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "SCout"):AT_NO_C_ARG,
                      (!(LastSeq&&AlwaysReset))?  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "SHout"):AT_NO_C_ARG,
		      (UseIn)?  		  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Xin"):AT_NO_C_ARG,

                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wf"),
                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bf"),

                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wi"),
                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bi"),

                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wg"),
                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bg"),

                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wo"),
                      				  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bo"),

		      (ExposeSequence)?		  TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Hout"):AT_NO_C_ARG,
		      (AlwaysReset==0)?		  TCArg(CNN_ArgDataType        (1,0,0),                   "Reset"):AT_NO_C_ARG,
		      (DynamicQuantization)?	  TCArg(CNN_ArgDataTypeExplicit(4,1,1,ARG_FLOAT32),       "WScales"):AT_NO_C_ARG
                ),
		Calls(1,
			Call(LSTMKerName, LOC_LOOP,
				Bindings(22,
					(!(FirstSeq&&AlwaysReset))?K_Arg("SCin",  KER_ARG_TILE):((!(LastSeq&&AlwaysReset))?K_Arg("SCout",  KER_ARG_TILE):Imm(0)),
					K_Arg("State",  KER_ARG_TILE),
					UseIn?K_Arg("Xin",  KER_ARG_TILE):Imm(0),
					Imm(NBatch),
					K_ArgPar("SCin", KER_IT_INDEX, D1),
					Imm(DimState),
					Imm(DimIn),
					K_Arg("Wf",  KER_ARG_TILE), K_Arg("Bf",  KER_ARG_TILE),
					K_Arg("Wi",  KER_ARG_TILE), K_Arg("Bi",  KER_ARG_TILE),
					K_Arg("Wg",  KER_ARG_TILE), K_Arg("Bg",  KER_ARG_TILE),
					K_Arg("Wo",  KER_ARG_TILE), K_Arg("Bo",  KER_ARG_TILE),
					(ExposeSequence)?K_Arg("Hout", KER_ARG_TILE):Imm(0),
					K_Arg("Bo", KER_ARG_TILE_H),
					K_Arg("Bo", KER_ARG_TILE_BASE),
					K_ArgPred("Wf", KER_ARG_TILEFIRST, D0),
					K_ArgPred("Wf", KER_ARG_TILEFIRST, T0),
					AlwaysReset?(FirstSeq?Imm(1):Imm(0)):C_Arg("Reset"),
                                        DynamicQuantization?K_Arg("WScales", KER_ARG_TILE):AT_IGNORE_ARG_BINDING
					)
			)
		),
		KerArgs(16,
                        KerArg("State",   KerArgSpace(2,D1,T0),    O_BUFF|O_NTILED,              		   2*DimState+DimIn, 1,  Abs(Ds),       0, 0, 0, ""),

			(!(FirstSeq&&AlwaysReset))?
                        KerArg("SCin",    KerArgSpace(1,T0),    Si_Attr|O_BUFF|O_NTILED,   		   NBatch * DimState,         1,        Abs(Ds),       0, 0, 0, "SCin"):AT_NO_KER_ARG,
			(!(FirstSeq&&AlwaysReset))?
                        KerArg("SHin",    KerArgSpace(1,T0),    Si_Attr|O_BUFF|O_NTILED|O_STACK_PRED,      NBatch * DimState,         1,        Abs(Ds),       0, 0, 0, "SHin"):AT_NO_KER_ARG,

			(!(LastSeq&&AlwaysReset))?
			((!(FirstSeq&&AlwaysReset))?
		 KerArgAliased("SCout",   KerArgSpace(1,T0), 1, So_Attr|O_BUFF|O_NTILED,	   	   NBatch * DimState,         1,        Abs(Ds),       0, 0, 0, "SCout"):
		        KerArg("SCout",   KerArgSpace(1,T0),    So_Attr|O_BUFF|O_NTILED,	   	   NBatch * DimState,         1,        Abs(Ds),       0, 0, 0, "SCout")):AT_NO_KER_ARG,

			(!(LastSeq&&AlwaysReset))?
			((!(FirstSeq&&AlwaysReset))?
		 KerArgAliased("SHout",   KerArgSpace(1,T0), 2, So_Attr|O_BUFF|O_NTILED,	   	   NBatch * DimState,         1,        Abs(Ds),       0, 0, 0, "SHout"):
		        KerArg("SHout",   KerArgSpace(1,T0),    So_Attr|O_BUFF|O_NTILED,	   	   NBatch * DimState,         1,        Abs(Ds),       0, 0, 0, "SHout")):AT_NO_KER_ARG,

			(UseIn)?
                        KerArg("Xin",     KerArgSpace(2,RD0,D1),   O_IN|O_DB,                    		   DimIn,            1,        Abs(Ds),       0, 0, 0, "Xin"):AT_NO_KER_ARG,
                        (Compressed[1])?
			KerArgC("Wf",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,		   DimIn+DimState,   DimState, Abs(Fs), ILUT, 0, 0, TileCons, "Wf"):
			KerArg ("Wf",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,		   DimIn+DimState,   DimState, Abs(Fs),       0, 0, TileCons, "Wf"),
			KerArg ("Bf",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,            		   1,                DimState, Abs(Ds),       0, 0, 0, "Bf"),
			(Compressed[1])?
			KerArgC("Wi",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,  		   DimIn+DimState,   DimState, Abs(Fs), ILUT, 0, 0, 0, "Wi"):
			KerArg ("Wi",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,  		   DimIn+DimState,   DimState, Abs(Fs),       0, 0, 0, "Wi"),
			KerArg ("Bi",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,            		   1,                DimState, Abs(Ds),       0, 0, 0, "Bi"),
			(Compressed[1])?
			KerArgC("Wg",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,  		   DimIn+DimState,   DimState, Abs(Fs), ILUT, 0, 0, 0, "Wg"):
			KerArg ("Wg",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,  		   DimIn+DimState,   DimState, Abs(Fs),       0, 0, 0, "Wg"),
			KerArg ("Bg",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,            		   1,                DimState, Abs(Ds),       0, 0, 0, "Bg"),
			(Compressed[1])?
			KerArgC("Wo",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,         	   DimIn+DimState,   DimState, Abs(Fs), ILUT, 0, 0, 0, "Wo"):
			KerArg ("Wo",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,         	   DimIn+DimState,   DimState, Abs(Fs),       0, 0, 0, "Wo"),
			KerArg ("Bo",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,            		   1,                DimState, Abs(Ds),       0, 0, 0, "Bo"),
			(ExposeSequence)?
                        KerArg("Hout",    KerArgSpace(3,RD0,D1,T0),O_OUT|O_DB,                   		   1,                DimState, Abs(Ds),       0, 0, 0, "Hout"):AT_NO_KER_ARG,
			(DynamicQuantization)?
                        KerArg("WScales", KerArgSpace(1,T0),    O_IN|O_BUFF|O_NTILED,                      4,                1,              4,       0, 0, 0, "WScales"):AT_NO_KER_ARG
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		if (!(FirstSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "SCin", ArgDType,  3, NBatch, DimState, Abs(Ds));
		if (!(FirstSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "SHin", ArgDType,  3, NBatch, DimState, Abs(Ds));
		if (!(LastSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "SCout", ArgDType, 3, NBatch, DimState, Abs(Ds));
		if (!(LastSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "SHout", ArgDType, 3, NBatch, DimState, Abs(Ds));
		if (UseIn)			AddKernelArgDimExplicit(Name, "Xin", ArgDType,   4, NCells, NBatch, DimIn, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Wf", ArgDType,    4, DimOut, DimState, DimIn+DimState, Abs(Fs));
						AddKernelArgDimExplicit(Name, "Bf", ArgDType,    3, DimOut, DimState, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Wi", ArgDType,    4, DimOut, DimState, DimIn+DimState, Abs(Fs));
						AddKernelArgDimExplicit(Name, "Bi", ArgDType,    3, DimOut, DimState, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Wg", ArgDType,    4, DimOut, DimState, DimIn+DimState, Abs(Fs));
						AddKernelArgDimExplicit(Name, "Bg", ArgDType,    3, DimOut, DimState, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Wo", ArgDType,    4, DimOut, DimState, DimIn+DimState, Abs(Fs));
						AddKernelArgDimExplicit(Name, "Bo", ArgDType,    3, DimOut, DimState, Abs(Ds));
		if (ExposeSequence)		AddKernelArgDimExplicit(Name, "Hout", ArgDType,  4, NCells, NBatch, DimState, Abs(Ds));
	}

	return (Kernel!=0);
}

static int LSTM_Stack_Seq_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *LSTMKerName,

        int Ds,
        int Fs,
        ArgType_T ArgDType,
        int DynamicQuantization,

	int AlwaysReset,
	int NBatch,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic)
{
	int Ker = 0;

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	Ker = LSTM_Stack_Seq_fp16_Internal(Name, Ctrl, LSTMKerName, Ds, Fs, ArgDType, DynamicQuantization, AlwaysReset, NBatch, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic);
	if (Ker) return 1;
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);

	GenTilingDebug("\n\n=============================== Solution not found for %s: Trying PARALLELFEATURES=0 ===============================\n\n", Name);
	/* If solution not found try with ParallelFeature = 0 */
	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;
    	CNN_SetGenCtrl(&InternalCtrl, "PARALLELFEATURES", AT_OPT_VAL(0));
    	Ker = LSTM_Stack_Seq_fp16_Internal(Name, &InternalCtrl, LSTMKerName, Ds, Fs, ArgDType, DynamicQuantization, AlwaysReset, NBatch, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic);
    	return Ker;
}

static int __LSTM_Stack_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

        int Ds,
        int Fs,
        ArgType_T ArgDType,
        int DynamicQuantization,

	int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert

	)

{
        ArgType_T FilterDType = DynamicQuantization ? ARG_INT : ArgDType;
	int Log = 1;

	if (K0<1) GenTilingError("LSTM_Stack_fp16, %s, K0, At least one input is expected\n", Name, K0);
	if (K1<1) GenTilingError("LSTM_Stack_fp16, %s, K1, At least one output is expected\n", Name, K1);
	if (K0>NCells) GenTilingError("LSTM_Stack_fp16, %s, K0, Number of input should be in [1,NCells]\n", Name, K0);
	if (K1>NCells) GenTilingError("LSTM_Stack_fp16, %s, K1, Number of ouput should be in [1,NCells]\n", Name, K1);

	int ParFeat = 1;
	int PerCell = 0;
	int PerChanQuant = 0;

	char *G1_Name=0, *G2_Name=0, *G3_Name=0;
	int N1, N2, N3, N2_IO, Seq = RNN_Sequence_fp16(NCells, K0, K1, &N1, &N2, &N3, &N2_IO);
	int DimOut = PerCell?NCells:1;
	int Dynamic = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
        int IDs = 0;
	if (Ctrl) {
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
                if (Ctrl->DynamicIter) Dynamic = 1;
                if (Ctrl->InternalDataSize) IDs = Ctrl->InternalDataSize;
        }
        int FAttr = CALL_FLOAT_KER|((ArgDType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        IDs = IDs ? IDs : Ds;
	char *LSTMKerName = CNN_FindMatchingKernelAttr(KOP_LSTM, 0, ParFeat, FAttr, Ds,Fs,0,IDs,Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
        if (LSTMKerName == 0) GenTilingError("Could not find a matching basic kernel for %s with ParFeat=%d Ds=%d IDs=%d\n", Name, ParFeat, Ds, IDs);

	if (Log) {
		GenTilingDebug("LSTM, %d Cells%s, %d Batches, DimState: %d, DimIn: %d, Input Cells: %d, Output Cells: %d\n", NCells, Dynamic?" Dynamic":"", NBatch, DimState, DimIn, K0, K1);
		GenTilingDebug("Basic Kernel: %s\n", LSTMKerName);
		GenTilingDebug("Dynamic Quantizaton: %d\n", DynamicQuantization);
		GenTilingDebug("In Seq: %d, %s Seq: %d, Out Seq: %d\n", N1, N2_IO?"In/Out":"void", N2, N3);
	}
	int Ok = 1;
	if (Dynamic && !((NCells==K0 && NCells==K1) || (NCells==K0 && K1==1))) GenTilingError("LSTM with dynamic cell count is valid only for NC=K0=K1 (all in and out) or NC=K0,K1=1 (all in, single out)");

	OpenKernelGroup(Name);
	if (Dynamic) UserSymbols(3, US_Int("Revert", Revert), US_Int("DimIn", DimIn), US_Type("pFeatType", CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType)));
	if (N1>0) Ok = Ok && LSTM_Stack_Seq_fp16(G1_Name = AppendNames(Name, "G1"), Ctrl, LSTMKerName, Ds, Fs, ArgDType, DynamicQuantization,
                                                 AlwaysReset, NBatch, N1, DimState, DimIn, 1,     0,
						 1, 0, Revert, Dynamic);
	if (N2>0) Ok = Ok && LSTM_Stack_Seq_fp16(G2_Name = AppendNames(Name, "G2"), Ctrl, LSTMKerName, Ds, Fs, ArgDType, DynamicQuantization,
                                                 AlwaysReset, NBatch, N2, DimState, DimIn, N2_IO, N2_IO,
						 (N1==0), (N3==0), Revert, Dynamic && (N1==0));
	if (N3>0) Ok = Ok && LSTM_Stack_Seq_fp16(G3_Name = AppendNames(Name, "G3"), Ctrl, LSTMKerName, Ds, Fs, ArgDType, DynamicQuantization,
                                                 AlwaysReset, NBatch, N3, DimState, DimIn, 0,     1,
						 0, 1, Revert, 0);
	CloseKernelGroupNoMerge();
	if (Ok==0) return 0;

        CKernel_Arg_T **GroupCArgs;
        CKernelCall_T **GroupCCalls;
        Object_T **GroupKerArgs;

	GroupCArgs = AllocateCArgs(10 + 3*(AlwaysReset==0)+ 2*(N1!=0) + 2*(N2!=0 && N3!=0) + (Dynamic!=0) + (DynamicQuantization!=0));
	int A= 0;

	if (Dynamic)                    GroupCArgs[A++] = TCArg(CNN_ArgDataType        (4,0,0),               "NCells");
	if (!AlwaysReset)		GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),"Cinout");
	if (!AlwaysReset)		GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),"Hinout");
	if (N1!=0)			GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),  "G1O0");
        if (N1!=0)			GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),  "G1O1");
        if (N2!=0 && N3!=0)		GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),  "G2O0");
        if (N2!=0 && N3!=0)		GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),  "G2O1");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),   "Xin");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wf");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bf");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wi");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bi");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wg");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bg");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wo");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bo");
					GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),  "Hout");
	if (AlwaysReset==0)		GroupCArgs[A++] = TCArg(CNN_ArgDataType        (1,0,0),                "Reset");
	if (DynamicQuantization)        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(4,1,1,ARG_FLOAT32),  "WScales");

	GroupCCalls = AllocateCalls((N1!=0)+(N2!=0)+(N3!=0));
	A=0;
	if (Dynamic) {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(16,BindKGExpr("CArg(NCells)-1"),
							    (!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING,
							    (!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							    C_Arg("G1O0"), C_Arg("G1O1"),
							    BindKGExpr("((pFeatType)CArg(Xin))+(Revert?(DimIn*(CArg(NCells)-1)):0)"),
							    C_Arg("Wf"), C_Arg("Bf"),
							    C_Arg("Wi"), C_Arg("Bi"),
							    C_Arg("Wg"), C_Arg("Bg"),
							    C_Arg("Wo"), C_Arg("Bo"),
							    (!AlwaysReset)?C_Arg("Reset"):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(17,(N1==0)?BindKGExpr("CArg(NCells)"):AT_NO_ARG_BINDING,
							    (N1)?C_Arg("G1O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							    (N1)?C_Arg("G1O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							    (N3)?C_Arg("G2O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							    (N3)?C_Arg("G2O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							    BindKGExpr("((pFeatType)CArg(Xin))+(Revert?0:(DimIn*(CArg(NCells)-1)))"),
							    KG_ArgOper("Wf",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bf",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wi",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bi",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wg",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bg",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wo",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bo",    '+', PerCell*N1*DimState),
							    C_Arg("Hout"),
							    (!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
	} else {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(15,(!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING,
							    (!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							    C_Arg("G1O0"), C_Arg("G1O1"),
							    Revert?KG_ArgOper("Xin",   '+', (N2_IO?N2:0)*DimIn):C_Arg("Xin"),
							    C_Arg("Wf"), C_Arg("Bf"),
							    C_Arg("Wi"), C_Arg("Bi"),
							    C_Arg("Wg"), C_Arg("Bg"),
							    C_Arg("Wo"), C_Arg("Bo"),
							    (!AlwaysReset)?C_Arg("Reset"):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(16,(N1)?C_Arg("G1O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							    (N1)?C_Arg("G1O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							    (N3)?C_Arg("G2O0"):((!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING),
							    (N3)?C_Arg("G2O1"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							    Revert?C_Arg("Xin"):KG_ArgOper("Xin",   '+', N1*DimIn),
							    KG_ArgOper("Wf",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bf",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wi",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bi",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wg",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bg",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wo",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bo",    '+', PerCell*N1*DimState),
							    C_Arg("Hout"),
							    (!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
		if (N2>0&&!N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(14,C_Arg("G1O0"), C_Arg("G1O1"),
							    C_Arg("G2O0"), C_Arg("G2O1"),
							    KG_ArgOper("Wf",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bf",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wi",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bi",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wg",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bg",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wo",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bo",    '+', PerCell*N1*DimState),
							    (AlwaysReset==0)?Imm(0):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
		if (N3>0)
			GroupCCalls[A++] = UserKernelCall(G3_Name, LOC_GROUP,
						Bindings(15,(N2)?C_Arg("G2O0"):C_Arg("G1O0"),
							    (N2)?C_Arg("G2O1"):C_Arg("G1O1"),
						       	    (!AlwaysReset)?C_Arg("Cinout"):AT_NO_ARG_BINDING,
							    (!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							    KG_ArgOper("Wf",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bf",    '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Wi",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bi",    '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Wg",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bg",    '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Wo",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bo",    '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Hout",  '+', N2_IO?N2*DimState:0),
							    (!AlwaysReset)?Imm(0):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
	}

	GroupKerArgs = AllocateKerArgs(10 + (Dynamic!=0) + 3*(AlwaysReset==0) + 2*(N1!=0) + 2*(N2!=0 && N3!=0) + (DynamicQuantization!=0));
	A = 0;
	if (Dynamic)            GroupKerArgs[A++] = KerGroupArg("NCells", O_IN,              1,                                  4,       "NCells");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Cinout", O_IN|O_OUT,        NBatch*DimState,                           Abs(Ds), "Cinout");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Hinout", O_IN|O_OUT,        NBatch*DimState,                           Abs(Ds), "Hinout");
	if (N1!=0)		GroupKerArgs[A++] = KerGroupArg("G1O0",   O_IN|O_OUT|O_BUFF, NBatch*DimState,                           Abs(Ds), "G1O0");
	if (N1!=0)		GroupKerArgs[A++] = KerGroupArg("G1O1",   O_IN|O_OUT|O_BUFF, NBatch*DimState,                           Abs(Ds), "G1O1");
	
        if (N2!=0 && N3!=0)	GroupKerArgs[A++] = KerGroupArg("G2O0",   O_IN|O_OUT|O_BUFF, NBatch*DimState,                           Abs(Ds), "G2O0");
        if (N2!=0 && N3!=0)	GroupKerArgs[A++] = KerGroupArg("G2O1",   O_IN|O_OUT|O_BUFF, NBatch*DimState,                           Abs(Ds), "G2O1");
	
				GroupKerArgs[A++] = KerGroupArg("Xin",    O_IN,              NBatch*DimIn*K0,                           Abs(Ds), "Xin");
				GroupKerArgs[A++] = KerGroupArg("Wf",     O_IN,              DimOut*(DimState + DimIn)*DimState, Abs(Fs), "Wf");
				GroupKerArgs[A++] = KerGroupArg("Bf",     O_IN,              DimOut*DimState,                    Abs(Ds), "Bf");
				GroupKerArgs[A++] = KerGroupArg("Wi",     O_IN,              DimOut*(DimState + DimIn)*DimState, Abs(Fs), "Wi");
				GroupKerArgs[A++] = KerGroupArg("Bi",     O_IN,              DimOut*DimState,                    Abs(Ds), "Bi");
				GroupKerArgs[A++] = KerGroupArg("Wg",     O_IN,              DimOut*(DimState + DimIn)*DimState, Abs(Fs), "Wg");
				GroupKerArgs[A++] = KerGroupArg("Bg",     O_IN,              DimOut*DimState,                    Abs(Ds), "Bg");
				GroupKerArgs[A++] = KerGroupArg("Wo",     O_IN,              DimOut*(DimState + DimIn)*DimState, Abs(Fs), "Wo");
				GroupKerArgs[A++] = KerGroupArg("Bo",     O_IN,              DimOut*DimState,                    Abs(Ds), "Bo");
				GroupKerArgs[A++] = KerGroupArg("Hout",   O_OUT,             NBatch*K1*DimState,                        Abs(Ds), "Hout");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Reset",  O_IN,              1,                                  1,       "Reset");
	if (DynamicQuantization)GroupKerArgs[A++] = KerGroupArg("WScales",O_IN,              6,                                  4,       "WScales");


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

int LSTM_StackBatched_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,
        int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        ArgType_T ArgDType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) ArgDType = Ctrl->ArgDType;
        }
        int Ds = -2;
        if (ArgDType == ARG_FLOAT32)
                Ds = 4;
        else if ((ArgDType == ARG_IEEE16) || (ArgDType == ARG_FLOAT))
                Ds = 2;

        return __LSTM_Stack_fp16(
                Name, Ctrl,
                Ds, // Data size
                Ds, // Filter size
                ArgDType,
                0, // Dynamic quantization
                NBatch,
		NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}

int LSTM_Stack_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return LSTM_StackBatched_fp16(Name, Ctrl, 1, NCells, K0, K1, DimState, DimIn, AlwaysReset, Revert);
}

int LSTM_StackBatchedDynQ_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

        int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        ArgType_T ArgDType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) ArgDType = Ctrl->ArgDType;
        }
        int Ds = -2;
        if (ArgDType == ARG_FLOAT32)
                Ds = 4;
        else if ((ArgDType == ARG_IEEE16) || (ArgDType == ARG_FLOAT))
                Ds = 2;

        return __LSTM_Stack_fp16(
                Name, Ctrl,
                Ds, // Data size
                1, // Filter size
                ArgDType,
                1, // Dynamic quantization
		NBatch,
                NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}

int LSTM_StackDynQ_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return LSTM_StackBatchedDynQ_fp16(Name, Ctrl, 1, NCells, K0, K1, DimState, DimIn, AlwaysReset, Revert);
}

int LSTM_StackBatched_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return __LSTM_Stack_fp16(
                Name, Ctrl,
                4, // Data size
                4, // Filter size
                ARG_FLOAT32,
                0, // Dynamic quantization
		NBatch,
                NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}

int LSTM_Stack_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return LSTM_StackBatched_fp32(Name, Ctrl, 1, NCells, K0, K1, DimState, DimIn, AlwaysReset, Revert);
}

int LSTM_StackBatchedDynQ_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

        int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return __LSTM_Stack_fp16(
                Name, Ctrl,
                4, // Data size
                1, // Filter size
                ARG_FLOAT,
                1, // Dynamic quantization
		NBatch,
                NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}

int LSTM_StackDynQ_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return LSTM_StackBatchedDynQ_fp32(Name, Ctrl, 1, NCells, K0, K1, DimState, DimIn, AlwaysReset, Revert);
}

static int GRU_Stack_Seq_fp16_Internal(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *GRUKerName,

        int Ds,
        int Fs,
        ArgType_T ArgDType,
        int DynamicQuantization,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic
	)

{
        ArgType_T FilterDType = DynamicQuantization ? ARG_INT : ArgDType;
	/*      Sequences
                In:     DimIn!=0, ExposeSequence==0
                InOut:  DimIn!=0, ExposeSequence!=0
                None:   DimIn==0, ExposeSequence==0
                Out:    DimIn==0, ExposeSequence!=0
	*/
	int RD0 = Revert?SPACE_PROP(D0, SPACE_PROP_REVERT):D0;
	int ParFeat = 1;
	int PerCell = 0;
	int PerChanQuant = 0;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int TileCons=0;
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;

	unsigned int Si_Attr = O_IN|((!FirstSeq||AlwaysReset)?O_NO_LOAD:0);
	unsigned int So_Attr = O_OUT|((!LastSeq||AlwaysReset)?O_NO_STORE:0);

	unsigned char Compressed[4] = {0, 0, 0, 0};
	if (Dynamic && (Si_Attr==O_IN)) Si_Attr |= O_ALWAYS_LOAD;
	if (Ctrl) {
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
	}
	if (ParFeat) TileCons = 8;

	int Din = UseIn?DimIn:0;
	int DimOut = PerCell?NCells:1;

	LayerOp = NCells*((DimState + (UseIn?DimIn:0))*DimState*3 + DimState*3 + DimState*3);
	LayerBandwidth = Abs(Ds)*NCells*(DimState + DimIn) + Abs(Fs)*3*(DimState + DimIn)*DimState*1 + Abs(Ds)*3*(DimState);
        LayerBandwidth += Abs(Ds)*((ExposeSequence?DimState:0) + ((!FirstSeq||AlwaysReset)?0:DimState) + ((!LastSeq||AlwaysReset)?0:DimState));

	KerArgLUT_T * ILUT = 0;
	if (Compressed[1]) {
		GenTilingDebug("Adding LUT compressed\n");
		ILUT = LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80);
	}
        Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(2, Dynamic?IterFixedSpaceDynBound(D0, NCells, "NCells"):IterFixedSpace(D0, NCells), IterTiledSpace(T0)),
                TileOrientation,
                CArgs(14,
		      (Dynamic)?                  	TCArg(CNN_ArgDataType        (4,0,0),                   "NCells"):AT_NO_C_ARG,
                      (!(FirstSeq&&AlwaysReset))?	TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Sin"):AT_NO_C_ARG,
                      (!(LastSeq&&AlwaysReset))?	TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Sout"):AT_NO_C_ARG,
		      (UseIn)?				TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Xin"):AT_NO_C_ARG,

							TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wr"),
       							TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Br"),

							TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wz"),
       							TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bz"),

							TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wh"),
       							TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bwh"),
       							TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Brh"),

		      (ExposeSequence)?			TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Hout"):AT_NO_C_ARG,
		      (!AlwaysReset)?			TCArg(CNN_ArgDataType        (1,0,0),                   "Reset"):AT_NO_C_ARG,
		      (DynamicQuantization)?		TCArg(CNN_ArgDataTypeExplicit(4,1,1,ARG_FLOAT32),       "WScales"):AT_NO_C_ARG
                ),
		Calls(1,
			Call(GRUKerName, LOC_LOOP,
				Bindings(19,
					(!(FirstSeq&&AlwaysReset))?K_Arg("Sin", KER_ARG_TILE):((!(LastSeq&&AlwaysReset))?K_Arg("Sout", KER_ARG_TILE):Imm(0)),
					K_Arg("State",  KER_ARG_TILE),
					UseIn?K_Arg("Xin",  KER_ARG_TILE):Imm(0),
					Imm(DimState), Imm(DimIn),
					K_Arg("Wr",  KER_ARG_TILE), K_Arg("Br",  KER_ARG_TILE),
					K_Arg("Wz",  KER_ARG_TILE), K_Arg("Bz",  KER_ARG_TILE),
					K_Arg("Wh",  KER_ARG_TILE), K_Arg("Bwh",  KER_ARG_TILE), K_Arg("Brh",  KER_ARG_TILE),
					(ExposeSequence)?K_Arg("Hout", KER_ARG_TILE):Imm(0),
					K_Arg("Bwh", KER_ARG_TILE_H),
					K_Arg("Bwh", KER_ARG_TILE_BASE),
					K_ArgPred("Wr", KER_ARG_TILEFIRST, D0),
					K_ArgPred("Wr", KER_ARG_TILEFIRST, T0),
					AlwaysReset?(FirstSeq?Imm(1):Imm(0)):C_Arg("Reset"),
					DynamicQuantization?K_Arg("WScales", KER_ARG_TILE):AT_IGNORE_ARG_BINDING
					)
			)
		),
		KerArgs(13,
                        KerArg("State",   KerArgSpace(1,T0),    O_BUFF|O_NTILED,      		   DimState+DimIn,  1,        Abs(Ds),       0, 0, 0, ""),
			(!(FirstSeq&&AlwaysReset))?
                        KerArg("Sin",     KerArgSpace(1,T0),    Si_Attr|O_BUFF|O_NTILED,           DimState,        1,        Abs(Ds),       0, 0, 0, "Sin"):AT_NO_KER_ARG,
			(!(LastSeq&&AlwaysReset))?
			((!(FirstSeq&&AlwaysReset))?
	         KerArgAliased("Sout",    KerArgSpace(1,T0),1,  So_Attr|O_BUFF|O_NTILED,           DimState,        1,        Abs(Ds),       0, 0, 0, "Sout"):
	                KerArg("Sout",    KerArgSpace(1,T0),    So_Attr|O_BUFF|O_NTILED,           DimState,        1,        Abs(Ds),       0, 0, 0, "Sout")):AT_NO_KER_ARG,
			(UseIn)?
                        KerArg("Xin",     KerArgSpace(1,RD0),   O_IN|O_DB,                         DimIn,           1,        Abs(Ds),       0, 0, 0, "Xin"):AT_NO_KER_ARG,
			(Compressed[1])?
			KerArgC("Wr",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,       DimIn+DimState,  DimState, Abs(Fs), ILUT, 0, 0, TileCons, "Wr"):
			KerArg ("Wr",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,       DimIn+DimState,  DimState, Abs(Fs),       0, 0, TileCons, "Wr"),
			KerArg ("Br",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,                 1,               DimState, Abs(Ds),       0, 0, 0, "Br"),
			(Compressed[1])?
			KerArgC("Wz",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,       DimIn+DimState,  DimState, Abs(Fs), ILUT, 0, 0, 0, "Wz"):
			KerArg ("Wz",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,       DimIn+DimState,  DimState, Abs(Fs),       0, 0, 0, "Wz"),
			KerArg ("Bz",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,                 1,               DimState, Abs(Ds),       0, 0, 0, "Bz"),
			(Compressed[1])?
			KerArgC("Wh",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,       DimIn+DimState,  DimState, Abs(Fs), ILUT, 0, 0, 0, "Wh"):
			KerArg ("Wh",     KerArgSpace(1,T0),    O_IN|O_DB|O_CONST|O_NOREORG,       DimIn+DimState,  DimState, Abs(Fs),       0, 0, 0, "Wh"),
			KerArg ("Bwh",    KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,                 1,               DimState, Abs(Ds),       0, 0, 0, "Bwh"),
			KerArg ("Brh",    KerArgSpace(1,T0),    O_IN|O_DB|O_CONST,                 1,               DimState, Abs(Ds),       0, 0, 0, "Brh"),
			(ExposeSequence)?
                        KerArg("Hout",    KerArgSpace(2,RD0,T0),O_OUT|O_DB,                        1,               DimState, Abs(Ds),       0, 0, 0, "Hout"):AT_NO_KER_ARG,
			(DynamicQuantization)?
                        KerArg("WScales", KerArgSpace(1,T0),    O_IN|O_BUFF|O_NTILED,              6,               1,              4,       0, 0, 0, "WScales"):AT_NO_KER_ARG
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		if (!(FirstSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "Sin",  ArgDType, 2, DimState, Abs(Ds));
		if (!(LastSeq&&AlwaysReset))	AddKernelArgDimExplicit(Name, "Sout", ArgDType, 2, DimState, Abs(Ds));
		if (UseIn)			AddKernelArgDimExplicit(Name, "Xin",  ArgDType, 3, NCells, DimIn, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Wr",   FilterDType, 4, DimOut, DimState, DimIn+DimState, Abs(Fs));
						AddKernelArgDimExplicit(Name, "Br",   ArgDType, 3, DimOut, DimState, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Wz",   FilterDType, 4, DimOut, DimState, DimIn+DimState, Abs(Fs));
						AddKernelArgDimExplicit(Name, "Bz",   ArgDType, 3, DimOut, DimState, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Wh",   FilterDType, 4, DimOut, DimState, DimIn+DimState, Abs(Fs));
						AddKernelArgDimExplicit(Name, "Bwh",  ArgDType, 3, DimOut, DimState, Abs(Ds));
						AddKernelArgDimExplicit(Name, "Brh",  ArgDType, 3, DimOut, DimState, Abs(Ds));
		if (ExposeSequence)		AddKernelArgDimExplicit(Name, "Hout", ArgDType, 3, NCells, DimState, Abs(Ds));
		if (DynamicQuantization)	AddKernelArgDimExplicit(Name, "WScales", ARG_FLOAT32, 2, 6, Abs(Ds));
		if (Ctrl && (Ctrl->Filter_L3)) {
			SetKerArgInL3(Name, "Wr");
			SetKerArgInL3(Name, "Wz");
			SetKerArgInL3(Name, "Wh");
		}

	}

	return (Kernel!=0);
}

static int GRU_Stack_Seq_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,
	char *GRUKerName,

        int Ds,
        int Fs,
        ArgType_T ArgDType,
        int DynamicQuantization,

	int AlwaysReset,
	int NCells,
	int DimState,
	int DimIn,
	int UseIn,
	int ExposeSequence,
	int FirstSeq,
	int LastSeq,
	int Revert,
	int Dynamic)
{
	int Ker = 0;

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	Ker = GRU_Stack_Seq_fp16_Internal(Name, Ctrl, GRUKerName, Ds, Fs, ArgDType, DynamicQuantization, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic);
	if (Ker) return 1;
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);

	GenTilingDebug("\n\n=============================== Solution not found for %s: Trying PARALLELFEATURES=0 ===============================\n\n", Name);
	/* If solution not found try with ParallelFeature = 0 */
	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;
    	CNN_SetGenCtrl(&InternalCtrl, "PARALLELFEATURES", AT_OPT_VAL(0));
    	Ker = GRU_Stack_Seq_fp16_Internal(Name, &InternalCtrl, GRUKerName, Ds, Fs, ArgDType, DynamicQuantization, AlwaysReset, NCells, DimState, DimIn, UseIn, ExposeSequence, FirstSeq, LastSeq, Revert, Dynamic);
    	return Ker;
}


static int __GRU_Stack_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,
        int Ds,
        int Fs,
        ArgType_T ArgDType,
        int DynamicQuantization,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)

{
        ArgType_T FilterDType = DynamicQuantization ? ARG_INT : ArgDType;
	int Log = 1;

	if (K0<1) GenTilingError("GRU_Stack_fp16, %s, K0, At least one input is expected\n", Name, K0);
	if (K1<1) GenTilingError("GRU_Stack_fp16, %s, K1, At least one output is expected\n", Name, K1);
	if (K0>NCells) GenTilingError("GRU_Stack_fp16, %s, K0, Number of input should be in [1,NCells]\n", Name, K0);
	if (K1>NCells) GenTilingError("GRU_Stack_fp16, %s, K1, Number of ouput should be in [1,NCells]\n", Name, K1);

	int ParFeat = 1;
	int PerCell = 0;
	int PerChanQuant = 0;

	char *G1_Name=0, *G2_Name=0, *G3_Name=0;
	int N1, N2, N3, N2_IO, Seq = RNN_Sequence_fp16(NCells, K0, K1, &N1, &N2, &N3, &N2_IO);

	int DimOut = PerCell?NCells:1;
        int Dynamic = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
        int IDs = 0;
	if (Ctrl) {
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
                if (Ctrl->DynamicIter) Dynamic = 1;
                if (Ctrl->InternalDataSize) IDs = Ctrl->InternalDataSize;
        }

        int FAttr = CALL_FLOAT_KER|((ArgDType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        IDs = IDs ? IDs : Ds;
	char *GRUKerName = CNN_FindMatchingKernelAttr(KOP_GRU, 0, ParFeat, FAttr, Ds,Fs,0,IDs,Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
        if (GRUKerName == 0) GenTilingError("Could not find a matching basic kernel for %s with ParFeat=%d Ds=%d IDs=%d\n", Name, ParFeat, Ds, IDs);

	if (Log) {
		GenTilingDebug("GRU, %d Cells%s, DimState: %d, DimIn: %d, Input Cells: %d, Output Cells: %d\n", NCells, Dynamic?" Dynamic":"", DimState, DimIn, K0, K1);
		GenTilingDebug("Basic Kernel: %s\n", GRUKerName);
		GenTilingDebug("In Seq: %d, %s Seq: %d, Out Seq: %d\n", N1, N2_IO?"In/Out":"void", N2, N3);
	}
	int Ok = 1;
	if (Dynamic && !((NCells==K0 && NCells==K1) || (NCells==K0 && K1==1))) GenTilingError("GRU with dynamic cell count is valid only for NC=K0=K1 (all in and out) or NC=K0,K1=1 (all in, single out)");
	OpenKernelGroup(Name);
	if (Dynamic) UserSymbols(3, US_Int("Revert", Revert), US_Int("DimIn", DimIn), US_Type("pFeatType", CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType)));
	if (N1>0) Ok = Ok && GRU_Stack_Seq_fp16(G1_Name = AppendNames(Name, "G1"), Ctrl, GRUKerName, Ds, Fs, ArgDType, DynamicQuantization,
                                                AlwaysReset, N1, DimState, DimIn, 1,     0,
		                                1, 0, Revert, Dynamic);
	if (N2>0) Ok = Ok && GRU_Stack_Seq_fp16(G2_Name = AppendNames(Name, "G2"), Ctrl, GRUKerName, Ds, Fs, ArgDType, DynamicQuantization,
                                                AlwaysReset, N2, DimState, DimIn, N2_IO, N2_IO,
		                                (N1==0), (N3==0), Revert, Dynamic && (N1==0));
	if (N3>0) Ok = Ok && GRU_Stack_Seq_fp16(G3_Name = AppendNames(Name, "G3"), Ctrl, GRUKerName, Ds, Fs, ArgDType, DynamicQuantization,
                                                AlwaysReset, N3, DimState, DimIn, 0,     1,
		                                0, 1, Revert, 0);
	CloseKernelGroupNoMerge();
	if (Ok==0) return 0;

        CKernel_Arg_T **GroupCArgs;
        CKernelCall_T **GroupCCalls;
        Object_T **GroupKerArgs;

	GroupCArgs = AllocateCArgs(9 + (N1!=0) + (N2!=0 && N3!=0) + 2*(AlwaysReset==0) + (Dynamic!=0) + (DynamicQuantization!=0));
	int A= 0;

	if (Dynamic)            GroupCArgs[A++] = TCArg(CNN_ArgDataType        (4,0,0),                   "NCells");
	if (!AlwaysReset)	GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Hinout");
        if (N1!=0)		GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "G1O");
        if (N2!=0 && N3!=0)	GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "G2O");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Xin");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wr");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Br");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wz");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bz");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterDType), "Wh");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Bwh");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Brh");
				GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,ArgDType),    "Hout");
	if (!AlwaysReset)	GroupCArgs[A++] = TCArg(CNN_ArgDataType        (1,0,0),                   "Reset");
	if (DynamicQuantization)GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(4,1,1,ARG_FLOAT32),       "WScales");

	GroupCCalls = AllocateCalls((N1!=0)+(N2!=0)+(N3!=0));
	A=0;
	if (Dynamic) {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(13,BindKGExpr("CArg(NCells)-1"),
							    (!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							    C_Arg("G1O"),
							    BindKGExpr("((pFeatType)CArg(Xin))+(Revert?(DimIn*(CArg(NCells)-1)):0)"),
							    C_Arg("Wr"), C_Arg("Br"),
							    C_Arg("Wz"), C_Arg("Bz"),
							    C_Arg("Wh"), C_Arg("Bwh"), C_Arg("Brh"),
							    (AlwaysReset==0)?C_Arg("Reset"):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(14,(N1==0)?BindKGExpr("CArg(NCells)"):AT_NO_ARG_BINDING,
							    (N1)?C_Arg("G1O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
	                                                    (N3)?C_Arg("G2O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							    BindKGExpr("((pFeatType)CArg(Xin))+(Revert?0:(DimIn*(CArg(NCells)-1)))"),
							    KG_ArgOper("Wr",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Br",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wz",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bz",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wh",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bwh",   '+', PerCell*N1*DimState),
							    KG_ArgOper("Brh",   '+', PerCell*N1*DimState),
							    C_Arg("Hout"),
							    (!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							)
					);
	} else {
		if (N1>0)
			GroupCCalls[A++] = UserKernelCall(G1_Name, LOC_GROUP,
						Bindings(12,(!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							    C_Arg("G1O"),
							    Revert?KG_ArgOper("Xin",   '+', (N2_IO?N2:0)*DimIn):C_Arg("Xin"),
							    C_Arg("Wr"), C_Arg("Br"),
							    C_Arg("Wz"), C_Arg("Bz"),
							    C_Arg("Wh"), C_Arg("Bwh"), C_Arg("Brh"),
							    (AlwaysReset==0)?C_Arg("Reset"):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							    )
						);
		if (N2>0&&N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(13,(N1)?C_Arg("G1O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
	                                                    (N3)?C_Arg("G2O"):((!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING),
							    Revert?C_Arg("Xin"):KG_ArgOper("Xin",   '+', N1*DimIn),
							    KG_ArgOper("Wr",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Br",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wz",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bz",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wh",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bwh",   '+', PerCell*N1*DimState),
							    KG_ArgOper("Brh",   '+', PerCell*N1*DimState),
							    C_Arg("Hout"),
							    (!AlwaysReset)?((N1==0)?C_Arg("Reset"):Imm(0)):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							)
					);
		if (N2>0&&!N2_IO)
			GroupCCalls[A++] = UserKernelCall(G2_Name, LOC_GROUP,
						Bindings(11,C_Arg("G1O"),
	                                                    C_Arg("G2O"),
							    KG_ArgOper("Wr",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Br",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wz",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bz",    '+', PerCell*N1*DimState),
							    KG_ArgOper("Wh",    '+', PerCell*N1*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bwh",   '+', PerCell*N1*DimState),
							    KG_ArgOper("Brh",   '+', PerCell*N1*DimState),
							    (!AlwaysReset)?Imm(0):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							)
					);
		if (N3>0)
			GroupCCalls[A++] = UserKernelCall(G3_Name, LOC_GROUP,
						Bindings(12,(N2)?C_Arg("G2O"):C_Arg("G1O"),
							    (!AlwaysReset)?C_Arg("Hinout"):AT_NO_ARG_BINDING,
							    KG_ArgOper("Wr",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							    KG_ArgOper("Br",    '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Wz",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bz",    '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Wh",    '+', PerCell*(N1+N2)*(DimState+DimIn)*DimState),
							    KG_ArgOper("Bwh",   '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Brh",   '+', PerCell*(N1+N2)*DimState),
							    KG_ArgOper("Hout",  '+', N2_IO?N2*DimState:0),
							    (!AlwaysReset)?Imm(0):AT_NO_ARG_BINDING,
                                                            DynamicQuantization?C_Arg("WScales"):AT_NO_ARG_BINDING
							)
					);
	}

	GroupKerArgs = AllocateKerArgs(10 + (Dynamic!=0) + (N1!=0) + (N2!=0 && N3!=0) + 2*(AlwaysReset==0) + (DynamicQuantization!=0));
	A = 0;
	if (Dynamic)            GroupKerArgs[A++] = KerGroupArg("NCells", O_IN,              1,                                  4,       "NCells");
	if (!AlwaysReset)	GroupKerArgs[A++] = KerGroupArg("Hinout", O_IN|O_OUT,        DimState,                           Abs(Ds), "Hinout");
        if (N1!=0)		GroupKerArgs[A++] = KerGroupArg("G1O",    O_IN|O_OUT|O_BUFF, DimState,                           Abs(Ds), "G1O");
        if (N2!=0 && N3!=0)	GroupKerArgs[A++] = KerGroupArg("G2O",    O_IN|O_OUT|O_BUFF, DimState,                           Abs(Ds), "G2O");
				GroupKerArgs[A++] = KerGroupArg("Xin",    O_IN,              DimIn*K0,                           Abs(Ds), "Xin");
				GroupKerArgs[A++] = KerGroupArg("Wr",     O_IN,              DimOut*(DimState + DimIn)*DimState, Abs(Fs), "Wr");
				GroupKerArgs[A++] = KerGroupArg("Br",     O_IN,              DimOut*DimState,                    Abs(Ds), "Br");
				GroupKerArgs[A++] = KerGroupArg("Wz",     O_IN,              DimOut*(DimState + DimIn)*DimState, Abs(Fs), "Wz");
				GroupKerArgs[A++] = KerGroupArg("Bz",     O_IN,              DimOut*DimState,                    Abs(Ds), "Bz");
				GroupKerArgs[A++] = KerGroupArg("Wh",     O_IN,              DimOut*(DimState + DimIn)*DimState, Abs(Fs), "Wh");
				GroupKerArgs[A++] = KerGroupArg("Bwh",    O_IN,              DimOut*DimState,                    Abs(Ds), "Bwh");
				GroupKerArgs[A++] = KerGroupArg("Brh",    O_IN,              DimOut*DimState,                    Abs(Ds), "Brh");
				GroupKerArgs[A++] = KerGroupArg("Hout",   O_OUT,             DimState*K1,                        Abs(Ds), "Hout");
	if (!AlwaysReset)       GroupKerArgs[A++] = KerGroupArg("Reset",  O_IN,              1,                                  1,       "Reset");
	if (DynamicQuantization)GroupKerArgs[A++] = KerGroupArg("WScales",O_IN,              6,                                  4,       "WScales");

	KernelGroup_T *UKGroup = UserKernelGroupK(
                Name,
                1,
                GroupCArgs,
                0,
                GroupCCalls,
                GroupKerArgs
        );
	if (UKGroup) {
		if (Ctrl && (Ctrl->Filter_L3)) {
			SetKerArgInL3(Name, "Wr");
			SetKerArgInL3(Name, "Wz");
			SetKerArgInL3(Name, "Wh");
		}
	}
	return (UKGroup!=0);
}

int GRU_Stack_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        ArgType_T ArgDType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) ArgDType = Ctrl->ArgDType;
        }
        int Ds = -2;
        if (ArgDType == ARG_FLOAT32)
                Ds = 4;
        else if ((ArgDType == ARG_IEEE16) || (ArgDType == ARG_FLOAT))
                Ds = 2;

        return __GRU_Stack_fp16(
                Name, Ctrl,
                Ds, // Data size
                Ds, // Filter size
                ArgDType,
                0, // Dynamic quantization
                NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}

int GRU_StackDynQ_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        ArgType_T ArgDType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) ArgDType = Ctrl->ArgDType;
        }
        int Ds = -2;
        if (ArgDType == ARG_FLOAT32)
                Ds = 4;
        else if ((ArgDType == ARG_IEEE16) || (ArgDType == ARG_FLOAT))
                Ds = 2;

        return __GRU_Stack_fp16(
                Name, Ctrl,
                Ds, // Data size
                1, // Filter size
                ArgDType,
                1, // Dynamic quantization
                NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}

int GRU_Stack_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return __GRU_Stack_fp16(
                Name, Ctrl,
                4, // Data size
                4, // Filter size
                ARG_FLOAT32,
                0, // Dynamic quantization
                NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}

int GRU_StackDynQ_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	)
{
        return __GRU_Stack_fp16(
                Name, Ctrl,
                4, // Data size
                1, // Filter size
                ARG_FLOAT,
                1, // Dynamic quantization
                NCells,
                K0,
                K1,
                DimState,
                DimIn,
                AlwaysReset,
                Revert
        );
}
