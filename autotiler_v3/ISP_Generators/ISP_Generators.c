/*
 * Copyright (C) 2017 GreenWaves Technologies
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD license.  See the LICENSE file for details.
 *
 */

#include <stdint.h>
#include <stdio.h>
#include "AutoTilerLib.h"
#include "ISP_Generators.h"

#define D0	KER_ITER_D0
#define D1	KER_ITER_D1
#define D2	KER_ITER_D2
#define D3	KER_ITER_D3
#define T0	KER_ITER_TILE0
#define T1	KER_ITER_TILE1
#define T2	KER_ITER_TILE2


void LoadISPLibrary()
{

	LibKernel("KerWB_hist_prolog_HWC", CALL_PARALLEL,
		CArgs(3,
			TCArg("unsigned int * __restrict__", "R_hist"),
			TCArg("unsigned int * __restrict__", "G_hist"),
			TCArg("unsigned int * __restrict__", "B_hist")
			),
		"KerWB_hist_prolog_HWC_ArgT",
		NULL
	); 

	LibKernel("KerWB_hist_HWC", CALL_PARALLEL,
		CArgs(6,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int* __restrict__", "R_hist"),
			TCArg("unsigned int* __restrict__", "G_hist"),
			TCArg("unsigned int* __restrict__", "B_hist")
			),
		"KerWB_hist_HWC_ArgT",
		NULL
	);

	LibKernel("KerWB_hist_epilog_HWC", CALL_SEQUENTIAL_STRUCT,
		CArgs(9,
			TCArg("unsigned char ", "Percentile"),
			TCArg("unsigned int* __restrict__", "R_hist"),
			TCArg("unsigned int* __restrict__", "G_hist"),
			TCArg("unsigned int* __restrict__", "B_hist"),
			TCArg("unsigned char*", "R_norm"),
			TCArg("unsigned char*", "G_norm"),
			TCArg("unsigned char*", "B_norm"),
			TCArg("unsigned int", "IMG_W"),
			TCArg("unsigned int", "IMG_H")
			),
		"KerWB_hist_epilog_HWC_ArgT",
		NULL
	);

	LibKernel("KerWB_norm_HWC", CALL_PARALLEL,
		CArgs(6,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char*", "R_norm"),
			TCArg("unsigned char*", "G_norm"),
			TCArg("unsigned char*", "B_norm")
			),
		"KerWB_norm_HWC_ArgT",
		NULL
	);
	LibKernel("KerWB_norm_HWC_L3", CALL_PARALLEL,
		CArgs(7,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char*", "R_norm"),
			TCArg("unsigned char*", "G_norm"),
			TCArg("unsigned char*", "B_norm")
			),
		"KerWB_norm_HWC_ArgT",
		NULL
	);
	

	LibKernel("KerDeMosaic_CHW_BGGR", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_ArgT",
		NULL
	);	
	LibKernel("KerDeMosaic_CHW_BGGR_16bit", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_16bit_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_CHW_RGGB", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_CHW_RGGB_16bit", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_CHW_GBRG", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_CHW_GBRG_16bit", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_CHW_GRBG", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_CHW_GRBG_16bit", CALL_PARALLEL,
		CArgs(8,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned char * __restrict__", "Out0"),
			TCArg("unsigned char * __restrict__", "Out1"),
			TCArg("unsigned char * __restrict__", "Out2"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_CHW_ArgT",
		NULL
	);

	
	LibKernel("KerDeMosaic_HWC_BGGR", CALL_PARALLEL,
		CArgs(6,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_HWC_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_HWC_BGGR_16bit", CALL_PARALLEL,
		CArgs(7,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast"),
			TCArg("unsigned char", "inputValueBits")
			),
		"KerDeMosaic_HWC_16bit_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_HWC_RGGB", CALL_PARALLEL,
		CArgs(6,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_HWC_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_HWC_RGGB_16bit", CALL_PARALLEL,
		CArgs(7,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast"),
			TCArg("unsigned char", "inputValueBits")
			),
		"KerDeMosaic_HWC_16bit_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_HWC_GBRG", CALL_PARALLEL,
		CArgs(6,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_HWC_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_HWC_GBRG_16bit", CALL_PARALLEL,
		CArgs(7,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast"),
			TCArg("unsigned char", "inputValueBits")
			),
		"KerDeMosaic_HWC_16bit_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_HWC_GRBG", CALL_PARALLEL,
		CArgs(6,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast")
			),
		"KerDeMosaic_HWC_ArgT",
		NULL
	);

	LibKernel("KerDeMosaic_HWC_GRBG_16bit", CALL_PARALLEL,
		CArgs(7,
			TCArg("unsigned short * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out"),
			TCArg("unsigned int", "isTileFirst"),
			TCArg("unsigned int", "isTileLast"),
			TCArg("unsigned char", "inputValueBits")
			),
		"KerDeMosaic_HWC_16bit_ArgT",
		NULL
	);

	LibKernel("KerDeMosaicAndResizeGRBG", CALL_PARALLEL,
		CArgs(4,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out")
			),
		"KerDeMosaicAndResize_ArgT",
		NULL
	);

	LibKernel("KerDeMosaicAndResizeGBRG", CALL_PARALLEL,
		CArgs(4,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out")
			),
		"KerDeMosaicAndResize_ArgT",
		NULL
	);

	LibKernel("KerDeMosaicAndResizeBGGR", CALL_PARALLEL,
		CArgs(4,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out")
			),
		"KerDeMosaicAndResize_ArgT",
		NULL
	);

	LibKernel("KerDeMosaicAndResizeRGGB", CALL_PARALLEL,
		CArgs(4,
			TCArg("unsigned char * __restrict__", "In"),
			TCArg("unsigned int", "W"),
			TCArg("unsigned int", "H"),
			TCArg("unsigned char * __restrict__", "Out")
			),
		"KerDeMosaicAndResize_ArgT",
		NULL
	);
}

static int GenerateWB_HWC_Internal(char *Name, unsigned int Width, unsigned int Height, char InOut_L3, int Percentile){

	int in_l=1,out_l=3;

	//if(In_L3 || Out_L3){ printf("IO in L3 not yet implemented"); return -1;}

	int InOutL3 = InOut_L3?O_L2DB:0;

	char *BodyName_ker0 = AppendNames(Name, "Histogram");
	char *BodyName_ker1 = AppendNames(Name, "Norm");
	
	char *KerNameHistogram_prolog = "KerWB_hist_prolog_HWC";
	char *KerNameHistogram        = "KerWB_hist_HWC";
	char *KerNameHistogram_epilog = "KerWB_hist_epilog_HWC";
	char *KerNameNormalization    = InOut_L3?"KerWB_norm_HWC_L3":"KerWB_norm_HWC";

	int k_idx=0;
	Object_T **PKerArgs_ker0 = AllocateKerArgs(7);
	//RGB norm are at the beginning since they are locals to the two kernels in the group. 
	//Don't move them since they rely on memory addesses to be properly accesed by the two kernels in the group
	PKerArgs_ker0[k_idx++] = KerArg("R_norm",     KerArgSpace(1,T0), O_BUFF | O_NTILED, 1,   1,  1,  0, 0, 0, "");
	PKerArgs_ker0[k_idx++] = KerArg("G_norm",     KerArgSpace(1,T0), O_BUFF | O_NTILED, 1,   1,  1,  0, 0, 0, "");
	PKerArgs_ker0[k_idx++] = KerArg("B_norm",     KerArgSpace(1,T0), O_BUFF | O_NTILED, 1,   1,  1,  0, 0, 0, "");
	PKerArgs_ker0[k_idx++] = KerArg("In",         KerArgSpace(1,T0), O_IN | O_DB | InOutL3 ,  Width, Height, 3,  0, 0, 8, "In");
	PKerArgs_ker0[k_idx++] = KerArg("R_hist",     KerArgSpace(1,T0), O_BUFF | O_NTILED, 8, 256,  4,  0, 0, 0, "");
	PKerArgs_ker0[k_idx++] = KerArg("G_hist",     KerArgSpace(1,T0), O_BUFF | O_NTILED, 8, 256,  4,  0, 0, 0, "");
	PKerArgs_ker0[k_idx++] = KerArg("B_hist",     KerArgSpace(1,T0), O_BUFF | O_NTILED, 8, 256,  4,  0, 0, 0, "");

	Object_T **PKerArgs_ker1 = AllocateKerArgs(5);
	k_idx=0;
	//RGB norm are at the beginning since they are locals to the two kernels in the group. 
	PKerArgs_ker1[k_idx++] = KerArg("R_norm",     KerArgSpace(1,T0),  O_BUFF | O_NTILED, 1, 1,  1,  0, 0, 0, "");
	PKerArgs_ker1[k_idx++] = KerArg("G_norm",     KerArgSpace(1,T0),  O_BUFF | O_NTILED, 1, 1,  1,  0, 0, 0, "");
	PKerArgs_ker1[k_idx++] = KerArg("B_norm",     KerArgSpace(1,T0),  O_BUFF | O_NTILED, 1, 1,  1,  0, 0, 0, "");
        PKerArgs_ker1[k_idx++] = KerArg("In",         KerArgSpace(1,T0),   O_IN  | O_DB | InOutL3,  Width, Height, 3,  0, 0, 8, "In");
        PKerArgs_ker1[k_idx++] = KerArgAliased("Out", KerArgSpace(1,T0),3, O_OUT | O_DB | InOutL3,  Width, Height, 3,  0, 0, 0, "Out");

    UserSymbols(1, US_Int("Percentile", Percentile));

	OpenKernelGroup(Name);

        Kernel_T *Kernel;
	Kernel = UserKernel(BodyName_ker0,
                KernelIterSpace(2, IterTiledSpace(T0),IterParSpace(D0,1,1)),
                TILE_HOR,
                CArgs(2,
                        TCArg(CNN_ArgDataTypeUns(1,1,1),"In"),
                        Percentile==0?TCArg(CNN_ArgDataTypeUns(1,0,0),"Percentile"):AT_NO_C_ARG
                ),
                Calls(3,
                        Call(KerNameHistogram_prolog, LOC_LOOP_PROLOG,
                                Bindings(3,
                                        K_Arg("R_hist",    KER_ARG), /* Histogram R buffer */
                                        K_Arg("G_hist",    KER_ARG), /* Histogram G buffer */
                                        K_Arg("B_hist",    KER_ARG)	 /* Histogram B buffer */
                                )
                        ),
                        Call(KerNameHistogram, LOC_LOOP,
                                Bindings(6,
                                        K_Arg("In",    KER_ARG_TILE),	/* Input tile */
                                        K_Arg("In",  KER_ARG_TILE_W),   /* tile width */
                                        K_Arg("In",  KER_ARG_TILE_H),	/* tile height */
                                        K_Arg("R_hist",    KER_ARG),	/* Red   histogram */
                                        K_Arg("G_hist",    KER_ARG),	/* Green histogram */
                                        K_Arg("B_hist",    KER_ARG)    /* Blue  histogram */
                                )
                        ),
                        Call(KerNameHistogram_epilog, LOC_LOOP_EPILOG,
                                Bindings(9,
                                        Percentile?
                                        BindKExpr("Percentile"):C_Arg("Percentile"),	        /* Input percentile */
                                        K_Arg("R_hist",    KER_ARG),	/* Red   histogram */
                                        K_Arg("G_hist",    KER_ARG),	/* Green histogram */
                                        K_Arg("B_hist",    KER_ARG),    /* Blue  histogram */
                                        K_Arg("R_norm",    KER_ARG),	/* Red   normalization value */
                                        K_Arg("G_norm",    KER_ARG),	/* Green normalization value */
                                        K_Arg("B_norm",    KER_ARG),	/* Blue  normalization value */
                                        K_Arg("In",   KER_ARG_W),
                                        K_Arg("In",   KER_ARG_H)
                                )
                        )
                ),
                PKerArgs_ker0
	);
	if (Kernel) {
		AddKernelInfos(BodyName_ker0, AT_KERINFO_OPER, Width * Height * 3 + 256*8*3, 0);
		AddKernelInfos(BodyName_ker0, AT_KERINFO_BANDWIDTH, Width * Height * 3, 0);
        }
	Kernel = UserKernel(BodyName_ker1,
                KernelIterSpace(1, IterTiledSpace(T0)),
                TILE_HOR,
                CArgs(2,
                        TCArg(CNN_ArgDataTypeUns(1,1,1),"In"),
                        TCArg(CNN_ArgDataTypeUns(1,1,1),"Out")
                ),
                Calls(1,
                        Call(KerNameNormalization, LOC_LOOP,
                                Bindings(7,
                                        K_Arg("In", KER_ARG_TILE),	     /* Input tile */
                                        InOut_L3?K_Arg("Out", KER_ARG_TILE):KER_ARG_NONE,	     /* Output tile */
                                        K_Arg("In",   KER_ARG_TILE_W),   /* tile width */
                                        K_Arg("In",   KER_ARG_TILE_H),	 /* tile height */
                                        K_Arg("R_norm", KER_ARG),	 /* Red   channel norm factor */
                                        K_Arg("G_norm", KER_ARG),	 /* Green channel norm factor */
                                        K_Arg("B_norm", KER_ARG)	 /* Blue  channel norm factor */
                                )
                        )
                ),
                PKerArgs_ker1
	);
	if (Kernel) {
		AddKernelInfos(BodyName_ker1, AT_KERINFO_OPER, Width * Height * 3, 0);
		AddKernelInfos(BodyName_ker1, AT_KERINFO_BANDWIDTH, Width * Height * 3 * 2, 0);
        }

	CloseKernelGroup();
	CKernel_Arg_T **KCArgs = AllocateCArgs(2 + (Percentile == 0 ? 1 : 0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Out");
        if (Percentile == 0)
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,0,0), "Percentile");

	Object_T **KArgs = AllocateKerArgs(2 + (Percentile == 0 ? 1 : 0));
	int Ka=0;
	KArgs[Ka++] = KerGroupArg("In",  O_IN,  Width*Height,3, "In");
	KArgs[Ka++] = KerGroupArg("Out",  O_OUT,  Width*Height,3, "Out");
        if (Percentile == 0)
	KArgs[Ka++] = KerGroupArg("Percentile",  O_IN ,  1,1, "Percentile");

	KernelGroup_T *UKG = UserKernelGroupK(Name,1,
                KCArgs, 0,
                Calls(2,
                        UserKernelCall(BodyName_ker0, LOC_GROUP,
                                Bindings(2,
                                        C_Arg("In"),
                                        Percentile?AT_NO_ARG_BINDING:C_Arg("Percentile")
                                )
                        ),
                        UserKernelCall(BodyName_ker1, LOC_GROUP,
                                Bindings(2,
                                        C_Arg("In"),
                                        C_Arg("Out")
                                )
                        )
                ),
                KArgs
        );
        UKG->Flags = KERNEL_FLAGS_DO_NOT_EXPAND_UKGROUP;

	return 0;
}

int GenerateWB_HWC(char *Name, unsigned int Width, unsigned int Height, char InOut_L3){
        return GenerateWB_HWC_Internal(Name, Width, Height, InOut_L3, 0);
}

int GenerateWBPercentile_HWC(char *Name, unsigned int Width, unsigned int Height, char InOut_L3, int Percentile){
        return GenerateWB_HWC_Internal(Name, Width, Height, InOut_L3, Percentile);
}


// Types of kernels are based on bayer filter first 4 pixel block:
// 
// IE for KerDeMosaicGRBG:
// *************************
// * Green *  Red  *  ...  *
// *************************
// * Blue  * Green *  ...  *
// *************************
// *  ...  *  ...  *  ...  *


int GenerateDeMosaic_OutCHW(char *Name, unsigned int Width, unsigned int Height, int In_DataSize, char In_L3,char Out_L3,BayerOrder_t bt){
	
	int in_l=1,out_l=3;
	char *KerName;
	char *KerTypeName;	

	if(Width%2!=0 || Height%2!=0){
		GenTilingError("GenerateDeMosaic_OutCHW needs dimension to be even...\n");
			return -1;
	}

	char *BodyName = AppendNames(Name, "Body");
	switch (bt){
		case BGGR:
			KerName = "KerDeMosaic_CHW_BGGR";
			break;
		case RGGB:
			KerName = "KerDeMosaic_CHW_RGGB";
			break;
		case GBRG:
			KerName = "KerDeMosaic_CHW_GBRG";
			break;
		case GRBG:
			KerName = "KerDeMosaic_CHW_GRBG";
			break;
		default:
			GenTilingError("Demosacing Order not implemented...\n");
			return -1;
	}
	if(In_DataSize==sizeof(int8_t)){
		KerTypeName="unsigned char *";
	}
	else if(In_DataSize==sizeof(int16_t)){
		KerTypeName="unsigned short *";
		KerName = AppendNames(KerName, "_16bit");
		BodyName = AppendNames(BodyName, "_16bit");
	}

	//if(In_L3 || Out_L3){ printf("IO in L3 not yet implemented"); return -1;}
	int InL3 = In_L3?O_L2DB:0;
	int OutL3 = Out_L3?O_L2DB:0;

	Object_T **PKerArgs = AllocateKerArgs(4);
	PKerArgs[0] = KerArg("In",   KerArgSpace(1,T0), O_IN  | O_DB | InL3,  Width, Height, In_DataSize, 1, 0, 0, "In"); //Preferred tile size 2 what about the 1 there? should I remove?
	PKerArgs[1] = KerArg("Out0", KerArgSpace(1,T0), O_OUT | O_DB | OutL3, Width, Height,  1,  0, 0, 2, "Out0");
	PKerArgs[2] = KerArg("Out1", KerArgSpace(1,T0), O_OUT | O_DB | OutL3, Width, Height,  1,  0, 0, 0, "Out1");
	PKerArgs[3] = KerArg("Out2", KerArgSpace(1,T0), O_OUT | O_DB | OutL3, Width, Height,  1,  0, 0, 0, "Out2"); // what if 4,0,0,0 because of 4 simulataneous output?
	
	OpenKernelGroup(Name);

	UserKernel(BodyName,
			KernelIterSpace(1, IterTiledSpace(T0)),
			TILE_HOR,
			CArgs(4, TCArg(KerTypeName,"In"),
					 TCArg(CNN_ArgDataTypeUns(1,1,1),"Out0"),
					 TCArg(CNN_ArgDataTypeUns(1,1,1),"Out1"),
					 TCArg(CNN_ArgDataTypeUns(1,1,1),"Out2")
				 ),
			Calls(1,
				Call(KerName, LOC_LOOP,
					Bindings(8,
						K_Arg("In", KER_ARG_TILE),	/* Input tile */
						K_Arg("Out0", KER_ARG_TILE),	/* Output tile */
						K_Arg("Out1", KER_ARG_TILE),	/* Output tile */
						K_Arg("Out2", KER_ARG_TILE),	/* Output tile */
						K_Arg("Out0", KER_ARG_TILE_W), /* tile width */
						K_Arg("Out0", KER_ARG_TILE_H),	 /* tile height */
						K_Arg("Out0", KER_ARG_TILELAST ),
						K_Arg("Out0", KER_ARG_TILEFIRST)
						)
				    )
			     ),
			PKerArgs
		  );
	//AddKernelInfos(BodyName, AT_KERINFO_OPER, LayerOp, 0);
	//AddKernelInfos(BodyName, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
	AddKernelArgDim(BodyName, "In",   4, 1, Height, Width, 1);
	AddKernelArgDim(BodyName, "Out0", 4, 1, Height, Width, 1);
	AddKernelArgDim(BodyName, "Out1", 4, 1, Height, Width, 1);
	AddKernelArgDim(BodyName, "Out2", 4, 1, Height, Width, 1);
	CloseKernelGroup();
	CKernel_Arg_T **KCArgs = AllocateCArgs(2);
	int Ca=0;
	KCArgs[Ca++] = TCArg(KerTypeName, "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Out");
	Object_T **KArgs = AllocateKerArgs(7);
	int Ka=0;
	KArgs[Ka++] = KerGroupArg("In",     O_IN,  Width*Height*1,1, "In");
	KArgs[Ka++] = KerGroupArg("Out",    O_OUT, Width*Height*3,1, "Out");
	UserKernelGroup(Name,
			KCArgs,
			Calls(1,
				UserKernelCall(BodyName, LOC_GROUP,
					Bindings(4,
						C_Arg("In"),
						C_ArgPlusImmOffset("Out", 0),
						C_ArgPlusImmOffset("Out", Height * Width),
						C_ArgPlusImmOffset("Out", Height * Width * 2)

						)
					)
			     )
		       );


	return 0;
}

static int GenerateDeMosaic_OutHWC_Internal(char *Name, unsigned int Width, unsigned int Height, int In_DataSize, char In_L3,char Out_L3,BayerOrder_t bt,unsigned int ValueBits){
	char *KerName;
	char *KerTypeName;	

	if(Width%2!=0 || Height%2!=0){
		GenTilingError("Simple_DeMosaic_Resize needs dimension to be even...\n");
			return -1;
	}

	switch (bt){
		case GRBG:
			KerName = "KerDeMosaic_HWC_GRBG";
			break;
		case GBRG:
			KerName = "KerDeMosaic_HWC_GBRG";
			break;
		case BGGR:
			KerName = "KerDeMosaic_HWC_BGGR";
			break;
		case RGGB:
			KerName = "KerDeMosaic_HWC_RGGB";
			break;
		
		default:
			GenTilingError("Demosacing Order not implemented...\n");
			return -1;
	}


	if(In_DataSize==sizeof(int8_t)){
		KerTypeName="unsigned char *";
	}
	else if(In_DataSize==sizeof(int16_t)){
		KerTypeName="unsigned short *";
		KerName = AppendNames(KerName, "_16bit");
		UserSymbols(1, US_Int("ValueBits", ValueBits));
	}
	else if(In_DataSize>=sizeof(int32_t)){
		GenTilingError("32 bit or higher input data size not implemented...\n");
		return -1;
	}

	int InL3 = In_L3?O_L2DB:0;
	int OutL3 = Out_L3?O_L2DB:0;
	
	UserKernel(Name,
		KernelIterSpace(1, IterTiledSpace(KER_ITER_TILE0)),
		TILE_HOR,
		CArgs(3, 
			TCArg(KerTypeName, "In"), 
			TCArg("unsigned char *", "Out"),
			(ValueBits==0 &&In_DataSize!=sizeof(int8_t) )?TCArg(CNN_ArgDataTypeUns(1,0,0),"ValueBits"):AT_NO_C_ARG
			),
			Calls(1, 
				Call(KerName, LOC_LOOP,
				Bindings(7, 
						K_Arg("In", KER_ARG_TILE),
						K_Arg("Out", KER_ARG_TILE_W),
						K_Arg("Out", KER_ARG_TILE_H),
						K_Arg("Out", KER_ARG_TILE),
						K_Arg("Out", KER_ARG_TILEFIRST),
						K_Arg("Out", KER_ARG_TILELAST),
						In_DataSize==sizeof(int8_t)?AT_NO_ARG_BINDING:
						(ValueBits? BindKExpr("ValueBits"):C_Arg("ValueBits"))	        /* Input ValueBits for normalization to 8 bit,usually 10 or 12 value bits from camera */
						))),
		KerArgs(2,
			//KerArg("In" , KerArgSpace(1,KER_ITER_TILE0) ,O_IN  | O_DB | InL3,  Width, Height, In_DataSize, 1, 0, 2, "In"),
			KerArgP("In" , KerArgSpace(1,KER_ITER_TILE0) ,O_IN  | O_DB | InL3,  Width, Height,Width, Height, (v4s){0,0,1,1},(v4s){0,0,1,1},In_DataSize, 2, 0, 2, "In"),
			KerArg("Out", KerArgSpace(1,KER_ITER_TILE0) ,O_OUT | O_DB | OutL3, Width, Height, sizeof(char)*3, 0, 0, 0, "Out")
		)
	);
}

int GenerateDeMosaic_OutHWC(char *Name, unsigned int Width, unsigned int Height, int In_DataSize, char In_L3,char Out_L3,BayerOrder_t bt){
        return GenerateDeMosaic_OutHWC_Internal(Name, Width, Height, In_DataSize,In_L3,Out_L3,bt, 0);
}

int GenerateDeMosaicValueBits_OutHWC(char *Name, unsigned int Width, unsigned int Height, int In_DataSize, char In_L3,char Out_L3,BayerOrder_t bt, unsigned int ValueBits){
        return GenerateDeMosaic_OutHWC_Internal(Name, Width, Height, In_DataSize,In_L3,Out_L3,bt, ValueBits);
}


static int Simple_DeMosaic_Resize_Internal(char *Name, unsigned int Width, unsigned int Height, char In_L3,char Out_L3, BayerOrder_t bt, char SignedInOut){

	char *KerName;

	if(Width%2!=0 || Height%2!=0){
		GenTilingError("Simple_DeMosaic_Resize needs dimension to be even...\n");
			return -1;
	}

	switch (bt){
		case GRBG:
			KerName = "KerDeMosaicAndResizeGRBG";
			break;
		case GBRG:
			KerName = "KerDeMosaicAndResizeGBRG";
			break;
		case BGGR:
			KerName = "KerDeMosaicAndResizeBGGR";
			break;
		case RGGB:
			KerName = "KerDeMosaicAndResizeRGGB";
			break;
		
		default:
			GenTilingError("Demosacing Order not implemented...\n");
			return -1;
	}

	int InL3 = In_L3?O_L2DB:0;
	int OutL3 = Out_L3?O_L2DB:0;

	Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(1, IterTiledSpace(KER_ITER_TILE0)),
		TILE_HOR,
		CArgs(2, 
			TCArg(CNN_ArgDataType(SignedInOut?1:-1,1,1), "In"), 
			TCArg(CNN_ArgDataType(SignedInOut?1:-1,1,1), "Out")),
			Calls(1, Call(KerName, LOC_LOOP,
				Bindings(4, K_Arg("In", KER_ARG_TILE),
				        K_Arg("Out", KER_ARG_TILE_W),
				        K_Arg("Out", KER_ARG_TILE_H),
				        K_Arg("Out", KER_ARG_TILE)
				        ))),
		KerArgs(2,
			KerArg("In" , KerArgSpace(1,KER_ITER_TILE0) ,O_IN  | O_DB | InL3,  Width, Height,     sizeof(char)  , 0, 0, 2, "In"),
			KerArg("Out", KerArgSpace(1,KER_ITER_TILE0) ,O_OUT | O_DB | OutL3, Width/2, Height/2, sizeof(char)*3, 0, 0, 0, "Out")
		)
	);
        unsigned long long int LayerOp = (Width/2) * (Height/2) * 3;
	unsigned long long int LayerBandwidth = (Width/2)*(Height/2)*3 + Width*Height;
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
        }
        return (Kernel != 0);
}

int Simple_DeMosaic_Resize(char *Name, unsigned int Width, unsigned int Height, char In_L3,char Out_L3, BayerOrder_t bt){
        return Simple_DeMosaic_Resize_Internal(Name, Width, Height, In_L3, Out_L3, bt, 0);
}

int Simple_DeMosaic_ResizeSigned(char *Name, unsigned int Width, unsigned int Height, char In_L3,char Out_L3, BayerOrder_t bt){
        return Simple_DeMosaic_Resize_Internal(Name, Width, Height, In_L3, Out_L3, bt, 1);
}
