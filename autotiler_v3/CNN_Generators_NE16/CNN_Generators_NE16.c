/*
 * Copyright (C) 2018 GreenWaves Technologies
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
#include <string.h>
#include "AutoTilerLib.h"
#include "CNN_Generators_SQ8.h"
#include "CNN_Generators_NE16.h"
#include "RNN_Generators_NE16.h"
#include "CNN_Generator_Util.h"
#include "at_api.h"
#include "../CNN_Libraries_SQ8/CNN_Infos_SQ8.h"

#define D0      KER_ITER_D0
#define D1      KER_ITER_D1
#define D2      KER_ITER_D2
#define D3      KER_ITER_D3
#define T0      KER_ITER_TILE0
#define T1      KER_ITER_TILE1
#define T2      KER_ITER_TILE2


// #define DISABLE_SEQ
#define N_SEQ_FUNCTIONS 6
int IsSequentialCall(char *KerName) {
        #ifndef DISABLE_SEQ
        char SeqFns[N_SEQ_FUNCTIONS][50] = {
                "KerConv3x3Stride1_NE16Seq",
                "KerConvDW3x3Stride1_NE16Seq",
                "KerConv1x1Stride1_NE16Seq",
                "KerConv1x1StrideS_NE16Seq",
                "KerConv1D_StrideS_New_NE16Seq",
                "KerConv1x1_SmallHW_Stride1_NE16Seq"
        };
        for (int i=0; i<N_SEQ_FUNCTIONS; i++) {
                if (!strcmp(KerName, SeqFns[i])) return 1;
        }
        #endif
        return 0;
}

static int CNN_NE16_LibLoaded = 0;

void LoadCNN_NE16_SQ8_Library()

{
        if (CNN_NE16_LibLoaded) return;
        CNN_NE16_LibLoaded = 1;
        Load_RNN_NE16_Library();
        LibKernelTemplate("KerConv_NE16_T",
                  CArgs(29,
                        TCArg("unsigned char * __restrict__", "In"),
                        TCArg("unsigned short * __restrict__","Filter"),
                        TCArg("int * __restrict__",           "Bias"),
                        TCArg("unsigned char * __restrict__", "Out"),
                        TCArg("unsigned char * __restrict__", "Scale"),
                        TCArg("unsigned char * __restrict__", "ScaleN"),
                        TCArg("unsigned short int",           "Tile_InFeat"),
                        TCArg("unsigned short int",           "TotalInFeatures"),
                        TCArg("unsigned short int",           "Tile_InH"),
                        TCArg("unsigned short int",           "Tile_InW"),
                        TCArg("unsigned short int",           "Tile_OutFeat"),
                        TCArg("unsigned short int",           "Tile_OutH"),
                        TCArg("unsigned short int",           "Tile_OutW"),
                        TCArg("unsigned short int",           "Pad_Val"),
                        TCArg("v4s",                          "Pad"),
                        TCArg("unsigned char",                "LastD0"),
                        TCArg("unsigned char",                "FirstD0"),
                        TCArg("unsigned char",                "Qw"),
                        TCArg("unsigned int",                 "Default_NE16_Job_Cfg"),
                        TCArg("int",                          "W_Offset"),
                        TCArg("unsigned short",               "Fx"),
                        TCArg("unsigned short",               "Sx"),
                        TCArg("unsigned char",                "Dx"),
                        TCArg("unsigned char",                "Fy"),
                        TCArg("unsigned char",                "Sy"),
                        TCArg("unsigned char",                "Dy"),
                        TCArg("int * __restrict__", "BuffOut"),
                        TCArg("unsigned char * __restrict__", "Infos"),
                        TCArg("void * __restrict__", "Extra")
                        )
        );
        LibKernelTemplate("KerConv_MM_NE16_T",
                  CArgs(29,
                        TCArg("unsigned char * __restrict__", "In"),
                        TCArg("unsigned char * __restrict__", "ColBuff"),
                        TCArg("unsigned short * __restrict__","Filter"),
                        TCArg("int * __restrict__",           "Bias"),
                        TCArg("unsigned char * __restrict__", "Out"),
                        TCArg("unsigned char * __restrict__", "Scale"),
                        TCArg("unsigned char * __restrict__", "ScaleN"),
                        TCArg("unsigned short int",           "Tile_InFeat"),
                        TCArg("unsigned short int",           "TotalInFeatures"),
                        TCArg("unsigned short int",           "Tile_InH"),
                        TCArg("unsigned short int",           "Tile_InW"),
                        TCArg("unsigned short int",           "Tile_OutFeat"),
                        TCArg("unsigned short int",           "Tile_OutH"),
                        TCArg("unsigned short int",           "Tile_OutW"),
                        TCArg("unsigned short int",           "Pad_Val"),
                        TCArg("v4s",                          "Pad"),
                        TCArg("unsigned char",                "LastD0"),
                        TCArg("unsigned char",                "FirstD0"),
                        TCArg("unsigned char",                "FirstTile"),
                        TCArg("unsigned char",                "Qw"),
                        TCArg("unsigned int",                 "Default_NE16_Job_Cfg"),
                        TCArg("int",                          "W_Offset"),
                        TCArg("unsigned short",               "Fx"),
                        TCArg("unsigned short",               "Sx"),
                        TCArg("unsigned char",                "Dx"),
                        TCArg("unsigned char",                "Fy"),
                        TCArg("unsigned char",                "Sy"),
                        TCArg("unsigned char",                "Dy"),
                        TCArg("unsigned char",                "Orientation")
                        )
        );
        LibKernelTemplate("KerLinear_NE16_T",
                  CArgs(16,
                        TCArg("signed char * __restrict__",   "In"),
                        TCArg("unsigned short * __restrict__","Filter"),
                        TCArg("int * __restrict__",           "Bias"),
                        TCArg("int * __restrict__",           "Out"),
                        TCArg("unsigned char * __restrict__", "Scale"),
                        TCArg("unsigned char * __restrict__", "ScaleN"),
                        TCArg("unsigned short int",           "Tile_InFeat"),
                        TCArg("unsigned short int",           "Tile_OutFeat"),
                        TCArg("unsigned char",                "LastD0"),
                        TCArg("unsigned char",                "FirstD0"),
                        TCArg("int",                          "W_Offset"),
                        TCArg("unsigned char",                "Qw"),
                        TCArg("unsigned int",                 "Default_NE16_Job_Cfg"),
                        TCArg("int * __restrict__", "BuffOut"),
                        TCArg("unsigned char * __restrict__", "Infos"),
                        TCArg("void * __restrict__", "Extra")
                        )
        );

        CKernel_Arg_T **CfgCArgs = CArgs(
                31,
                TCArg("unsigned char * __restrict__", "In"),
                TCArg("unsigned char * __restrict__", "Out"),
                TCArg("int * __restrict__", "Bias"),
                TCArg("unsigned char * __restrict__", "Filter"),
                TCArg("unsigned char * __restrict__", "Scale"),
                TCArg("unsigned char * __restrict__", "ScaleN"),

                TCArg("unsigned int", "Nb_KI"),
                TCArg("unsigned int", "Rem_KI"),
                TCArg("unsigned int", "Nb_KO"),
                TCArg("unsigned int", "Rem_KO"),
                TCArg("unsigned int", "Nb_HO"),
                TCArg("unsigned int", "Rem_HO"),
                TCArg("unsigned int", "Nb_WO"),
                TCArg("unsigned int", "Rem_WO"),
                TCArg("unsigned int", "Rem_HI"),
                TCArg("unsigned int", "Rem_WI"),

                TCArg("unsigned int", "InD0"),
                TCArg("unsigned int", "InD1"),
                TCArg("unsigned int", "InD2"),
                TCArg("unsigned int", "WD0"),
                TCArg("unsigned int", "WD1"),
                TCArg("unsigned int", "WD2"),
                TCArg("unsigned int", "OutD0"),
                TCArg("unsigned int", "OutD1"),
                TCArg("unsigned int", "OutD2"),
                TCArg("v4s",          "Pad"),
                TCArg("unsigned int", "PadVal"),
                TCArg("unsigned int", "WOffset"),
                TCArg("unsigned char","LastD0"),
                TCArg("unsigned char","FirstD0"),
                TCArg("unsigned int", "NE16JobCfg")
        );

        LibKernel("NE16_Enable",     CALL_SEQUENTIAL, CArgs(0), "", 0);
        LibKernel("NE16_SoftReset",  CALL_SEQUENTIAL, CArgs(0), "", 0);
        LibKernel("NE16_Disable",    CALL_SEQUENTIAL, CArgs(0), "", 0);
        LibKernel("NE16_FireJob",    CALL_SEQUENTIAL, CArgs(0), "", 0);
        LibKernel("NE16_WaitJob",    CALL_SEQUENTIAL, CArgs(0), "", 0);

        /* Convolution or Linear output reduction with per channel scaling and optional activation. Out != In and In Place (IO)  */
        /* Activation wth tensor centric scaling */

        #ifndef DISABLE_SEQ
        LibKernel("KerConv3x3Stride1_NE16Seq",   CALL_SEQUENTIAL|CALL_NE16_KER, CfgCArgs, "",
                CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(1,1,0,0,4), 3,3,1,1,1,1));
        LibKernel("KerConvDW3x3Stride1_NE16Seq",   CALL_SEQUENTIAL|CALL_NE16_KER, CfgCArgs, "",
                CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(1,1,0,0,4), 3,3,1,1,1,1));
        LibKernel("KerConv1x1Stride1_NE16Seq",     CALL_SEQUENTIAL|CALL_NE16_KER, CfgCArgs, "",
                CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(1,1,0,0,4),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1_SmallHW_Stride1_NE16Seq",CALL_SEQUENTIAL|CALL_NE16_KER, CfgCArgs, "",
                CNN_Match(CNN_OperList(1, KOP_CONV1D), 0, 1, CNN_Type(1,1,0,0,4),1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1StrideS_NE16Seq",     CALL_SEQUENTIAL|CALL_NE16_KER, CfgCArgs, "",
                CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(1,1,0,0,4),  1, 1, 1, 1,-1,-1));
        LibKernel("KerConv1D_StrideS_New_NE16Seq", CALL_SEQUENTIAL|CALL_NE16_KER, CfgCArgs, "",
                CNN_Match(CNN_OperList(1, KOP_CONV1D),0, 0, CNN_Type(1,1,0,0,4), -1, 1, 1, 1,-1, 1));
        #endif
        LibKernel("KerConv3x3Stride1_NE16",     CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER, 0, "KerConv_NE16_T",
                CNN_Match(CNN_OperList(1, KOP_CONV), 0, -1, CNN_Type(0,0,0,0,4),  3, 3, 1, 1, 1, 1));

        LibKernel("KerConv3x3Stride2_NE16",     CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER, 0, "KerConv_NE16_T",
                CNN_Match(CNN_OperList(1, KOP_CONV), 0, -1, CNN_Type(0,0,0,0,4),  3, 3, 1, 1, 2, 2));
        LibKernel("KerConv3x3Stride1_DxDy_NE16",CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER, 0, "KerConv_NE16_T",
                CNN_Match(CNN_OperList(1, KOP_CONV), 0, -1, CNN_Type(0,0,0,0,4),  3, 3,-1,-1, 1, 1));

        LibKernel("KerConv1x1Stride1_NE16",     CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER, 0, "KerConv_NE16_T",
                CNN_Match(CNN_OperList(1, KOP_CONV), 0, -1, CNN_Type(0,0,0,0,4),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1_SmallHW_Stride1_NE16",CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER, 0, "KerConv_NE16_T",
                CNN_Match(CNN_OperList(1, KOP_CONV1D), 0, -1, CNN_Type(0,0,0,0,4),  1, 1, 1, 1, 1, 1));

        LibKernel("KerConv1x1StrideS_NE16",             CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV),     0, -1, CNN_Type(0,0,0,0,4),  1, 1, 1, 1,-1,-1));
        LibKernel("KerConv1D_StrideS_NE16",             CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV1D),   0,  1, CNN_Type(0,0,0,0,4), -1, 1, 1, 1,-1, 1));
        LibKernel("KerConv1D_StrideS_New_NE16",         CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV1D),   0,  0, CNN_Type(0,0,0,0,4), -1, 1, 1, 1,-1, 1));
        LibKernel("KerConvNxMDxDy_StrideSxSy_NE16",     CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV),     0, -1, CNN_Type(0,0,0,0,4), -1,-1,-1,-1,-1,-1));
        LibKernel("KerConvDW3x3Stride1_NE16",           CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV_DW),  0, -1, CNN_Type(0,0,0,0,4),  3, 3, 1, 1, 1, 1));
        LibKernel("KerConvDW3x3Stride2_NE16",           CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV_DW),  0, -1, CNN_Type(0,0,0,0,4),  3, 3, 1, 1, 2, 2));

        /* MM: Im2Col with Cores and MatMul with NE16 (mode 1x1) */
        LibKernel("Ker_MM_Conv2D_NE16",                 CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  1, CNN_Type(1,0,0,0,4), -1,-1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv2DSmallv2_NE16",          CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1,-1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv2DSmallv2_DxDy_NE16",     CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1,-1,-1,-1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2_NE16",          CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1, 1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2_DxDy_NE16",     CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1, 1,-1, 1,-1,-1));

        LibKernel("Ker_MM_Conv2D_16a_NE16",             CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  1, CNN_Type(2,0,0,0,4), -1,-1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv2DSmallv2_16a_NE16",      CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1,-1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv2DSmallv2_DxDy_16a_NE16", CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1,-1,-1,-1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2_16a_NE16",      CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1, 1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2_DxDy_16a_NE16", CALL_PARALLEL_CC|CALL_NE16_KER,                 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1, 1,-1,-1,-1,-1));

        /* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
        LibKernel("Ker_MM_Conv2DSmallv2Seq_NE16",       CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER,    0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1,-1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv2DSmallv2Seq_DxDy_NE16",  CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER,    0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1,-1,-1,-1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2Seq_NE16",       CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER,    0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1, 1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2Seq_DxDy_NE16",  CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER,    0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(1,0,0,0,4), -1, 1,-1, 1,-1,-1));

        LibKernel("Ker_MM_Conv2DSmallv2Seq_16a_NE16",      CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER, 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1,-1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv2DSmallv2Seq_DxDy_16a_NE16", CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER, 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1,-1,-1,-1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2Seq_16a_NE16",      CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER, 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1, 1, 1, 1,-1,-1));
        LibKernel("Ker_MM_Conv1DSmallv2Seq_DxDy_16a_NE16", CALL_PARALLEL_CC|CALL_NE16_KER|CALL_HWC_KER, 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_MM_CONV),  0,  0, CNN_Type(2,0,0,0,4), -1, 1,-1,-1,-1,-1));

        /* Linear Layers */
        LibKernel("KerLinear_8a_NE16",                  CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerLinear_NE16_T", CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_NONE), -1, CNN_Type(1,0,4,0,0), 0,0,0,0,0,0));
        LibKernel("KerLinear_16a_NE16",                 CALL_SEQUENTIAL_STRUCT|CALL_NE16_KER,           0, "KerLinear_NE16_T", CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_NONE), -1, CNN_Type(2,0,4,0,0), 0,0,0,0,0,0));

#define ENABLE_ACTFUSION
#ifdef ENABLE_ACTFUSION
        /* Lin/Conv + Act Fused */
        LibKernel("KerConv3x3Stride1ReLU_NE16",                 CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_RELU),         -1, CNN_Type(-1,0,0,0,-1),  3, 3, 1, 1, 1, 1));
        LibKernel("KerConv3x3Stride1Leaky_NE16",                CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_LEAKYRELU),    -1, CNN_Type(-1,0,0,0,-1),  3, 3, 1, 1, 1, 1));
        LibKernel("KerConv3x3Stride1Sigmoid_NE16",              CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_SIGMOID),      -1, CNN_Type(-1,0,0,0,-1),  3, 3, 1, 1, 1, 1));
        LibKernel("KerConv3x3Stride1ReLU_OutSigned_NE16",       CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_RELU),         -1, CNN_Type(-1,0,0,0,1),   3, 3, 1, 1, 1, 1));
        LibKernel("KerConv3x3Stride1Leaky_OutSigned_NE16",      CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_LEAKYRELU),    -1, CNN_Type(-1,0,0,0,1),   3, 3, 1, 1, 1, 1));
        LibKernel("KerConv3x3Stride1Sigmoid_OutSigned_NE16",    CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_SIGMOID),      -1, CNN_Type(-1,0,0,0,1),   3, 3, 1, 1, 1, 1));

        LibKernel("KerConv1x1Stride1ReLU_NE16",                 CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_RELU),         -1, CNN_Type(-1,0,0,0,-1),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1Stride1Leaky_NE16",                CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_LEAKYRELU),    -1, CNN_Type(-1,0,0,0,-1),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1Stride1Sigmoid_NE16",              CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_SIGMOID),      -1, CNN_Type(-1,0,0,0,-1),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1Stride1ReLU_OutSigned_NE16",       CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_RELU),         -1, CNN_Type(-1,0,0,0,1),   1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1Stride1Leaky_OutSigned_NE16",      CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_LEAKYRELU),    -1, CNN_Type(-1,0,0,0,1),   1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1Stride1Sigmoid_OutSigned_NE16",    CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV), CNN_OperList(1, KOP_SIGMOID),      -1, CNN_Type(-1,0,0,0,1),   1, 1, 1, 1, 1, 1));

        LibKernel("KerConv1x1_SmallHW_Stride1ReLU_NE16",        CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV1D), CNN_OperList(1, KOP_RELU),       -1, CNN_Type(-1,0,0,0,-1),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1_SmallHW_Stride1Leaky_NE16",       CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV1D), CNN_OperList(1, KOP_LEAKYRELU),  -1, CNN_Type(-1,0,0,0,-1),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1_SmallHW_Stride1Sigmoid_NE16",     CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",    CNN_Match(CNN_OperList(1, KOP_CONV1D), CNN_OperList(1, KOP_SIGMOID),    -1, CNN_Type(-1,0,0,0,-1),  1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1_SmallHW_Stride1ReLU_OutSigned_NE16",CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",  CNN_Match(CNN_OperList(1, KOP_CONV1D), CNN_OperList(1, KOP_RELU),       -1, CNN_Type(-1,0,0,0,1),   1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1_SmallHW_Stride1Leaky_OutSigned_NE16",CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T", CNN_Match(CNN_OperList(1, KOP_CONV1D), CNN_OperList(1, KOP_LEAKYRELU),  -1, CNN_Type(-1,0,0,0,1),   1, 1, 1, 1, 1, 1));
        LibKernel("KerConv1x1_SmallHW_Stride1Sigmoid_OutSigned_NE16",CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_NE16_T",CNN_Match(CNN_OperList(1, KOP_CONV1D),CNN_OperList(1, KOP_SIGMOID),    -1, CNN_Type(-1,0,0,0,1),   1, 1, 1, 1, 1, 1));

        LibKernel("KerLinear_8aReLU_NE16",                      CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerLinear_NE16_T",  CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_RELU),       -1, CNN_Type(-1,-1,4,0,0), 0,0,0,0,0,0));
        LibKernel("KerLinear_8aLeaky_NE16",                     CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerLinear_NE16_T",  CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_LEAKYRELU),  -1, CNN_Type(-1,-1,4,0,0), 0,0,0,0,0,0));
        LibKernel("KerLinear_8aSigmoid_NE16",                   CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerLinear_NE16_T",  CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_SIGMOID),    -1, CNN_Type(-1,-1,4,0,0), 0,0,0,0,0,0));
        LibKernel("KerLinear_8aReLU_OutSigned_NE16",            CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerLinear_NE16_T",  CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_RELU),       -1, CNN_Type(-1,-1,4,0,0), 0,0,0,0,0,0));
        LibKernel("KerLinear_8aLeaky_OutSigned_NE16",           CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerLinear_NE16_T",  CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_LEAKYRELU),  -1, CNN_Type(-1,-1,4,0,0), 0,0,0,0,0,0));
        LibKernel("KerLinear_8aSigmoid_OutSigned_NE16",         CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerLinear_NE16_T",  CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_SIGMOID),    -1, CNN_Type(-1,-1,4,0,0), 0,0,0,0,0,0));
#endif
        LibKernel("Ker_MM_TransposedConv2D_NE16",               CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_TRANSPOSED_CONV), 0,                       0, CNN_Type(1,0,0,0,4), -1,-1, 1, 1,-1,-1));
        LibKernel("Ker_MM_TransposedConv1D_NE16",               CALL_PARALLEL_CC|CALL_NE16_KER, 0, "KerConv_MM_NE16_T", CNN_Match(CNN_OperList(1, KOP_TRANSPOSED_CONV), 0,                       0, CNN_Type(1,0,0,0,4), -1, 1, 1, 1,-1,-1));
}

ArgBindingDescr_T ** SetSequentialConvBindings(char *ConvKerName, int *PrepareAndFire, int NArgs, int DWConv, int Fcx, int Scx, int Filter_DataSizeBits, int QuantBits, int InFeat, int Mode16, int NeedConvout, int PadValue, unsigned int DEFAULT_NE16_JOB_CFG)
{
        ArgBindingDescr_T ** SeqConvBindings = 0;
        int SequentialCallT = IsSequentialCall(ConvKerName);
        int SeqBind = 0;
        if (SequentialCallT) {
                GenTilingDebug("Using Sequential NE16 call (less overhead)\n");
                SeqConvBindings = AllocateBindings(NArgs);
                SeqConvBindings[SeqBind++] = K_Arg("In", KER_ARG_TILE);                                 /* TCArg("int * __restrict__", "In") */
                SeqConvBindings[SeqBind++] = K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE);          /* TCArg("int * __restrict__", "Out") */
                SeqConvBindings[SeqBind++] = K_Arg("Bias", KER_ARG_TILE);                               /* TCArg("int * __restrict__", "Bias") */
                SeqConvBindings[SeqBind++] = K_Arg("Filter", KER_ARG_TILE);                             /* TCArg("int * __restrict__", "Filter") */
                SeqConvBindings[SeqBind++] = K_Arg("Scale", KER_ARG_TILE);                              /* TCArg("int * __restrict__", "Scale") */
                SeqConvBindings[SeqBind++] = K_Arg("ScaleN", KER_ARG_TILE);                             /* TCArg("int * __restrict__", "ScaleN") */
                if (!strcmp(ConvKerName, "KerConv1D_StrideS_New_NE16Seq")) {
                        int IntInFeat = (Mode16?2:1) * InFeat;
                        int KI = (Fcx*IntInFeat)/16 + (Fcx*IntInFeat%16?1:0);
                        SeqConvBindings[SeqBind++] = Imm(KI);                                           /* TCArg("unsigned int", "Nb_KI") */
                        SeqConvBindings[SeqBind++] = Imm((Fcx*IntInFeat)%16?(Fcx*IntInFeat)%16:16);     /* TCArg("unsigned int", "Rem_KI") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) / 32 + 1):(KArg(ConvOut, TileNDim, D1) / 32)":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) / 32 + 1):(KArg(Out, TileNDim, D1) / 32)");
                                                                                                        /* TCArg("unsigned int", "Nb_KO") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) % 32):32":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) % 32):32");
                                                                                                        /* TCArg("unsigned int", "Rem_KO") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileW) / 9":
                                                        "KArg(Out, TileW) / 9");                        //TCArg("unsigned int", "Nb_HO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileW) % 9) / 3":
                                                        "(KArg(Out, TileW) % 9) / 3");                  //TCArg("unsigned int", "Rem_HO")
                        SeqConvBindings[SeqBind++] = Imm(1);                                            //TCArg("unsigned int", "Nb_WO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileW) % 9) % 3":
                                                        "(KArg(Out, TileW) % 9) % 3");                  /* TCArg("unsigned int", "Rem_WO") */
                        SeqConvBindings[SeqBind++] = Imm(1);                                            /* TCArg("unsigned int", "Rem_HI") */
                        SeqConvBindings[SeqBind++] = Imm(1);                                            /* TCArg("unsigned int", "Rem_WI") */
                        SeqConvBindings[SeqBind++] = Imm(IntInFeat * Scx);                              /* TCArg("unsigned int", "InD0") */
                        SeqConvBindings[SeqBind++] = Imm(IntInFeat * Scx * 3);                          /* TCArg("unsigned int", "InD1") */
                        SeqConvBindings[SeqBind++] = Imm(0);                                            /* TCArg("unsigned int", "InD2") */
                        SeqConvBindings[SeqBind++] = Imm((Mode16?1:2)*Filter_DataSizeBits);             /* TCArg("unsigned int", "WD0") */
                        SeqConvBindings[SeqBind++] = Imm((Mode16?1:2)*KI*Filter_DataSizeBits);          /* TCArg("unsigned int", "WD1") */
                        SeqConvBindings[SeqBind++] = Imm(0);                                            /* TCArg("unsigned int", "WD2") */
                        SeqConvBindings[SeqBind++] = Imm((QuantBits==2)?32:((QuantBits==1)?16:0));      /* TCArg("unsigned int", "OutD0") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D1) * OutBytes":
                                                        "KArg(Out, TileNDim, D1) * OutBytes");          /* TCArg("unsigned int", "OutD1") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D1) * OutBytes * 3":
                                                        "KArg(Out, TileNDim, D1) * OutBytes * 3");      /* TCArg("unsigned int", "OutD2") */
                        SeqConvBindings[SeqBind++] = K_Arg("In", KER_ARG_TILE_PAD);                     /* TCArg("v4s",          "Pad") */
                        SeqConvBindings[SeqBind++] = Imm(PadValue);                                     /* TCArg("unsigned int", "PadVal") */
                        SeqConvBindings[SeqBind++] = K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4);
                                                                                                        /* TCArg("unsigned int", "WOffset") */
                        SeqConvBindings[SeqBind++] = Imm(1);                                            /* TCArg("unsigned char","LastD0") */
                        SeqConvBindings[SeqBind++] = Imm(1);                                            /* TCArg("unsigned char","FirstD0") */
                        SeqConvBindings[SeqBind++] = Imm(DEFAULT_NE16_JOB_CFG);                         /* TCArg("unsigned int", "NE16JobCfg") */

                } else if (!strcmp(ConvKerName, "KerConvDW3x3Stride1_NE16Seq") || !strcmp(ConvKerName, "KerConv3x3Stride1_NE16Seq")) {
                        *PrepareAndFire = 1;
                        SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) / 16 + 1):(KArg(In, TileNDim, D0) / 16)");
                                                                                                        /* TCArg("unsigned int", "Nb_KI") */
                        SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) % 16):16");
                                                                                                        /* TCArg("unsigned int", "Rem_KI") */
                        if (DWConv) {
                        SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) / 16 + 1):(KArg(In, TileNDim, D0) / 16)");
                                                                                                        /* TCArg("unsigned int", "Nb_KO") */
                        SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) % 16):16");
                                                                                                        /* TCArg("unsigned int", "Rem_KO") */
                        } else {
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) / 32 + 1):(KArg(ConvOut, TileNDim, D1) / 32)":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) / 32 + 1):(KArg(Out, TileNDim, D1) / 32)");
                                                                                                        /* TCArg("unsigned int", "Nb_KO") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) % 32):32":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) % 32):32");
                                                                                                        /* TCArg("unsigned int", "Rem_KO") */
                        }
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileH) % 3)?(KArg(ConvOut, TileH) / 3 + 1):(KArg(ConvOut, TileH) / 3)":
                                                        "(KArg(Out, TileH) % 3)?(KArg(Out, TileH) / 3 + 1):(KArg(Out, TileH) / 3)");
                                                                                                        /* TCArg("unsigned int", "Nb_HO") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileH) % 3":
                                                        "KArg(Out, TileH) % 3");                        /* TCArg("unsigned int", "Rem_HO") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileW) % 3)?(KArg(ConvOut, TileW) / 3 + 1):(KArg(ConvOut, TileW) / 3)":
                                                        "(KArg(Out, TileW) % 3)?(KArg(Out, TileW) / 3 + 1):(KArg(Out, TileW) / 3)");
                                                                                                        /* TCArg("unsigned int", "Nb_WO") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileW) % 3":
                                                        "KArg(Out, TileW) % 3");                        /* TCArg("unsigned int", "Rem_WO") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileH) % 3)?((KArg(ConvOut, TileH) % 3) + 2):0":
                                                        "(KArg(Out, TileH) % 3)?((KArg(Out, TileH) % 3) + 2):0");
                                                                                                        /* TCArg("unsigned int", "Rem_HI") */
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileW) % 3)?((KArg(ConvOut, TileW) % 3) + 2):0":
                                                        "(KArg(Out, TileW) % 3)?((KArg(Out, TileW) % 3) + 2):0");                                          //TCArg("unsigned int", "Rem_WI")
                        SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileNDim, D0)");
                        SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileW)");
                        SeqConvBindings[SeqBind++] = Imm(0);
                        SeqConvBindings[SeqBind++] = Imm((Mode16?1:2)*3*3);                                                           //TCArg("unsigned int", "WD0")
                        SeqConvBindings[SeqBind++] = Imm((Mode16?1:2)*3*3*Filter_DataSizeBits);                                       //TCArg("unsigned int", "WD1")
                        SeqConvBindings[SeqBind++] = Imm(0);                                                                          //TCArg("unsigned int", "WD2")
                        SeqConvBindings[SeqBind++] = Imm((QuantBits==2)?32:((QuantBits==1)?16:0));                                    //TCArg("unsigned int", "OutD0")
                        if (DWConv) {
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D0) * OutBytes":
                                                        "KArg(Out, TileNDim, D0) * OutBytes");                                 //TCArg("unsigned int", "OutD1")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D0) * OutBytes * KArg(ConvOut, TileW)":
                                                        "KArg(Out, TileNDim, D0) * OutBytes * KArg(Out, TileW)");              //TCArg("unsigned int", "OutD2")
                        } else {
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D1) * OutBytes":
                                                        "KArg(Out, TileNDim, D1) * OutBytes");                                 //TCArg("unsigned int", "OutD1")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D1) * OutBytes * KArg(ConvOut, TileW)":
                                                        "KArg(Out, TileNDim, D1) * OutBytes * KArg(Out, TileW)");              //TCArg("unsigned int", "OutD2")
                        }
                        SeqConvBindings[SeqBind++] = K_Arg("In", KER_ARG_TILE_PAD);                                                   //TCArg("v4s",          "Pad")
                        SeqConvBindings[SeqBind++] = Imm(PadValue);                                                                   //TCArg("unsigned int", "PadVal")
                        SeqConvBindings[SeqBind++] = K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4);                        //TCArg("unsigned int", "WOffset")
                        SeqConvBindings[SeqBind++] = K_ArgPred("In", KER_ARG_TILELAST, D0);                                           //TCArg("unsigned char","LastD0")
                        SeqConvBindings[SeqBind++] = K_ArgPred("In", KER_ARG_TILEFIRST, D0);                                          //TCArg("unsigned char","FirstD0")
                        SeqConvBindings[SeqBind++] = Imm(DEFAULT_NE16_JOB_CFG);                                                       //TCArg("unsigned int", "NE16JobCfg")

                } else if (!strcmp(ConvKerName, "KerConv1x1Stride1_NE16Seq") || !strcmp(ConvKerName, "KerConv1x1StrideS_NE16Seq")) {
                        *PrepareAndFire = 1;
                        if (Mode16) {
                                SeqConvBindings[SeqBind++] = BindKExpr("((2*KArg(In, TileNDim, D0)) % 16)?((2*KArg(In, TileNDim, D0)) / 16 + 1):((2*KArg(In, TileNDim, D0)) / 16)"); //TCArg("unsigned int", "Nb_KI")
                                SeqConvBindings[SeqBind++] = BindKExpr("((2*KArg(In, TileNDim, D0)) % 16)?((2*KArg(In, TileNDim, D0)) % 16):16");                                //TCArg("unsigned int", "Nb_KI")
                        } else {
                                SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) / 16 + 1):(KArg(In, TileNDim, D0) / 16)"); //TCArg("unsigned int", "Nb_KI")
                                SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) % 16):16");                                //TCArg("unsigned int", "Nb_KI")
                        }

                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) / 32 + 1):(KArg(ConvOut, TileNDim, D1) / 32)":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) / 32 + 1):(KArg(Out, TileNDim, D1) / 32)");  //TCArg("unsigned int", "Nb_KO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) % 32):32":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) % 32):32");   //TCArg("unsigned int", "Rem_KO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileH) % 3)?(KArg(ConvOut, TileH) / 3 + 1):(KArg(ConvOut, TileH) / 3)":
                                                        "(KArg(Out, TileH) % 3)?(KArg(Out, TileH) / 3 + 1):(KArg(Out, TileH) / 3)"); //TCArg("unsigned int", "Nb_HO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileH) % 3":
                                                        "KArg(Out, TileH) % 3");                                          //TCArg("unsigned int", "Rem_HO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileW) % 3)?(KArg(ConvOut, TileW) / 3 + 1):(KArg(ConvOut, TileW) / 3)":
                                                        "(KArg(Out, TileW) % 3)?(KArg(Out, TileW) / 3 + 1):(KArg(Out, TileW) / 3)"); //TCArg("unsigned int", "Nb_WO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileW) % 3":
                                                        "KArg(Out, TileW) % 3");                                          //TCArg("unsigned int", "Rem_WO")
                        SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileH) % 3");                                          //TCArg("unsigned int", "Rem_HI")
                        SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileW) % 3");                                          //TCArg("unsigned int", "Rem_WI")
                        if (Mode16) {
                                SeqConvBindings[SeqBind++] = BindKExpr("2*KArg(In, TileNDim, D0) * Sx");                              //TCArg("unsigned int", "InD0")
                                SeqConvBindings[SeqBind++] = BindKExpr("2*KArg(In, TileNDim, D0) * KArg(In, TileW) * Sy");            //TCArg("unsigned int", "InD1")
                        } else {
                                SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileNDim, D0) * Sx");                                //TCArg("unsigned int", "InD0")
                                SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileNDim, D0) * KArg(In, TileW) * Sy");              //TCArg("unsigned int", "InD1")
                        }
                        SeqConvBindings[SeqBind++] = Imm(0); // InD2
                        SeqConvBindings[SeqBind++] = Imm((Mode16?1:2)*Filter_DataSizeBits);                                           //TCArg("unsigned int", "WD0")
                        SeqConvBindings[SeqBind++] = Imm(0);                                                                          //TCArg("unsigned int", "WD1")
                        SeqConvBindings[SeqBind++] = Imm(0);                                                                          //TCArg("unsigned int", "WD2")

                        SeqConvBindings[SeqBind++] = Imm((QuantBits==2)?32:((QuantBits==1)?16:0));                                    //TCArg("unsigned int", "OutD0")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D1) * OutBytes":
                                                        "KArg(Out, TileNDim, D1) * OutBytes");                                 //TCArg("unsigned int", "OutD1")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D1) * OutBytes * KArg(ConvOut, TileW)":
                                                        "KArg(Out, TileNDim, D1) * OutBytes * KArg(Out, TileW)");              //TCArg("unsigned int", "OutD2")
                        SeqConvBindings[SeqBind++] = K_Arg("In", KER_ARG_TILE_PAD);                                                   //TCArg("v4s",          "Pad")
                        SeqConvBindings[SeqBind++] = Imm(PadValue);                                                                   //TCArg("unsigned int", "PadVal")
                        SeqConvBindings[SeqBind++] = K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4);                        //TCArg("unsigned int", "WOffset")
                        SeqConvBindings[SeqBind++] = K_ArgPred("In", KER_ARG_TILELAST, D0);                                           //TCArg("unsigned char","LastD0")
                        SeqConvBindings[SeqBind++] = K_ArgPred("In", KER_ARG_TILEFIRST, D0);                                          //TCArg("unsigned char","FirstD0")
                        SeqConvBindings[SeqBind++] = Imm(DEFAULT_NE16_JOB_CFG);                                                       //TCArg("unsigned int", "NE16JobCfg")
                } else if (!strcmp(ConvKerName, "KerConv1x1_SmallHW_Stride1_NE16Seq")) {
                        *PrepareAndFire = 0;
                        if (Mode16) {
                                SeqConvBindings[SeqBind++] = BindKExpr("((2*KArg(In, TileNDim, D0)) % 16)?((2*KArg(In, TileNDim, D0)) / 16 + 1):((2*KArg(In, TileNDim, D0)) / 16)"); //TCArg("unsigned int", "Nb_KI")
                                SeqConvBindings[SeqBind++] = BindKExpr("((2*KArg(In, TileNDim, D0)) % 16)?((2*KArg(In, TileNDim, D0)) % 16):16");                                //TCArg("unsigned int", "Nb_KI")
                        } else {
                                SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) / 16 + 1):(KArg(In, TileNDim, D0) / 16)"); //TCArg("unsigned int", "Nb_KI")
                                SeqConvBindings[SeqBind++] = BindKExpr("(KArg(In, TileNDim, D0) % 16)?(KArg(In, TileNDim, D0) % 16):16");                                //TCArg("unsigned int", "Nb_KI")
                        }

                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) / 32 + 1):(KArg(ConvOut, TileNDim, D1) / 32)":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) / 32 + 1):(KArg(Out, TileNDim, D1) / 32)");  //TCArg("unsigned int", "Nb_KO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileNDim, D1) % 32)?(KArg(ConvOut, TileNDim, D1) % 32):32":
                                                        "(KArg(Out, TileNDim, D1) % 32)?(KArg(Out, TileNDim, D1) % 32):32");   //TCArg("unsigned int", "Rem_KO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileH)*KArg(ConvOut, TileW)/3)":
                                                        "(KArg(Out, TileH)*KArg(Out, TileW)/3)");                               //TCArg("unsigned int", "Nb_HO")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "(KArg(ConvOut, TileH)*KArg(ConvOut, TileW) % 3)":
                                                        "(KArg(Out, TileH)*KArg(Out, TileW) % 3)");                             //TCArg("unsigned int", "Rem_HO")
                        SeqConvBindings[SeqBind++] = Imm(0);                                          //TCArg("unsigned int", "Nb_WO")
                        SeqConvBindings[SeqBind++] = Imm(0);                                          //TCArg("unsigned int", "Rem_WO")
                        SeqConvBindings[SeqBind++] = Imm(0);                                          //TCArg("unsigned int", "Rem_HI")
                        SeqConvBindings[SeqBind++] = Imm(0);                                          //TCArg("unsigned int", "Rem_WI")
                        if (Mode16) {
                                SeqConvBindings[SeqBind++] = BindKExpr("2*KArg(In, TileNDim, D0) * Sx");                              //TCArg("unsigned int", "InD0")
                                SeqConvBindings[SeqBind++] = BindKExpr("2*KArg(In, TileNDim, D0) * KArg(In, TileW) * Sy");            //TCArg("unsigned int", "InD1")
                        } else {
                                SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileNDim, D0) * Sx");                                //TCArg("unsigned int", "InD0")
                                SeqConvBindings[SeqBind++] = BindKExpr("KArg(In, TileNDim, D0) * KArg(In, TileW) * Sy");              //TCArg("unsigned int", "InD1")
                        }
                        SeqConvBindings[SeqBind++] = Imm(0); // InD2
                        SeqConvBindings[SeqBind++] = Imm((Mode16?1:2)*Filter_DataSizeBits);                                           //TCArg("unsigned int", "WD0")
                        SeqConvBindings[SeqBind++] = Imm(0);                                                                          //TCArg("unsigned int", "WD1")
                        SeqConvBindings[SeqBind++] = Imm(0);                                                                          //TCArg("unsigned int", "WD2")

                        SeqConvBindings[SeqBind++] = Imm((QuantBits==2)?32:((QuantBits==1)?16:0));                                    //TCArg("unsigned int", "OutD0")
                        SeqConvBindings[SeqBind++] = BindKExpr(NeedConvout?
                                                        "KArg(ConvOut, TileNDim, D1) * OutBytes":
                                                        "KArg(Out, TileNDim, D1) * OutBytes");                                 //TCArg("unsigned int", "OutD1")
                        SeqConvBindings[SeqBind++] = Imm(0);              //TCArg("unsigned int", "OutD2")
                        SeqConvBindings[SeqBind++] = K_Arg("In", KER_ARG_TILE_PAD);                                                   //TCArg("v4s",          "Pad")
                        SeqConvBindings[SeqBind++] = Imm(PadValue);                                                                   //TCArg("unsigned int", "PadVal")
                        SeqConvBindings[SeqBind++] = K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4);                        //TCArg("unsigned int", "WOffset")
                        SeqConvBindings[SeqBind++] = K_ArgPred("In", KER_ARG_TILELAST, D0);                                           //TCArg("unsigned char","LastD0")
                        SeqConvBindings[SeqBind++] = K_ArgPred("In", KER_ARG_TILEFIRST, D0);                                          //TCArg("unsigned char","FirstD0")
                        SeqConvBindings[SeqBind++] = Imm(DEFAULT_NE16_JOB_CFG);                                                       //TCArg("unsigned int", "NE16JobCfg")
                }
        }
        return SeqConvBindings;
}


Kernel_T *CNN_MM_ConvolutionNE16(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T PoolOper,
        int Fpx,
        int Fpy,
        int Dpx,
        int Dpy,
        int Spx,
        int Spy,
        int PoolPad,

        KernelOper_T ActOper,
        int InFeatSingleTile,
        int SequentialIm2Col
        )
{
        if (Abs(In_DataSize)!=1 && Abs(In_DataSize)!=2) GenTilingError("Node: %s Input DataSize %d not supported in NE16", Name, In_DataSize);
        int Ws = Filter_DataSizeBits;
        unsigned long int Wa = 0;
        if (((Ws%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        unsigned int Wp = SPACE_PROP_PAD2PREF;
        unsigned int Bs = Bias_DataSize;
        int ParFeat = 1;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
        AT_PadType PadType = PAD_BALANCED_LEFT;
        if (PoolOper==KOP_NONE) {
                Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
        }

        char * CustomActKerName = 0;
        CNN_ExtraActivationArgs_T * ExtraArgs = 0;

        if (Ctrl) {
                if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
                ExtraArgs = Ctrl->ExtraActivationArgs;
                if (ActOper==KOP_CUSTOM) CustomActKerName = Ctrl->CustomActivationName;
                // ParFeat cannot be automatic because the way the weights are generated, when 0 nntool needs to generate padded weights
                if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
        }
        if (ActOper==KOP_CUSTOM&&!CustomActKerName)
                GenTilingError("CNN_MM_ConvolutionNE16 Kernel: %s, KOP_CUSTOM set but no kernel name in generator controller", Name);
        int OverlapC, OverlapP;
        // int TileCons;
        int Wo, Ho, Wc, Hc;
        int PadCw=0, PadCh=0, PadPw=0, PadPh=0;
        v4s PadInp  = (v4s){0,0,0,0}, PadInc  = (v4s){0,0,0,0}, PadIncT = (v4s){0,0,0,0};
        char *ConvKerName=0, *PoolKerName=0, *ActKerName=0, *SetBiasKerName=0, *DPReductionKerName=0;
        int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy, NeedFpx, NeedFpy, NeedDpx, NeedDpy, NeedSpx, NeedSpy, NArgs;
        int UsedWidth, UsedHeight, UsedWc, UsedHc;
        int OutTileCons = 32;

        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
        int Log=1;

        if (!(ConvOper == KOP_CONV))
                GenTilingError("CNN_MM_ConvolutionNE16 Kernel: %s, ConvOper, expecting KOP_CONV", Name);
        if (!(PoolOper == KOP_NONE || PoolOper == KOP_MAXPOOL || PoolOper == KOP_AVGPOOL)) // || PoolOper == KOP_AVGPOOL))
                GenTilingError("CNN_MM_ConvolutionNE16 Kernel: %s, PoolOper, expecting KOP_NONE, KOP_MAXPOOL, KOP_AVGPOOL", Name);
        if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM  || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_RELUM || ActOper == KOP_HSIGMOID || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU || ActOper == KOP_SIGMOID || ActOper == KOP_TANH))
                GenTilingError("CNN_MM_ConvolutionNE16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_RELUM, KOP_HSIGMOID, KOP_HSWISH, KOP_LEAKYRELU, KOP_SIGMOID or KOP_TANH", Name);

        int Mode16 = (Abs(In_DataSize) == 2);
        if (Mode16) {
            Wa |= O_NE16_MODE16;
        }

        unsigned int InTileCons = Mode16?8:16;
        int NeedSetBias = Mode16;
        /* When there is a special activation (not supported by the accelerator itself), you need to streamout 32bits and do the act in the cluster but the ((*S) >> N) is done in the accelerator (KOP_DP_REDUCT_NOSCALE) */
        int NeedReductNoScale = 
                Mode16 || \
                (((InTileCons < InFeat) && !InFeatSingleTile)) || \
                (!(ActOper == KOP_RELU || ActOper == KOP_NONE || ActOper == KOP_CUSTOM));
        /* Also when in/out are 16bits you need to streamout 32bits but here the reduction step will be done in the cluster (KOP_DP_REDUCT) */
        int NeedReductScale = NeedSetBias;
        int NeedReduct = NeedReductNoScale || NeedReductScale;

        CNN_LayerOutputDim(Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad,
                           &Wc, &Hc, &Wo, &Ho, &PadCw, &PadCh, &PadPw, &PadPh);
        PadInc = CNN_EdgePaddingValue(PadType, PadCw, PadCh);
        PadInp = CNN_EdgePaddingValue(PadType, PadPw, PadPh);
        /* Pad value for tiling, need to accrue phantom values created for Pool padding */
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};

        CNN_TileOverlap(TileOrientation, Fcx, Fcy, Dcx, Dcy, Scx, Scy, Fpx, Fpy, Dpx, Dpy, Spx, Spy, &OverlapC, &OverlapP);
        UsedWc = CNN_UsedInputDimension(Wo, Fpx, Spx, Dpx, PadPw);
        UsedHc = CNN_UsedInputDimension(Ho, Fpy, Spy, Dpy, PadPh);
        UsedWidth  = CNN_UsedInputDimension(UsedWc, Fcx, Scx, Dcx, PadCw);
        UsedHeight = CNN_UsedInputDimension(UsedHc, Fcy, Scy, Dcy, PadCh);
        // TileCons = (TileOrientation==TILE_HOR)?CNN_Scm(Scy, Spy):CNN_Scm(Scx, Spx);

        /* Re evaluate now that we know exactly what is used */
        PadInc[1] = Max(0, PadInc[1]-(Width-UsedWidth)); PadInc[3] = Max(0, PadInc[3]-(Height-UsedHeight));
        PadInp[1] = Max(0, PadInp[1]-(Wc-UsedWc)); PadInp[3] = Max(0, PadInp[3]-(Hc-UsedHc));
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};
        UsedWc = (Wo-1)*Spx+(Dpx*(Fpx-1)+1)-PadInp[0]-PadInp[1]; UsedHc = (Ho-1)*Spy+(Dpy*(Fpy-1)+1)-PadInp[2]-PadInp[3];
        UsedWidth  = (UsedWc-1)*Scx+(Dcx*(Fcx-1)+1) -PadInc[0]-PadInc[1]; UsedHeight = (UsedHc-1)*Scy+(Dcy*(Fcy-1)+1)-PadInc[2]-PadInc[3];

        /* Im2Col Size is aligned to 16bits for linear padding */
        int Im2ColSize = InFeat*Fcx*Fcy;
        int WBuffSize, BuffS;
        int EachCoreIm2Col = 1;
        int ConvCallKernelType = CALL_NE16_KER;
        if (EachCoreIm2Col) {
                // 1x1 on 9 columns
                ParFeat = 0;
                /* If InFeatSingleTile == 0 we are tiling the input features and we are sure it will be multiple of 16
                   No need to pad the tile space */
                if (InFeatSingleTile) {
                        WBuffSize = PAD(Im2ColSize, Mode16?8:16);
                        BuffS = (SequentialIm2Col?1:2)*9*(Im2ColSize);
                        Wa |= O_NE16_IM2COL;
                } else {
                        WBuffSize = (Fcx*Fcy);
                        BuffS = (SequentialIm2Col?1:2)*9*(Fcx*Fcy);
                        Wa |= O_NE16_IM2COL_T;
                }
                if (SequentialIm2Col) {
                        ConvCallKernelType |= CALL_HWC_KER;
                }
        } else {
                // Linear on 1 column
                ParFeat = 1;
                WBuffSize = PAD(Im2ColSize, 16);
                BuffS = 2*(Mode16?PAD(Im2ColSize, 128):ALIGN(Im2ColSize, 4));
                Wa |= O_NE16_LIN | O_LINEAR;        
        }

        /* Layer number of operations and memory bandwidth requirements */
        LayerOp += Wc*Hc*Fcx*Fcy*OutFeat;
        LayerOp *= InFeat;
        if (PoolOper) LayerOp += OutFeat*Wo*Ho*Fpx*Fpy;
        if (ActOper) LayerOp += OutFeat*Wo*Ho;
        LayerBandwidth += Width*Height*Abs(In_DataSize)*InFeat;
        LayerBandwidth += Wo*Ho*Abs(Out_DataSize)*OutFeat;
        LayerBandwidth += ((Fcx*Fcy*InFeat*Filter_DataSizeBits*OutFeat)+7)/8;
        LayerBandwidth += Bias_DataSize*OutFeat;
        LayerBandwidth += 2*OutFeat; // Scale+ScaleN
        LayerBandwidth += AT_INF_NE16_DIM;

        ConvKerName = CNN_FindMatchingKernelAttr(KOP_MM_CONV, KOP_NONE, ParFeat, ConvCallKernelType, Abs(In_DataSize), Abs(Out_DataSize), Bias_DataSize, 0, 4, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
                                                 &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, &NArgs);
        if (ConvKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Convolution basic kernel", Name);

        if (PoolOper==KOP_MAXPOOL || PoolOper==KOP_AVGPOOL) {
                PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, NeedReduct?KOP_NONE:ActOper, 1, CALL_HWC_KER, In_DataSize, 0, 0, 0, Out_DataSize, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
                                                         &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
                if (PoolKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Pooling basic kernel", Name);
                if (NeedReduct) {
                        DPReductionKerName = CNN_FindMatchingKernelAttr(NeedReductScale?KOP_DP_REDUCT_IO:KOP_DP_REDUCT_IO_NOSCALE, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, 1, CALL_HWC_KER,
                                                                        4, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                        if (DPReductionKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Reduction basic kernel %d %s", Name, Out_DataSize, NeedReductNoScale?"NoScale":"Scale");
                }

        } else if (NeedReduct) {
                DPReductionKerName = CNN_FindMatchingKernelAttr(NeedReductScale?KOP_DP_REDUCT:KOP_DP_REDUCT_NOSCALE, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, 1, CALL_HWC_KER,
                                                                4, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                if (DPReductionKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Reduction basic kernel %d %s", Name, Out_DataSize, NeedReductNoScale?"NoScale":"Scale");
        }
        if (NeedSetBias) {
                SetBiasKerName = CNN_FindMatchingKernelAttr(KOP_SETBIAS, KOP_NONE, ParFeat, CALL_HWC_KER, Bias_DataSize,0,0,0,4, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                if (SetBiasKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching SetBias basic kernel", Name);
        }

        // If pooling you need an extra buffer for convout but reduction can be done in the accelerator
        int NeedConvout = NeedReduct || NeedSetBias || PoolKerName;
        unsigned int Cos = NeedConvout?4:1;

        if (Log) {
                GenTilingDebug("InFeat: %d Im2ColSize: %d Elements, OutFeat: %d, InFeatCons: %d\n", InFeat, Im2ColSize, OutFeat, InTileCons);
                GenTilingDebug("Conv => W:  %4d, Pad:[%d,%d] PadT:[%d,%d] => Wc: %d, Filter:[%d,%d]x%d Bits\n", Width,  PadInc[0], PadInc[1], PadIncT[0], PadIncT[1], Wc, Fcx, Fcy, Filter_DataSizeBits);
                GenTilingDebug("     => H:  %4d, Pad:[%d,%d] PadT:[%d,%d] => Hc: %d\n", Height, PadInc[2], PadInc[3], PadIncT[2], PadIncT[3], Hc);
                GenTilingDebug("%s -- >ConvOut_DataSize: %d\n", NeedConvout?"NeedConvOut":"NoConvOut", Cos);
                GenTilingDebug("Pool => Wc: %4d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d] %d\n", UsedWc, PadInp[0], PadInp[1], Wo, Fpx, Fpy, Mode16);
                GenTilingDebug("     => Hc: %4d, Pad:[%d,%d] => Ho: %d\n", UsedHc, PadInp[2], PadInp[3], Ho);
                GenTilingDebug("OverlapC: %d\n", OverlapC);
                GenTilingDebug("OverlapP: %d\n", OverlapP);
                GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
                GenTilingDebug("UsedC   : [%d x %d]\n", UsedWc, UsedHc);
                if (SetBiasKerName) GenTilingDebug("%20s: %s\n", "SetBiasKerName", SetBiasKerName);
                if (ConvKerName) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName);
                if (DPReductionKerName) GenTilingDebug("%20s: %s\n", "DPReductionKerName", DPReductionKerName);
                if (PoolKerName) GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
                GenTilingDebug("Nb Oper : %lld\n", LayerOp);

        }

        int StreamoutMode   = !Mode16; // Streamout = apply *Scale >> ScaleN
        int Streamin        = Mode16; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        int FilterMode      = ParFeat?3:2;
        int LinearMode      = ParFeat;
        int StridedMode     = 0;
        int NormBits        = 0;
        int WOffsetCfg      = 1;
        int QuantRightShift = 0;
        int QuantBits       = (NeedReduct)?2:(Abs(Out_DataSize)==2?2:0); // 00: 8bit, 01: 16bit, 10: 32bit --> If tiling the channel input dimension you need to streamin (need 32 bits output)
        int QuantNoRect     = (NeedReduct || (Out_DataSize>0 && ActOper != KOP_RELU))?1:0;
        int NormShift       = 1;
        int NormBias        = !Mode16;
        unsigned int DEFAULT_NE16_JOB_CFG = NE16_DefaultConfig(Filter_DataSizeBits, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, \
                                                               WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);
        /* User kernel C arguments */
        CKernel_Arg_T **KCArgs = AllocateCArgs(7+(ExtraArgs?ExtraArgs->NumArgs:0));
        int Ca=0;
        KCArgs[Ca++] = TCArg(In_DataSize>0?CNN_ArgDataType(In_DataSize,1,1):CNN_ArgDataTypeUns(-In_DataSize,1,1), "In");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1), "Filter"); // int16_t for 16 chin contribution
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(Bias_DataSize,1,1),   "Bias");
        KCArgs[Ca++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Out_DataSize,1,1):CNN_ArgDataTypeUns(-Out_DataSize,1,1), "Out");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1),  "Scale");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1), "ScaleN");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1),  "Infos");

        Object_T **KArgs = AllocateKerArgs(8+(NeedConvout?1:0)+(ExtraArgs?ExtraArgs->NumArgs:0));
        int Ka=0;
        if (InFeatSingleTile) {
                KArgs[Ka++] = KerArg ("ColBuff",KerArgSpace(1,T0),       O_BUFF|O_NTILED,    BuffS,         1,                                                   Abs(In_DataSize),        0, 0, 0, 0);
                KArgs[Ka++] = KerArgPV("In",    KerArgSpace(2,T0,D0),    O_IN|O_DB,          Width,    Height, UsedWidth, UsedHeight, PadIncT, PadInc, PadValue, Abs(In_DataSize), OverlapC, 0, 0, "In");
                KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                 Bs,        0, 0, 0, "Bias");
                KArgs[Ka++] = KerArg ("Scale",  KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "Scale");
                KArgs[Ka++] = KerArg ("ScaleN", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "ScaleN");
                if (ParFeat)
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST|Wa,   1, WBuffSize,                                                                 Ws,        0, 0, 0, "Filter");
                else
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST|Wa, WBuffSize,   1,                                                                 Ws,        0, 0, 0, "Filter");
                if (NeedConvout)
                KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,T0,D1),    O_BUFF|O_ONETILE|O_HWC,Wc,        Hc,    UsedWc, UsedHc, PadInp, PadInp,                             Cos, OverlapP, 0, 0, "");
                KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D1),    O_OUT|O_DB|O_HWC,      Wo,        Ho,                                                  Abs(Out_DataSize),        0, 0, 0, "Out");
                KArgs[Ka++] = KerArg ("Infos",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST, AT_INF_NE16_DIM,1,                                                       1,        0, 0, 0, "Infos");
        } else {
                KArgs[Ka++] = KerArg ("ColBuff",KerArgSpace(1,D0),       O_BUFF|O_ONETILE,       1,         1,                                             BuffS*Abs(In_DataSize),        0, 0, 0, 0);
                KArgs[Ka++] = KerArgPV("In",    KerArgSpace(2,T0,D0),    O_IN|O_DB,          Width,    Height, UsedWidth, UsedHeight, PadIncT, PadInc, PadValue, Abs(In_DataSize), OverlapC, 0, 0, "In");
                KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                 Bs,        0, 0, 0, "Bias");
                KArgs[Ka++] = KerArg ("Scale",  KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "Scale");
                KArgs[Ka++] = KerArg ("ScaleN", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "ScaleN");
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(2,D1,D0|SPACE_PROP_PAD2PREF),    O_IN|O_DB|O_CONST|Wa, Fcx,       Fcy,                                                                 Ws,        0, 0, 0, "Filter");
                if (NeedConvout)
                KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,T0,D1),    O_BUFF|O_ONETILE,Wc,        Hc,    UsedWc, UsedHc, PadInp, PadInp,                                   Cos, OverlapP, 0, 0, "");
                KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D1),    O_OUT|O_DB,      Wo,        Ho,                                                  Abs(Out_DataSize),        0, 0, 0, "Out");
                KArgs[Ka++] = KerArg ("Infos",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST, AT_INF_NE16_DIM,1,                                                       1,        0, 0, 0, "Infos");
        }
	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (CustomActKerName) {
		CABindings = AllocateBindings(5 + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 					/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);					/* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1);	                /* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);					/* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);					/* Tile height */
	}

	ArgBindingDescr_T ** RedBindings = 0;
	int RedBind = 0;
        if (NeedReduct) {
		RedBindings = AllocateBindings(9);
                RedBindings[RedBind++] = K_Arg("ConvOut", KER_ARG_TILE);                                /* Double precision input tile */
                RedBindings[RedBind++] = K_Arg(PoolOper?"ConvOut":"Out", KER_ARG_TILE);                 /* Single precision output tile, warning use IO kernel when In=Out */
                RedBindings[RedBind++] = K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, Cos);                /* Input tile Number of features */
                RedBindings[RedBind++] = K_Arg("ConvOut", KER_ARG_TILE_W);                              /* Input tile width */
                RedBindings[RedBind++] = K_Arg("ConvOut", KER_ARG_TILE_H);                              /* Input tile height */
                RedBindings[RedBind++] = K_Arg("Scale", KER_ARG_TILE);                                  /* Per channel scale tile */
                RedBindings[RedBind++] = K_Arg("ScaleN", KER_ARG_TILE);                                 /* Per channel scale normalization tile */
                RedBindings[RedBind++] = K_Arg("Infos", KER_ARG_TILE);                                  /* Infos */
                RedBindings[RedBind++] = ((ActOper!=KOP_CUSTOM)&&ExtraArgs&&ExtraArgs->NumArgs)?K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE):Imm(0);
        }

	if (ExtraArgs) {
		for (int i=0; i<ExtraArgs->NumArgs; i++) {
			char * ArgName = ExtraArgs->Args[i].ArgName;
			int ArgLen = ExtraArgs->Args[i].ArgLen;
			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
			int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
			KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
	        	KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
			if (CustomActKerName)
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
                        // else if (i==0&&NeedReduct)
			// 	RedBindings[RedBind++] = K_Arg(ArgName, KER_ARG_TILE);
		}
	}
        // if (NeedReduct) {
        //         RedBindings[RedBind++] = Imm(0);
        // }

        int InFeatProp = InFeatSingleTile?SPACE_PROP_ONE_TILE:0;
        Kernel_T *Kernel = UserKernel(Name,
                KernelIterSpace(3, IterParSpace(D1, OutFeat, OutTileCons), IterTiledSpace(T0), IterParSpace(D0|InFeatProp, InFeat, InTileCons)),
                TileOrientation,
                KCArgs,
                Calls(8,
                        Call("NE16_Enable", LOC_D1_PROLOG, Bindings(0)),
                        SetBiasKerName?Call(SetBiasKerName, LOC_D0_PROLOG,
                                Bindings(6,
                                        K_Arg("ConvOut", KER_ARG_TILE),                                         /* SetBias output tile */
                                        K_Arg("ConvOut", KER_ARG_TILE_W),                                       /* SetBias output tile width */
                                        K_Arg("ConvOut", KER_ARG_TILE_H),                                       /* SetBias output tile height */
                                        ParFeat?K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D1):Imm(OutFeat),     /* Number of output features in this tile */
                                        K_Arg("Bias", KER_ARG_TILE),                                            /* SetBias Bias tile */
                                        K_TileOper("Infos", "char *", '@', AT_INF_BIASN)                        /* Bias Norm */
                                )
                        ):AT_NO_CALL,
                        Call("NE16_SoftReset", LOC_D0, Bindings(0)),
                        Call(ConvKerName, LOC_D0,
                                Bindings(29,
                                        K_Arg("In", KER_ARG_TILE),                                              /* Conv input tile */
                                        K_Arg("ColBuff", KER_ARG_TILE),                                         /* Im2Col Buffer */
                                        K_Arg("Filter", KER_ARG_TILE),                                          /* Conv filter */
                                        K_Arg("Bias", KER_ARG_TILE),                                            /* Conv Bias when depth wise conv*/
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE),                       /* Conv output */
                                        K_Arg("Scale", KER_ARG_TILE),                                           /* Per channel scale tile */
                                        K_Arg("ScaleN", KER_ARG_TILE),                                          /* Per channel scale normalization tile */
                                        K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0),                               /* Number of input features in this tile */
                                        K_ArgPar("In", KER_ARG_LOADEDPARTILE_SIZE, D0),                         /* Total Number of loaded input features in case of promotion */
                                        // K_ArgPar("Filter", KER_ARG_FIRST_PARTILE_SIZE, D0),
                                        K_Arg("In", KER_ARG_TILE_H),                                            /* Conv input tile height */
                                        K_Arg("In", KER_ARG_TILE_W),                                            /* Conv input tile width */
                                        K_ArgPar(NeedConvout?"ConvOut":"Out", KER_ARG_PARTILE_SIZE, D1),        /* Number of output features in this tile */
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE_H),
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE_W),
                                        Imm(PadValue),
                                        K_Arg("In", KER_ARG_TILE_PAD),                                          /* Conv Padding */
                                        K_ArgPred("In", KER_ARG_TILELAST, D0),
                                        K_ArgPred("In", KER_ARG_TILEFIRST, D0),
                                        K_ArgPred("In", KER_ARG_TILEFIRST, T0),                                 /* First Tile */
                                        Imm(Filter_DataSizeBits),
                                        Imm(DEFAULT_NE16_JOB_CFG),                                              /* MOVE TO INFOS !!!! */
                                        K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4),               /* W_Offset */
                                        NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fx */
                                        NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridex */
                                        NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dx */
                                        NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fy */
                                        NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridey */
                                        NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dy */
                                        Imm(TileOrientation)
                                )
                        ),
                        (NeedReduct==0)?AT_NO_CALL:
                        Call(DPReductionKerName, LOC_D0_EPILOG,                                             /* DP Reduction also take care of optional activation */
                                RedBindings
                        ),
                        (PoolKerName==0)?AT_NO_CALL:
                        Call(PoolKerName, LOC_D0_EPILOG,
                                Bindings(15,
                                        K_Arg("ConvOut", KER_ARG_TILE),
                                        K_Arg("ConvOut", KER_ARG_TILE_W),
                                        K_Arg("ConvOut", KER_ARG_TILE_H),
                                        NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,                 /* Pool Fx */
                                        NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,                 /* Pool Fy */
                                        NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,                 /* Pool Stridex */
                                        NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,                 /* Pool Stridey */
                                        K_ArgPred("ConvOut", KER_ARG_TILEFIRST, T0),            /* First Tile */
                                        K_Arg("ConvOut", KER_ARG_TILE_PAD),                     /* Pool Padding */
                                        K_Arg("Out", KER_ARG_TILE),                             /* Pooling output tile */
                                        K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D1),          /* In Features */
                                        K_Arg("Out", KER_ARG_TILE_W),                           /* Output tile width */
                                        K_Arg("Out", KER_ARG_TILE_H),                           /* Output tile height */
                                        K_Arg("Infos", KER_ARG_TILE),                           /* Infos */
                                        !NeedReduct&&(ActOper!=KOP_CUSTOM)&&ExtraArgs&&ExtraArgs->NumArgs?K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE):Imm(0)
                                )
                        ),
                        (ActOper!=KOP_CUSTOM)?AT_NO_CALL:
                        Call(Ctrl->CustomActivationName, LOC_D0_EPILOG,                                             /* DP Reduction also take care of optional activation */
                                CABindings
                        ),
                        Call("NE16_Disable", LOC_D1_EPILOG, Bindings(0))
                ),
                KArgs
        );
        if (Kernel) {
                int InFeatPadded = (InFeat%16)?16*(InFeat/16+1):InFeat;
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDim(Name, "In", 4, Height, Width, InFeat, Abs(In_DataSize));
                AddKernelArgDim(Name, "Filter", 5, OutFeat, Fcx, Fcy, InFeatPadded, 1);
                AddKernelArgDim(Name, "Bias", 2, OutFeat, Bias_DataSize);
                AddKernelArgDim(Name, "Out", 4, Ho, Wo, OutFeat, Abs(Out_DataSize));
                AddKernelArgDim(Name, "Scale", 2, OutFeat, 1);
                AddKernelArgDim(Name, "ScaleN", 2, OutFeat, 1);
                AddKernelArgDim(Name, "Infos", 2, AT_INF_NE16_DIM, 1);
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
        			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}

                AT_PrepareForTest_SQ8(Name, InFeat, OutFeat, Width, Height, Bias_DataSize,
                                      ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, PadInc,
                                      PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PadInp,
                                      ActOper);
        }
        return Kernel;
}

static Kernel_T *CNN_ConvolutionNE16_Internal(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T PoolOper,
        int Fpx,
        int Fpy,
        int Dpx,
        int Dpy,
        int Spx,
        int Spy,
        int PoolPad,

        KernelOper_T ActOper,

        unsigned int MinTileDim,
        int InFeatTileCons, // 1: FULL In Feat, 0: Mode16?8:16, N: multiple of N
        unsigned int TileCons
        )

{
        if (Abs(In_DataSize)!=1 && Abs(In_DataSize)!=2) GenTilingError("Node: %s Input DataSize %d not supported in NE16", Name, In_DataSize);
        int Ws = Filter_DataSizeBits;
        unsigned long int Wa = 0;
        // if (1 || ((Ws%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        if (((Ws%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        unsigned int Wp = SPACE_PROP_PAD2PREF;
        unsigned int Bs = Bias_DataSize;
        int ParFeat = 1;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        AT_PadType PadType = PAD_BALANCED_LEFT;
        if (PoolOper==KOP_NONE) {
                Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
        }
        int CustomInfos = 0;
        int Mode16 = (Abs(In_DataSize) == 2);
        int NeedSetBias = Mode16;
        int AllowActFusion = 1;

        char * CustomActKerName = 0;
	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        if (Ctrl) {
                if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
                if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
		ExtraArgs = Ctrl->ExtraActivationArgs;
                if (ActOper==KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
                if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
                if (Ctrl->NE16SetBias != -1) NeedSetBias = NeedSetBias && Ctrl->NE16SetBias;
                if (Ctrl->HWC != 0) AllowActFusion = 0;
        }
        if (ActOper==KOP_CUSTOM&&!CustomActKerName)
                GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, KOP_CUSTOM set but no kernel name in generator controller", Name);
        int OverlapC, OverlapP;
        // int TileCons;
        int Wo, Ho, Wc, Hc;
        int PadCw=0, PadCh=0, PadPw=0, PadPh=0;
        v4s PadInp  = (v4s){0,0,0,0}, PadInc  = (v4s){0,0,0,0}, PadIncT = (v4s){0,0,0,0};
        char *ConvKerName=0, *PoolKerName=0, *ActKerName=0, *SetBiasKerName=0, *DPReductionKerName=0;
        int DWConv=(ConvOper==KOP_CONV_DW);
        int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy, NeedFpx, NeedFpy, NeedDpx, NeedDpy, NeedSpx, NeedSpy, NArgs;
        int Os=(DWConv?D0:D1);
        int UsedWidth, UsedHeight, UsedWc, UsedHc;

        int InFeatOneTile = (InFeatTileCons==1);
        unsigned int InFeatProp = (InFeatOneTile!=0)?SPACE_PROP_ONE_TILE:0;
        int OutTileCons = 32;

        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
        int Log=1;

        if (!(ConvOper == KOP_NONE || ConvOper == KOP_CONV || ConvOper == KOP_CONV_DW))
                GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, ConvOper, expecting KOP_NONE, KOP_CONV or KOP_CONV_DW", Name);
        if (!(PoolOper == KOP_NONE || PoolOper == KOP_MAXPOOL || PoolOper == KOP_AVGPOOL)) // || PoolOper == KOP_AVGPOOL))
                GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, PoolOper, expecting KOP_NONE, KOP_MAXPOOL, KOP_AVGPOOL", Name);
        if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_RELUM || ActOper == KOP_HSIGMOID || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU || ActOper == KOP_SIGMOID || ActOper == KOP_TANH))
                GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_RELUM, KOP_HSIGMOID, KOP_HSWISH, KOP_LEAKYRELU, KOP_SIGMOID or KOP_TANH", Name);

        if (DWConv && (InFeat != OutFeat)) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Depth wise convolution requested with InFeat:%d != OutFeat:%d", Name, InFeat, OutFeat);

        if (DWConv) Wa |= O_NE16_DW; else Wa |= O_NE16_PW;
        //if (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2)) && Dcx == 1 && Dcy == 1) Wa |= O_NE16_3X3;
        if (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2))) Wa |= O_NE16_3X3;
        if (Mode16) Wa |= O_NE16_MODE16;

        CNN_LayerOutputDim(Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad,
                           &Wc, &Hc, &Wo, &Ho, &PadCw, &PadCh, &PadPw, &PadPh);
        PadInc = CNN_EdgePaddingValue(PadType, PadCw, PadCh);
        PadInp = CNN_EdgePaddingValue(PadType, PadPw, PadPh);
        /* Pad value for tiling, need to accrue phantom values created for Pool padding */
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};

        CNN_TileOverlap(TileOrientation, Fcx, Fcy, Dcx, Dcy, Scx, Scy, Fpx, Fpy, Dpx, Dpy, Spx, Spy, &OverlapC, &OverlapP);
        UsedWc = CNN_UsedInputDimension(Wo, Fpx, Spx, Dpx, PadPw);
        UsedHc = CNN_UsedInputDimension(Ho, Fpy, Spy, Dpy, PadPh);
        UsedWidth  = CNN_UsedInputDimension(UsedWc, Fcx, Scx, Dcx, PadCw);
        UsedHeight = CNN_UsedInputDimension(UsedHc, Fcy, Scy, Dcy, PadCh);
        // TileCons = (TileOrientation==TILE_HOR)?CNN_Scm(Scy, Spy):CNN_Scm(Scx, Spx);

        /* Re evaluate now that we know exactly what is used */
        PadInc[1] = Max(0, PadInc[1]-(Width-UsedWidth)); PadInc[3] = Max(0, PadInc[3]-(Height-UsedHeight));
        PadInp[1] = Max(0, PadInp[1]-(Wc-UsedWc)); PadInp[3] = Max(0, PadInp[3]-(Hc-UsedHc));
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};
        UsedWc = (Wo-1)*Spx+(Dpx*(Fpx-1)+1)-PadInp[0]-PadInp[1]; UsedHc = (Ho-1)*Spy+(Dpy*(Fpy-1)+1)-PadInp[2]-PadInp[3];
        UsedWidth  = (UsedWc-1)*Scx+(Dcx*(Fcx-1)+1) -PadInc[0]-PadInc[1]; UsedHeight = (UsedHc-1)*Scy+(Dcy*(Fcy-1)+1)-PadInc[2]-PadInc[3];

        /* Layer number of operations and memory bandwidth requirements */
        LayerOp += Wc*Hc*Fcx*Fcy*OutFeat;
        if (!DWConv) LayerOp *= InFeat;
        if (PoolOper) LayerOp += OutFeat*Wo*Ho*Fpx*Fpy;
        if (ActOper) LayerOp += OutFeat*Wo*Ho;
        LayerBandwidth += Width*Height*Abs(In_DataSize)*InFeat;
        LayerBandwidth += Wo*Ho*Abs(Out_DataSize)*OutFeat;
        LayerBandwidth += (Fcx*Fcy*Filter_DataSizeBits*InFeat*(DWConv?1:OutFeat)+7)/8;
        LayerBandwidth += Bias_DataSize*OutFeat;
        LayerBandwidth += 2*OutFeat;
	LayerBandwidth += AT_INF_NE16_DIM;

        int NE16_ParFeat = 1;
        if (ConvOper == KOP_CONV && Height == 1 && Fcy == 1 && Fcx > 1 && Width != 1) {
                ConvOper = KOP_CONV1D;
                //if ((InFeatTileCons == 1) && (ConvPad == 0) && (Fcx == 1)) NE16_ParFeat = 0;
                if ((InFeatTileCons == 1) && (ConvPad == 0)) {
                       NE16_ParFeat = 0;
                       if (Fcx > 1) Wa |= O_NE16_IM2COL;
                }
        } else if (ConvOper == KOP_CONV \
                        && (Fcy == 1 && Fcx == 1) \
                        && (Scx == 1 && Scy == 1) \
                        && (Dcx == 1 && Dcy == 1) \
                        && ((Width * Height) > 3) \
                        && ( ((Width * Height) < 200) || (Min(Height, Width) % 3) )\
        ) {
                ConvOper = KOP_CONV1D;
        }
        unsigned int InTileCons = ((InFeatTileCons!=0) && (InFeatTileCons!=1))?InFeatTileCons:(Mode16?8:16);
        if (AllowActFusion && ActOper != KOP_NONE && (InFeatTileCons == 1) && PoolOper == KOP_NONE) {
                ConvKerName = CNN_FindMatchingKernelAttr(ConvOper, ActOper, NE16_ParFeat, CALL_NE16_KER, In_DataSize, 0, 0, 0, Out_DataSize, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
                                                         &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, &NArgs);
        }
        int FusedConvAct = ConvKerName != 0;
        /* When there is a special activation (not supported by the accelerator itself), you need to streamout 32bits and do the act in the cluster but the ((*S) >> N) is done in the accelerator (KOP_DP_REDUCT_NOSCALE) */
        int NeedReluMN = InFeatOneTile && (ActOper == KOP_RELUM || ActOper == KOP_RELUMN) && !Mode16;
        int NeedReductNoScale = 
                Mode16 || \
                (((InTileCons < InFeat) && !InFeatOneTile) && (!DWConv)) || \
                (!(Wa&O_NE16_3X3) && !(Fcx == 1 && Fcy == 1) && NE16_ParFeat) || \
                (!((ActOper == KOP_RELU && Out_DataSize<0) || ActOper == KOP_NONE || NeedReluMN || (ActOper == KOP_CUSTOM && !FusedConvAct)));
        int NeedReductScale = !FusedConvAct && NeedSetBias;
        int NeedReduct = !FusedConvAct && (NeedReductNoScale || NeedReductScale);

        if (ConvKerName == 0) {
                ConvKerName = CNN_FindMatchingKernelAttr(ConvOper, KOP_NONE, NE16_ParFeat, CALL_NE16_KER, Abs(In_DataSize), Abs(Out_DataSize), Bias_DataSize, 0, 4, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
                                                        &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, &NArgs);
                if (ConvKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Convolution basic kernel", Name);
        }

        if (PoolOper==KOP_MAXPOOL || PoolOper==KOP_AVGPOOL) {
                PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, NeedReduct?KOP_NONE:ActOper, 1, CALL_HWC_KER, In_DataSize, 0, 0, 0, Out_DataSize, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
                                                         &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
                if (PoolKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Pooling basic kernel", Name);
                if (NeedReduct) {
                        DPReductionKerName = CNN_FindMatchingKernelAttr(NeedReductScale?KOP_DP_REDUCT_IO:KOP_DP_REDUCT_IO_NOSCALE, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, 1, CALL_HWC_KER,
                                                                        4, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                        if (DPReductionKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Reduction basic kernel %d %s", Name, Out_DataSize, NeedReductNoScale?"NoScale":"Scale");
                }

        } else if (NeedReduct) {
                DPReductionKerName = CNN_FindMatchingKernelAttr(NeedReductScale?KOP_DP_REDUCT:KOP_DP_REDUCT_NOSCALE, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, 1, CALL_HWC_KER,
                                                                4, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                if (DPReductionKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Reduction basic kernel %d %s", Name, Out_DataSize, NeedReductNoScale?"NoScale":"Scale");
        } else if (NeedReluMN) {
                DPReductionKerName = CNN_FindMatchingKernelAttr(ActOper, 0, 0, 0,
                                                                Out_DataSize, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                if (DPReductionKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching RELUMN basic kernel %d %s", Name, Out_DataSize, NeedReductNoScale?"NoScale":"Scale");
        }
        if (NeedSetBias) {
                SetBiasKerName = CNN_FindMatchingKernelAttr(KOP_SETBIAS, KOP_NONE, ParFeat, CALL_HWC_KER, Bias_DataSize,0,0,0,4, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                if (SetBiasKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching SetBias basic kernel", Name);
        }

        // If pooling you need an extra buffer for convout but reduction can be done in the accelerator
        int NeedConvout = NeedReduct || NeedSetBias || PoolKerName;
        unsigned int Cos = (NeedReduct || NeedSetBias)?4:1;

        if (Log) {
                GenTilingDebug("InFeat: %d%s, OutFeat: %d, InFeatCons: %d\n", InFeat, InFeatOneTile?" (FULL)":"(PART)", OutFeat, InTileCons);
                GenTilingDebug("Conv => W:  %4d, Pad:[%d,%d] PadT:[%d,%d] => Wc: %d, Filter:[%d,%d]x%d Bits\n", Width,  PadInc[0], PadInc[1], PadIncT[0], PadIncT[1], Wc, Fcx, Fcy, Filter_DataSizeBits);
                GenTilingDebug("     => H:  %4d, Pad:[%d,%d] PadT:[%d,%d] => Hc: %d\n", Height, PadInc[2], PadInc[3], PadIncT[2], PadIncT[3], Hc);
                GenTilingDebug("%s -- >ConvOut_DataSize: %d\n", NeedConvout?"NeedConvOut":"NoConvOut", Cos);
                GenTilingDebug("Pool => Wc: %4d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d] %d\n", UsedWc, PadInp[0], PadInp[1], Wo, Fpx, Fpy, Mode16);
                GenTilingDebug("     => Hc: %4d, Pad:[%d,%d] => Ho: %d\n", UsedHc, PadInp[2], PadInp[3], Ho);
                GenTilingDebug("OverlapC: %d\n", OverlapC);
                GenTilingDebug("OverlapP: %d\n", OverlapP);
                GenTilingDebug("TileCons: %d, MinTile: %d\n", TileCons, MinTileDim);
                GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
                GenTilingDebug("UsedC   : [%d x %d]\n", UsedWc, UsedHc);
                if (SetBiasKerName) GenTilingDebug("%20s: %s\n", "SetBiasKerName", SetBiasKerName);
                if (ConvKerName) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName);
                if (DPReductionKerName) GenTilingDebug("%20s: %s\n", "DPReductionKerName", DPReductionKerName);
                if (PoolKerName) GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
                GenTilingDebug("Nb Oper : %lld\n", LayerOp);

        }
        // int MinTile = (Fcx==1)?3:5;

        int StreamoutMode   = !NeedSetBias; // Streamout = apply *Scale >> ScaleN
        int Streamin        = NeedSetBias; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        //int FilterMode      = (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2)) && Dcx == 1 && Dcy == 1)?(DWConv?1:0):2;
        int FilterMode      = (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2)))?(DWConv?1:0):2;
        int LinearMode      = 0;
        int StridedMode     = (Fcx==3 && Fcy==3 && Scx==2 && Scy==2)?1:0;
        int NormBits        = 0;
        int WOffsetCfg      = 1;
        int QuantRightShift = 0;
        int QuantBits       = (NeedReduct || FusedConvAct)?2:(Abs(Out_DataSize)==2?2:0); // 00: 8bit, 01: 16bit, 10: 32bit --> If tiling the channel input dimension you need to streamin (need 32 bits output)
        int QuantNoRect     = (NeedReduct || FusedConvAct || (Out_DataSize>0 && ActOper != KOP_RELU))?1:0;
        int NormShift       = 1;
        int NormBias        = !NeedSetBias;
        unsigned int DEFAULT_NE16_JOB_CFG = NE16_DefaultConfig(Filter_DataSizeBits, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, \
                                                               WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);

        /* User kernel C arguments */
        CKernel_Arg_T **KCArgs = AllocateCArgs(7+(ExtraArgs?ExtraArgs->NumArgs:0));
        Kernel_T *Kernel;
        int Ca=0;
        KCArgs[Ca++] = TCArg(In_DataSize>0?CNN_ArgDataType(In_DataSize,1,1):CNN_ArgDataTypeUns(-In_DataSize,1,1), "In");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1), "Filter"); // int16_t for 16 chin contributions
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(Bias_DataSize,1,1),   "Bias");
        KCArgs[Ca++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Out_DataSize,1,1):CNN_ArgDataTypeUns(-Out_DataSize,1,1), "Out");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1),  "Scale");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1), "ScaleN");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1),  "Infos");

        /* User kernel kernel arguments */
        Object_T **KArgs = AllocateKerArgs((NeedConvout?8:7)+(ExtraArgs?ExtraArgs->NumArgs:0)+(FusedConvAct?1:0));
        int Ka=0;
        KArgs[Ka++] = KerArgPV("In",    KerArgSpace(2,T0,D0),    O_IN|O_DB|O_HWC,  Width, Height, UsedWidth, UsedHeight, PadIncT, PadInc, PadValue, Abs(In_DataSize),   OverlapC, 0, TileCons, "In");
        if (MinTileDim && (MinTileDim > TileCons)) SetKerArgMinTileSize(KArgs[Ka-1], MinTileDim);
        KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,Os),       O_IN|O_DB|O_CONST,  1,     1,                                         Bs,         0, 0,        0, "Bias");
        KArgs[Ka++] = KerArg ("Scale",  KerArgSpace(1,Os),       O_IN|O_DB|O_CONST,  1,     1,                                         1,          0, 0,        0, "Scale");
        KArgs[Ka++] = KerArg ("ScaleN", KerArgSpace(1,Os),       O_IN|O_DB|O_CONST,  1,     1,                                         1,          0, 0,        0, "ScaleN");
        if (DWConv) {
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(1,Os|Wp),    O_IN|O_DB|O_CONST|Wa, Fcx, Fcy,                               Ws, 0, 0,        0, "Filter");
        } else {
                if (NE16_ParFeat || (Fcx == 1))
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(2,Os,D0|Wp), O_IN|O_DB|O_CONST|Wa, Fcx, Fcy,                               Ws, 0, 0,        0, "Filter");
                else
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(1,Os),       O_IN|O_DB|O_CONST|Wa, PAD(Fcx*Fcy*InFeat, InTileCons),1,                        Ws, 0, 0,        0, "Filter");
        }
        if (NeedConvout) 
        KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,T0,Os),    O_BUFF|O_ONETILE|O_HWC,  Wc,    Hc,  UsedWc, UsedHc, PadInp, PadInp,        Cos, OverlapP, 0,        0, "");
        KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,Os),    O_OUT|O_DB|O_HWC,        Wo,    Ho,                                         Abs(Out_DataSize),0,0,        0, "Out");
        KArgs[Ka++] = KerArg ("Infos",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST,  AT_INF_NE16_DIM,    1,                      1,          0, 0,        0, "Infos");
        if (FusedConvAct)
        KArgs[Ka++] = KerArg ("BuffOut",KerArgSpace(1,Os),       O_BUFF|O_ONETILE,          3,     3,                                     2*4,          0, 0,        0, "");

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (CustomActKerName && !FusedConvAct) {
		CABindings = AllocateBindings(5 + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 			    /* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);			    /* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, Os);           /* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);			    /* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);			    /* Tile height */
	}

	ArgBindingDescr_T ** RedBindings = 0;
	int RedBind = 0;
        if (DPReductionKerName) {
		RedBindings = AllocateBindings(7 + (!NeedReluMN?2:0));
                char *OutStr = NeedConvout?"ConvOut":"Out";
                RedBindings[RedBind++] = K_Arg(OutStr, KER_ARG_TILE);                     /* Double precision input tile */
                RedBindings[RedBind++] = K_Arg(PoolOper?OutStr:"Out", KER_ARG_TILE);      /* Single precision output tile, warning use IO kernel when In=Out */
                RedBindings[RedBind++] = K_ArgPar(OutStr, KER_ARG_PARTILE_SIZE, Os);      /* Input tile Number of features */
                RedBindings[RedBind++] = K_Arg(OutStr, KER_ARG_TILE_W);                   /* Input tile width */
                RedBindings[RedBind++] = K_Arg(OutStr, KER_ARG_TILE_H);                   /* Input tile height */
                if (!NeedReluMN) {
                RedBindings[RedBind++] = K_Arg("Scale", KER_ARG_TILE);                       /* Per channel scale tile */
                RedBindings[RedBind++] = K_Arg("ScaleN", KER_ARG_TILE);                      /* Per channel scale normalization tile */
                }
                RedBindings[RedBind++] = K_Arg("Infos", KER_ARG_TILE);                       /* Infos */
                RedBindings[RedBind++] = ((ActOper!=KOP_CUSTOM)&&ExtraArgs&&ExtraArgs->NumArgs)?K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE):Imm(0);
        }

	if (ExtraArgs) {
		for (int i=0; i<ExtraArgs->NumArgs; i++) {
			char * ArgName = ExtraArgs->Args[i].ArgName;
			int ArgLen = ExtraArgs->Args[i].ArgLen;
			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
			int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
			KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
	        	KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST, ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
			if (CustomActKerName && !FusedConvAct)
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
		}
	}


        int OutBytes    = (QuantBits==2)?4: ((QuantBits==1)?2:1);
        UserSymbols(4, US_Int("OutBytes", OutBytes), US_Int("Qw", Filter_DataSizeBits), US_Int("Sx", Scx), US_Int("Sy", Scy));
        int PrepareAndFire = 0;
        ArgBindingDescr_T ** SeqConvBindings = SetSequentialConvBindings(ConvKerName, &PrepareAndFire, NArgs, DWConv, Fcx, Scx, Filter_DataSizeBits, QuantBits, InFeat, Mode16, NeedConvout, PadValue, DEFAULT_NE16_JOB_CFG);
        Kernel = UserKernel(Name,
                (DWConv?
                KernelIterSpace(2, IterParSpace(D0|InFeatProp, InFeat, InTileCons), IterTiledSpace(T0)):
                KernelIterSpace(3, IterParSpace(D1, OutFeat, OutTileCons), IterTiledSpace(T0), IterParSpace(D0|InFeatProp, InFeat, InTileCons))),
                TileOrientation|TILE_HWC,
                KCArgs,
                Calls(10,
                        Call("NE16_Enable", DWConv?LOC_D0_PROLOG:LOC_D1_PROLOG, Bindings(0)),
                        // Call("NE16_SoftReset", DWConv?LOC_D0_PROLOG:LOC_D1_PROLOG, Bindings(0)),
                        SetBiasKerName?Call(SetBiasKerName, DWConv?LOC_LOOP:LOC_D0_PROLOG,
                                Bindings(6,
                                        K_Arg("ConvOut", KER_ARG_TILE),                                         /* SetBias output tile */
                                        K_Arg("ConvOut", KER_ARG_TILE_W),                                       /* SetBias output tile width */
                                        K_Arg("ConvOut", KER_ARG_TILE_H),                                       /* SetBias output tile height */
                                        ParFeat?K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, Os):Imm(1),           /* Number of output features in this tile */
                                        K_Arg("Bias", KER_ARG_TILE),                                            /* SetBias Bias tile */
                                        K_TileOper("Infos", "char *", '@', AT_INF_BIASN)                        /* Bias Norm */
                                )
                        ):AT_NO_CALL,
                        Call("NE16_SoftReset", DWConv?LOC_LOOP:LOC_D0, Bindings(0)),
                        Call(ConvKerName, DWConv?LOC_LOOP:LOC_D0,
                                SeqConvBindings?
                                SeqConvBindings:
                                Bindings(29,
                                        K_Arg("In", KER_ARG_TILE),                                              /* Conv input tile */
                                        K_Arg("Filter", KER_ARG_TILE),                                          /* Conv filter */
                                        NeedSetBias?AT_IGNORE_ARG_BINDING:K_Arg("Bias", KER_ARG_TILE),                                            /* Conv Bias when depth wise conv*/
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE),                       /* Conv output */
                                        NeedReductScale?AT_IGNORE_ARG_BINDING:K_Arg("Scale", KER_ARG_TILE),                                           /* Per channel scale tile */
                                        NeedReductScale?AT_IGNORE_ARG_BINDING:K_Arg("ScaleN", KER_ARG_TILE),                                          /* Per channel scale normalization tile */
                                        NE16_ParFeat?K_ArgPar("Filter", KER_ARG_PARTILE_SIZE, D0):Imm(InFeat),  /* Number of input features in this tile */
                                        NE16_ParFeat?K_ArgPar("Filter", KER_ARG_LOADEDPARTILE_SIZE, D0):Imm(InFeat), /* Total Number of loaded input features in case of promotion */
                                        K_Arg("In", KER_ARG_TILE_H),                                            /* Conv input tile height */
                                        K_Arg("In", KER_ARG_TILE_W),                                            /* Conv input tile width */
                                        K_ArgPar(NeedConvout?"ConvOut":"Out", KER_ARG_PARTILE_SIZE, Os),        /* Number of output features in this tile */
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE_H),
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE_W),
                                        Imm(PadValue),
                                        K_Arg("In", KER_ARG_TILE_PAD),                                          /* Conv Padding */
                                        K_ArgPred("In", KER_ARG_TILELAST, D0),
                                        K_ArgPred("In", KER_ARG_TILEFIRST, D0),
                                        Imm(Filter_DataSizeBits),
                                        Imm(DEFAULT_NE16_JOB_CFG),                                              /* MOVE TO INFOS !!!! */ 
                                        K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4),               /* W_Offset */
                                        NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fx */
                                        NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridex */
                                        NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dx */
                                        NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fy */
                                        NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridey */
                                        NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dy */
                                        FusedConvAct?K_Arg("BuffOut", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
                                        FusedConvAct?K_Arg("Infos", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
                                        FusedConvAct&&(ExtraArgs&&ExtraArgs->NumArgs)?K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE):AT_IGNORE_ARG_BINDING
                                )
                        ),
                        (PrepareAndFire==0)?AT_NO_CALL:
                        Call("NE16_FireJob", DWConv?LOC_LOOP:LOC_D0, Bindings(0)),
                        (PrepareAndFire==0)?AT_NO_CALL:
                        Call("NE16_WaitJob", DWConv?LOC_LOOP:LOC_D0, Bindings(0)),
                        (DPReductionKerName==0)?AT_NO_CALL:
                        Call(DPReductionKerName, DWConv?LOC_LOOP:LOC_D0_EPILOG,                          /* DPReduction also take care of optional activation */
                                RedBindings
                        ),
                        (PoolKerName==0)?AT_NO_CALL:
                        Call(PoolKerName, DWConv?LOC_LOOP:LOC_D0_EPILOG,
                                Bindings(15,
                                        K_Arg("ConvOut", KER_ARG_TILE),
                                        K_Arg("ConvOut", KER_ARG_TILE_W),
                                        K_Arg("ConvOut", KER_ARG_TILE_H),
                                        NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,                 /* Pool Fx */
                                        NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,                 /* Pool Fy */
                                        NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,                 /* Pool Stridex */
                                        NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,                 /* Pool Stridey */
                                        K_ArgPred("ConvOut", KER_ARG_TILEFIRST, T0),            /* First Tile */   
                                        K_Arg("ConvOut", KER_ARG_TILE_PAD),                     /* Pool Padding */
                                        K_Arg("Out", KER_ARG_TILE),                             /* Pooling output tile */
                                        K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, Os),          /* In Features */
                                        K_Arg("Out", KER_ARG_TILE_W),                           /* Output tile width */
                                        K_Arg("Out", KER_ARG_TILE_H),                           /* Output tile height */
                                        K_Arg("Infos", KER_ARG_TILE)                            /* Infos */,
                                        !NeedReduct&&(ActOper!=KOP_CUSTOM)&&ExtraArgs&&ExtraArgs->NumArgs?K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE):Imm(0)

                                )
                        ),
                        (CustomActKerName && !FusedConvAct)?
                        Call(Ctrl->CustomActivationName, DWConv?LOC_LOOP:LOC_D0_EPILOG,                                             /* DP Reduction also take care of optional activation */
                                CABindings
                        ):AT_NO_CALL,
                        Call("NE16_Disable", DWConv?LOC_D0_EPILOG:LOC_D1_EPILOG, Bindings(0))
                ),
                KArgs
        );
        if (Kernel) {
                int InFeatPadded = (InFeat%16)?16*(InFeat/16+1):InFeat;
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDim(Name, "In", 4, Height, Width, InFeat, Abs(In_DataSize));
                if (DWConv) AddKernelArgDim(Name, "Filter", 4, Fcx, Fcy, InFeatPadded, 1);
                else AddKernelArgDim(Name, "Filter", 5, OutFeat, Fcx, Fcy, InFeatPadded, 1);
                AddKernelArgDim(Name, "Bias", 2, OutFeat, Bias_DataSize);
                AddKernelArgDim(Name, "Out", 4, Ho, Wo, OutFeat, Abs(Out_DataSize));
                AddKernelArgDim(Name, "Scale", 2, OutFeat, 1);
                AddKernelArgDim(Name, "ScaleN", 2, OutFeat, 1);
                AddKernelArgDim(Name, "Infos", 2, AT_INF_NE16_DIM, 1);
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
        			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}

                AT_PrepareForTest_SQ8(Name, InFeat, OutFeat, Width, Height, Bias_DataSize,
                                      ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, PadInc,
                                      PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PadInp,
                                      ActOper);
        }
        return Kernel;
}

int CNN_ConvolutionNE16(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T PoolOper,
        int Fpx,
        int Fpy,
        int Dpx,
        int Dpy,
        int Spx,
        int Spy,
        int PoolPad,

        KernelOper_T ActOper
        )

{
        //if (Fcx==1 && Fcy==1 && Height==1 && Width==1 && !(Abs(In_DataSize) == 2) && (Ctrl && !Ctrl->AvoidConvToLinear)) {

        unsigned int MinTile;
        unsigned int InTileCons;
        if (PoolOper==KOP_NONE) {
	        if ( ( ((Fcy==1 && Height==1) && (Fcx==1 && Width==1) && ConvPad==0) || (Height==Fcy && Fcx==Width && !ConvPad) ) && (!Ctrl || !Ctrl->AvoidConvToLinear)) {
	                GenTilingInfo("%s is a pointwise on 1x1 input --> Mapping to CNN_Linear_NE16\n", Name);
	                CNN_LinearAct_NE16(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat*Fcx*Fcy, OutFeat, KOP_LINEAR, ActOper);
	                return 1;
	        }
                Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
        }
        unsigned int TileCons = CNN_Scm(Scy, Spy);
        unsigned int OrgTileCons = TileCons;

        Kernel_T *Ker = 0, *Sol1 = 0, *Sol2 = 0;
        int DW = (ConvOper==KOP_CONV_DW);
        int PW = (ConvOper==KOP_CONV) && ((Fcx==1) && (Fcy==1));
        float K = DW?0.8:0.5;

        if (TileCons == 1) TileCons = 3;
        else if ((Fcx==3) && (Fcy==3) && (Scx == 2) && (Scy == 2) && (Dcx == 1) && (Dcy == 1)) TileCons = 4;
        else TileCons = CNN_Scm(TileCons, 3);
        unsigned int Sol1TileCons = TileCons, Sol2TileCons = TileCons;

        if (Ctrl && (!DW && !PW && Ctrl->EnableIm2Col==1)) {
                int SequentialIm2Col = Ctrl->HWC;
                AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
                GenTilingDebug("---------------------------------------------------------- CNN_ConvolutionNE16 MM: %s ---------------------------------------------------------------------------\n", Name);
                Ker = CNN_MM_ConvolutionNE16(Name, Ctrl, 
                                             In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                                             ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper, 1, SequentialIm2Col);
                   if (Ker) return 1;
                if (Height == 1) {
                        // Before trying tiling inchannels, we try with vertical tiling if it is a 1D convolution
                        CNN_GenControl_T InternalCtrl;
                        if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
                        else       InternalCtrl = *Ctrl;
                        CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(1));
                        Ker = CNN_MM_ConvolutionNE16(Name, &InternalCtrl, 
                                                In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                                                ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper, 1, SequentialIm2Col);
                        if (Ker) return 1;
                }
                AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
                Ker = CNN_MM_ConvolutionNE16(Name, Ctrl, 
                                             In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                                             ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper, 0, SequentialIm2Col);
                if (Ker) return 1;
                // GenTilingError("---------------------------------------------------------- MM NO SOLUTION FOUND ---------------------------------------------------------------------------\n");
        }
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
        int ForceFullTile = 0;
        if (Ctrl && (Ctrl->ForceFullFeatTilesNE16)) {
                ForceFullTile = (int) (Ctrl->ForceFullFeatTilesNE16);
        }
        GenTilingDebug("---------------------------------------------------------- CNN_ConvolutionNE16: %s ------------------------------------------------------------------------------\n", Name);
        GenTilingDebug("\n\n>>>>>>>>>> FULL INFEAT\n");
        Ker = CNN_ConvolutionNE16_Internal(Name, Ctrl,
                    In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                    ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper,
                    0, 1, TileCons);
        if (Ker) Sol1 = CopyAndPopUserKernel(Ker);
        else if (OrgTileCons != TileCons) {
                Sol1TileCons = OrgTileCons;
                Ker = CNN_ConvolutionNE16_Internal(Name, Ctrl,
                                In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                                ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper,
                                0, 1, OrgTileCons);
                if (Ker) Sol1 = CopyAndPopUserKernel(Ker);
        }
        if ((!ForceFullTile) && (InFeat>16)) {
                GenTilingDebug("\n\n>>>>>>>>>> TILED INFEAT\n");
                Ker = CNN_ConvolutionNE16_Internal(Name, Ctrl,
                            In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                        ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper,
                        0, 0, TileCons);
                if (Ker) Sol2 = CopyAndPopUserKernel(Ker);
                else if (OrgTileCons != TileCons) {
                    Sol2TileCons = OrgTileCons;
                    Ker = CNN_ConvolutionNE16_Internal(Name, Ctrl,
                                In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                            ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper,
                            0, 0, OrgTileCons);
                    if (Ker) Sol2 = CopyAndPopUserKernel(Ker);
                }
        }
        if (Sol1 && Sol2) {
                int TakeSol1 = (PW || ((K*Sol1->Cost->TileOverhead) < Sol2->Cost->TileOverhead));
                Kernel_T *Sol = TakeSol1?Sol1:Sol2;
                int Full = (GetKernelTileSize(Sol, "In", D0) == InFeat);

                GenTilingDebug("Eval [%s] CNN_ConvolutionNE16, %35s: %s InFeat: %4d/%4d, Tile: %4d/%4d, Tiling Overhead:  %f %s (%s overhead is %f)\n",
                        DW?"DW":"PW", Name, Full?"FULL ":"TILED", InFeat, GetKernelTileSize(Sol, "In", D0), GetKernelTileSize(Sol, "In", T0),
                        TakeSol1?Sol1TileCons:Sol2TileCons, Sol->Cost->TileOverhead,  (TakeSol1)?"FULL ":"TILED",
                        (!TakeSol1)?"FULL ":"TILED", (!TakeSol1)?Sol1->Cost->TileOverhead:Sol2->Cost->TileOverhead);
                if (TakeSol1) {
                    PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
                } else {
                    PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
                }
        } else if (Sol1) {
                Kernel_T *Sol = Sol1;
                int Full = (GetKernelTileSize(Sol, "In", D0) == InFeat);
                GenTilingDebug("Eval [%s] CNN_ConvolutionNE16, %35s: %s InFeat: %4d/%4d, Tile: %4d/%4d, Tiling Overhead: %f\n", DW?"DW":"PW",
                    Name, Full?"FULL ":"TILED", InFeat, GetKernelTileSize(Sol, "In", D0), GetKernelTileSize(Sol1, "In", T0), Sol1TileCons, Sol1->Cost->TileOverhead);
                PushBackUserKernel(Sol1);
        } else if (Sol2) {
                Kernel_T *Sol = Sol2;
                int Full = (GetKernelTileSize(Sol, "In", D0) == InFeat);
                GenTilingDebug("Eval [%s] CNN_ConvolutionNE16, %35s: %s InFeat: %4d/%4d, Tile: %4d/%4d, Tiling Overhead: %f\n", DW?"DW":"PW",
                    Name, Full?"FULL ":"TILED", InFeat, GetKernelTileSize(Sol, "In", D0), GetKernelTileSize(Sol2, "In", T0), Sol2TileCons, Sol2->Cost->TileOverhead);
                PushBackUserKernel(Sol2);
        } else {
                if (Ctrl && Ctrl->TileOrientation != -1) GenTilingError("CNN_ConvolutionNE16, %s: NO SOLUTION FOUND, can't find any possible mapping", Name);
                GenTilingDebug("\n=============================== Trying Tile Orientation: TILE_VER ===============================\n\n");
                CNN_GenControl_T InternalCtrl;
                if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
                else       InternalCtrl = *Ctrl;
                CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(1));
                CNN_ConvolutionNE16(Name, &InternalCtrl, In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        }
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
        GenTilingDebug("-----------------------------------------------------------------------------------------------------------------------------------------------------------\n");
        return 1;
}

/*********************************************************************************************************************************************************************
        Generator for Linear layers followed wth channel centric scaling followed by an optional activation

        Template:
                Name:           Name of the generated user kernel

                Ctrl:           Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 0)

                Bias_DataSize:  1: byte, 2: half word, 4: word
                Scale_DataSize: 1: byte, 2: half word, 4: word

                InDim:          Number of inputs
                OutDim:         Number of outputs

                LinearOper      KOP_LINEAR
                ActOper         Optional activation function: KOP_NONE, KOP_RELU, KOP_RELUN, KOP_HSWISH, KOP_HSIGMOID, KOP_LEAKYRELU, KOP_SIGMOID, KOP_TANH

                Signature:      Name(In, Filter, Bias, Out, Scale, ScaleN, Infos)

        CNN_LinearAct_NE16
        
*********************************************************************************************************************************************************************/

static Kernel_T *CNN_LinearAct_NE16_Internal(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InDim,
        int OutDim,

        KernelOper_T LinearOper,
        KernelOper_T ActOper,

        int InFeatOneTile,
        int OutTileCons
        )

{
        if (Abs(In_DataSize)!=1 && Abs(In_DataSize)!=2) GenTilingError("Node: %s Input DataSize %d not supported in NE16", Name, In_DataSize);
        int Ws = Filter_DataSizeBits;
        unsigned long int Wp = SPACE_PROP_PAD2PREF;
        unsigned int Bs = Bias_DataSize;
        unsigned long int Wa = 0;
        int Mode16 = (Abs(In_DataSize) == 2);
        if (((Ws%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        Wa |= O_NE16_LIN | O_LINEAR;
        if (Mode16) Wa |= O_NE16_MODE16;
        unsigned int InTileCons = Mode16?16:16;
        unsigned int InFeatProp = (InFeatOneTile!=0)?SPACE_PROP_ONE_TILE:0;

        int Log = 1;
        int Iter;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        int ParFeat = 1;
        char *LinearKerName=0, *ActKerName=0, *SetBiasKerName=0;
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

        if (Ctrl) {
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
        }
        if (ActOper==KOP_CUSTOM&&!CustomActKerName)
                GenTilingError("CNN_LinearAct_NE16 Kernel: %s, KOP_CUSTOM set but no kernel name in generator controller", Name);

        /* First try to map on Linear Kernel without reduction, for that In and one full line of Weights must fit into L1 */
        if (LinearOper != KOP_LINEAR) GenTilingError("CNN_LinearAct_NE16 Kernel: %s, only KOP_LINEAR should be used as LinearOper argument", Name);

        if (ActOper != KOP_NONE && (InFeatOneTile == 1)) {
                LinearKerName = CNN_FindMatchingKernelAttr(LinearOper, ActOper, 0, CALL_NE16_KER, In_DataSize, Out_DataSize, Bias_DataSize, 0, 1, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
        }
        int FusedConvAct = LinearKerName != 0;

        if (!FusedConvAct) {
                LinearKerName = CNN_FindMatchingKernelAttr(LinearOper, KOP_NONE, 0, CALL_NE16_KER, Abs(In_DataSize), 0, Bias_DataSize, 0,0,  0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                if (LinearKerName==0) GenTilingError("CNN_LinearAct_NE16 Kernel: %s, Can't find a matching Linear basic kernel: %d %d", Name, Abs(In_DataSize), Bias_DataSize);
                if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_RELUM || ActOper == KOP_HSIGMOID || ActOper == KOP_SIGMOID || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU || ActOper == KOP_TANH))
                        GenTilingError("CNN_LinearAct_NE16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_RELUM, KOP_HSIGMOID, KOP_HSWISH, KOP_LEAKYRELU, KOP_SIGMOID or KOP_TANH", Name);
        }

        /* Also when in/out are 16bits you need to streamout 32bits but here the reduction step will be done in the cluster (KOP_DP_REDUCT) */
        int NeedReductScale = Mode16; //Abs(Out_DataSize) == 2;
        int NeedSetBias = Mode16;
        int NeedReductNoScale = !FusedConvAct && ((InTileCons < InDim) && !InFeatOneTile) || NeedSetBias || (!(ActOper == KOP_RELU || ActOper == KOP_NONE || ActOper == KOP_CUSTOM));
        int NeedReduct = !FusedConvAct && (NeedReductNoScale || NeedReductScale);

        int NeedLinOut = NeedReduct || NeedSetBias;
        unsigned int Ls = NeedLinOut?4:1;
        if (NeedReduct) {
                ActKerName = CNN_FindMatchingKernelAttr(NeedReductScale?KOP_DP_REDUCT:KOP_DP_REDUCT_NOSCALE, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, 1, CALL_HWC_KER, 4, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                if (ActKerName==0) GenTilingError("CNN_LinearAct_NE16 Kernel: %s, Can't find a matching Reduction basic kernel %d", Name, Out_DataSize);
        }
        if (NeedSetBias) {
                SetBiasKerName = CNN_FindMatchingKernelAttr(KOP_SETBIAS, KOP_NONE, ParFeat, CALL_HWC_KER, Bias_DataSize,0,0,0,4, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                if (SetBiasKerName==0) GenTilingError("CNN_LinearAct_NE16 Kernel: %s, Can't find a matching SetBias basic kernel", Name);
        }
        NeedLinOut = NeedLinOut || ActKerName;

        LayerOp += InDim*OutDim;
        if (ActOper) LayerOp += OutDim;
        LayerBandwidth += InDim*OutDim*((Filter_DataSizeBits+7)/8);
        LayerBandwidth += OutDim*Abs(Out_DataSize);
        LayerBandwidth += InDim*Abs(In_DataSize);
        LayerBandwidth += Bs*OutDim;
        LayerBandwidth += 2*1*OutDim; // Scale + ScaleN
        LayerBandwidth += AT_INF_NE16_DIM;

        int StreamoutMode   = !Mode16;
        int Streamin        = Mode16; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        int FilterMode      = 3;
        int LinearMode      = 1;
        int StridedMode     = 0;
        int NormBits        = 0;
        int WOffsetCfg      = 1;
        int QuantRightShift = 0;
        int QuantBits       = (NeedLinOut || FusedConvAct)?2:((Abs(Out_DataSize)==1)?0:1); // 00: 8bit, 01: 16bit, 10: 32bit
        int QuantNoRect     = (NeedReduct || FusedConvAct || (Out_DataSize>0 && ActOper != KOP_RELU))?1:0;
        int NormBias        = !Mode16;
        int NormShift       = 1;
        unsigned int DEFAULT_NE16_JOB_CFG = NE16_DefaultConfig(Filter_DataSizeBits, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, \
                                                               WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);

        if (Log) {
                GenTilingDebug("Linear Layer %s, %s: InDim: %d%s, Cons: %d, OutDim: %d, Cons: %d, Activation: %s\n",
                       Name, CNN_KernelOperImage(LinearOper), InDim, InFeatOneTile?" (FULL)":"(PART)", InTileCons, OutDim, OutTileCons, CNN_KernelOperImage(ActOper));
                if (LinearKerName) GenTilingDebug("Linear Kernel: %s\n", LinearKerName);
                if (ActKerName)    GenTilingDebug("Act Kernel: %s\n", ActKerName);
        }

	CKernel_Arg_T **KCArgs = AllocateCArgs(7+(ExtraArgs?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(In_DataSize>0?CNN_ArgDataType(In_DataSize,1,1):CNN_ArgDataTypeUns(-In_DataSize,1,1), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Filter");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(Bs,1,1),   "Bias");
	KCArgs[Ca++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Out_DataSize,1,1):CNN_ArgDataTypeUns(-Out_DataSize,1,1), "Out");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Scale");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,1,1),    "ScaleN");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,1,1),    "Infos");

	Object_T **KArgs = AllocateKerArgs(7+(NeedLinOut?1:0)+(ExtraArgs?ExtraArgs->NumArgs:0)+(FusedConvAct?1:0));
	int Ka=0;
        int PaddedFeat = PAD(InDim, 128); 
        v4s PadInF = {0, PaddedFeat-InDim, 0, 0};
        if (Mode16)
        // KArgs[Ka++] = KerArgP("In",     KerArgSpace(1,T0),                    O_IN|O_NTILED, PaddedFeat, 1, InDim, 1, PadInF, PadInF, Abs(In_DataSize),  0, 0, 0, "In");
        KArgs[Ka++] = KerArgPad("In",     KerArgSpace(1,T0),                    O_IN|O_NTILED, InDim, 1, 0, PaddedFeat-InDim, Abs(In_DataSize),  0, 0, 0, "In");
        else
	KArgs[Ka++] = KerArg("In",      KerArgSpace(1,D0|SPACE_PROP_PAD2PREF),OBJ_IN_DB,            1, 1,  Abs(In_DataSize),  0, 0, 0, "In");
	KArgs[Ka++] = KerArg("Filter",  KerArgSpace(2,D1,D0|Wp),              OBJ_IN_DB|O_CONST|Wa, 1, 1,  Ws,                0, 0, 0, "Filter");
	KArgs[Ka++] = KerArg("Bias",    KerArgSpace(1,D1),                    OBJ_IN_DB|O_CONST,    1, 1,  Bs,                0, 0, 0, "Bias");
        if (NeedLinOut)
        	KArgs[Ka++] = KerArg("LinOut",  KerArgSpace(1,D1),                    O_BUFF|O_ONETILE,     1, 1,  Ls,                0, 0, 0, "");
	KArgs[Ka++] = KerArg("Out",     KerArgSpace(1,D1),                    OBJ_OUT_DB,           1, 1,  Abs(Out_DataSize), 0, 0, 0, "Out");
	KArgs[Ka++] = KerArg("Scale",   KerArgSpace(1,D1),                    OBJ_IN_DB|O_CONST,    1, 1,  1,                 0, 0, 0, "Scale");
	KArgs[Ka++] = KerArg("ScaleN",  KerArgSpace(1,D1),                    OBJ_IN_DB|O_CONST,    1, 1,  1,                 0, 0, 0, "ScaleN");
	KArgs[Ka++] = KerArg("Infos",   KerArgSpace(1,T0),                    O_IN|O_BUFF|O_NTILED, 1, 1,  AT_INF_NE16_DIM*1, 0, 0, 0, "Infos");
        if (FusedConvAct)
        KArgs[Ka++] = KerArg ("BuffOut",KerArgSpace(1,T0),                    O_BUFF, 32, 1, 2*4, 0, 0, 0, "");

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (CustomActKerName) {
		CABindings = AllocateBindings(5 + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 					/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);					/* Output tile */
		CABindings[CAbind++] = K_ArgPar(NeedLinOut?"LinOut":"Out", KER_ARG_PARTILE_SIZE, D1);	/* Number of features in this tile */
		CABindings[CAbind++] = Imm(1);					                        /* Tile width */
		CABindings[CAbind++] = Imm(1);					                        /* Tile height */
	}

	ArgBindingDescr_T ** RedBindings = 0;
	int RedBind = 0;
        if (ActKerName) {
		RedBindings = AllocateBindings(9);
                RedBindings[RedBind++] = K_Arg("LinOut", KER_ARG_TILE);                                          /* Double precision input tile */
                RedBindings[RedBind++] = K_Arg("Out", KER_ARG_TILE);                                             /* Single precision output tile, warning use IO kernel when In=Out */
                RedBindings[RedBind++] = ParFeat?K_ArgPar("LinOut", KER_ARG_PARTILE_SIZE, D1):Imm(1);            /* Input tile Number of features */
                RedBindings[RedBind++] = Imm(1);                                                                 /* Input tile width */
                RedBindings[RedBind++] = Imm(1);                                                                 /* Input tile height */
                RedBindings[RedBind++] = K_Arg("Scale", KER_ARG_TILE);                                           /* Per channel scale tile */
                RedBindings[RedBind++] = K_Arg("ScaleN", KER_ARG_TILE);                                          /* Per channel scale normalization tile */
                RedBindings[RedBind++] = K_Arg("Infos", KER_ARG_TILE);                                           /* Infos */
                if (CustomActKerName||!ExtraArgs||!ExtraArgs->NumArgs)
                        RedBindings[RedBind++] = AT_IGNORE_ARG_BINDING;
                else
                        RedBindings[RedBind++] = K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE);
        }

	if (ExtraArgs) {
		for (int i=0; i<ExtraArgs->NumArgs; i++) {
			char * ArgName = ExtraArgs->Args[i].ArgName;
			int ArgLen = ExtraArgs->Args[i].ArgLen;
			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
			int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
			KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
	        	KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
			if (CustomActKerName)
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
		}
	}

        KernelInfos_T *Infos = (KernelInfos_T *) AT_Calloc(sizeof(KernelInfos_T), 1);
        Infos->Oper = LayerOp;
        Infos->Bandwidth = LayerBandwidth;
        Kernel_T *Kernel = UserKernelInfos(Name,
                KernelIterSpace(3, IterTiledSpace(T0), IterParSpace(D1, OutDim, OutTileCons), IterParSpace(D0|InFeatProp, InDim, InTileCons)),
                TileOrientation,
                KCArgs,
                Calls(7,
                        Call("NE16_Enable", LOC_PROLOG, Bindings(0)),
                        SetBiasKerName?Call(SetBiasKerName, LOC_D0_PROLOG,
                                Bindings(6,
                                        K_Arg("LinOut", KER_ARG_TILE),                                         /* SetBias output tile */
                                        Imm(1),                                                                /* SetBias output tile width */
                                        Imm(1),                                                                /* SetBias output tile height */
                                        ParFeat?K_ArgPar("LinOut", KER_ARG_PARTILE_SIZE, D1):Imm(1),           /* Number of output features in this tile */
                                        K_Arg("Bias", KER_ARG_TILE),                                           /* SetBias Bias tile */
                                        K_TileOper("Infos", "char *", '@', AT_INF_BIASN)                       /* Bias Norm */
                                )
                        ):AT_NO_CALL,
                        Call("NE16_SoftReset", LOC_D0, Bindings(0)),
                        Call(LinearKerName, LOC_D0,
                                Bindings(16,
                                        K_Arg("In", KER_ARG_TILE),                                              /* Conv input tile */
                                        K_Arg("Filter", KER_ARG_TILE),                                          /* Conv filter */
                                        K_Arg("Bias", KER_ARG_TILE),                                            /* Conv Bias when depth wise conv*/
                                        K_Arg(NeedLinOut?"LinOut":"Out", KER_ARG_TILE),                         /* Conv output */
                                        K_Arg("Scale", KER_ARG_TILE),                                           /* Per channel scale tile */
                                        K_Arg("ScaleN", KER_ARG_TILE),                                          /* Per channel scale normalization tile */
                                        Mode16?Imm(InDim):K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0),             /* Number of input features in this tile */
                                        K_ArgPar(NeedLinOut?"LinOut":"Out", KER_ARG_PARTILE_SIZE, D1),          /* Number of output features in this tile */
                                        K_ArgPred("In", KER_ARG_TILELAST, D0),                                  /* First In Tile */
                                        K_ArgPred("In", KER_ARG_TILEFIRST, D0),                                 /* Last In Tile */
                                        K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4),               /* W_Offset */
                                        Imm(Filter_DataSizeBits),
                                        Imm(DEFAULT_NE16_JOB_CFG),                                              /* MOVE TO INFOS !!!! */ 
                                        FusedConvAct?K_Arg("BuffOut", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
                                        FusedConvAct?K_Arg("Infos", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
                                        FusedConvAct&&((ActOper!=KOP_CUSTOM)&&ExtraArgs&&ExtraArgs->NumArgs)?K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE):AT_IGNORE_ARG_BINDING
                                )
                        ),
                        (ActKerName==0)?AT_NO_CALL:
                        Call(ActKerName, LOC_D0,                                                                /* DP Reduction also take care of optional activation */
                                RedBindings
                        ),
                        (ActOper!=KOP_CUSTOM)?AT_NO_CALL:
                        Call(CustomActKerName, LOC_D0_EPILOG,                                             /* DP Reduction also take care of optional activation */
                                CABindings
                        ),
                        Call("NE16_Disable", LOC_EPILOG, Bindings(0))
                ),
                KArgs,
                Infos,
                KERNEL_FLAGS_RUN_ON_CLUSTER
        );
        if (Kernel) {
                //AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                //AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDim(Name, "In", 2, InDim, 1);
                AddKernelArgDim(Name, "Filter", 3, OutDim, InDim, Abs(In_DataSize));
                AddKernelArgDim(Name, "Bias", 2, OutDim, Bias_DataSize);
                AddKernelArgDim(Name, "Out", 2, OutDim, Abs(Out_DataSize));
                AddKernelArgDim(Name, "Scale", 2, OutDim, 1);
                AddKernelArgDim(Name, "ScaleN", 2, OutDim, 1);
                AddKernelArgDim(Name, "Infos", 2, AT_INF_NE16_DIM, 1);
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
        			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
                AT_PrepareForTest_SQ8(Name, InDim,OutDim,1,1, Bias_DataSize, LinearOper, 0,0,0,0,0,0,(v4s)0, 0, 0,0,0,0,0,0,(v4s)0, ActOper);
        }
        return Kernel;
}



int CNN_LinearAct_NE16(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

        int InDim,
        int OutDim,

        KernelOper_T LinearOper,
        KernelOper_T ActOper
        )

{
        //if (Abs(In_DataSize)==2) return CNN_ConvolutionNE16(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits, InDim, OutDim, 1, 1, KOP_CONV,1,1,1,1,1,1,0,0, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        // if (InDim < 64) {
        //     printf("In Dimension is too small for NE16 LinearMode level of parallelism: Mapping to 1x1\n");
        //     CNN_GenControl_T InternalCtrl;
        //     if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
        //     else       InternalCtrl = *Ctrl;
        //     InternalCtrl.AvoidConvToLinear = 1;

        //     return CNN_ConvolutionNE16(Name, &, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits, InDim, OutDim, 1, 1, KOP_CONV,1,1,1,1,1,1,0,0, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        // }
        Kernel_T *Ker = 0, *Sol1 = 0, *Sol2 = 0;
        float K = 0.7;
        GenTilingDebug("---------------------------------------------------------- CNN_LinearNE16: %s ------------------------------------------------------------------------------\n", Name);

        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);

        Ker = CNN_LinearAct_NE16_Internal(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InDim, OutDim, LinearOper, ActOper, 1, 32);
        if (Ker) Sol1 = CopyAndPopUserKernel(Ker);
        else {
                /* Mode 16 only supports Total feat in 1 Tile */
                if (In_DataSize == 2)
                        Ker = CNN_LinearAct_NE16_Internal(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InDim, OutDim, LinearOper, ActOper, 0, 32);
                else
                        Ker = 0;
                if (Ker) Sol1 = CopyAndPopUserKernel(Ker);
        }
        Ker = CNN_LinearAct_NE16_Internal(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InDim, OutDim, LinearOper, ActOper, 1, 1);
        if (Ker) Sol2 = CopyAndPopUserKernel(Ker);
        else {
                /* Mode 16 only supports Total feat in 1 Tile */
                if (In_DataSize == 2)
                        Ker = CNN_LinearAct_NE16_Internal(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InDim, OutDim, LinearOper, ActOper, 0, 1);
                else
                        Ker = 0;
                if (Ker) Sol2 = CopyAndPopUserKernel(Ker);
        }

        if (Sol1 && Sol2) {
                int TakeSol1 = ((K*Sol1->Cost->TileOverhead) < Sol2->Cost->TileOverhead);
                Kernel_T *Sol = TakeSol1?Sol1:Sol2;
                int Full = (GetKernelTileSize(Sol, "In", D0) == InDim);
                GenTilingDebug("Eval CNN_LinearAct_NE16, %35s: %s InDim: %4d/%4d, OutDim: %4d/%4d, Tiling Overhead: %f (%s overhead is %f)\n",
                       Name, Full?"FULL ":"TILED", InDim, GetKernelTileSize(Sol, "In", D0), OutDim, GetKernelTileSize(Sol, "Out", D1),
                       Sol->Cost->TileOverhead, (!TakeSol1)?"FULL ":"TILED", (!TakeSol1)?Sol1->Cost->TileOverhead:Sol2->Cost->TileOverhead);
                if (TakeSol1) {
                        PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
                } else {
                        PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
                }
        } else if (Sol1) {
                Kernel_T *Sol = Sol1;
                int Full = (GetKernelTileSize(Sol, "In", D0) == InDim);
                GenTilingDebug("Eval CNN_LinearAct_NE16, %35s: %s InDim: %4d/%4d, OutDim: %4d/%4d, Tiling Overhead: %f\n",
                        Name, Full?"FULL ":"TILED", InDim, GetKernelTileSize(Sol, "In", D0), OutDim, GetKernelTileSize(Sol, "Out", D1), Sol->Cost->TileOverhead);
                PushBackUserKernel(Sol1);
        } else if (Sol2) {
                Kernel_T *Sol = Sol2;
                int Full = (GetKernelTileSize(Sol, "In", D0) == InDim);
                GenTilingDebug("Eval CNN_LinearAct_NE16, %35s: %s InDim: %4d/%4d, OutDim: %4d/%4d, Tiling Overhead: %f\n",
                        Name, Full?"FULL ":"TILED", InDim, GetKernelTileSize(Sol, "In", D0), OutDim, GetKernelTileSize(Sol, "Out", D1), Sol->Cost->TileOverhead);
                PushBackUserKernel(Sol2);
        } else {
                GenTilingWarning("CNN_LinearAct_NE16, %s: NO SOLUTION FOUND, can't find any possible mapping: trying with 1x1 convolution", Name);
                return CNN_ConvolutionNE16(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits, InDim, OutDim, 1, 1, KOP_CONV,1,1,1,1,1,1,0,0, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        }

        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
        return 1;

}


/*********************************************************************************************************************************************************************
        Generator for Matrix Multiplication layers with channel centric scaling followed by an optional Activation.

        Can be used for 1x1 convolutions with Filters in In1 [OutFeat x InFeat] and Features in In2 [InFeat x W*H]
        When non unit strides are used they apply to In2, produced output is [OutFeat x Floor((W+Scx-1)/Scx)*Floor((H+Scy-1)/Scy)]
        Bias [OutFeat x 1] is added to each individual features
        Line x Col sum of products are evaluated on 32 bits therefore, when used for 1x1 convolution, this generator is equivalent to KOP_CONV_DP

        Template:
                Name:           Name of the generated user kernel

                Ctrl:           Overide generator default options

                Bias_DataSize:  1: byte, 2: half word,
                Scale_DataSize: 1: byte, 2: half word, 4: word

                ColM1:          Number of colums for matrix In1, for 1x1 convolution this is InFeat
                LineM1:         Number of lines for matrix In1, for 1x1 convolution this is OutFeat
                ColM2:          Number of colums for matrix In2, for 1x1 convolution this is W*H
                LineM2:         Number of lines for matrix In2, for 1x1 convolution this is InFeat

                MatMulOper:     Should always be KOP_MATMUL

                ActOper:        Optionnal Activation (KOP_RELU, KOP_RELUN, KOP_HSWISH, KOP_HSIGMOID, KOP_LEAKYRELU)

                Signature:      Name(In2, In1, Bias, Out, Scale, ScaleN, Infos)

        CNN_MatMulAct_SQ8
        
*********************************************************************************************************************************************************************/

// Returns floor of square root of x
int floorSqrt(int x)
{
        // Base cases
        if (x == 0 || x == 1) return x;

        // Staring from 1, try all numbers until
        // i*i is greater than or equal to x.
        int i = 1, result = 1;
        while (result <= x) {
                i++;
                result = i * i;
        }
        return i - 1;
}

int larger_than_3(int sz)
{
        int limit = floorSqrt(sz);
        // First try to find the largest multiple of 3 that can do the job
        int ret_val = 0;
        for (int i=3; i<=limit; i+=3) {
                if (sz%i==0) ret_val = sz/i;
        }
        if (ret_val) return ret_val;
        // Else try to find the 'higher than 3' value that can work
        for (int i=3; i<=limit; i++) {
                if (sz%i==0) return sz/i;
        }
        if (sz%2==0) return sz/2;
        return 1;
}

int CNN_MatMulAct_NE16(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Filter_DataSizeBits,
        int PadValue,

        int ColM1,
        int LineM1,
        int ColM2,
        int LineM2,

        KernelOper_T MatMulOper,
        KernelOper_T ActOper
        )

{
        GenTilingDebug(">>>>>>>>>>>>>>>>>>>> CNN_MatMulAct_NE16: Generating code for: %s\n", Name);
        int Width = larger_than_3(LineM1);
        int Height = LineM1 / Width;
        if (Width != 1 || (LineM1 == 1 && Width == 1) || ((Width * Height) <= 3)) {
                GenTilingInfo("CNN_MatMulAct_NE16: LM1xCM1 * LM2xCM2 (%dx%d * %dx%d) --> HxWxCinxCout (%dx%dx%dx%d)\n", LineM1, ColM1, LineM2, ColM2, Height, Width, ColM1, ColM2);
                return CNN_ConvolutionNE16(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits, ColM1, ColM2, Width, Height, KOP_CONV,1,1,1,1,1,1,0, PadValue, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        }

        CKernel_Arg_T **GroupCArgs;
        CKernelCall_T **GroupCCalls;
        Object_T **GroupKerArgs;

        Height = 3;
        Width = LineM1 / Height;
        int Rem = LineM1 % Height;

        GenTilingDebug("CNN_MatMulAct_NE16: LM1xCM1 * LM2xCM2 (%dx%d * %dx%d) --> HxWxCinxCout (%dx%dx%dx%d)\n", LineM1, ColM1, LineM2, ColM2, Height, Width, ColM1, ColM2);

        char *BodyName = AppendNames(Name, "Body");
        char *RemName = AppendNames(Name, "Rem");
	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        if (Ctrl) {
                if (ActOper == KOP_CUSTOM) {
                        if (!Ctrl->CustomActivationName) GenTilingError("CNN_BatchedMatMulAct_NE16: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
        }

        CNN_GenControl_T InternalCtrl;
        if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
        else       InternalCtrl = *Ctrl;
        InternalCtrl.AvoidConvToLinear = 1;

        OpenKernelGroup(Name);
        CNN_ConvolutionNE16(
                BodyName, &InternalCtrl, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits,
                ColM1, ColM2, Width, Height, KOP_CONV,1,1,1,1,1,1,0,PadValue, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        if (Rem) {
                CNN_ConvolutionNE16(
                        RemName, &InternalCtrl, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits,
                        ColM1, ColM2, Rem, 1, KOP_CONV,1,1,1,1,1,1,0,PadValue, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        }
        CloseKernelGroup();

        int Is = Abs(In_DataSize), Os = Abs(Out_DataSize), Bs = Abs(Bias_DataSize);
        KerDynamicSymbols(6, US_Int("Os", Os), US_Int("Is", Is), US_Int("ColM1", ColM1), US_Int("ColM2", ColM2), US_Int("Width", Width), US_Int("Height", Height));

        GroupCArgs = AllocateCArgs(7 + (ExtraArgs?ExtraArgs->NumArgs:0));
        int A = 0;
        GroupCArgs[A++] = TCArg(In_DataSize>0?CNN_ArgDataType(Is,1,1):CNN_ArgDataTypeUns(Is,1,1),   "In");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1),    "Filter");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(Bs,1,1),   "Bias");
        GroupCArgs[A++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Os,1,1):CNN_ArgDataTypeUns(Os,1,1),   "Out");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Scale");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(1,1,1),    "ScaleN");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(1,1,1),    "Infos");

        GroupKerArgs = AllocateKerArgs(7 + (ExtraArgs?ExtraArgs->NumArgs:0));
        int KA = 0;
        GroupKerArgs[KA++] = KerGroupArg("In",     O_IN,        LineM1*ColM1,          Is,     "In");
        GroupKerArgs[KA++] = KerGroupArg("Filter", O_IN,        LineM2*ColM2,           1, "Filter");
        GroupKerArgs[KA++] = KerGroupArg("Bias",   O_IN,        ColM2,                 Bs,   "Bias");
        GroupKerArgs[KA++] = KerGroupArg("Out",    O_OUT,       LineM1*ColM2,          Os,    "Out");
        GroupKerArgs[KA++] = KerGroupArg("Scale",  O_IN,        ColM2,                  1,  "Scale");
        GroupKerArgs[KA++] = KerGroupArg("ScaleN", O_IN,        ColM2,                  1, "ScaleN");
        GroupKerArgs[KA++] = KerGroupArg("Infos",  O_IN|O_NTILED, AT_INF_NE16_DIM,      1,  "Infos");

	ArgBindingDescr_T ** BodyBindings = AllocateBindings(8 + (ExtraArgs?ExtraArgs->NumArgs:0));
	int BodyBind = 0;
        BodyBindings[BodyBind++] = KG_ArgOper("In", '+', 0);
        BodyBindings[BodyBind++] = KG_ArgOper("Filter", '+', 0);
        BodyBindings[BodyBind++] = KG_ArgOper("Bias",  '+', 0);
        BodyBindings[BodyBind++] = KG_ArgOper("Out",  '+', 0);
        BodyBindings[BodyBind++] = KG_ArgOper("Scale", '+', 0);
        BodyBindings[BodyBind++] = KG_ArgOper("ScaleN",'+', 0);
        BodyBindings[BodyBind++] = KG_ArgOper("Infos", '+', 0);

	ArgBindingDescr_T ** RemBindings = 0;
	int RemBind = 0;
        if (Rem) {
                RemBindings = AllocateBindings(8 + (ExtraArgs?ExtraArgs->NumArgs:0));
                RemBindings[RemBind++] = KG_ArgOperCharPnt("In", '+', Is*ColM1*Height*Width);
                RemBindings[RemBind++] = KG_ArgOper("Filter", '+', 0);
                RemBindings[RemBind++] = KG_ArgOper("Bias",  '+', 0);
                RemBindings[RemBind++] = KG_ArgOperCharPnt("Out", '+', Os*ColM2*Height*Width);
                RemBindings[RemBind++] = KG_ArgOper("Scale", '+', 0);
                RemBindings[RemBind++] = KG_ArgOper("ScaleN",'+', 0);
                RemBindings[RemBind++] = KG_ArgOper("Infos", '+', 0);
        }

	if (ExtraArgs) {
		for (int i=0; i<ExtraArgs->NumArgs; i++) {
			char * ArgName = ExtraArgs->Args[i].ArgName;
			int ArgLen = ExtraArgs->Args[i].ArgLen;
			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
			int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
                        GroupCArgs[A++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
	        	GroupKerArgs[KA++] = KerGroupArg(ArgName, O_IN|O_NTILED, ArgLen, ArgSize, ArgName);
                        BodyBindings[BodyBind++] = KG_ArgOper(ArgName, '+', 0);
                        if (Rem) RemBindings[RemBind++] = KG_ArgOper(ArgName, '+', 0);
		}
	}

        GroupCCalls = AllocateCalls(1 + (Rem?1:0));
        A = 0;
        GroupCCalls[A++] =
                UserKernelCall(
                        BodyName, LOC_GROUP,
                        BodyBindings
                );
        if (Rem) {
                GroupCCalls[A++] =
                        UserKernelCall(
                                RemName, LOC_GROUP,
                                RemBindings
                        );
        }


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


int CNN_BatchedMatMulAct_NE16(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Filter_DataSizeBits,
        int PadValue,

        int NBatches,
        int ColM1,
        int LineM1,
        int ColM2,
        int LineM2,

        KernelOper_T MatMulOper,
        KernelOper_T ActOper
        )

{
        if (NBatches == 1) return CNN_MatMulAct_NE16(Name, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, Filter_DataSizeBits, PadValue, ColM1, LineM1, ColM2, LineM2, MatMulOper, ActOper);

        char *BodyName = AppendNames(Name, "Body");
	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        if (Ctrl) {
		ExtraArgs = Ctrl->ExtraActivationArgs;
        }

        OpenKernelGroup(Name);
        CNN_ConvolutionNE16(
                BodyName, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits,
                ColM1, ColM2, LineM1, 1, KOP_CONV,1,1,1,1,1,1,0,PadValue, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        CloseKernelGroup();
        int Is = Abs(In_DataSize), Os = Abs(Out_DataSize), Bs = Abs(Bias_DataSize);

	CKernel_Arg_T **KCArgs = AllocateCArgs(7+(ExtraArgs?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(In_DataSize>0?CNN_ArgDataType(Is,1,1):CNN_ArgDataTypeUns(Is,1,1),   "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(Bs,1,1),   "Bias");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,1,1),    "Filter");
	KCArgs[Ca++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Os,1,1):CNN_ArgDataTypeUns(Os,1,1),   "Out");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Scale");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,1,1),    "ScaleN");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,1,1),    "Infos");

	Object_T **KArgs = AllocateKerArgs(7+(ExtraArgs?ExtraArgs->NumArgs:0));
	int Ka=0;
	KArgs[Ka++] = KerGroupArg("In",     O_IN,        NBatches*LineM1*ColM1, Is,     "In");
	KArgs[Ka++] = KerGroupArg("Out",    O_OUT,       NBatches*LineM1*ColM2, Os,    "Out");
	KArgs[Ka++] = KerGroupArg("Filter", O_IN,        NBatches*LineM2*ColM2,  1, "Filter");
	KArgs[Ka++] = KerGroupArg("Bias",   O_IN,        ColM2,                 Bs,   "Bias");
	KArgs[Ka++] = KerGroupArg("Scale",  O_IN,        ColM2,                  1,  "Scale");
	KArgs[Ka++] = KerGroupArg("ScaleN", O_IN,        ColM2,                  1, "ScaleN");
	KArgs[Ka++] = KerGroupArg("Infos",  O_IN|O_NTILED, AT_INF_NE16_DIM,      1,  "Infos");

        ArgBindingDescr_T **CABindings = AllocateBindings(7 + (ExtraArgs?ExtraArgs->NumArgs:0));
	int CAbind = 0;

        CABindings[CAbind++] = BindKGExpr("KArg(In, Name) + LineM1*ColM1 * KArg(In, TileIndex)");
        CABindings[CAbind++] = BindKGExpr("KArg(Filter, Name) + LineM2*ColM2 * KArg(Filter, TileIndex)");
        //BindKGExpr("KArg(Bias, Name) + ColM2 * KArg(Bias, TileIndex)"),
        CABindings[CAbind++] = KG_ArgOper("Bias",  '+', 0);
        CABindings[CAbind++] = BindKGExpr("KArg(Out, Name) + LineM1*ColM2 * KArg(Out, TileIndex)");
        //BindKGExpr("KArg(Scale, Name) + ColM2 * KArg(Scale, TileIndex)"),
        //BindKGExpr("KArg(ScaleN, Name) + ColM2 * KArg(ScaleN, TileIndex)"),
        CABindings[CAbind++] = KG_ArgOper("Scale", '+', 0);
        CABindings[CAbind++] = KG_ArgOper("ScaleN",'+', 0);
        CABindings[CAbind++] = KG_ArgOper("Infos", '+', 0);


	if (ExtraArgs) {
		for (int i=0; i<ExtraArgs->NumArgs; i++) {
			char * ArgName = ExtraArgs->Args[i].ArgName;
			int ArgLen = ExtraArgs->Args[i].ArgLen;
			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
			int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
			KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
	        	KArgs[Ka++] = KerGroupArg(ArgName, O_IN|O_NTILED, ArgLen, ArgSize, ArgName);
                        CABindings[CAbind++] = KG_ArgOper(ArgName, '+', 0);
		}
	}

        KerDynamicSymbols(4,
                US_Int("LineM1", LineM1), US_Int("ColM1", ColM1),
                US_Int("LineM2", LineM2), US_Int("ColM2", ColM2)
        );
        KernelGroup_T *UKGroup = UserKernelGroupK(
                Name,
                NBatches,
                KCArgs,
                0,
                Calls(1,
                      UserKernelCall(BodyName, LOC_GROUP,
                                CABindings
                        )
                ),
                KArgs
        );
        return (UKGroup!=0);
}

static Kernel_T *CNN_DepthSeparableConv_NE16_Internal(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits1,
        int Filter_DataSizeBits2,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T ActOper
        )
{
        if (Abs(In_DataSize)!=1 && Abs(In_DataSize)!=2) GenTilingError("Node: %s Input DataSize %d not supported in NE16", Name, In_DataSize);
        int Ws1 = Filter_DataSizeBits1;
        int Ws2 = Filter_DataSizeBits2;
        unsigned long int Wa1 = 0, Wa2 = 0;
        // if (1 || ((Ws%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        if (((Ws1%8)!=0)) Wa1 = O_BIT; else Ws1 = Ws1/8;
        if (((Ws2%8)!=0)) Wa2 = O_BIT; else Ws2 = Ws2/8;
        unsigned int Wp = SPACE_PROP_PAD2PREF;
        unsigned int Bs = Bias_DataSize;
        int ParFeat = 1;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        AT_PadType PadType = PAD_BALANCED_LEFT;
        int CustomInfos = 0;
        int Mode16 = (Abs(In_DataSize) == 2);
        int NeedSetBias = Mode16;
        unsigned int InTileCons = Mode16?32:16;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;
        if (Ctrl) {
		ExtraArgs = Ctrl->ExtraActivationArgs;
                if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
                if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
 		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
                if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
                if (Ctrl->NE16SetBias != -1) NeedSetBias = NeedSetBias && Ctrl->NE16SetBias;
        }
        if (ActOper==KOP_CUSTOM&&!CustomActKerName)
                GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, KOP_CUSTOM set but no kernel name in generator controller", Name);
        int OverlapC, OverlapP;
        int TileCons = 5;
        int Wo, Ho, Wc, Hc;
        int PadCw=0, PadCh=0, PadPw=0, PadPh=0;
        v4s PadInp  = (v4s){0,0,0,0}, PadInc  = (v4s){0,0,0,0}, PadIncT = (v4s){0,0,0,0};
        char *ConvKerName1=0, *ConvKerName2=0, *PoolKerName=0, *ActKerName=0, *SetBiasKerName=0, *DPReductionKerName=0;
        int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy, NeedFpx, NeedFpy, NeedDpx, NeedDpy, NeedSpx, NeedSpy, NArgs1, NArgs2;
        int UsedWidth, UsedHeight, UsedWc, UsedHc;

        int InFeatOneTile = 1;
        unsigned int InFeatProp = (InFeatOneTile!=0)?SPACE_PROP_ONE_TILE:0;
        int OutTileCons = 32;
        int StandAloneAct = (ActOper!=KOP_NONE);
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
        int Log=1;

        if (!(ConvOper == KOP_NONE || ConvOper == KOP_CONV || ConvOper == KOP_CONV_DW))
                GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, ConvOper, expecting KOP_NONE, KOP_CONV or KOP_CONV_DW", Name);
        if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_RELUM || ActOper == KOP_HSIGMOID || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU || ActOper == KOP_SIGMOID || ActOper == KOP_TANH))
                GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_RELUM, KOP_HSIGMOID, KOP_HSWISH, KOP_LEAKYRELU, KOP_SIGMOID or KOP_TANH", Name);

        Wa1 |= O_NE16_DW; 
        Wa2 |= O_NE16_PW;
        //if (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2)) && Dcx == 1 && Dcy == 1) Wa |= O_NE16_3X3;
        if (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2))) Wa1 |= O_NE16_3X3;
        if (Mode16) {
                Wa1 |= O_NE16_MODE16;
                Wa2 |= O_NE16_MODE16;
        }

        int Fpx=1, Dpx=1, Spx=1, Fpy=1, Dpy=1, Spy=1;
        CNN_LayerOutputDim(Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, ConvOper, 1, 1, 1, 1, 1, 1, 0,
                           &Wc, &Hc, &Wo, &Ho, &PadCw, &PadCh, &PadPw, &PadPh);
        PadInc = CNN_EdgePaddingValue(PadType, PadCw, PadCh);
        PadInp = CNN_EdgePaddingValue(PadType, PadPw, PadPh);
        /* Pad value for tiling, need to accrue phantom values created for Pool padding */
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};

        CNN_TileOverlap(TileOrientation, Fcx, Fcy, Dcx, Dcy, Scx, Scy, 1, 1, 1, 1, 1, 1, &OverlapC, &OverlapP);
        UsedWc = CNN_UsedInputDimension(Wo, 1, 1, 1, PadPw);
        UsedHc = CNN_UsedInputDimension(Ho, 1, 1, 1, PadPh);
        UsedWidth  = CNN_UsedInputDimension(UsedWc, Fcx, Scx, Dcx, PadCw);
        UsedHeight = CNN_UsedInputDimension(UsedHc, Fcy, Scy, Dcy, PadCh);
        // TileCons = (TileOrientation==TILE_HOR)?CNN_Scm(Scy, Spy):CNN_Scm(Scx, Spx);

        /* Re evaluate now that we know exactly what is used */
        PadInc[1] = Max(0, PadInc[1]-(Width-UsedWidth)); PadInc[3] = Max(0, PadInc[3]-(Height-UsedHeight));
        PadInp[1] = Max(0, PadInp[1]-(Wc-UsedWc)); PadInp[3] = Max(0, PadInp[3]-(Hc-UsedHc));
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};
        UsedWc = (Wo-1)*Spx+(Dpx*(Fpx-1)+1)-PadInp[0]-PadInp[1]; UsedHc = (Ho-1)*Spy+(Dpy*(Fpy-1)+1)-PadInp[2]-PadInp[3];
        UsedWidth  = (UsedWc-1)*Scx+(Dcx*(Fcx-1)+1) -PadInc[0]-PadInc[1]; UsedHeight = (UsedHc-1)*Scy+(Dcy*(Fcy-1)+1)-PadInc[2]-PadInc[3];

        /* Layer number of operations and memory bandwidth requirements */
        LayerOp += Wc*Hc*Fcx*Fcy*InFeat + Wo*Ho*1*1*InFeat*OutFeat;
        if (ActOper) LayerOp += Wc*Hc*InFeat + OutFeat*Wo*Ho;
        LayerBandwidth += Width*Height*Abs(In_DataSize)*InFeat;
        LayerBandwidth += Wo*Ho*Abs(Out_DataSize)*OutFeat;
        LayerBandwidth += (Fcx*Fcy*Filter_DataSizeBits1*InFeat+7)/8;
        LayerBandwidth += (1*1*Filter_DataSizeBits2*InFeat*OutFeat+7)/8;
        LayerBandwidth += Bias_DataSize*(OutFeat+InFeat);
        LayerBandwidth += AT_INF_NE16_DIM;

        /* When there is a special activation (not supported by the accelerator itself), you need to streamout 32bits and do the act in the cluster but the ((*S) >> N) is done in the accelerator (KOP_DP_REDUCT_NOSCALE) */
        int NeedReductNoScale = 
                Mode16 || \
                (!(ActOper == KOP_RELU || ActOper == KOP_NONE || ActOper == KOP_CUSTOM));
        int NeedReductScale = NeedSetBias;
        int NeedReduct = NeedReductNoScale || NeedReductScale;

        ConvKerName1 = CNN_FindMatchingKernelAttr(KOP_CONV_DW, KOP_NONE, 0, CALL_NE16_KER, Abs(In_DataSize), Abs(Out_DataSize), Bias_DataSize, 0, 4, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
                                                  &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, &NArgs1);
        if (ConvKerName1==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Convolution basic kernel", Name);
        if (((Wo*Ho) > 3) && ( ((Wo*Ho) < 200) || (Min(Ho, Wo) % 3) )\
        ) {
                ConvOper = KOP_CONV1D;
        }
        ConvKerName2 = CNN_FindMatchingKernelAttr(ConvOper, KOP_NONE, 0, CALL_NE16_KER, Abs(In_DataSize), Abs(Out_DataSize), Bias_DataSize, 0, 4, 1, 1, 1, 1, 1, 1,
                                                  &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, &NArgs2);
        if (ConvKerName2==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Convolution basic kernel", Name);

        if (NeedReduct) {
                DPReductionKerName = CNN_FindMatchingKernelAttr(NeedReductScale?KOP_DP_REDUCT:KOP_DP_REDUCT_NOSCALE, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, 1, CALL_HWC_KER,
                                                                4, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                if (DPReductionKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Reduction basic kernel %d %s", Name, Out_DataSize, NeedReductNoScale?"NoScale":"Scale");
        }
        if (NeedSetBias) {
                SetBiasKerName = CNN_FindMatchingKernelAttr(KOP_SETBIAS, KOP_NONE, ParFeat, CALL_HWC_KER, Bias_DataSize,0,0,0,4, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                if (SetBiasKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching SetBias basic kernel", Name);
        }

        // If pooling you need an extra buffer for convout but reduction can be done in the accelerator
        int NeedConvout = NeedReduct || NeedSetBias || PoolKerName;
        unsigned int Cos = NeedConvout?4:1;

        if (Log) {
                GenTilingDebug("InFeat: %d%s, OutFeat: %d, InFeatCons: %d\n", InFeat, InFeatOneTile?" (FULL)":"(PART)", OutFeat, InTileCons);
                GenTilingDebug("Conv => W:  %4d, Pad:[%d,%d] PadT:[%d,%d] => Wc: %d, Filter:[%d,%d]x%d Bits\n", Width,  PadInc[0], PadInc[1], PadIncT[0], PadIncT[1], Wc, Fcx, Fcy, Filter_DataSizeBits1);
                GenTilingDebug("     => H:  %4d, Pad:[%d,%d] PadT:[%d,%d] => Hc: %d\n", Height, PadInc[2], PadInc[3], PadIncT[2], PadIncT[3], Hc);
                GenTilingDebug("%s -- >ConvOut_DataSize: %d\n", NeedConvout?"NeedConvOut":"NoConvOut", Cos);
                GenTilingDebug("Pool => Wc: %4d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d] %d\n", UsedWc, PadInp[0], PadInp[1], Wo, Fpx, Fpy, Mode16);
                GenTilingDebug("     => Hc: %4d, Pad:[%d,%d] => Ho: %d\n", UsedHc, PadInp[2], PadInp[3], Ho);
                GenTilingDebug("OverlapC: %d\n", OverlapC);
                GenTilingDebug("OverlapP: %d\n", OverlapP);
                GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
                GenTilingDebug("UsedC   : [%d x %d]\n", UsedWc, UsedHc);
                if (SetBiasKerName) GenTilingDebug("%20s: %s\n", "SetBiasKerName", SetBiasKerName);
                if (ConvKerName1) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName1);
                if (ConvKerName2) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName2);
                if (DPReductionKerName) GenTilingDebug("%20s: %s\n", "DPReductionKerName", DPReductionKerName);
                if (PoolKerName) GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
                GenTilingDebug("Nb Oper : %lld\n", LayerOp);

        }
        /* User kernel C arguments */
        CKernel_Arg_T **KCArgs = AllocateCArgs((CustomInfos)?13:12);
        Kernel_T *Kernel;
        // int MinTile = (Fcx==1)?3:5;

        int StreamoutMode   = !NeedSetBias; // Streamout = apply *Scale >> ScaleN
        int Streamin        = NeedSetBias; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        //int FilterMode      = (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2)) && Dcx == 1 && Dcy == 1)?(DWConv?1:0):2;
        int FilterMode      = 1;
        int LinearMode      = 0;
        int StridedMode     = (Fcx==3 && Fcy==3 && Scx==2 && Scy==2)?1:0;
        int NormBits        = 0;
        int WOffsetCfg      = 1;
        int QuantRightShift = 0;
        int QuantBits       = (NeedReduct)?2:(Abs(Out_DataSize)==2?2:0); // 00: 8bit, 01: 16bit, 10: 32bit --> If tiling the channel input dimension you need to streamin (need 32 bits output)
        int QuantNoRect     = (NeedReduct || (Out_DataSize>0 && ActOper != KOP_RELU))?1:0;
        int NormShift       = 1;
        int NormBias        = !NeedSetBias;
        unsigned int DEFAULT_NE16_JOB_CFG1 = NE16_DefaultConfig(Filter_DataSizeBits1, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, \
                                                                WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);

        int StreamoutMode2  = !NeedSetBias; // Streamout = apply *Scale >> ScaleN
        int Streamin2       = NeedSetBias; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        //int FilterMode2     = (Fcx==3 && Fcy==3 && ((Scx==1 && Scy==1) || (Scx==2 && Scy==2)) && Dcx == 1 && Dcy == 1)?(DWConv?1:0):2;
        int FilterMode2     = 2;
        int LinearMode2     = 0;
        int StridedMode2    = 0;
        int NormBits2       = 0;
        int WOffsetCfg2     = 1;
        int QuantRightShift2= 0;
        int QuantBits2      = (NeedReduct)?2:(Abs(Out_DataSize)==2?2:0); // 00: 8bit, 01: 16bit, 10: 32bit --> If tiling the channel input dimension you need to streamin (need 32 bits output)
        int QuantNoRect2    = (NeedReduct || (Out_DataSize>0 && ActOper != KOP_RELU))?1:0;
        int NormShift2      = 1;
        int NormBias2       = !NeedSetBias;
        unsigned int DEFAULT_NE16_JOB_CFG2 = NE16_DefaultConfig(Filter_DataSizeBits2, Mode16, StreamoutMode2, FilterMode2, LinearMode2, StridedMode2, NormBits2, Streamin2, \
                                                                WOffsetCfg2, QuantRightShift2, QuantBits2, QuantNoRect2, NormShift2, NormBias2);

        int Ca=0;
        KCArgs[Ca++] = TCArg(In_DataSize>0?CNN_ArgDataType(In_DataSize,1,1):CNN_ArgDataTypeUns(-In_DataSize,1,1), "In");
        KCArgs[Ca++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Out_DataSize,1,1):CNN_ArgDataTypeUns(-Out_DataSize,1,1), "Out");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1), "Filter1");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(Bias_DataSize,1,1),   "Bias1");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1),  "Scale1");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1), "ScaleN1");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1),  "Infos1");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1), "Filter2");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(Bias_DataSize,1,1),   "Bias2");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1),  "Scale2");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1), "ScaleN2");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1),  "Infos2");
        if (CustomInfos)
                KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1),  "CustomInfos");

        /* User kernel kernel arguments */
        Object_T **KArgs = AllocateKerArgs(13+(CustomInfos?1:0));
        int Ka=0;
        KArgs[Ka++] = KerArgPV("In",    KerArgSpace(2,T0,D0),    O_IN|O_DB|O_HWC,  Width, Height, UsedWidth, UsedHeight, PadIncT, PadInc, PadValue, Abs(In_DataSize),   OverlapC, 0, TileCons, "In");
        //if (MinTileDim && (MinTileDim > TileCons)) SetKerArgMinTileSize(KArgs[Ka-1], MinTileDim);
        KArgs[Ka++] = KerArg ("Bias1",   KerArgSpace(1,D0),       O_IN|O_DB|O_CONST,  1,     1,                                         Bs,         0, 0,        0, "Bias1");
        KArgs[Ka++] = KerArg ("Scale1",  KerArgSpace(1,D0),       O_IN|O_DB|O_CONST,  1,     1,                                         1,          0, 0,        0, "Scale1");
        KArgs[Ka++] = KerArg ("ScaleN1", KerArgSpace(1,D0),       O_IN|O_DB|O_CONST,  1,     1,                                         1,          0, 0,        0, "ScaleN1");
        KArgs[Ka++] = KerArg ("Filter1", KerArgSpace(1,D0|Wp),    O_IN|O_DB|O_CONST|Wa1, Fcx, Fcy,                                       Ws1,        0, 0,        0, "Filter1");
        KArgs[Ka++] = KerArg ("Bias2",   KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,  1,     1,                                         Bs,         0, 0,        0, "Bias2");
        KArgs[Ka++] = KerArg ("Scale2",  KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,  1,     1,                                         1,          0, 0,        0, "Scale2");
        KArgs[Ka++] = KerArg ("ScaleN2", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,  1,     1,                                         1,          0, 0,        0, "ScaleN2");
        KArgs[Ka++] = KerArg ("Filter2", KerArgSpace(2,D1,D0|Wp), O_IN|O_DB|O_CONST|Wa2, 1, 1,                                           Ws2,        0, 0,        0, "Filter2");
        KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,T0,D0),    O_BUFF|O_ONETILE|O_HWC,  Wc,    Hc,  UsedWc, UsedHc, PadInp, PadInp,        Cos, OverlapP, 0,        0, "");
        KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D1),    O_OUT|O_DB|O_HWC,        Wo,    Ho,                                         Abs(Out_DataSize),0,0,        0, "Out");
        KArgs[Ka++] = KerArg ("Infos1",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST,  AT_INF_NE16_DIM,    1,                      1,          0, 0,        0, "Infos1");
        KArgs[Ka++] = KerArg ("Infos2",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST,  AT_INF_NE16_DIM,    1,                      1,          0, 0,        0, "Infos2");
        if (CustomInfos)
                KArgs[Ka++] = KerArg ("CustomInfos",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST,  CustomInfos,    1,                      1,          0, 0,        0, "CustomInfos");


        Kernel = UserKernel(Name,
                KernelIterSpace(3, IterTiledSpace(T0), IterParSpace(D1, OutFeat, OutTileCons), IterParSpace(D0|SPACE_PROP_ONE_TILE, InFeat, InTileCons)),
                TileOrientation|TILE_HWC,
                KCArgs,
                Calls(7,
                        Call("NE16_Enable", LOC_PROLOG, Bindings(0)),
                        SetBiasKerName?Call(SetBiasKerName, LOC_D0, 
                                Bindings(6,
                                        K_Arg("ConvOut", KER_ARG_TILE),                                         /* SetBias output tile */
                                        K_Arg("ConvOut", KER_ARG_TILE_W),                                       /* SetBias output tile width */
                                        K_Arg("ConvOut", KER_ARG_TILE_H),                                       /* SetBias output tile height */
                                        ParFeat?K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D0):Imm(1),           /* Number of output features in this tile */
                                        K_Arg("Bias", KER_ARG_TILE),                                            /* SetBias Bias tile */
                                        K_TileOper("Infos", "char *", '@', AT_INF_BIASN)                        /* Bias Norm */
                                )
                        ):AT_NO_CALL,
                        Call("NE16_SoftReset", LOC_D1_PROLOG, Bindings(0)),
                        Call(ConvKerName1, LOC_D1_PROLOG,
                                Bindings(29,
                                        K_Arg("In", KER_ARG_TILE),                                              /* Conv input tile */
                                        K_Arg("Filter1", KER_ARG_TILE),                                          /* Conv filter */
                                        K_Arg("Bias1", KER_ARG_TILE),                                            /* Conv Bias when depth wise conv*/
                                        K_Arg("ConvOut", KER_ARG_TILE),                       /* Conv output */
                                        K_Arg("Scale1", KER_ARG_TILE),                                           /* Per channel scale tile */
                                        K_Arg("ScaleN1", KER_ARG_TILE),                                          /* Per channel scale normalization tile */
                                        K_ArgPar("Filter1", KER_ARG_PARTILE_SIZE, D0),  /* Number of input features in this tile */
                                        K_ArgPar("Filter1", KER_ARG_LOADEDPARTILE_SIZE, D0), /* Total Number of loaded input features in case of promotion */
                                        K_Arg("In", KER_ARG_TILE_H),                                            /* Conv input tile height */
                                        K_Arg("In", KER_ARG_TILE_W),                                            /* Conv input tile width */
                                        K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D0),        /* Number of output features in this tile */
                                        K_Arg("ConvOut", KER_ARG_TILE_H),
                                        K_Arg("ConvOut", KER_ARG_TILE_W),
                                        Imm(PadValue),
                                        K_Arg("In", KER_ARG_TILE_PAD),                                          /* Conv Padding */
                                        K_ArgPred("In", KER_ARG_TILELAST, D0),
                                        K_ArgPred("In", KER_ARG_TILEFIRST, D0),
                                        Imm(Filter_DataSizeBits1),
                                        Imm(DEFAULT_NE16_JOB_CFG1),                                              /* MOVE TO INFOS !!!! */ 
                                        K_TileOper("Infos1", "int *", '@', AT_INF_NE16_WOFFSET/4),               /* W_Offset */
                                        NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fx */
                                        NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridex */
                                        NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dx */
                                        NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fy */
                                        NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridey */
                                        NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dy */
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING
                                )
                        ),
                        Call("NE16_SoftReset", LOC_D0, Bindings(0)),
                        Call(ConvKerName2, LOC_D0,
                                Bindings(29,
                                        K_Arg("ConvOut", KER_ARG_TILE),                                              /* Conv input tile */
                                        K_Arg("Filter2", KER_ARG_TILE),                                          /* Conv filter */
                                        K_Arg("Bias2", KER_ARG_TILE),                                            /* Conv Bias when depth wise conv*/
                                        K_Arg("Out", KER_ARG_TILE),                       /* Conv output */
                                        K_Arg("Scale2", KER_ARG_TILE),                                           /* Per channel scale tile */
                                        K_Arg("ScaleN2", KER_ARG_TILE),                                          /* Per channel scale normalization tile */
                                        K_ArgPar("Filter2", KER_ARG_PARTILE_SIZE, D0),  /* Number of input features in this tile */
                                        K_ArgPar("Filter2", KER_ARG_LOADEDPARTILE_SIZE, D0), /* Total Number of loaded input features in case of promotion */
                                        K_Arg("ConvOut", KER_ARG_TILE_H),                                            /* Conv input tile height */
                                        K_Arg("ConvOut", KER_ARG_TILE_W),                                            /* Conv input tile width */
                                        K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1),        /* Number of output features in this tile */
                                        K_Arg("Out", KER_ARG_TILE_H),
                                        K_Arg("Out", KER_ARG_TILE_W),
                                        Imm(0),
                                        Imm(0),                                          /* Conv Padding */
                                        K_ArgPred("ConvOut", KER_ARG_TILELAST, D0),
                                        K_ArgPred("ConvOut", KER_ARG_TILEFIRST, D0),
                                        Imm(Filter_DataSizeBits2),
                                        Imm(DEFAULT_NE16_JOB_CFG2),                                              /* MOVE TO INFOS !!!! */ 
                                        K_TileOper("Infos2", "int *", '@', AT_INF_NE16_WOFFSET/4),               /* W_Offset */
                                        NeedFpx?Imm(1):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fx */
                                        NeedSpx?Imm(1):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridex */
                                        NeedDpx?Imm(1):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dx */
                                        NeedFpy?Imm(1):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fy */
                                        NeedSpy?Imm(1):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridey */
                                        NeedDpy?Imm(1):AT_IGNORE_ARG_BINDING,                                  /* Pooling Dy */
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING
                                )
                        ),
                        (ActOper!=KOP_CUSTOM)?AT_NO_CALL:
                        Call(CustomActKerName, LOC_D0_EPILOG,                                             /* DP Reduction also take care of optional activation */
                                Bindings(6,
                                        K_Arg("Out", KER_ARG_TILE),                                         /* Double precision input tile */
                                        K_Arg("Out", KER_ARG_TILE),                          /* Single precision output tile, warning use IO kernel when In=Out */
                                        ParFeat?K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1):Imm(1),           /* Input tile Number of features */
                                        K_Arg("Out", KER_ARG_TILE_W),                                       /* Input tile width */
                                        K_Arg("Out", KER_ARG_TILE_H),                                       /* Input tile height */
                                        (CustomInfos)?K_Arg("CustomInfos", KER_ARG_TILE):AT_NO_ARG_BINDING      /* Infos */
                                )
                        ),
                        Call("NE16_Disable", LOC_EPILOG, Bindings(0))
                ),
                KArgs
        );
        if (Kernel) {
                int InFeatPadded = (InFeat%16)?16*(InFeat/16+1):InFeat;
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDim(Name, "In", 4, Height, Width, InFeat, Abs(In_DataSize));
                AddKernelArgDim(Name, "Filter1", 4, Fcx, Fcy, InFeatPadded, 1);
                AddKernelArgDim(Name, "Filter2", 5, OutFeat, Fcx, Fcy, InFeatPadded, 1);
                AddKernelArgDim(Name, "Bias1", 2, InFeat, Bias_DataSize);
                AddKernelArgDim(Name, "Scale1", 2, InFeat, 1);
                AddKernelArgDim(Name, "ScaleN1", 2, InFeat, 1);
                AddKernelArgDim(Name, "Bias2", 2, OutFeat, Bias_DataSize);
                AddKernelArgDim(Name, "Scale2", 2, OutFeat, 1);
                AddKernelArgDim(Name, "ScaleN2", 2, OutFeat, 1);
                AddKernelArgDim(Name, "Infos1", 2, AT_INF_NE16_DIM, 1);
                AddKernelArgDim(Name, "Infos2", 2, AT_INF_NE16_DIM, 1);
                AddKernelArgDim(Name, "Out", 4, Ho, Wo, OutFeat, Abs(Out_DataSize));
                if (CustomInfos)
                        AddKernelArgDim(Name, "CustomInfos", 2, CustomInfos, 1);

        }
        return Kernel;
}

int CNN_DepthSeparableConv_NE16(
        char         *Name,

        CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits1,
        int Filter_DataSizeBits2,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

        KernelOper_T ConvOper,
        int Fcx,
        int Fcy,
        int Dcx,
        int Dcy,
        int Scx,
        int Scy,
        int ConvPad,
        int PadValue,

        KernelOper_T ActOper,
        int AlwaysTakeFusedSol
        )
{
        GenTilingDebug("======================================================= CNN_DepthSeparableConv_NE16: Start =======================================================\n");
        Kernel_T *Ker = 0, *Sol1 = 0;
        KernelGroup_T *Sol2 = 0;

        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
        Ker = CNN_DepthSeparableConv_NE16_Internal(
                Name, Ctrl,
                In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits1, Filter_DataSizeBits2, InFeat, OutFeat, Width, Height,
                KOP_CONV, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PadValue, ActOper);
        if (Ker) Sol1 = CopyAndPopUserKernel(Ker);
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);

        CKernel_Arg_T **GroupCArgs;
        CKernelCall_T **GroupCCalls;
        Object_T **GroupKerArgs;
        char *DWName = AppendNames(Name, "DW");
        char *PWName = AppendNames(Name, "PW");

        int Wc, Wo, Hc, Ho, PadCw, PadCh, PadPh, PadPw;
        CNN_LayerOutputDim(Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, ConvOper, 1, 1, 1, 1, 1, 1, 0,
                                   &Wc, &Hc, &Wo, &Ho, &PadCw, &PadCh, &PadPw, &PadPh);
        OpenKernelGroup(Name);
        CNN_ConvolutionNE16(
                DWName, Ctrl, In_DataSize, In_DataSize, Bias_DataSize, 1, Filter_DataSizeBits1,
                InFeat, InFeat, Width, Height, KOP_CONV_DW,Fcx,Fcy,Dcx,Dcy,Scx,Scy,ConvPad,PadValue, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        CNN_ConvolutionNE16(
                PWName, Ctrl, In_DataSize, Out_DataSize, Bias_DataSize, 1, Filter_DataSizeBits2,
                InFeat, OutFeat, Wc, Hc, KOP_CONV,1,1,1,1,1,1,0,0, KOP_NONE,0,0,0,0,0,0,0, ActOper);
        CloseKernelGroup();

        int Is = Abs(In_DataSize), Os = Abs(Out_DataSize), Bs = Abs(Bias_DataSize);
        GroupCArgs = AllocateCArgs(13);
        int A = 0;
        GroupCArgs[A++] = TCArg(In_DataSize>0?CNN_ArgDataType(Is,1,1):CNN_ArgDataTypeUns(Is,1,1),   "In");
        GroupCArgs[A++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Os,1,1):CNN_ArgDataTypeUns(Os,1,1),   "Out0");
        GroupCArgs[A++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Os,1,1):CNN_ArgDataTypeUns(Os,1,1),   "Out");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Filter1");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(Bs,1,1),   "Bias1");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Scale1");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(1,1,1),    "ScaleN1");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(1,1,1),    "Infos1");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Filter2");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(Bs,1,1),   "Bias2");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeUns(1,1,1), "Scale2");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(1,1,1),    "ScaleN2");
        GroupCArgs[A++] = TCArg(CNN_ArgDataType(1,1,1),    "Infos2");

        GroupCCalls = AllocateCalls(2);
        A = 0;
        GroupCCalls[A++] =
                UserKernelCall(
                        DWName, LOC_GROUP,
                        Bindings(7,
                                C_Arg("In"),
                                C_Arg("Filter1"),
                                C_Arg("Bias1"),
                                C_Arg("Out0"),
                                C_Arg("Scale1"),
                                C_Arg("ScaleN1"),
                                C_Arg("Infos1")
                        )
                );
        GroupCCalls[A++] =
                UserKernelCall(
                        PWName, LOC_GROUP,
                        Bindings(7,
                                C_Arg("Out0"),
                                C_Arg("Filter2"),
                                C_Arg("Bias2"),
                                C_Arg("Out"),
                                C_Arg("Scale2"),
                                C_Arg("ScaleN2"),
                                C_Arg("Infos2")
                        )
                );

        int Ws1 = Filter_DataSizeBits1;
        int Ws2 = Filter_DataSizeBits2;
        unsigned long int Wa1 = 0, Wa2 = 0;
        // if (1 || ((Ws%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        if (((Ws1%8)!=0)) Wa1 = O_BIT; else Ws1 = Ws1/8;
        if (((Ws2%8)!=0)) Wa2 = O_BIT; else Ws2 = Ws2/8;
        GroupKerArgs = AllocateKerArgs(13);
        A = 0;
        GroupKerArgs[A++] = KerGroupArg("In",      O_IN, InFeat*Width*Height, Is,      "In");
        GroupKerArgs[A++] = KerGroupArg("Out0",    O_IN|O_OUT|O_BUFF, InFeat*Wc*Hc, Os, "Out0");
        GroupKerArgs[A++] = KerGroupArg("Out",     O_OUT, OutFeat*Wo*Ho, Os, "Out");

        GroupKerArgs[A++] = KerGroupArg("Filter1", O_IN|Wa1,      InFeat*Fcx*Fcy,Ws1, "Filter1");
        GroupKerArgs[A++] = KerGroupArg("Bias1",   O_IN,              InFeat, Bs,   "Bias1");
        GroupKerArgs[A++] = KerGroupArg("Scale1",  O_IN,              InFeat,  1,  "Scale1");
        GroupKerArgs[A++] = KerGroupArg("ScaleN1", O_IN,              InFeat,  1, "ScaleN1");
        GroupKerArgs[A++] = KerGroupArg("Infos1",  O_IN|O_NTILED, AT_INF_NE16_DIM,      1,  "Infos1");

        GroupKerArgs[A++] = KerGroupArg("Filter2", O_IN|Wa2,      InFeat*OutFeat,Ws2, "Filter2");
        GroupKerArgs[A++] = KerGroupArg("Bias2",   O_IN,             OutFeat, Bs,   "Bias2");
        GroupKerArgs[A++] = KerGroupArg("Scale2",  O_IN,             OutFeat,  1,  "Scale2");
        GroupKerArgs[A++] = KerGroupArg("ScaleN2", O_IN,             OutFeat,  1, "ScaleN2");
        GroupKerArgs[A++] = KerGroupArg("Infos2",  O_IN|O_NTILED, AT_INF_NE16_DIM,      1,  "Infos2");

        KernelGroup_T *UKGroup = UserKernelGroupK(
                Name,
                1,
                GroupCArgs,
                0,
                GroupCCalls,
                GroupKerArgs
        );
        Kernel_T **KernelsInGroup = (Kernel_T **) AT_Malloc(2*sizeof(Kernel_T));
        Sol2 = CopyAndPopUserKernelGroup(UKGroup, KernelsInGroup);
        float K = 0.9;
        int TakeSol1 = 0;
        if (Sol1) {
                TakeSol1 = AlwaysTakeFusedSol || ((K*Sol1->Cost->TileOverhead) < Sol2->Cost->TileOverhead);
                Kernel_T *Sol = TakeSol1?Sol1:Sol2;
                GenTilingDebug("Eval CNN_DepthSeparableConv_NE16, %35s: Fused Tiling Overhead: %f vs Unfused Tiling overhead: %f (Take: %s)\n",
                       Name, Sol1->Cost->TileOverhead, Sol2->Cost->TileOverhead, TakeSol1?"FUSED":"UNFUSED");
        } else {
                GenTilingDebug("FUSED solution Not Found\n");
        }

        if (TakeSol1) {
                PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
        } else {
                PushBackUserKernelGroup(Sol2, KernelsInGroup); ReleaseUserKernelGroup(Sol1);
        }
        GenTilingDebug("======================================================= CNN_DepthSeparableConv_NE16: End =======================================================\n");
        /* 
                Return 1 if you took the fused solution, -1 otherwise. This will be needed in the model definition because the non-fused one will require an extra Graph Local Arg
                Example of usage:
                        // generator for Conv
                        int S3_fused = CNN_DepthSeparableConv_NE16("S3_Conv2d_128x1x3x3", 0,
                                        -1, -1, 4, 1, 8, 8,
                                        256, 256, 10, 10,
                                        KOP_CONV_DW, 3, 3, 1, 1, 1, 1, 0, 0,
                                        KOP_NONE, 0);
                        CArgs(XXXX + (S3_fused>0)?0:1,
                                ...
                                TCArgInfo("unsigned char * __restrict__", "S3_Output", ARG_SCOPE_LOCAL, ARG_DIR_INOUT, AT_MEM_UNDEF, AT_MEM_UNDEF, 0)
                        )

                        // Node S3_Conv2d_128x1x3x3 inq 0.00<(u8-0.00)*0.00392135<1.00 weightsq chan<(u8-128.00)*chan<chan outq -5.74<(u8-136.00)*0.04219100<5.02 biasesq chan<(i32-0.00)*chan<chan
                        AddNode("S3_Conv2d_128x1x3x3",
                        Bindings(13,
                            GNodeArg(GNA_IN, "Input_1", 0),
                            (S3_fused>0)?AT_NO_ARG_BINDING:GNodeArg(GNA_IN, "S3_Output", 0),
                            GNodeArg(GNA_OUT, "Output_1", 0),
                            GNodeArg(GNA_IN, "W1", 0),
                            GNodeArg(GNA_IN, "B1", 0),
                            GNodeArg(GNA_IN, "S3_Mul_scale", 0),
                            GNodeArg(GNA_IN, "S3_Mul_shift", 0),
                            GNodeArg(GNA_IN, "S3_Infos", 0),
                            GNodeArg(GNA_IN, "W2", 0),
                            GNodeArg(GNA_IN, "B2", 0),
                            GNodeArg(GNA_IN, "S6_Mul_scale", 0),
                            GNodeArg(GNA_IN, "S6_Mul_shift", 0),
                            GNodeArg(GNA_IN, "S6_Infos", 0)
                        )
                        );
        )

         */
        return TakeSol1?1:-1;
}

static Kernel_T *CNN_ConvTransposedAct_NE16_Internal(
	char         *Name,

	CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

       	int InFeat,
       	int OutFeat,
       	int Width,
       	int Height,

	KernelOper_T ConvOper,
       	int Fcx,
       	int Fcy,
	int Dcx,
	int Dcy,
	int Scx,
	int Scy,
        int PadValue,

        int OutPadW,
        int OutPadH,
        int PadL,
        int PadR,
        int PadT,
        int PadB,

	KernelOper_T ActOper,
        int InFeatSingleTile,
        int SequentialIm2Col
	)

{
        if (Abs(In_DataSize)!=1 && Abs(In_DataSize)!=2) GenTilingError("Node: %s Input DataSize %d not supported in NE16", Name, In_DataSize);
        int Ws = Filter_DataSizeBits;
        unsigned long int Wa = 0;
        if (((Ws%8)!=0)) Wa = O_BIT; else Ws = Ws/8;
        unsigned int Wp = SPACE_PROP_PAD2PREF;
        unsigned int Bs = Bias_DataSize;
        int ParFeat = 0;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
        AT_PadType PadType = PAD_BALANCED_LEFT;

        char * CustomActKerName = 0;
        CNN_ExtraActivationArgs_T * ExtraArgs = 0;

        if (Ctrl) {
                if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
                ExtraArgs = Ctrl->ExtraActivationArgs;
                if (ActOper==KOP_CUSTOM) CustomActKerName = Ctrl->CustomActivationName;
                // ParFeat cannot be automatic because the way the weights are generated, when 0 nntool needs to generate padded weights
                if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
        }
        if (ActOper==KOP_CUSTOM&&!CustomActKerName)
                GenTilingError("CNN_MM_ConvolutionNE16 Kernel: %s, KOP_CUSTOM set but no kernel name in generator controller", Name);

	int OverlapC;
	int TileCons;
	int Wo, Ho;
        int PadCw=0, PadCh=0;
        v4s PadInc  = (v4s){0,0,0,0};
	char *ConvKerName=0, *ActKerName=0, *SetBiasKerName=0, *DPReductionKerName=0;
	int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy;
	int UsedWidth, UsedHeight;
	int StandAloneAct = (ActOper!=KOP_NONE);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

        int OutTileCons = 32;

        int Log=1;

        if (!(ConvOper == KOP_TRANSPOSED_CONV))
                GenTilingError("CNN_ConvTransposedAct_NE16 Kernel: %s, ConvOper, expecting KOP_TRANSPOSED_CONV", Name);
        if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM  || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_RELUM || ActOper == KOP_HSIGMOID || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU || ActOper == KOP_SIGMOID || ActOper == KOP_TANH))
                GenTilingError("CNN_ConvTransposedAct_NE16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_RELUM, KOP_HSIGMOID, KOP_HSWISH, KOP_LEAKYRELU, KOP_SIGMOID or KOP_TANH", Name);

        int Mode16 = (Abs(In_DataSize) == 2);
        if (Mode16) {
            Wa |= O_NE16_MODE16;
        }

        unsigned int InTileCons = Mode16?8:16;
        int NeedSetBias = Mode16;
        /* When there is a special activation (not supported by the accelerator itself), you need to streamout 32bits and do the act in the cluster but the ((*S) >> N) is done in the accelerator (KOP_DP_REDUCT_NOSCALE) */
        int NeedReductNoScale = 
                Mode16 || \
                (((InTileCons < InFeat) && !InFeatSingleTile)) || \
                (!(ActOper == KOP_RELU || ActOper == KOP_NONE || ActOper == KOP_CUSTOM));
        /* Also when in/out are 16bits you need to streamout 32bits but here the reduction step will be done in the cluster (KOP_DP_REDUCT) */
        int NeedReductScale = NeedSetBias;
        int NeedReduct = NeedReductNoScale || NeedReductScale;

        /* Calculate how many virtual 0s in between the original input and at borders */
        int HAfterZeroInsert = (Height - 1) * Scy + 1;
        int WAfterZeroInsert = (Width  - 1) * Scx + 1;
        int TotPadT = Fcy - PadT - 1;
        int TotPadB = Fcy - PadB - 1 + OutPadH;
        int TotPadL = Fcx - PadL - 1;
        int TotPadR = Fcx - PadR - 1 + OutPadW;
        PadCw = TotPadL + TotPadR;
        PadCh = TotPadT + TotPadB;

        /* Pad here is always explicit */
        CNN_LayerOutputDim(WAfterZeroInsert+PadCw, HAfterZeroInsert+PadCh, ConvOper, Fcx, Fcy, 1, 1, 1, 1, 0, KOP_NONE, 0,0,0,0,0,0,0, &Wo, &Ho, 0,0,0,0,0,0);
        PadInc = (v4s) {TotPadL, TotPadR, TotPadT, TotPadB};

        CNN_TileOverlap(TileOrientation, Fcx, Fcy, Dcx, Dcy, 1, 1, 0,0,0,0,0,0, &OverlapC, 0);
        OverlapC /= ((TileOrientation==TILE_HOR)? Scy : Scx);

        UsedWidth  = CNN_UsedInputDimension(Wo, Fcx, Scx, Dcx, PadCw);
        UsedHeight = CNN_UsedInputDimension(Ho, Fcy, Scy, Dcy, PadCh);
        TileCons = (TileOrientation==TILE_HOR)? Scy : Scx;

        /* Im2Col Size is aligned to 16bits for linear padding */
        int Im2ColSize = InFeat*Fcx*Fcy;
        int WBuffSize, BuffS;
        int ConvCallKernelType = CALL_NE16_KER;
        /*
        *  If InFeatSingleTile == 0 we are tiling the input features and we are sure it will be multiple of 16
        *  No need to pad the tile space
        */
        if (InFeatSingleTile) {
                WBuffSize = PAD(Im2ColSize, Mode16?8:16);
                BuffS = (SequentialIm2Col?1:2)*9*(Im2ColSize);
                Wa |= O_NE16_IM2COL;
        } else {
                WBuffSize = (Fcx*Fcy);
                BuffS = (SequentialIm2Col?1:2)*9*(Fcx*Fcy);
                Wa |= O_NE16_IM2COL_T;
        }
        if (SequentialIm2Col) {
                ConvCallKernelType |= CALL_HWC_KER;
        }

        /* Layer number of operations and memory bandwidth requirements */
        LayerOp += Wo*Ho*Fcx*Fcy*OutFeat;
        LayerOp *= InFeat;
        if (ActOper) LayerOp += OutFeat*Wo*Ho;
        LayerBandwidth += Width*Height*Abs(In_DataSize)*InFeat;
        LayerBandwidth += Wo*Ho*Abs(Out_DataSize)*OutFeat;
        LayerBandwidth += ((Fcx*Fcy*InFeat*Filter_DataSizeBits*OutFeat)+7)/8;
        LayerBandwidth += Bias_DataSize*OutFeat;
        LayerBandwidth += 2*OutFeat; // Scale+ScaleN
        LayerBandwidth += AT_INF_NE16_DIM;

        ConvKerName = CNN_FindMatchingKernelAttr(ConvOper, KOP_NONE, ParFeat, ConvCallKernelType, Abs(In_DataSize), Abs(Out_DataSize), Bias_DataSize, 0, 4, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
                                                 &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
        if (ConvKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Convolution basic kernel ParFeat: %d SequentialIm2Col: %d ", Name, ParFeat, SequentialIm2Col);
        if (NeedReduct) {
                DPReductionKerName = CNN_FindMatchingKernelAttr(NeedReductScale?KOP_DP_REDUCT:KOP_DP_REDUCT_NOSCALE, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, 1, CALL_HWC_KER,
                                                                4, 0, 0, 0, Out_DataSize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                if (DPReductionKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching Reduction basic kernel %d %s", Name, Out_DataSize, NeedReductNoScale?"NoScale":"Scale");
        }
        if (NeedSetBias) {
                SetBiasKerName = CNN_FindMatchingKernelAttr(KOP_SETBIAS, KOP_NONE, ParFeat, CALL_HWC_KER, Bias_DataSize,0,0,0,4, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                if (SetBiasKerName==0) GenTilingError("CNN_ConvolutionPoolAct_NE16 Kernel: %s, Can't find a matching SetBias basic kernel", Name);
        }

        // If pooling you need an extra buffer for convout but reduction can be done in the accelerator
        int NeedConvout = NeedReduct || NeedSetBias;
        unsigned int Cos = NeedConvout?4:1;

        if (Log) {
                GenTilingDebug("InFeat: %d Im2ColSize: %d Elements, OutFeat: %d, InFeatCons: %d\n", InFeat, Im2ColSize, OutFeat, InTileCons);
        	GenTilingDebug("Conv => W:  %d ZH: %d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d] (ParallelFeature: %d)\n", Width, WAfterZeroInsert, PadInc[0], PadInc[1], Wo, Fcx, Fcy, ParFeat);
        	GenTilingDebug("     => H:  %d ZW: %d, Pad:[%d,%d] => Ho: %d\n", Height, HAfterZeroInsert, PadInc[2], PadInc[3], Ho);
                GenTilingDebug("%s -- >ConvOut_DataSize: %d\n", NeedConvout?"NeedConvOut":"NoConvOut", Cos);
                GenTilingDebug("OverlapC: %d\n", OverlapC);
                GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
                if (SetBiasKerName) GenTilingDebug("%20s: %s\n", "SetBiasKerName", SetBiasKerName);
                if (ConvKerName) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName);
                if (DPReductionKerName) GenTilingDebug("%20s: %s\n", "DPReductionKerName", DPReductionKerName);
                GenTilingDebug("Nb Oper : %lld\n", LayerOp);

        }

        int StreamoutMode   = !Mode16; // Streamout = apply *Scale >> ScaleN
        int Streamin        = Mode16; // Streamin initialized at 0, set to 1 in the basic kernel if multiple chin tile
        int FilterMode      = ParFeat?3:2;
        int LinearMode      = ParFeat;
        int StridedMode     = 0;
        int NormBits        = 0;
        int WOffsetCfg      = 1;
        int QuantRightShift = 0;
        int QuantBits       = (NeedReduct)?2:(Abs(Out_DataSize)==2?2:0); // 00: 8bit, 01: 16bit, 10: 32bit --> If tiling the channel input dimension you need to streamin (need 32 bits output)
        int QuantNoRect     = (NeedReduct || (Out_DataSize>0 && ActOper != KOP_RELU))?1:0;
        int NormShift       = 1;
        int NormBias        = !Mode16;
        unsigned int DEFAULT_NE16_JOB_CFG = NE16_DefaultConfig(Filter_DataSizeBits, Mode16, StreamoutMode, FilterMode, LinearMode, StridedMode, NormBits, Streamin, \
                                                               WOffsetCfg, QuantRightShift, QuantBits, QuantNoRect, NormShift, NormBias);
        /* User kernel C arguments */
        CKernel_Arg_T **KCArgs = AllocateCArgs(7+(ExtraArgs?ExtraArgs->NumArgs:0));
        int Ca=0;
        KCArgs[Ca++] = TCArg(In_DataSize>0?CNN_ArgDataType(In_DataSize,1,1):CNN_ArgDataTypeUns(-In_DataSize,1,1), "In");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1), "Filter"); // int16_t for 16 chin contribution
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(Bias_DataSize,1,1),   "Bias");
        KCArgs[Ca++] = TCArg(Out_DataSize>0?CNN_ArgDataType(Out_DataSize,1,1):CNN_ArgDataTypeUns(-Out_DataSize,1,1), "Out");
        KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,         1,1),  "Scale");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1), "ScaleN");
        KCArgs[Ca++] = TCArg(CNN_ArgDataType(1,            1,1),  "Infos");

        Object_T **KArgs = AllocateKerArgs(8+(NeedConvout?1:0)+(ExtraArgs?ExtraArgs->NumArgs:0));
        int Ka=0;
        if (InFeatSingleTile) {
                KArgs[Ka++] = KerArg ("ColBuff",KerArgSpace(1,T0),       O_BUFF|O_NTILED,    BuffS,         1,                                                   Abs(In_DataSize),        0, 0, 0, 0);
                KArgs[Ka++] = KerArgPV("In",    KerArgSpace(2,T0,D0),    O_IN|O_DB|O_HWC,    Width,    Height,         Width, Height,  PadInc, PadInc, PadValue, Abs(In_DataSize), OverlapC, 0, TileCons, "In");
                KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                 Bs,        0, 0, 0, "Bias");
                KArgs[Ka++] = KerArg ("Scale",  KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "Scale");
                KArgs[Ka++] = KerArg ("ScaleN", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "ScaleN");
                if (ParFeat)
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST|Wa,   1, WBuffSize,                                                                 Ws,        0, 0, 0, "Filter");
                else
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST|Wa, WBuffSize,   1,                                                                 Ws,        0, 0, 0, "Filter");
                if (NeedConvout)
                KArgs[Ka++] = KerArg ("ConvOut",KerArgSpace(2,T0,D1),    O_BUFF|O_ONETILE|O_HWC,Wo,        Ho,                                                                Cos,        0, 0, 0, "");
                KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D1),    O_OUT|O_DB|O_HWC,      Wo,        Ho,                                                  Abs(Out_DataSize),        0, 0, 0, "Out");
                KArgs[Ka++] = KerArg ("Infos",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST, AT_INF_NE16_DIM,1,                                                       1,        0, 0, 0, "Infos");
        } else {
                KArgs[Ka++] = KerArg ("ColBuff",KerArgSpace(1,D0),       O_BUFF|O_ONETILE,       1,         1,                                             BuffS*Abs(In_DataSize),        0, 0, 0, 0);
                KArgs[Ka++] = KerArgPV("In",    KerArgSpace(2,T0,D0),    O_IN|O_DB|O_HWC,    Width,    Height,         Width, Height,  PadInc, PadInc, PadValue, Abs(In_DataSize), OverlapC, 0, TileCons, "In");
                KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                 Bs,        0, 0, 0, "Bias");
                KArgs[Ka++] = KerArg ("Scale",  KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "Scale");
                KArgs[Ka++] = KerArg ("ScaleN", KerArgSpace(1,D1),       O_IN|O_DB|O_CONST,      1,         1,                                                                  1,        0, 0, 0, "ScaleN");
                KArgs[Ka++] = KerArg ("Filter", KerArgSpace(2,D1,D0|SPACE_PROP_PAD2PREF),    O_IN|O_DB|O_CONST|Wa, Fcx,       Fcy,                                             Ws,        0, 0, 0, "Filter");
                if (NeedConvout)
                KArgs[Ka++] = KerArg ("ConvOut",KerArgSpace(2,T0,D1),    O_BUFF|O_ONETILE,Wo,        Ho,                                                                      Cos,        0, 0, 0, "");
                KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D1),    O_OUT|O_DB|O_HWC,Wo,        Ho,                                                        Abs(Out_DataSize),        0, 0, 0, "Out");
                KArgs[Ka++] = KerArg ("Infos",  KerArgSpace(1,T0),       O_IN|O_BUFF|O_NTILED|O_CONST, AT_INF_NE16_DIM,1,                                                       1,        0, 0, 0, "Infos");
        }
	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (CustomActKerName) {
		CABindings = AllocateBindings(5 + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 					/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);					/* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1);	                /* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);					/* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);					/* Tile height */
	}

	ArgBindingDescr_T ** RedBindings = 0;
	int RedBind = 0;
        if (NeedReduct) {
		RedBindings = AllocateBindings(9);
                RedBindings[RedBind++] = K_Arg("ConvOut", KER_ARG_TILE);                                /* Double precision input tile */
                RedBindings[RedBind++] = K_Arg("Out", KER_ARG_TILE);                 /* Single precision output tile, warning use IO kernel when In=Out */
                RedBindings[RedBind++] = K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, Cos);                /* Input tile Number of features */
                RedBindings[RedBind++] = K_Arg("ConvOut", KER_ARG_TILE_W);                              /* Input tile width */
                RedBindings[RedBind++] = K_Arg("ConvOut", KER_ARG_TILE_H);                              /* Input tile height */
                RedBindings[RedBind++] = K_Arg("Scale", KER_ARG_TILE);                                  /* Per channel scale tile */
                RedBindings[RedBind++] = K_Arg("ScaleN", KER_ARG_TILE);                                 /* Per channel scale normalization tile */
                RedBindings[RedBind++] = K_Arg("Infos", KER_ARG_TILE);                                  /* Infos */
                RedBindings[RedBind++] = ((ActOper!=KOP_CUSTOM)&&ExtraArgs&&ExtraArgs->NumArgs)?K_Arg(ExtraArgs->Args[0].ArgName, KER_ARG_TILE):Imm(0);
        }

	if (ExtraArgs) {
		for (int i=0; i<ExtraArgs->NumArgs; i++) {
			char * ArgName = ExtraArgs->Args[i].ArgName;
			int ArgLen = ExtraArgs->Args[i].ArgLen;
			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
			int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
			KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
	        	KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
			if (CustomActKerName)
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
                        // else if (i==0&&NeedReduct)
			// 	RedBindings[RedBind++] = K_Arg(ArgName, KER_ARG_TILE);
		}
	}
        // if (NeedReduct) {
        //         RedBindings[RedBind++] = Imm(0);
        // }
	UserSymbols(2,
                US_Int("S", TileOrientation==TILE_HOR?Scy:Scx),
                US_Int("Pad", TileOrientation==TILE_HOR?PadT:PadL)
        );

        int InFeatProp = InFeatSingleTile?SPACE_PROP_ONE_TILE:0;
        Kernel_T *Kernel = UserKernel(Name,
                KernelIterSpace(3, IterParSpace(D1, OutFeat, OutTileCons), IterTiledSpace(T0), IterParSpace(D0|InFeatProp, InFeat, InTileCons)),
                TileOrientation,
                KCArgs,
                Calls(7,
                        Call("NE16_Enable", LOC_D1_PROLOG, Bindings(0)),
                        Call("NE16_SoftReset", LOC_D0, Bindings(0)),
                        SetBiasKerName?Call(SetBiasKerName, LOC_D0, 
                                Bindings(6,
                                        K_Arg("ConvOut", KER_ARG_TILE),                                         /* SetBias output tile */
                                        K_Arg("ConvOut", KER_ARG_TILE_W),                                       /* SetBias output tile width */
                                        K_Arg("ConvOut", KER_ARG_TILE_H),                                       /* SetBias output tile height */
                                        ParFeat?K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D1):Imm(OutFeat),     /* Number of output features in this tile */
                                        K_Arg("Bias", KER_ARG_TILE),                                            /* SetBias Bias tile */
                                        K_TileOper("Infos", "char *", '@', AT_INF_BIASN)                        /* Bias Norm */
                                )
                        ):AT_NO_CALL,
                        Call(ConvKerName, LOC_D0,
                                Bindings(29,
                                        K_Arg("In", KER_ARG_TILE),                                              /* Conv input tile */
                                        K_Arg("ColBuff", KER_ARG_TILE),                                         /* Im2Col Buffer */
                                        K_Arg("Filter", KER_ARG_TILE),                                          /* Conv filter */
                                        K_Arg("Bias", KER_ARG_TILE),                                            /* Conv Bias when depth wise conv*/
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE),                       /* Conv output */
                                        K_Arg("Scale", KER_ARG_TILE),                                           /* Per channel scale tile */
                                        K_Arg("ScaleN", KER_ARG_TILE),                                          /* Per channel scale normalization tile */
                                        K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0),                               /* Number of input features in this tile */
                                        K_ArgPar("In", KER_ARG_LOADEDPARTILE_SIZE, D0),                         /* Total Number of loaded input features in case of promotion */
                                        K_Arg("In", KER_ARG_TILE_H),                                            /* Conv input tile height */
                                        K_Arg("In", KER_ARG_TILE_W),                                            /* Conv input tile width */
                                        K_ArgPar(NeedConvout?"ConvOut":"Out", KER_ARG_PARTILE_SIZE, D1),        /* Number of output features in this tile */
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE_H),
                                        K_Arg(NeedConvout?"ConvOut":"Out", KER_ARG_TILE_W),
                                        Imm(PadValue),
                                        K_Arg("In", KER_ARG_TILE_PAD),                                          /* Conv Padding */
                                        K_ArgPred("In", KER_ARG_TILELAST, D0),
                                        K_ArgPred("In", KER_ARG_TILEFIRST, D0),
                                        K_ArgPred("In", KER_ARG_TILEFIRST, T0),                                 /* First Tile */
                                        // NeedConvout?
                                        // BindKExpr("KArg(ConvOut, TileBase, T0) - Pad"):
                                        // BindKExpr("KArg(Out, TileBase, T0) - Pad"),
                                        Imm(Filter_DataSizeBits),
                                        Imm(DEFAULT_NE16_JOB_CFG),                                              /* MOVE TO INFOS !!!! */
                                        K_TileOper("Infos", "int *", '@', AT_INF_NE16_WOFFSET/4),               /* W_Offset */
                                        NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fx */
                                        NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridex */
                                        NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dx */
                                        NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Fy */
                                        NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Stridey */
                                        NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING,                                 /* Pooling Dy */
                                        Imm(TileOrientation)
                                )
                        ),
                        (NeedReduct==0)?AT_NO_CALL:
                        Call(DPReductionKerName, LOC_D0_EPILOG,                                             /* DP Reduction also take care of optional activation */
                                RedBindings
                        ),
                        (ActOper!=KOP_CUSTOM)?AT_NO_CALL:
                        Call(Ctrl->CustomActivationName, LOC_D0_EPILOG,                                             /* DP Reduction also take care of optional activation */
                                CABindings
                        ),
                        Call("NE16_Disable", LOC_D1_EPILOG, Bindings(0))
                ),
                KArgs
        );
        if (Kernel) {
                int InFeatPadded = (InFeat%16)?16*(InFeat/16+1):InFeat;
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDim(Name, "In", 4, Height, Width, InFeat, Abs(In_DataSize));
                AddKernelArgDim(Name, "Filter", 5, OutFeat, Fcx, Fcy, InFeatPadded, 1);
                AddKernelArgDim(Name, "Bias", 2, OutFeat, Bias_DataSize);
                AddKernelArgDim(Name, "Out", 4, Ho, Wo, OutFeat, Abs(Out_DataSize));
                AddKernelArgDim(Name, "Scale", 2, OutFeat, 1);
                AddKernelArgDim(Name, "ScaleN", 2, OutFeat, 1);
                AddKernelArgDim(Name, "Infos", 2, AT_INF_NE16_DIM, 1);
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
        			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
        }
        return Kernel;
}


int CNN_ConvTransposedAct_NE16(
	char         *Name,

	CNN_GenControl_T *Ctrl,

        int In_DataSize,
        int Out_DataSize,
        int Bias_DataSize,
        int Scale_DataSize,
        int Filter_DataSizeBits,

       	int InFeat,
       	int OutFeat,
       	int Width,
       	int Height,

	KernelOper_T ConvOper,
       	int Fcx,
       	int Fcy,
	int Dcx,
	int Dcy,
	int Scx,
	int Scy,
        int PadValue,

        int OutPadW,
        int OutPadH,
        int PadL,
        int PadR,
        int PadT,
        int PadB,

	KernelOper_T ActOper
	)

{
        Kernel_T *Ker = 0, *Sol1 = 0, *Sol2 = 0;

        int SequentialIm2Col = Ctrl->HWC;
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
        GenTilingDebug("---------------------------------------------------------- CNN_ConvTransposedAct_NE16_Internal MM: %s ---------------------------------------------------------------------------\n", Name);
        Ker = CNN_ConvTransposedAct_NE16_Internal(
                Name, Ctrl,
                In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                KOP_TRANSPOSED_CONV, Fcx, Fcy, Dcx, Dcy, Scx, Scy, PadValue, OutPadW, OutPadH, PadL, PadR, PadT, PadB, ActOper, 1, SequentialIm2Col
        );
        if (Ker) return 1;

        if (Height == 1) {
                // Before trying tiling inchannels, we try with vertical tiling if it is a 1D convolution
                CNN_GenControl_T InternalCtrl;
                if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
                else       InternalCtrl = *Ctrl;
                CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(1));
                Ker = CNN_ConvTransposedAct_NE16_Internal(
                        Name, &InternalCtrl, 
                        In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                        KOP_TRANSPOSED_CONV, Fcx, Fcy, Dcx, Dcy, Scx, Scy, PadValue, OutPadW, OutPadH, PadL, PadR, PadT, PadB, ActOper, 1, SequentialIm2Col
                );
                if (Ker) return 1;
        }
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
        Ker = CNN_ConvTransposedAct_NE16_Internal(Name, Ctrl, 
                In_DataSize, Out_DataSize, Bias_DataSize, Scale_DataSize, Filter_DataSizeBits, InFeat, OutFeat, Width, Height,
                KOP_TRANSPOSED_CONV, Fcx, Fcy, Dcx, Dcy, Scx, Scy, PadValue, OutPadW, OutPadH, PadL, PadR, PadT, PadB, ActOper, 1, SequentialIm2Col
        );
        return Ker != 0;
}
