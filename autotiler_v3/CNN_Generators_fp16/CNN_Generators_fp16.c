#include <stdint.h>
#include <string.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include "AutoTilerLib.h"
#include "CNN_Generators_fp16.h"
#include "CNN_Generator_Util.h"
#include "CNN_Copy_Generators.h"
#include "at_api.h"

static int GetDataSize(int FloatType) {
        if (FloatType == ARG_FLOAT32)
                return 4;

        if ((FloatType == ARG_IEEE16) || (FloatType == ARG_FLOAT))
                return 2;

        return -2;
}

static char * FStr(char const *fmt, ...) {
        va_list arg;
        int length;
        va_start(arg, fmt);

        static char GlobalString[100];
        vsprintf(GlobalString, fmt, arg);

        va_end(arg);
        return strdup(GlobalString);
}

static void LoadCNNLibrary_fp16_internal(int F16Type)
{
	char DTypeStr[5];
	char PStr[5];
        switch (F16Type) {
                case 0:
                        strcpy(DTypeStr, "F16"); strcpy(PStr, "fp16"); break;
                case 1:
                        strcpy(DTypeStr, "f16"); strcpy(PStr, "f16"); break;
                case 2:
                        strcpy(DTypeStr, "f16a"); strcpy(PStr, "f16a"); break;
        }
	char PtrStr[80];
	sprintf(PtrStr, "%s * __restrict__", DTypeStr);

	/* Templates for Features and coefficients on 16 bits */
        LibKernelTemplate(FStr("KerSetBias_%s_T", PStr),
                  CArgs(5,
			TCArg(PtrStr, "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg(PtrStr, "Bias")
			)
	);
        LibKernelTemplate(FStr("KerConv_%s_T", PStr),
                  CArgs(19,
			TCArg(PtrStr, "In"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "UsedW"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "UsedH"),
			TCArg("unsigned short int", "InFeatures"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg("short int", "TotalInFeatures"),
			TCArg(PtrStr, "Filter"),
			TCArg(PtrStr, "Bias"),
			TCArg(PtrStr, "Out"),
			TCArg("v4s", "Pad"),
                        TCArg("unsigned char", "Orientation"),
                        TCArg("unsigned short int", "N"),
                        TCArg("unsigned short int", "S"),
                        TCArg("unsigned short int", "D"),
                        TCArg("unsigned short int", "Ny"),
                        TCArg("unsigned short int", "Sy"),
                        TCArg("unsigned short int", "Dy")
			)
	);
        LibKernelTemplate(FStr("Ker_MM_Conv_%s_T", PStr),
                CArgs(20,
                        TCArg(PtrStr, "In"),
                        TCArg("unsigned short int", "W"),
                        TCArg("unsigned short int", "H"),
                        TCArg("unsigned short int", "Fx"),
                        TCArg("unsigned short int", "Fy"),
                        TCArg("unsigned short int", "Sx"),
                        TCArg("unsigned short int", "Sy"),
                        TCArg("unsigned short int", "Dx"),
                        TCArg("unsigned short int", "Dy"),
                        TCArg("unsigned char", "FirstTile"),
                        TCArg("v4s", "Pad"),
                        TCArg(PtrStr, "Filter"),
                        TCArg(PtrStr, "Bias"),
                        TCArg(PtrStr, "Out"),
                        TCArg("unsigned short int", "InFeat"),
                        TCArg("unsigned short int", "OutFeat"),
                        TCArg("unsigned short int", "Wo"),
                        TCArg("unsigned short int", "Ho"),
                        TCArg(PtrStr, "ColBuff"),
                        TCArg("unsigned char", "Orientation")
                )
        );
        LibKernelTemplate(FStr("KerPool_%s_T", PStr),
                  CArgs(16,
			TCArg(PtrStr, "In"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "UsedW"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "UsedH"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg(PtrStr, "Out"),
			TCArg("v4s", "Pad"),
			TCArg("unsigned short int", "M"),
			TCArg("unsigned short int", "S"),
                        TCArg("unsigned short int", "D"),
                        TCArg("unsigned short int", "My"),
                        TCArg("unsigned short int", "Sy"),
                        TCArg("unsigned short int", "Dy"),
			TCArg("unsigned char", "Oper"),
			TCArg("unsigned char", "Orientation")
			)
	);
        LibKernelTemplate(FStr("Ker_MM_Pool_%s_T", PStr),
                CArgs(13,
                        TCArg(PtrStr, "In"),
                        TCArg("unsigned short int", "W"),
                        TCArg("unsigned short int", "H"),
                        TCArg("unsigned short int", "Fx"),
                        TCArg("unsigned short int", "Fy"),
                        TCArg("unsigned short int", "Sx"),
                        TCArg("unsigned short int", "Sy"),
                        TCArg("unsigned char", "FirstTile"),
                        TCArg("v4s", "Pad"),
                        TCArg(PtrStr, "Out"),
                        TCArg("unsigned short int", "Feat"),
                        TCArg("unsigned short int", "Wo"),
                        TCArg("unsigned short int", "Ho")
                )
        );
        LibKernelTemplate(FStr("KerGlobalPool_%s_T", PStr),
                  CArgs(8,
			TCArg(PtrStr, "In"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned int", "FullHW"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg(PtrStr, "Out"),
                        TCArg("unsigned int", "LastTile"),
                        TCArg("unsigned int", "TileIndex")
			)
	);
        LibKernelTemplate(FStr("KerGlobalPool_fp32_%s_T", PStr),
                  CArgs(8,
			TCArg(PtrStr, "In"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned int", "FullHW"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg("float * __restrict__", "Out"),
                        TCArg("unsigned int", "LastTile"),
                        TCArg("unsigned int", "TileIndex")
			)
	);
        LibKernelTemplate(FStr("KerLayerNorm_%s_T", PStr),
                  CArgs(6,
			TCArg(PtrStr, "InOut"),
			TCArg(PtrStr, "Mean"),
			TCArg(PtrStr, "Weights"),
			TCArg(PtrStr, "Out"),
			TCArg("unsigned int", "InnerDim"),
			TCArg("unsigned short int", "OutFeatures")
			)
	);
        LibKernelTemplate(FStr("KerLinear_%s_T", PStr),
                  CArgs(11,
			TCArg(PtrStr, "In"),
			TCArg(PtrStr, "Filter"),
			TCArg(PtrStr, "Bias"),
			TCArg(PtrStr, "Out"),
			TCArg("unsigned short int", "InDim"),
			TCArg("unsigned short int", "TotalInDim"),
			TCArg("unsigned short int", "OutDim"),
                        TCArg(DTypeStr, "UB"),
                        TCArg(DTypeStr, "LB"),
                        TCArg("unsigned short int", "TileIndex"),
			TCArg(PtrStr, "WScales")
			)
	);
        LibKernelTemplate(FStr("KerActivation_%s_T", PStr),
                  CArgs(7,
                        TCArg(PtrStr, "In"),
                        TCArg(PtrStr, "Out"),
                        TCArg("unsigned short int", "Feat"),
                        TCArg("unsigned short int", "W"),
                        TCArg("unsigned short int", "H"),
                        TCArg(DTypeStr, "UB"),
                        TCArg(DTypeStr, "LB")
                       )
        );
        LibKernelTemplate(FStr("KerMat3_%s_T", PStr),
                  CArgs(6,
			TCArg(PtrStr, "In1"),
			TCArg(PtrStr, "In2"),
			TCArg(PtrStr, "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "N")
			)
	);
        LibKernelTemplate(FStr("KerMatMul_%s_T", PStr),
                  CArgs(17,
			TCArg(PtrStr, "In1"),
			TCArg("unsigned short int", "W_In1"),
			TCArg("unsigned short int", "H_In1"),
			TCArg(PtrStr, "In2"),
			TCArg("unsigned short int", "W_In2"),
			TCArg(PtrStr, "Bias"),
			TCArg(PtrStr, "Out"),
			TCArg("unsigned short int", "W_Out"),
			TCArg("unsigned int", "OutFirstCol"),
			TCArg(PtrStr, "BufferColIn2"),
			TCArg("unsigned char", "ColFirst"),
			TCArg("unsigned short int", "Sx"),
			TCArg("unsigned short int", "Sy"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
                        TCArg(DTypeStr, "UB"),
                        TCArg(DTypeStr, "LB")
			)
	);
        LibKernelTemplate(FStr("KerSoftMax_%s_T", PStr),
                  CArgs(4,
			TCArg(PtrStr, "In"),
			TCArg("unsigned short int", "Feat"),
			TCArg("unsigned short int", "N"),
			TCArg(PtrStr, "Out")
			)
	);
        LibKernelTemplate(FStr("KerAttnNorm_%s_T", PStr),
                  CArgs(5,
			TCArg(PtrStr, "InOut"),
			TCArg(PtrStr, "RowBuf"),
			TCArg(PtrStr, "ColBuf"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H")
			)
	);
	LibKernelTemplate(FStr("KerGlobalAverage1D_%s_T", PStr),
                  CArgs(7,
			TCArg(PtrStr, "In"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "W"),
			TCArg("float *", "Reduct"),
			TCArg(PtrStr, "Out"),
			TCArg(PtrStr, "MeanIn"),
			TCArg(PtrStr, "MeanOut")
			)
	);
}

static void Library_fp16_Internal(int F16Type)
{
	char PStr[5];
        KernelCallTypeT FAttr = CALL_FLOAT_KER;
        int Ds = 2;
        switch (F16Type) {
                case 0:
                        strcpy(PStr, "fp16");
                        FAttr = CALL_FLOAT_KER|CALL_GENERIC_F16;
                        break;
                case 1:
                        strcpy(PStr, "f16");
                        break;
                case 2:
                        Ds = -2;
                        strcpy(PStr, "f16a");
                        break;
        }

	/****************************************************************************************************************/
	/* Kernels for features and coefficients on 16 bits. Kernels for multiple output features evaluated in parallel */
	/****************************************************************************************************************/
	/* Bias setting */
        LibKernel(FStr("KerParSetBias_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("KerSetBias_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_SETBIAS), 0, 1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));

	/* Regular Convolutions */
        LibKernel(FStr("KerParConv1x1Stride1_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),  CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,1,1));
        LibKernel(FStr("KerParConv1x1Stride2_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,2,2));
        LibKernel(FStr("KerParConv1x1StrideS_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,-1,-2));

        LibKernel(FStr("KerParConv3x1Stride1x1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,1,1));
        LibKernel(FStr("KerParConv3x1Stride2x1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,2,1));
        LibKernel(FStr("KerParConv1x3Stride1x1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,1));
        LibKernel(FStr("KerParConv1x3Stride1x2_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,2));
        
	LibKernel(FStr("KerParConv3x3Stride1_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,1,1));
        LibKernel(FStr("KerParConv3x3Stride2_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,2,2));
        LibKernel(FStr("KerParConv3x3StrideS_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,-1,-2));

        LibKernel(FStr("KerParConv5x1Stride1x1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,1,1));
        LibKernel(FStr("KerParConv5x1Stride2x1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,2,1));
        LibKernel(FStr("KerParConv1x5Stride1x1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,1));
        LibKernel(FStr("KerParConv1x5Stride1x2_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,2));

        LibKernel(FStr("KerParConv5x5Stride1_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,1,1));
        LibKernel(FStr("KerParConv5x5Stride2_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,2,2));
        LibKernel(FStr("KerParConv5x5StrideS_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,-1,-2));

        LibKernel(FStr("KerParConvNxNStrideS_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-2,1,1,-1,-2));
        LibKernel(FStr("KerParConvNxMStrideSxSy_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));

        LibKernel(FStr("KerParConvNxMDxDyStrideSxSy_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,-1,-1,-1,-1));

	/* Depth Wise Convolutions */
        LibKernel(FStr("KerParConvDW1x1Stride1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),  CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,1,1));
        LibKernel(FStr("KerParConvDW1x1Stride2_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,2,2));
        LibKernel(FStr("KerParConvDW1x1StrideS_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,-1,-2));

        LibKernel(FStr("KerParConvDW3x1Stride1x1_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,1,1));
        LibKernel(FStr("KerParConvDW3x1Stride2x1_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,2,1));
        LibKernel(FStr("KerParConvDW1x3Stride1x1_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,1));
        LibKernel(FStr("KerParConvDW1x3Stride1x2_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,2));
        
	LibKernel(FStr("KerParConvDW3x3Stride1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,1,1));
        LibKernel(FStr("KerParConvDW3x3Stride2_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,2,2));
        LibKernel(FStr("KerParConvDW3x3StrideS_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,-1,-2));

        LibKernel(FStr("KerParConvDW5x1Stride1x1_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,1,1));
        LibKernel(FStr("KerParConvDW5x1Stride2x1_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,2,1));
        LibKernel(FStr("KerParConvDW1x5Stride1x1_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,1));
        LibKernel(FStr("KerParConvDW1x5Stride1x2_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,2));

        LibKernel(FStr("KerParConvDW5x5Stride1_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,1,1));
        LibKernel(FStr("KerParConvDW5x5Stride2_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,2,2));
        LibKernel(FStr("KerParConvDW5x5StrideS_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,-1,-2));

        LibKernel(FStr("KerParConvDWNxNStrideS_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-2,1,1,-1,-2));
        LibKernel(FStr("KerParConvDWNxMStrideSxSy_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));

        LibKernel(FStr("KerParConvDWNxMDxDyStrideSxSy_%s", PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,-1,-1,-1,-1));

	/* Pooling (Max or Avg) followed by an optional ReLU */
        LibKernel(FStr("KerParPool2x2Stride2_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerPool_%s_T", PStr),	CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 1, CNN_Type(Ds,0,0,0,Ds), 2,2,1,1,2,2));
        LibKernel(FStr("KerParPoolNxNStrideS_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerPool_%s_T", PStr),	CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 1, CNN_Type(Ds,0,0,0,Ds), -1,-2,1,1,-1,-2));
        LibKernel(FStr("KerParPoolNxMStrideSxSy_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerPool_%s_T", PStr),	CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 1, CNN_Type(Ds,0,0,0,Ds), -1,-1,1,1,-1,-1));
	/* Global Pooling (Max or Avg) */
        LibKernel(FStr("KerParGlobalMaxPool_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_MAXPOOL), 0, 1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParGlobalAvgPool_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_AVGPOOL), 0, 1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParGlobalAvgPool_fp32_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_fp32_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_AVGPOOL), 0, 1, CNN_Type(Ds,0,0,0,4), 0,0,0,0,0,0));
        LibKernel(FStr("KerParGlobalSum_%s", PStr),                CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_SUMPOOL), 0, 1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParHWGlobalMaxPool_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_MAXPOOL), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParHWGlobalAvgPool_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_AVGPOOL), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParHWGlobalAvgPool_fp32_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_fp32_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_AVGPOOL), 0, 0, CNN_Type(Ds,0,0,0,4), 0,0,0,0,0,0));
        LibKernel(FStr("KerParHWGlobalSum_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerGlobalPool_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_GLOBAL_SUMPOOL), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerSubPowInplace_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerLayerNorm_%s_T", PStr),     0);
        LibKernel(FStr("KerAddAndRSqrt_%s", PStr),                 CALL_PARALLEL|FAttr, 0, FStr("KerLayerNorm_%s_T", PStr),	0);

	/* Activations */
        LibKernel(FStr("KerParReLU_%s", PStr),                     CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_RELU), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParReLUNM_%s", PStr),                   CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_RELUN), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParSwish_%s", PStr),                    CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_SWISH), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParHSwish_%s", PStr),                   CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_HSWISH), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParSigmoid_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_SIGMOID), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParHSigmoid_%s", PStr),                 CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_HSIGMOID), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParTanh_%s", PStr),                     CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_TANH), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParHTanh_%s", PStr),                    CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_HTANH), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParLeakyReLU_%s", PStr),                CALL_PARALLEL|FAttr, 0, FStr("KerActivation_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_LEAKYRELU), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));

	/* Linear layer followed by an optional activation, don't use when partial evaluation of the output is needed */
	LibKernel(FStr("KerParLinearLayer_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), 0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
	LibKernel(FStr("KerParLinearLayerReLU_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
	LibKernel(FStr("KerParLinearLayerReLUNM_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_RELUN), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
	LibKernel(FStr("KerParLinearLayerSwish_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_SWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParLinearLayerHSwish_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
	LibKernel(FStr("KerParLinearLayerSigmoid_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr), 	CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParLinearLayerHSigmoid_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParLinearLayerTanh_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_TANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerParLinearLayerHTanh_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_HTANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));
	LibKernel(FStr("KerParLinearLayerLeakyReLU_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr), 	CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));

	/* Matrix Algebra */

	/* Matrix Addition */
	LibKernel(FStr("KerParMatAdd_%s", PStr),                   CALL_PARALLEL|FAttr, 0, FStr("KerMat3_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATADD), 0, 1, CNN_Type(Ds,Ds,0,0,Ds), 0,0,0,0,0,0));

	/* Matrix Addition with post ReLU or ReLUN */
	LibKernel(FStr("KerParMatAddReLU_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerMat3_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATADD), CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,0,0,Ds), 0,0,0,0,0,0));

	/* Matrix multiplication */
	LibKernel(FStr("KerParMatMul_%s", PStr),                   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulNoBias_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposed_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedNoBias_%s", PStr),   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), 0, 1, CNN_Type(Ds,Ds,0,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulSxSy_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
	LibKernel(FStr("KerParMatMulSmallFeat_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),               0, 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

	/* Matrix multiplication with ReLU reduction */
	LibKernel(FStr("KerParMatMulReLU_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulNoBiasReLU_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedReLU_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedNoBiasReLU_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulReLUSxSy_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
	LibKernel(FStr("KerParMatMulSmallFeatReLU_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),               CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

	/* Matrix multiplication with ReLUN reduction */
	LibKernel(FStr("KerParMatMulReLUNM_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_RELUN), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulNoBiasReLUNM_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_RELUN), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedReLUNM_%s", PStr),   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_RELUN), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedNoBiasReLUNM_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),     CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_RELUN), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulReLUNSxSy_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_RELUN), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
	LibKernel(FStr("KerParMatMulSmallFeatReLUNM_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),               CNN_OperList(1, KOP_RELUN), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

	/* Matrix multiplication with Swish reduction */
	LibKernel(FStr("KerParMatMulSwish_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_SWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulNoBiasSwish_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_SWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedSwish_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_SWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedNoBiasSwish_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_SWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulSwishSxSy_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_SWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
	LibKernel(FStr("KerParMatMulSmallFeatSwish_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),               CNN_OperList(1, KOP_SWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

	/* Matrix multiplication with Sigmoid reduction */
	LibKernel(FStr("KerParMatMulSigmoid_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulNoBiasSigmoid_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedSigmoid_%s", PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedNoBiasSigmoid_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulSigmoidSxSy_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
	LibKernel(FStr("KerParMatMulSmallFeatSigmoid_%s", PStr),   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),               CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

        /* Matrix multiplication with Tanh reduction */
        LibKernel(FStr("KerParMatMulTanh_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_TANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulNoBiasTanh_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_TANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedTanh_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_TANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedNoBiasTanh_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),     CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_TANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTanhSxSy_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_TANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
        LibKernel(FStr("KerParMatMulSmallFeatTanh_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),                 CNN_OperList(1, KOP_TANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

        /* Matrix multiplication with H Swish reduction */
        LibKernel(FStr("KerParMatMulHSwish_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulNoBiasHSwish_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedHSwish_%s", PStr),   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedNoBiasHSwish_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),   CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulHSwishSxSy_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
        LibKernel(FStr("KerParMatMulSmallFeatHSwish_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),                 CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

        /* Matrix multiplication with H Sigmoid reduction */
        LibKernel(FStr("KerParMatMulHSigmoid_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulNoBiasHSigmoid_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedHSigmoid_%s", PStr), CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedNoBiasHSigmoid_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulHSigmoidSxSy_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
        LibKernel(FStr("KerParMatMulSmallFeatHSigmoid_%s", PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),                 CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

        /* Matrix multiplication with H Tanh reduction */
        LibKernel(FStr("KerParMatMulHTanh_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HTANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulNoBiasHTanh_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_HTANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedHTanh_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_HTANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulTransposedNoBiasHTanh_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_HTANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerParMatMulHTanhSxSy_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),      CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HTANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
        LibKernel(FStr("KerParMatMulSmallFeatHTanh_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),     	CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),               CNN_OperList(1, KOP_HTANH), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

	/* Matrix multiplication with Leaky ReLU reduction */
	LibKernel(FStr("KerParMatMulLeakyrelu_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulNoBiasLeakyrelu_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedLeakyrelu_%s", PStr),CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulTransposedNoBiasLeakyrelu_%s", PStr), CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerParMatMulLeakyreluSxSy_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));
	LibKernel(FStr("KerParMatMulSmallFeatLeakyrelu_%s", PStr), CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_MATMUL_SM1),               CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));

        /* No ParFeat MatMul */
	/* Matrix multiplication */
	LibKernel(FStr("KerMatMul_%s", PStr),                           CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulNoBias_%s", PStr),                     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposed_%s", PStr),                 CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedNoBias_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   0, 0, CNN_Type(Ds,Ds,0,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulSxSy_%s", PStr),                       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

	/* Matrix multiplication with ReLU reduction */
	LibKernel(FStr("KerMatMulReLU_%s", PStr),                       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_RELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulNoBiasReLU_%s", PStr),                 CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_RELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedReLU_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_RELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedNoBiasReLU_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_RELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulReLUSxSy_%s", PStr),                   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_RELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

	/* Matrix multiplication with ReLUN reduction */
	LibKernel(FStr("KerMatMulReLUNM_%s", PStr),                     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_RELUN), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulNoBiasReLUNM_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_RELUN), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedReLUNM_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_RELUN), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedNoBiasReLUNM_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_RELUN), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulReLUNSxSy_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_RELUN), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

	/* Matrix multiplication with Swish reduction */
	LibKernel(FStr("KerMatMulSwish_%s", PStr),                      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_SWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulNoBiasSwish_%s", PStr),                CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_SWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedSwish_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_SWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedNoBiasSwish_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_SWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulSwishSxSy_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_SWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

	/* Matrix multiplication with Sigmoid reduction */
	LibKernel(FStr("KerMatMulSigmoid_%s", PStr),                    CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulNoBiasSigmoid_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedSigmoid_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedNoBiasSigmoid_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulSigmoidSxSy_%s", PStr),                CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

        /* Matrix multiplication with Tanh reduction */
        LibKernel(FStr("KerMatMulTanh_%s", PStr),                       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_TANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulNoBiasTanh_%s", PStr),                 CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_TANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedTanh_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_TANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedNoBiasTanh_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_TANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTanhSxSy_%s", PStr),                   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_TANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

        /* Matrix multiplication with H Swish reduction */
        LibKernel(FStr("KerMatMulHSwish_%s", PStr),                     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulNoBiasHSwish_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedHSwish_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedNoBiasHSwish_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulHSwishSxSy_%s", PStr),                 CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

        /* Matrix multiplication with H Sigmoid reduction */
        LibKernel(FStr("KerMatMulHSigmoid_%s", PStr),                   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulNoBiasHSigmoid_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedHSigmoid_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedNoBiasHSigmoid_%s", PStr),   CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulHSigmoidSxSy_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

        /* Matrix multiplication with H Tanh reduction */
        LibKernel(FStr("KerMatMulHTanh_%s", PStr),                      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HTANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulNoBiasHTanh_%s", PStr),                CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_HTANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedHTanh_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_HTANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulTransposedNoBiasHTanh_%s", PStr),      CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_HTANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
        LibKernel(FStr("KerMatMulHTanhSxSy_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_HTANH), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

	/* Matrix multiplication with Leaky ReLU reduction */
	LibKernel(FStr("KerMatMulLeakyrelu_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulNoBiasLeakyrelu_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),              CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedLeakyrelu_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),          CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulTransposedNoBiasLeakyrelu_%s", PStr),  CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,1,1));
	LibKernel(FStr("KerMatMulLeakyreluSxSy_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerMatMul_%s_T", PStr), CNN_Match(CNN_OperList(1, KOP_MATMUL),                     CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,-1,-1));

	/* SoftMax */
	LibKernel(FStr("KerParSoftMax_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("KerSoftMax_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_SOFTMAX), 0, -1, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));


	/****************************************************************************************************************/
	/* Kernels for Features and coefficients on 16 bits. Kernels for a single feature evaluated in parallel         */
	/****************************************************************************************************************/

	/* Bias setting */
        LibKernel(FStr("KerSetBias_%s", PStr),                     CALL_PARALLEL|FAttr, 0, FStr("KerSetBias_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_SETBIAS), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));

	/* Convolutions */
        LibKernel(FStr("KerConv1x1Stride1_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,1,1));
        LibKernel(FStr("KerConv1x1Stride2_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,2,2));
        LibKernel(FStr("KerConv1x1StrideS_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,-1,-2));

        LibKernel(FStr("KerConv3x1Stride1x1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,1,1));
        LibKernel(FStr("KerConv3x1Stride2x1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,2,1));
        LibKernel(FStr("KerConv1x3Stride1x1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,1));
        LibKernel(FStr("KerConv1x3Stride1x2_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,2));

        LibKernel(FStr("KerConv3x3Stride1_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,1,1));
        LibKernel(FStr("KerConv3x3Stride2_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,2,2));
        LibKernel(FStr("KerConv3x3StrideS_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,-1,-2));

        LibKernel(FStr("KerConv5x1Stride1x1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,1,1));
        LibKernel(FStr("KerConv5x1Stride2x1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,2,1));
        LibKernel(FStr("KerConv1x5Stride1x1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,1));
        LibKernel(FStr("KerConv1x5Stride1x2_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,2));

        LibKernel(FStr("KerConv5x5Stride1_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,1,1));
        LibKernel(FStr("KerConv5x5Stride2_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,2,2));
        LibKernel(FStr("KerConv5x5StrideS_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,-1,-2));

        LibKernel(FStr("KerConvNxNStrideS_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-2,1,1,-1,-2));
        LibKernel(FStr("KerConvNxMStrideSxSy_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));

        LibKernel(FStr("KerConvNxMDxDyStrideSxSy_%s", PStr),       CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,-1,-1,-1,-1));

	/* Depth Wise Convolutions */
        LibKernel(FStr("KerConvDW1x1Stride1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,1,1));
        LibKernel(FStr("KerConvDW1x1Stride2_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,2,2));
        LibKernel(FStr("KerConvDW1x1StrideS_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,-1,-2));

        LibKernel(FStr("KerConvDW3x1Stride1x1_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,1,1));
        LibKernel(FStr("KerConvDW3x1Stride2x1_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,1,1,1,2,1));
        LibKernel(FStr("KerConvDW1x3Stride1x1_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,1));
        LibKernel(FStr("KerConvDW1x3Stride1x2_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,3,1,1,1,2));

        LibKernel(FStr("KerConvDW3x3Stride1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,1,1));
        LibKernel(FStr("KerConvDW3x3Stride2_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,2,2));
        LibKernel(FStr("KerConvDW3x3StrideS_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 3,3,1,1,-1,-2));

        LibKernel(FStr("KerConvDW5x1Stride1x1_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,1,1));
        LibKernel(FStr("KerConvDW5x1Stride2x1_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,1,1,1,2,1));
        LibKernel(FStr("KerConvDW1x5Stride1x1_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,1));
        LibKernel(FStr("KerConvDW1x5Stride1x2_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 1,5,1,1,1,2));

        LibKernel(FStr("KerConvDW5x5Stride1_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,1,1));
        LibKernel(FStr("KerConvDW5x5Stride2_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,2,2));
        LibKernel(FStr("KerConvDW5x5StrideS_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), 5,5,1,1,-1,-2));

        LibKernel(FStr("KerConvDWNxNStrideS_%s", PStr),            CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-2,1,1,-1,-2));
        LibKernel(FStr("KerConvDWNxMStrideSxSy_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));

        LibKernel(FStr("KerConvDWNxMDxDyStrideSxSy_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("KerConv_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_CONV_DW), 0, 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,-1,-1,-1,-1));

	/* Pooling (Max or Avg) followed by an optional ReLU */
        LibKernel(FStr("KerPool2x2Stride2_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerPool_%s_T", PStr),	CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 0, CNN_Type(Ds,0,0,0,Ds), 2,2,1,1,2,2));
        LibKernel(FStr("KerPoolNxNStrideS_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerPool_%s_T", PStr),	CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 0, CNN_Type(Ds,0,0,0,Ds), -1,-2,1,1,-1,-2));
        LibKernel(FStr("KerPoolNxMStrideSxSy_%s", PStr),           CALL_PARALLEL|FAttr, 0, FStr("KerPool_%s_T", PStr),	CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 0, CNN_Type(Ds,0,0,0,Ds), -1,-1,1,1,-1,-1));

	/* Linear layer followed by an optional activation */
	LibKernel(FStr("KerLinearLayerReLU_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerLinear_%s_T", PStr),	CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(3, KOP_RELU, KOP_RELUN, KOP_NONE), 0, CNN_Type(Ds,Ds,Ds,0,Ds), 0,0,0,0,0,0));

        /* Mat Mul based convolutions */

        /* CHW In and Out tensors, [OutFeat,InFeat,Fy,Fx] weights */
        LibKernel(FStr("KerPar_MM_Conv1D_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,1,1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv1D_ReLU_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,1,1,-1,-1));
        LibKernel(FStr("Ker_MM_Conv1D_%s", PStr),                  CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,1,1,-1,-1));

        LibKernel(FStr("KerPar_MM_Conv1D_DxDy_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,-1,-1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv1D_DxDy_ReLU_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,-1,-1,-1,-1));

        LibKernel(FStr("KerPar_MM_Conv2D_%s", PStr),               CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv2D_ReLU_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv2D_DxDy_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,-1,-1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv2D_DxDy_ReLU_%s", PStr),     CALL_PARALLEL|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),    CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_RELU), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,-1,-1,-1,-1));


        /* HWC In and Out tensors, [OutFeat,Fy,Fx,InFeat] weights */
        LibKernel(FStr("KerPar_MM_Conv1x1_HWC_%s", PStr),          CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), 1,1,1,1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv1D_HWC_%s", PStr),           CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,1,1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv1D_DxDy_HWC_%s", PStr),      CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,-1,-1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv2D_HWC_%s", PStr),           CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));
        LibKernel(FStr("KerPar_MM_Conv2D_DxDy_HWC_%s", PStr),      CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,-1,-1,-1,-1));

        LibKernel(FStr("Ker_MM_Conv1D_HWC_%s", PStr),              CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,1,1,1,-1,-1));
        LibKernel(FStr("Ker_MM_Conv2D_HWC_%s", PStr),              CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));
	LibKernel(FStr("KerParH_MM_Conv2D_HWC_%s", PStr),          CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MM_CONV), CNN_OperList(1, KOP_NONE), 2, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));

        /* HWC Pooling */
        LibKernel(FStr("KerParMaxPoolNxMStrideSxSy_HWC_%s", PStr), CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Pool_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_MAXPOOL), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,0,0,0,Ds), -1,-1,1,1,-1,-1));
        LibKernel(FStr("KerParAvgPoolNxMStrideSxSy_HWC_%s", PStr), CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Pool_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_AVGPOOL), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,0,0,0,Ds), -1,-1,1,1,-1,-1));

        LibKernel(FStr("KerAttnNormRowSum_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerAttnNorm_%s_T", PStr),	              CNN_Match(CNN_OperList(1, KOP_ATTN_NORM_ROWSUM), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerAttnNormColSum_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerAttnNorm_%s_T", PStr),	              CNN_Match(CNN_OperList(1, KOP_ATTN_NORM_COLSUM), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));

        /* Transposed convolution: limited support only in HWC */
        LibKernel(FStr("KerPar_MM_TransposedConv2D_HWC_%s", PStr), CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_TRANSPOSED_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));
        LibKernel(FStr("KerPar_MM_TransposedConv1D_HWC_%s", PStr), CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_TRANSPOSED_CONV), CNN_OperList(1, KOP_NONE), 1, CNN_Type(Ds,Ds,Ds,0,Ds), -1, 1,1,1,-1,-1));

        LibKernel(FStr("Ker_MM_TransposedConv2D_HWC_%s", PStr),    CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_TRANSPOSED_CONV), CNN_OperList(1, KOP_NONE), 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1,-1,1,1,-1,-1));
        LibKernel(FStr("Ker_MM_TransposedConv1D_HWC_%s", PStr),    CALL_PARALLEL|CALL_HWC_KER|FAttr, 0, FStr("Ker_MM_Conv_%s_T", PStr),       CNN_Match(CNN_OperList(1, KOP_TRANSPOSED_CONV), CNN_OperList(1, KOP_NONE), 0, CNN_Type(Ds,Ds,Ds,0,Ds), -1, 1,1,1,-1,-1));

        LibKernel(FStr("KerGlobalAverage1D_%s", PStr),             CALL_PARALLEL|FAttr, 0, FStr("KerGlobalAverage1D_%s_T", PStr),	      CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_AVERAGE), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerGlobalMeanNormRStd1D_%s", PStr),        CALL_PARALLEL|FAttr, 0, FStr("KerGlobalAverage1D_%s_T", PStr),	      CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_STD), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerGlobalMulStd1D_%s", PStr),              CALL_PARALLEL|FAttr, 0, FStr("KerGlobalAverage1D_%s_T", PStr),	      CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_SUB), 0, 0, CNN_Type(Ds,0,0,0,Ds), 0,0,0,0,0,0));
        LibKernel(FStr("KerGlobalCplxAverage1D_%s", PStr),         CALL_PARALLEL|FAttr, 0, FStr("KerGlobalAverage1D_%s_T", PStr),	      CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_AVERAGE), 0, 0, CNN_Type(Ds*2,0,0,0,Ds*2), 0,0,0,0,0,0));
        LibKernel(FStr("KerGlobalCplxMeanNormRStd1D_%s", PStr),    CALL_PARALLEL|FAttr, 0, FStr("KerGlobalAverage1D_%s_T", PStr),	      CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_STD), 0, 0, CNN_Type(Ds*2,0,0,0,Ds*2), 0,0,0,0,0,0));
        LibKernel(FStr("KerGlobalCplxMulStd1D_%s", PStr),          CALL_PARALLEL|FAttr, 0, FStr("KerGlobalAverage1D_%s_T", PStr),	      CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_SUB), 0, 0, CNN_Type(Ds*2,0,0,0,Ds*2), 0,0,0,0,0,0));
}

static void LoadCNNLibrary_fp32_Internal()
{
	/* Templates for Features and coefficients on 16 bits */
        LibKernelTemplate("KerSetBias_fp32_T",
                  CArgs(5,
			TCArg("float * __restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg("float * __restrict__", "Bias")
			)
	);
        LibKernelTemplate("KerLinear_fp32_T",
                  CArgs(11,
			TCArg("float * __restrict__", "In"),
			TCArg("float * __restrict__", "Filter"),
			TCArg("float * __restrict__", "Bias"),
			TCArg("float * __restrict__", "Out"),
			TCArg("unsigned short int", "InDim"),
			TCArg("unsigned short int", "TotalInDim"),
			TCArg("unsigned short int", "OutDim"),
                        TCArg("float", "UB"),
                        TCArg("float", "LB"),
                        TCArg("unsigned short int", "TileIndex"),
			TCArg("float * __restrict__", "WScales")
			)
	);
        LibKernelTemplate("KerActivation_fp32_T",
                  CArgs(7,
                        TCArg("float * __restrict__", "In"),
                        TCArg("float * __restrict__", "Out"),
                        TCArg("unsigned short int", "Feat"),
                        TCArg("unsigned short int", "W"),
                        TCArg("unsigned short int", "H"),
                        TCArg("float", "UB"),
                        TCArg("float", "LB")
                       )
        );
        LibKernelTemplate("KerPool_fp32_T",
                  CArgs(16,
			TCArg("float * __restrict__", "In"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "UsedW"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "UsedH"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg("float * __restrict__", "Out"),
			TCArg("v4s", "Pad"),
			TCArg("unsigned short int", "M"),
			TCArg("unsigned short int", "S"),
                        TCArg("unsigned short int", "D"),
                        TCArg("unsigned short int", "My"),
                        TCArg("unsigned short int", "Sy"),
                        TCArg("unsigned short int", "Dy"),
			TCArg("unsigned char", "Oper"),
			TCArg("unsigned char", "Orientation")
			)
	);
        LibKernelTemplate("Ker_MM_Pool_fp32_T",
                CArgs(13,
                        TCArg("float * __restrict__", "In"),
                        TCArg("unsigned short int", "W"),
                        TCArg("unsigned short int", "H"),
                        TCArg("unsigned short int", "Fx"),
                        TCArg("unsigned short int", "Fy"),
                        TCArg("unsigned short int", "Sx"),
                        TCArg("unsigned short int", "Sy"),
                        TCArg("unsigned char", "FirstTile"),
                        TCArg("v4s", "Pad"),
                        TCArg("float * __restrict__", "Out"),
                        TCArg("unsigned short int", "Feat"),
                        TCArg("unsigned short int", "Wo"),
                        TCArg("unsigned short int", "Ho")
                )
        );
        LibKernelTemplate("KerGlobalPool_fp32_T",
                  CArgs(8,
			TCArg("float * __restrict__", "In"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned int", "FullHW"),
			TCArg("unsigned short int", "OutFeatures"),
			TCArg("float * __restrict__", "Out"),
                        TCArg("unsigned int", "LastTile"),
                        TCArg("unsigned int", "TileIndex")
			)
	);
        LibKernelTemplate("KerMatMul_fp32_T",
                  CArgs(17,
			TCArg("float *__restrict__", "In1"),
			TCArg("unsigned short int", "W_In1"),
			TCArg("unsigned short int", "H_In1"),
			TCArg("float *__restrict__", "In2"),
			TCArg("unsigned short int", "W_In2"),
			TCArg("float *__restrict__", "Bias"),
			TCArg("float *__restrict__", "Out"),
			TCArg("unsigned short int", "W_Out"),
			TCArg("unsigned int", "OutFirstCol"),
			TCArg("float *__restrict__", "BufferColIn2"),
			TCArg("unsigned char", "ColFirst"),
			TCArg("unsigned short int", "Sx"),
			TCArg("unsigned short int", "Sy"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
                        TCArg("float", "UB"),
                        TCArg("float", "LB")
			)
	);
	LibKernelTemplate("KerGlobalAverage1D_fp32_T",
                  CArgs(7,
			TCArg("float *__restrict__", "In"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "W"),
			TCArg("float *", "Reduct"),
			TCArg("float *__restrict__", "Out"),
			TCArg("float *__restrict__", "MeanIn"),
			TCArg("float *__restrict__", "MeanOut")
			)
	);
}

void Library_fp32_Internal() {

	/* Bias setting */
        LibKernel("KerSetBias_fp32",                     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerSetBias_fp32_T",          CNN_Match(CNN_OperList(1, KOP_SETBIAS),   0,  0, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParSetBias_fp32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerSetBias_fp32_T",          CNN_Match(CNN_OperList(1, KOP_SETBIAS),   0,  1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));

	/* Activations */
        LibKernel("KerParReLU_fp32",                     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",	CNN_Match(CNN_OperList(1, KOP_RELU),      0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParReLUNM_fp32",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",	CNN_Match(CNN_OperList(1, KOP_RELUN),     0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParSwish_fp32",                    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",	CNN_Match(CNN_OperList(1, KOP_SWISH),     0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParHSwish_fp32",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",       CNN_Match(CNN_OperList(1, KOP_HSWISH),    0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParSigmoid_fp32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",	CNN_Match(CNN_OperList(1, KOP_SIGMOID),   0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParHSigmoid_fp32",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",       CNN_Match(CNN_OperList(1, KOP_HSIGMOID),  0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParTanh_fp32",                     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",       CNN_Match(CNN_OperList(1, KOP_TANH),      0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParHTanh_fp32",                    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",       CNN_Match(CNN_OperList(1, KOP_HTANH),     0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParLeakyReLU_fp32",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerActivation_fp32_T",	CNN_Match(CNN_OperList(1, KOP_LEAKYRELU), 0, -1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));

	/* Linear layer followed by an optional activation, don't use when partial evaluation of the output is needed */
	LibKernel("KerParLinearLayer_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), 0,                              1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
	LibKernel("KerParLinearLayerReLU_fp32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_RELU),      1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
	LibKernel("KerParLinearLayerReLUNM_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_RELUN),     1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
	LibKernel("KerParLinearLayerSwish_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_SWISH),     1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
        LibKernel("KerParLinearLayerHSwish_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_HSWISH),    1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
	LibKernel("KerParLinearLayerSigmoid_fp32",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T", 	        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_SIGMOID),   1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
        LibKernel("KerParLinearLayerHSigmoid_fp32",      CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_HSIGMOID),  1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
        LibKernel("KerParLinearLayerTanh_fp32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_TANH),      1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
        LibKernel("KerParLinearLayerHTanh_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_HTANH),     1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));
	LibKernel("KerParLinearLayerLeakyReLU_fp32",     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T", 	        CNN_Match(CNN_OperList(1, KOP_LINEAR), CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,0,0));

        /* Dynamic quantization: act: fp32 weights: int8 */
	LibKernel("KerParLinearLayer_DynQ_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerLinear_fp32_T",           CNN_Match(CNN_OperList(1, KOP_LINEAR), 0,                              1, CNN_Type(4,1,4,0,4), 0,0,0,0,0,0));

	/* Pooling (Max or Avg) followed by an optional ReLU */
        LibKernel("KerParPoolNxNStrideS_fp32",           CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPool_fp32_T",	        CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 1, CNN_Type(4,0,0,0,4), -1,-2,1,1,-1,-2));
        LibKernel("KerParPoolNxMStrideSxSy_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPool_fp32_T",	        CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 1, CNN_Type(4,0,0,0,4), -1,-1,1,1,-1,-1));
        LibKernel("KerPoolNxNStrideS_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPool_fp32_T",	        CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 0, CNN_Type(4,0,0,0,4), -1,-2,1,1,-1,-2));
        LibKernel("KerPoolNxMStrideSxSy_fp32",           CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPool_fp32_T",	        CNN_Match(CNN_OperList(2, KOP_MAXPOOL, KOP_AVGPOOL), CNN_OperList(2, KOP_RELU, KOP_NONE), 0, CNN_Type(4,0,0,0,4), -1,-1,1,1,-1,-1));

	/* Global Pooling (Max or Avg) */
        LibKernel("KerParGlobalMaxPool_fp32",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalPool_fp32_T",	CNN_Match(CNN_OperList(1, KOP_GLOBAL_MAXPOOL), 0, 1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParGlobalAvgPool_fp32",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalPool_fp32_T",	CNN_Match(CNN_OperList(1, KOP_GLOBAL_AVGPOOL), 0, 1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParGlobalSum_fp32",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalPool_fp32_T",	CNN_Match(CNN_OperList(1, KOP_GLOBAL_SUMPOOL), 0, 1, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParHWGlobalMaxPool_fp32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalPool_fp32_T",	CNN_Match(CNN_OperList(1, KOP_GLOBAL_MAXPOOL), 0, 0, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParHWGlobalAvgPool_fp32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalPool_fp32_T",	CNN_Match(CNN_OperList(1, KOP_GLOBAL_AVGPOOL), 0, 0, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerParHWGlobalSum_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalPool_fp32_T",	CNN_Match(CNN_OperList(1, KOP_GLOBAL_SUMPOOL), 0, 0, CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));

	/* Matrix multiplication */
	LibKernel("KerParMatMul_fp32",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL),                   0, 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulNoBias_fp32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            0, 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposed_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        0, 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedNoBias_fp32",   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), 0, 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with ReLU reduction */
	LibKernel("KerParMatMulReLU_fp32",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_RELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulNoBiasReLU_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_RELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedReLU_fp32",     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_RELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedNoBiasReLU_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),        CNN_OperList(1, KOP_RELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with ReLUN reduction */
	LibKernel("KerParMatMulReLUNM_fp32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_RELUN), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulNoBiasReLUNM_fp32",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_RELUN), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedReLUNM_fp32",   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_RELUN), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedNoBiasReLUNM_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),        CNN_OperList(1, KOP_RELUN), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with Swish reduction */
	LibKernel("KerParMatMulSwish_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_SWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulNoBiasSwish_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_SWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedSwish_fp32",    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_SWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedNoBiasSwish_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),        CNN_OperList(1, KOP_SWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with Sigmoid reduction */
	LibKernel("KerParMatMulSigmoid_fp32",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulNoBiasSigmoid_fp32",      CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedSigmoid_fp32",  CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerParMatMulTransposedNoBiasSigmoid_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),       CNN_OperList(1, KOP_SIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with Tanh reduction */
        LibKernel("KerParMatMulTanh_fp32",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_TANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulNoBiasTanh_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_TANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedTanh_fp32",     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_TANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedNoBiasTanh_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",  CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),        CNN_OperList(1, KOP_TANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with H Swish reduction */
        LibKernel("KerParMatMulHSwish_fp32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulNoBiasHSwish_fp32",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedHSwish_fp32",   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedNoBiasHSwish_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),        CNN_OperList(1, KOP_HSWISH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with H Sigmoid reduction */
        LibKernel("KerParMatMulHSigmoid_fp32",           CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",      CNN_Match(CNN_OperList(1, KOP_MATMUL),                       CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulNoBiasHSigmoid_fp32",     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",      CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedHSigmoid_fp32", CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",      CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),            CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedNoBiasHSigmoid_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),     CNN_OperList(1, KOP_HSIGMOID), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with H Tanh reduction */
        LibKernel("KerParMatMulHTanh_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_HTANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulNoBiasHTanh_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_HTANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedHTanh_fp32",    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",   CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_HTANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedNoBiasHTanh_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),        CNN_OperList(1, KOP_HTANH), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with Leaky ReLU reduction */
        LibKernel("KerParMatMulLeakyrelu_fp32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL),                          CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulNoBiasLeakyrelu_fp32",    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),                   CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedLeakyrelu_fp32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T",	CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),               CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerParMatMulTransposedNoBiasLeakyrelu_fp32", CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED),   CNN_OperList(1, KOP_LEAKYRELU), 1, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication */
	LibKernel("KerMatMul_fp32",                             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   0, 0, CNN_Type(0,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulNoBias_fp32",                       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            0, 0, CNN_Type(0,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposed_fp32",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        0, 0, CNN_Type(0,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedNoBias_fp32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), 0, 0, CNN_Type(0,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with ReLU reduction */
	LibKernel("KerMatMulReLU_fp32",                         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_RELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulNoBiasReLU_fp32",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_RELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedReLU_fp32",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_RELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedNoBiasReLU_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_RELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with ReLUN reduction */
	LibKernel("KerMatMulReLUNM_fp32",                       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_RELUN), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulNoBiasReLUNM_fp32",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_RELUN), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedReLUNM_fp32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_RELUN), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedNoBiasReLUNM_fp32",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_RELUN), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with Swish reduction */
	LibKernel("KerMatMulSwish_fp32",                        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_SWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulNoBiasSwish_fp32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_SWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedSwish_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_SWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedNoBiasSwish_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_SWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

	/* Matrix multiplication with Sigmoid reduction */
	LibKernel("KerMatMulSigmoid_fp32",                      CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulNoBiasSigmoid_fp32",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedSigmoid_fp32",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
	LibKernel("KerMatMulTransposedNoBiasSigmoid_fp32",      CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_SIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with Tanh reduction */
        LibKernel("KerMatMulTanh_fp32",                         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_TANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulNoBiasTanh_fp32",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_TANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedTanh_fp32",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_TANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedNoBiasTanh_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_TANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with H Swish reduction */
        LibKernel("KerMatMulHSwish_fp32",                       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulNoBiasHSwish_fp32",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedHSwish_fp32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedNoBiasHSwish_fp32",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_HSWISH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with H Sigmoid reduction */
        LibKernel("KerMatMulHSigmoid_fp32",                     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulNoBiasHSigmoid_fp32",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedHSigmoid_fp32",           CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedNoBiasHSigmoid_fp32",     CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_HSIGMOID), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with H Tanh reduction */
        LibKernel("KerMatMulHTanh_fp32",                        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_HTANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulNoBiasHTanh_fp32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_HTANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedHTanh_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_HTANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedNoBiasHTanh_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_HTANH), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        /* Matrix multiplication with Leaky ReLU reduction */
        LibKernel("KerMatMulLeakyrelu_fp32",                    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL),                   CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulNoBiasLeakyrelu_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS),            CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedLeakyrelu_fp32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_TRANSPOSED),        CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));
        LibKernel("KerMatMulTransposedNoBiasLeakyrelu_fp32",    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerMatMul_fp32_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_NOBIAS_TRANSPOSED), CNN_OperList(1, KOP_LEAKYRELU), 0, CNN_Type(4,4,4,0,4), 0,0,0,0,1,1));

        LibKernel("KerGlobalAverage1D_fp32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalAverage1D_fp32_T",	CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_AVERAGE), 0, 0, 	CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerGlobalMeanNormRStd1D_fp32",        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalAverage1D_fp32_T",	CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_STD), 0, 0, 		CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerGlobalMulStd1D_fp32",              CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalAverage1D_fp32_T",	CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_SUB), 0, 0, 		CNN_Type(4,0,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerGlobalCplxAverage1D_fp32",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalAverage1D_fp32_T",	CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_AVERAGE), 0, 0, 	CNN_Type(4,4,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerGlobalCplxMeanNormRStd1D_fp32",    CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalAverage1D_fp32_T",	CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_STD), 0, 0, 		CNN_Type(4,4,0,0,4), 0,0,0,0,0,0));
        LibKernel("KerGlobalCplxMulStd1D_fp32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerGlobalAverage1D_fp32_T",	CNN_Match(CNN_OperList(1, KOP_LAYER_NORM_SUB), 0, 0, 		CNN_Type(4,4,0,0,4), 0,0,0,0,0,0));
}

void LoadCNNLibrary_fp16()

{
	LoadCNN_Copy_Library();

        /* Load Library templates for: */
        LoadCNNLibrary_fp16_internal(0); // F16
        LoadCNNLibrary_fp16_internal(1); // f16
        LoadCNNLibrary_fp16_internal(2); // f16a

        LoadCNNLibrary_fp32_Internal(); // float

        Library_fp16_Internal(0);
        Library_fp16_Internal(1);
        Library_fp16_Internal(2);

        Library_fp32_Internal();
}

/*********************************************************************************************************************************************************************
 	Generator for Convolutions with channel centric scaling, followed by an optional pooling (Max or Average),
	followed by an optional Activation. Imm2Col based

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features, Use HWCE), Def=(TILE_HOR, 1, 0)

		InFeat:		Number of input feature's maps
		OutFeat:	Number of output feature's maps
		Width:		Number of columns of a given feature map
		Height:		Number of lines of a given feature map

		ConvOper:	Type of convolution, Regular convolution: KOP_CONV, KOP_CONV_DP, Depth wise convolution: KOP_CONV_DW
		Fcx:		Convolution filter x dimension
		Fcy:		Convolution filter y dimension
		Dcx:		Convolution filter dilation factor, x dimension
		Dcy:		Convolution filter dilation factor, y dimension
		Scx:		Convolution filter stride x dimension
		Scy:		Convolution filter stride y dimension
		ConvPad:	0: No padding, 1: Zero padding

		PoolOper:	Type of Pooling, KOP_NONE, Max Pooling: KOP_MAXPOOL, Average Pooling: KOP_AVGPOOL
		Fpx:		Pooling filter x dimension
		Fpy:		Pooling filter y dimension
		Dpx:		Pooling filter dilation factor, x dimension
		Dpy:		Pooling filter dilation factor, y dimension
		Spx:		Pooling filter stride x dimension
		Spy:		Pooling filter stride y dimension
		PoolPad:	0: No padding, 1: Zero padding

		ActOper:	Optional activation function: KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU

		Signature:	Name(In, Filter, Bias, Out, Scale, ScaleN, Infos)

	CNN_MM_ConvolutionPoolAct_fp16

*********************************************************************************************************************************************************************/

Kernel_T *CNN_MM_ConvolutionPoolAct_fp16_Internal(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
	if (ConvOper==KOP_NONE) {
		if (PoolOper!=KOP_NONE)
			return CNN_PoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
		else if (ActOper!=KOP_NONE)
			return CNN_Act_fp16_Internal(Name, Ctrl, InFeat, Width, Height, ActOper);
		else GenTilingError("CNN_MM_ConvolutionPoolAct_fp16 Kernel: %s, All requested operations are KOP_NONE", Name);
	}

	int ParFeat = 1, HWC = 0, ParFeatConv = 2;
        float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	AT_PadType PadType = PAD_BALANCED_LEFT;

        char * CustomActKerName = 0;
        CNN_ExtraActivationArgs_T * ExtraArgs = 0;

	if (PoolOper==KOP_NONE) {
		Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
	}
	unsigned char Compressed[4] = {0, 0, 0, 0};

        ArgType_T FloatType = ARG_FLOAT;
	int LBSet = 0;

	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
		if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
		if (Ctrl->HWC) HWC = 1;
		if (Ctrl->ParallelFeatures != -1) ParFeatConv = Ctrl->ParallelFeatures;
                if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
                ExtraArgs = Ctrl->ExtraActivationArgs;
                if (ActOper==KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	if (HWC && Fcy==1 && Fcx==1 && Scy==1 && Scx==1 && Dcy==1 && Dcx==1 && (PoolOper==KOP_NONE))
		return CNN_MatMulAct_fp16_Internal(Name, Ctrl, 1, InFeat, Width*Height, OutFeat, InFeat, 0, 0, 1, 1, KOP_MATMUL_TRANSPOSED, ActOper, 0);

	unsigned int Bs = 2;
	KernelOper_T COper = ConvOper;
	int OverlapC, OverlapP;
	int TileCons;
	int Wo, Ho, Wc, Hc;
        int PadCw=0, PadCh=0, PadPw=0, PadPh=0;
        v4s PadInp  = (v4s){0,0,0,0}, PadInc  = (v4s){0,0,0,0}, PadIncT = (v4s){0,0,0,0};
	char *ConvKerName=0, *PoolKerName=0, *ActKerName=0;
	int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy, NeedFpx, NeedFpy, NeedDpx, NeedDpy, NeedSpx, NeedSpy;
	int UsedWidth, UsedHeight, UsedWc, UsedHc;
	int StandAloneAct = (ActOper!=KOP_NONE);
	KernelOper_T KernelOper = CNN_CompositeKernel(ConvOper, PoolOper, ActOper);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
	int Log=1;

	if (ConvOper != KOP_CONV)
		GenTilingError("CNN_MM_ConvolutionPoolAct_fp16 Kernel: %s, ConvOper, expecting KOP_CONV", Name);
	if (!(PoolOper == KOP_NONE || PoolOper == KOP_MAXPOOL || PoolOper == KOP_AVGPOOL))
		GenTilingError("CNN_MM_ConvolutionPoolAct_fp16 Kernel: %s, PoolOper, expecting KOP_NONE, KOP_MAXPOOL or KOP_AVGPOOL", Name);
	if (!(ActOper == KOP_NONE  || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
		GenTilingError("CNN_MM_ConvolutionPoolAct_fp16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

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
	TileCons = (TileOrientation==TILE_HOR)?CNN_Scm(Scy, Spy):CNN_Scm(Scx, Spx);


	/* Re evaluate now that we know exactly what is used */
	PadInc[1] = Max(0, PadInc[1]-(Width-UsedWidth)); PadInc[3] = Max(0, PadInc[3]-(Height-UsedHeight));
	PadInp[1] = Max(0, PadInp[1]-(Wc-UsedWc)); PadInp[3] = Max(0, PadInp[3]-(Hc-UsedHc));
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};
	UsedWc = (Wo-1)*Spx+(Dpx*(Fpx-1)+1)-PadInp[0]-PadInp[1]; UsedHc = (Ho-1)*Spy+(Dpy*(Fpy-1)+1)-PadInp[2]-PadInp[3];
	UsedWidth  = (UsedWc-1)*Scx+(Dcx*(Fcx-1)+1) -PadInc[0]-PadInc[1]; UsedHeight = (UsedHc-1)*Scy+(Dcy*(Fcy-1)+1)-PadInc[2]-PadInc[3];
	Wc = UsedWc; Hc = UsedHc;

        if ((Fcx == 1) && (Fcy == 1))
                ParFeatConv = 1; // In 1x1 you can only use the parfeat = 1 kernel
	else if (ParFeatConv == 2 && HWC && ((InFeat < 8) || (OutFeat < 32)))
		ParFeatConv = 0;
	else if (ParFeatConv == 2)
                ParFeatConv = 1;

	int BuffS = (ParFeatConv ? 1 : 8) * ALIGN(InFeat*Fcx*Fcy, 2);
	if (HWC) {
		//if (Fcx==1&&Fcy==1&&Scx==1&&Scy==1) return CNN_MatMulAct_fp16(Name, Ctrl, InFeat, Width*Height, OutFeat, InFeat, 0, 0, 1, 1, KOP_MATMUL_TRANSPOSED, ActOper); 
		if (Fcx==1&&Fcy==1) BuffS = 1;
		else if (ParFeatConv) BuffS = 2*ALIGN(InFeat*Fcx*Fcy, 2);
		else BuffS = 2 * InFeat*Fcx*Fcy*8;
	}
	if (ParFeatConv == 0 && Height > 4*Width) ParFeatConv = 2;

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	int KerLayout = FAttr|(HWC?CALL_HWC_KER:0);

	/* Layer number of operations and memory bandwidth requirements */
	LayerOp += (int64_t) Wc*Hc*Fcx*Fcy*OutFeat*InFeat;
	if (PoolOper) LayerOp += (int64_t) OutFeat*Wo*Ho*Fpx*Fpy;
	if (ActOper) LayerOp += (int64_t) OutFeat*Wo*Ho;
	LayerBandwidth += (int64_t) Width*Height*Abs(Ds)*InFeat;      // In
	LayerBandwidth += (int64_t) Wo*Ho*Abs(Ds)*OutFeat;            // Out
	LayerBandwidth += (int64_t) Fcx*Fcy*Abs(Ds)*InFeat*OutFeat;   // Filter
	LayerBandwidth += (int64_t) Abs(Ds)*OutFeat;                  // Bias

	if (Log) {
		GenTilingDebug("InFeat: %d, OutFeat: %d%s - TileOrientation: %s\n", InFeat, OutFeat, HWC?", HWC":", CHW", TileOrientation==TILE_HOR?"TILE_HOR":"TILE_VER");
        	GenTilingDebug("Conv => W:  %d, Pad:[%d,%d] PadT:[%d,%d] => Wc: %d, Filter:[%d,%d] (ParallelFeature: %d)\n", Width,  PadInc[0], PadInc[1], PadIncT[0], PadIncT[1], Wc, Fcx, Fcy, ParFeatConv);
        	GenTilingDebug("     => H:  %d, Pad:[%d,%d] PadT:[%d,%d] => Hc: %d\n", Height, PadInc[2], PadInc[3], PadIncT[2], PadIncT[3], Hc);
        	GenTilingDebug("Pool => Wc: %d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d]\n", Wc, PadInp[0], PadInp[1], Wo, Fpx, Fpy);
        	GenTilingDebug("     => Hc: %d, Pad:[%d,%d] => Ho: %d\n", Hc, PadInp[2], PadInp[3], Ho);
        	GenTilingDebug("OverlapC: %d\n", OverlapC);
        	GenTilingDebug("OverlapP: %d\n", OverlapP);
        	GenTilingDebug("TileCons: %d\n", TileCons);
		GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
		GenTilingDebug("UsedC   : [%d x %d]\n", UsedWc, UsedHc);
        }

	ConvKerName = CNN_FindMatchingKernelAttr(KOP_MM_CONV, (PoolOper==KOP_NONE)?ActOper:KOP_NONE, ParFeatConv, KerLayout, Ds, Ds, Ds, 0, Ds, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
				     	     	 &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
	if (ConvKerName) {
		if (PoolOper==KOP_NONE) StandAloneAct = 0;
	} else ConvKerName = CNN_FindMatchingKernelAttr(KOP_MM_CONV, KOP_NONE, ParFeatConv, KerLayout, Ds, Ds, Ds, 0, Ds, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
	 				            	 &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
	if (ConvKerName==0) GenTilingError("CNN_MM_ConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching Convolution basic kernel  (ParFeatConv: %d)", Name, ParFeatConv);

	if (PoolOper!=KOP_NONE) {
		PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, ActOper, ParFeat, KerLayout, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
						     	 &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
		if (PoolKerName==0) 
			PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, KOP_NONE, ParFeat, KerLayout, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
							     	 &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
		else if (ActOper) StandAloneAct = 0;
		else if (PoolOper==KOP_AVGPOOL && ActOper==KOP_NONE && HWC) {
			StandAloneAct = 1; ActOper = KOP_SCALE;
		}
		if (PoolKerName==0) GenTilingError("CNN_MM_ConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching Pooling %s basic kernel", Name, ActOper?"with linear rectification":"");
	}
	if (ActOper && StandAloneAct) {
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_MM_ConvolutionPoolAct_fp16: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_MM_ConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching Activation basic kernel", Name);
                }
	}

	if (Log) {
		if (ConvKerName) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName);
		if (PoolKerName) GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
		if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
		GenTilingDebug("Extra Args : %d\n", (ExtraArgs)?ExtraArgs->NumArgs:0);
	}
        // If TILE_VER you cannot have the out features tiled in HWC
	int OutTileCons = (TileOrientation==TILE_VER && HWC && Ho > 1) ? OutFeat : 8;
	int TileFirst = 0; // ((InFeat*OutFeat*Fcx*Fcy) < (InFeat*Width*Height));
	UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

        /* User kernel C arguments */
	CKernel_Arg_T **KCArgs = AllocateCArgs(4+(ExtraArgs?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Filter");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Bias");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out");

	Object_T **KArgs = AllocateKerArgs(5+(PoolKerName?1:0)+((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
	if (HWC==0) {
		KArgs[Ka++] = KerArg ("KerBuff",KerArgSpace(1,T0),    O_BUFF|O_NTILED, BuffS,      1,                             	       Abs(Ds),          0, 0,        0, 0);
		KArgs[Ka++] = KerArgP("In",     KerArgSpace(2,D0,T0), O_IN|O_DB|O_HWC, Width, Height, UsedWidth, UsedHeight, PadIncT, PadInc,  Abs(Ds),   OverlapC, 0, TileCons, "In");
		KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,   1,      1,                                          Abs(Ds),          0, 0,        0, "Bias");
		KArgs[Ka++] = Compressed[1]?
			      KerArgC("Filter", KerArgSpace(2,D1,D0), O_IN|O_DB|O_CONST, Fcx,    Fcy,                                          Abs(Ds), LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),
                               				                                                                                                         0, 0,        0, "Filter"):
			      KerArg ("Filter", KerArgSpace(2,D1,D0), O_IN|O_DB|O_CONST, Fcx,    Fcy,                                          Abs(Ds),          0, 0,        0, "Filter");
		KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,D1,T0), O_OUT|O_DB|O_HWC,   Wo,     Ho,                                          Abs(Ds),          0, 0,        0, "Out");
		if (PoolKerName)
		KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,D1,T0), O_BUFF|O_ONETILE,    Wc,    Hc,  UsedWc, UsedHc, PadInp, PadInp,         Abs(Ds),   OverlapP, 0,        0, "");
	} else {
		KArgs[Ka++] = KerArg ("KerBuff",KerArgSpace(1,T0),    O_BUFF|O_NTILED, BuffS,      1,                             	       Abs(Ds),          0, 0,        0, 0);
		KArgs[Ka++] = KerArgP("In",     KerArgSpace(2,T0,D0), O_IN|O_DB|O_HWC, Width, Height, UsedWidth, UsedHeight, PadIncT, PadInc,  Abs(Ds),   OverlapC, 0, TileCons, "In");
		KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,   1,      1,                                          Abs(Ds),          0, 0,        0, "Bias");
		KArgs[Ka++] = Compressed[1]?
			      KerArgC("Filter", KerArgSpace(2,D1,D0), O_IN|O_DB|O_CONST, Fcx,    Fcy,                       		       Abs(Ds), LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),
                                                                                                                                                                 0, 0,        0, "Filter"):
			      KerArg ("Filter", KerArgSpace(2,D1,D0), O_IN|O_DB|O_CONST, Fcx,    Fcy,                                          Abs(Ds),          0, 0,        0, "Filter");
		KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D1), O_OUT|O_DB|O_HWC,   Wo,     Ho,                                          Abs(Ds),          0, 0,        0, "Out");
		if (PoolKerName)
			KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,T0,D1), O_BUFF|O_ONETILE,    Wc,    Hc,  UsedWc, UsedHc, PadInp, PadInp, Abs(Ds),   OverlapP, 0,        0, "");
	}

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 			/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);			/* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1);	/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);						/* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);						/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}

		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg(ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}

        Kernel_T *Kernel = UserKernel(Name,
		TileFirst?
		KernelIterSpace(3, IterTiledSpace(T0), IterParSpace(D1, OutFeat, OutTileCons), IterParSpace(D0|SPACE_PROP_ONE_TILE, InFeat, InFeat)):
		KernelIterSpace(3, IterParSpace(D1, OutFeat, OutTileCons), IterTiledSpace(T0), IterParSpace(D0|SPACE_PROP_ONE_TILE, InFeat, InFeat)),
                TileOrientation,
                KCArgs,
		Calls(3,
			Call(ConvKerName, LOC_D0,
				Bindings(20,
					K_Arg("In", KER_ARG_TILE),
					K_Arg("In", KER_ARG_TILE_W),
					K_Arg("In", KER_ARG_TILE_H),
					NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,					/* Conv Fx */
					NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,					/* Conv Fy */
					NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,					/* Conv Stridex */
					NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,					/* Conv Stridey */
					NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,					/* Conv x dilation */
					NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING,					/* Conv y dilation */
					K_ArgPred("In", KER_ARG_TILEFIRST, T0), 				/* First Tile */
					K_Arg("In", KER_ARG_TILE_PAD),						/* Conv Padding */
					K_Arg("Filter", KER_ARG_TILE),
					K_Arg("Bias", KER_ARG_TILE),
					K_Arg(PoolKerName?"ConvOut":"Out", KER_ARG_TILE),
					Imm(InFeat),								/* In Features */
					K_ArgPar(PoolKerName?"ConvOut":"Out", KER_ARG_PARTILE_SIZE, D1),	/* Out Features */
					K_Arg(PoolKerName?"ConvOut":"Out", KER_ARG_TILE_W),
					K_Arg(PoolKerName?"ConvOut":"Out", KER_ARG_TILE_H),
					K_Arg("KerBuff", KER_ARG_TILE),
                                        Imm(TileOrientation)
				)
			),
			(PoolKerName==0)?AT_NO_CALL:
			Call(PoolKerName, LOC_D0_EPILOG,
				(HWC==0)?
				Bindings(16,
					K_Arg("ConvOut", KER_ARG_TILE),						/* Pooling input tile */
					K_Arg("ConvOut", KER_ARG_TILE_W),					/* Pooling input tile width */
					K_Arg("ConvOut", KER_ARG_TILE_USEDW),					/* Pooling input tile width, used part of it */
					K_Arg("ConvOut", KER_ARG_TILE_H),					/* Pooling input tile height */
					K_Arg("ConvOut", KER_ARG_TILE_USEDH),					/* Pooling input tile height, used part of it */
					K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D1),				/* Number of output features in this tile */
					K_Arg("Out", KER_ARG_TILE),						/* Pooling output tile */
					K_Arg("ConvOut", KER_ARG_TILE_PAD),					/* Pooling Pad */
					NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,					/* Pooling Fx */
					NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,					/* Pooling Stridex */
					NeedDpx?Imm(Dpx):AT_IGNORE_ARG_BINDING,					/* Pooling Dx */
					NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,					/* Pooling Fy */
					NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,					/* Pooling Stridey */
					NeedDpy?Imm(Dpy):AT_IGNORE_ARG_BINDING,					/* Pooling Dy */
					Imm((PoolOper==KOP_MAXPOOL)?1:0),					/* PoolMax or PoolAverage */
					AT_IGNORE_ARG_BINDING							/* Pooling Orientation when feature parallel */
				):
				Bindings(13,
					K_Arg("ConvOut", KER_ARG_TILE),						/* Input tile */
					K_Arg("ConvOut", KER_ARG_TILE_W),					/* Input tile width */
					K_Arg("ConvOut", KER_ARG_TILE_H),					/* Input tile height */
					NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,					/* Pool Fx */
					NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,					/* Pool Fy */
					NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,					/* Pool Stridex */
					NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,					/* Pool Stridey */
					K_ArgPred("ConvOut", KER_ARG_TILEFIRST, T0), 				/* First Tile */
					K_Arg("ConvOut", KER_ARG_TILE_PAD),					/* Pool Padding */
					K_Arg("Out", KER_ARG_TILE),						/* Pooling output tile */
					K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D1),				/* In Features */
					K_Arg("Out", KER_ARG_TILE_W),						/* Output tile width */
					K_Arg("Out", KER_ARG_TILE_H)						/* Output tile height */
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_D0_EPILOG,
				CABindings
			)
		),
		KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
                AddKernelArgDimExplicit(Name, "In", FloatType, 4, Height, Width, InFeat, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Filter", FloatType, 5, OutFeat, InFeat, Fcx, Fcy, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, OutFeat, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Out", FloatType, 4, Ho, Wo, OutFeat, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
		if (Ctrl && (Ctrl->Out_L3)) SetKerArgInL3(Name, "Out");
                AT_PrepareForTest(Name,
                                  (v4s) {2, 2, 2, 2},
                                  (v4s) {0,0,0,0},
                                  InFeat, OutFeat, Width, Height,
                                  Fcx, Fcy, Scx, Scy, Dcx, Dcy, PadInc, Fpx, Fpy, Spx, Spy, Dpx, Dpy, PadInp, KernelOper,
                                  0, 0);
	}
	return Kernel;
}


Kernel_T *CNN_HWC_DWConvolutionPoolAct_fp16_Internal(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
	if (ConvOper==KOP_NONE) {
		if (PoolOper!=KOP_NONE)
			return CNN_PoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
		else if (ActOper!=KOP_NONE)
			return CNN_Act_fp16_Internal(Name, Ctrl, InFeat, Width, Height, ActOper);
		else GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, All requested operations are KOP_NONE", Name);
	}

        int IsL1Promotion = GraphControl.GraphL1Promotion;
	int ParFeat = 1, HWC = 1;
        float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	AT_PadType PadType = PAD_BALANCED_LEFT;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

	if (PoolOper==KOP_NONE) {
		Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
	}
	unsigned char Compressed[4] = {0, 0, 0, 0};
	int LBSet = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
		if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
                if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	unsigned int Bs = 2;
	KernelOper_T COper = ConvOper;
	int OverlapC, OverlapP;
	int TileCons;
	int Wo, Ho, Wc, Hc;
        int PadCw=0, PadCh=0, PadPw=0, PadPh=0;
        v4s PadInp  = (v4s){0,0,0,0}, PadInc  = (v4s){0,0,0,0}, PadIncT = (v4s){0,0,0,0};
	char *MatPermInKerName=0, *MatPermOutKerName=0, *ConvKerName=0, *DPReductionKerName=0, *PoolKerName=0, *ActKerName=0;
	int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy, NeedFpx, NeedFpy, NeedDpx, NeedDpy, NeedSpx, NeedSpy;
	int UsedWidth, UsedHeight, UsedWc, UsedHc;
	int StandAloneAct = (ActOper!=KOP_NONE);
	KernelOper_T KernelOper = CNN_CompositeKernel(ConvOper, PoolOper, ActOper);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
	int Log=1;

	if (ConvOper != KOP_CONV_DW)
		GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, ConvOper, expecting KOP_CONV", Name);
	if (!(PoolOper == KOP_NONE || PoolOper == KOP_MAXPOOL || PoolOper == KOP_AVGPOOL))
		GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, PoolOper, expecting KOP_NONE, KOP_MAXPOOL or KOP_AVGPOOL", Name);
	if (!(ActOper == KOP_NONE  || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
		GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);
        if (InFeat != OutFeat) GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, Depth wise convolution requested with InFeat:%d != OutFeat:%d", Name, InFeat, OutFeat);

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
	TileCons = (TileOrientation==TILE_HOR)?CNN_Scm(Scy, Spy):CNN_Scm(Scx, Spx);


	/* Re evaluate now that we know exactly what is used */
	PadInc[1] = Max(0, PadInc[1]-(Width-UsedWidth)); PadInc[3] = Max(0, PadInc[3]-(Height-UsedHeight));
	PadInp[1] = Max(0, PadInp[1]-(Wc-UsedWc)); PadInp[3] = Max(0, PadInp[3]-(Hc-UsedHc));
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};
	UsedWc = (Wo-1)*Spx+(Dpx*(Fpx-1)+1)-PadInp[0]-PadInp[1]; UsedHc = (Ho-1)*Spy+(Dpy*(Fpy-1)+1)-PadInp[2]-PadInp[3];
	UsedWidth  = (UsedWc-1)*Scx+(Dcx*(Fcx-1)+1) -PadInc[0]-PadInc[1]; UsedHeight = (UsedHc-1)*Scy+(Dcy*(Fcy-1)+1)-PadInc[2]-PadInc[3];
	Wc = UsedWc; Hc = UsedHc;

	int BuffS = InFeat*Fcx*Fcy;

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	int KerLayout = FAttr|(HWC?CALL_HWC_KER:0);

	/* Layer number of operations and memory bandwidth requirements */
	LayerOp += (int64_t) Wc*Hc*Fcx*Fcy*InFeat;
	if (PoolOper) LayerOp += (int64_t) InFeat*Wo*Ho*Fpx*Fpy;
	if (ActOper) LayerOp += (int64_t) InFeat*Wo*Ho;
	LayerBandwidth += (int64_t) Width*Height*Abs(Ds)*InFeat; // In
	LayerBandwidth += (int64_t) Wo*Ho*Abs(Ds)*InFeat;        // Out
	LayerBandwidth += (int64_t) Fcx*Fcy*Abs(Ds)*InFeat;      // Filter
	LayerBandwidth += (int64_t) Abs(Ds)*InFeat;              // Bias

	ConvKerName = CNN_FindMatchingKernelAttr(KOP_CONV_DW, (PoolOper==KOP_NONE)?ActOper:KOP_NONE, ParFeat, FAttr, Ds, Ds, Ds, 0, Ds, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
				     	         &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
	if (ConvKerName) {
		if (PoolOper==KOP_NONE) StandAloneAct = 0;
	} else ConvKerName = CNN_FindMatchingKernelAttr(KOP_CONV_DW, KOP_NONE, ParFeat, FAttr, Ds, Ds, Ds, 0, Ds, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
	 				                &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
	if (ConvKerName==0) GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, Can't find a matching Convolution basic kernel", Name);

	MatPermInKerName = CNN_FindMatchingKernelAttr(KOP_MATPERM_HWC2CHW, KOP_NONE, ParFeat, (HWC?CALL_HWC_KER:0), 2, 0, 0, 0, 2, 0,0,0,0,0,0, 0,0,0,0, 0, 0, 0);
	if (MatPermInKerName==0) GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching basic kernel for 3D Tensor Permutation In", Name);

        MatPermOutKerName = CNN_FindMatchingKernelAttr(KOP_MATPERM_CHW2HWC, KOP_NONE, ParFeat, 0, 2, 0, 0, 0, 2, 0,0,0,0,0,0, 0,0,0,0, 0, 0, 0);
        if (MatPermOutKerName==0) GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching basic kernel for 3D Tensor Permutation Out", Name);

	if (PoolOper!=KOP_NONE) {
		PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, ActOper, ParFeat, KerLayout, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
						     	 &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
		if (PoolKerName==0) 
			PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, KOP_NONE, ParFeat, KerLayout, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
							     	 &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
		else if (ActOper) StandAloneAct = 0;
		if (PoolKerName==0) GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, Can't find a matching Pooling %s basic kernel", Name, ActOper?"with linear rectification":"");
	}
	if (ActOper && StandAloneAct) {
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_HWC_DWConvolutionPoolAct_fp16: %s, Can't find a matching Activation basic kernel", Name);
                }
	}

	if (Log) {
		GenTilingDebug("CNN_HWC_DWConvolutionPoolAct_fp16_Internal\n");
		GenTilingDebug("InFeat: %d, OutFeat: %d%s - TileOrientation: %s\n", InFeat, OutFeat, HWC?", HWC":", CHW", TileOrientation==TILE_HOR?"TILE_HOR":"TILE_VER");
        	GenTilingDebug("Conv => W:  %d, Pad:[%d,%d] PadT:[%d,%d] => Wc: %d, Filter:[%d,%d]\n", Width,  PadInc[0], PadInc[1], PadIncT[0], PadIncT[1], Wc, Fcx, Fcy);
        	GenTilingDebug("     => H:  %d, Pad:[%d,%d] PadT:[%d,%d] => Hc: %d\n", Height, PadInc[2], PadInc[3], PadIncT[2], PadIncT[3], Hc);
        	GenTilingDebug("Pool => Wc: %d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d]\n", Wc, PadInp[0], PadInp[1], Wo, Fpx, Fpy);
        	GenTilingDebug("     => Hc: %d, Pad:[%d,%d] => Ho: %d\n", Hc, PadInp[2], PadInp[3], Ho);
        	GenTilingDebug("OverlapC: %d\n", OverlapC);
        	GenTilingDebug("OverlapP: %d\n", OverlapP);
        	GenTilingDebug("TileCons: %d\n", TileCons);
		GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
		GenTilingDebug("UsedC   : [%d x %d]\n", UsedWc, UsedHc);
		if (MatPermInKerName) GenTilingDebug("%20s: %s\n", "MatPermInKerName", MatPermInKerName);
                if (MatPermOutKerName) GenTilingDebug("%20s: %s\n", "MatPermOutKerName", MatPermOutKerName);
		if (ConvKerName) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName);
		if (PoolKerName) GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
		if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
		
	}
	UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	CKernel_Arg_T **KCArgs = AllocateCArgs(4+((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Filter");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Bias");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out");

	Object_T **KArgs = AllocateKerArgs(6+((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
	KArgs[Ka++] = KerArgP("In",     KerArgSpace(2,T0,D0), O_IN|O_DB|O_HWC, Width, Height, UsedWidth, UsedHeight, PadIncT, PadInc, Abs(Ds),   OverlapC, 0, TileCons, "In");
	KArgs[Ka++] = KerArgP("PermOut",KerArgSpace(2,D0,T0), O_BUFF|O_ONETILE,Width, Height, UsedWidth, UsedHeight, PadIncT, PadInc, Abs(Ds),   OverlapC, 0,        0, "");
	KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D0),    O_IN|O_DB|O_CONST,   1,      1,                                         Abs(Ds),          0, 0,        0, "Bias");
	KArgs[Ka++] = Compressed[1]?
		KerArgC("Filter", KerArgSpace(1,D0),    O_IN|O_DB|O_CONST,       Fcx,   Fcy,   Abs(Ds), LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80), 0, 0,    0, "Filter"):
		KerArg ("Filter", KerArgSpace(1,D0),    O_IN|O_DB|O_CONST,       Fcx,   Fcy,   Abs(Ds),                                                 0, 0,        0, "Filter");
	KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D0), O_OUT|O_DB|O_HWC,   Wo,    Ho,                                          Abs(Ds),          0, 0,        0, "Out");
	KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,T0,D0), O_BUFF|O_ONETILE,   Wc,    Hc,  UsedWc, UsedHc, PadInp, PadInp,         Abs(Ds),   OverlapP, 0,        0, "");

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg(IsL1Promotion?"ConvOut":"In", KER_ARG_TILE); 			/* Input tile */
		CABindings[CAbind++] = K_Arg(IsL1Promotion?"ConvOut":"In", KER_ARG_TILE);			/* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0);	/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);						/* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);						/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}

        Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(2, IterTiledSpace(T0), IterParSpace(D0, InFeat, 8)),
                TileOrientation,
                KCArgs,
		Calls(5,
			Call(MatPermInKerName, LOC_D0,
				Bindings(7,
					K_Arg("In", KER_ARG_TILE),						/* Input tile */
					K_Arg("PermOut", KER_ARG_TILE),						/* Output tile */
					K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0),				/* Out Features */
					K_Arg("In", KER_ARG_TILE_W),						/* Input tile width */
					K_Arg("In", KER_ARG_TILE_H),						/* Input tile height */
					AT_IGNORE_ARG_BINDING,							/* StrideX */
					AT_IGNORE_ARG_BINDING							/* StrideY */
				)
			),
                        Call(ConvKerName, LOC_D0,
                                Bindings(19, 
					K_Arg("PermOut", KER_ARG_TILE),						/* Conv input tile */
					K_Arg("In", KER_ARG_TILE_W),						/* Conv input tile width */
					K_Arg("In", KER_ARG_TILE_USEDW),					/* Conv input tile width, used part of it */
					K_Arg("In", KER_ARG_TILE_H),						/* Conv input tile height */
					K_Arg("In", KER_ARG_TILE_USEDH),					/* Conv input tile height, used part of it */
					K_ArgPar("Filter", KER_ARG_PARTILE_SIZE, D0),				/* Number of input features in this tile */
					K_ArgPar((PoolKerName||IsL1Promotion)?"ConvOut":"In", KER_ARG_PARTILE_SIZE, D0),	/* Number of output features in this tile */
					K_ArgPar("Filter", KER_ARG_LOADEDPARTILE_SIZE, D0),			/* Total number of input features currently in L1 memory, argument promotion */
					K_Arg("Filter", KER_ARG_TILE),						/* Conv filter */
					K_Arg("Bias", KER_ARG_TILE),						/* Conv Bias when depth wise conv*/
					K_Arg((PoolKerName||IsL1Promotion)?"ConvOut":"In", KER_ARG_TILE),			/* Conv output */
					K_Arg("In", KER_ARG_TILE_PAD),						/* Conv Padding */
					AT_IGNORE_ARG_BINDING,							/* Orientation when feature parallel */
					NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,					/* Conv Fx */
					NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,					/* Conv Stridex */
					NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,					/* Conv Dx */
					NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,					/* Conv Fy */
					NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,					/* Conv Stridey */
					NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING					/* Conv Dy */
					)
			),
			(PoolKerName==0)?AT_NO_CALL:
			Call(PoolKerName, LOC_D0,
				Bindings(13,
					K_Arg("ConvOut", KER_ARG_TILE),						/* Input tile */
					K_Arg("ConvOut", KER_ARG_TILE_W),					/* Input tile width */
					K_Arg("ConvOut", KER_ARG_TILE_H),					/* Input tile height */
					NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,					/* Pool Fx */
					NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,					/* Pool Fy */
					NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,					/* Pool Stridex */
					NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,					/* Pool Stridey */
					K_ArgPred("ConvOut", KER_ARG_TILEFIRST, T0), 				/* First Tile */
					K_Arg("ConvOut", KER_ARG_TILE_PAD),					/* Pool Padding */
					K_Arg("In", KER_ARG_TILE),						/* Pooling output tile */
					K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, D0),				/* In Features */
                                        K_Arg("Out", KER_ARG_TILE_W),                                           /* Output tile width */
                                        K_Arg("Out", KER_ARG_TILE_H)                                            /* Output tile height */
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_D0,
				CABindings
			),
                        Call(MatPermOutKerName, LOC_D0,
                                Bindings(7,
                                        K_Arg(IsL1Promotion?"ConvOut":"In", KER_ARG_TILE),                                         /* Input tile */
                                        K_Arg("Out", KER_ARG_TILE),                                             /* Output tile */
                                        K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0),                               /* Out Features */
                                        K_Arg("Out", KER_ARG_TILE_W),                                            /* Input tile width */
                                        K_Arg("Out", KER_ARG_TILE_H),                                            /* Input tile height */
                                        AT_IGNORE_ARG_BINDING,                                                  /* StrideX */
                                        AT_IGNORE_ARG_BINDING                                                   /* StrideY */
                                )
                        )
		),
		KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
                AddKernelArgDimExplicit(Name, "In", FloatType, 4, Height, Width, InFeat, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Filter", FloatType, 4, InFeat, Fcx, Fcy, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, InFeat, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Out", FloatType, 4, Ho, Wo, InFeat, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}

		if (Ctrl && (Ctrl->Out_L3)) SetKerArgInL3(Name, "Out");
                AT_PrepareForTest(Name,
                                  (v4s) {2, 2, 2, 2},
                                  (v4s) {0,0,0,0},
                                  InFeat, OutFeat, Width, Height,
                                  Fcx, Fcy, Scx, Scy, Dcx, Dcy, PadInc, Fpx, Fpy, Spx, Spy, Dpx, Dpy, PadInp, KernelOper,
                                  0, 0);
	}
	return Kernel;
}

/*********************************************************************************************************************************************************************
 	Generator for Convolutions, followed by an optional pooling (Max or Average), followed by an optional linear rectification (ReLU).

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features, Use double precision convolution, Use HWCE), Def=(TILE_HOR, 1, 0, 0)

		InFeat:		Number of input feature's maps
		OutFeat:	Number of output feature's maps
		Width:		Number of columns of a given feature map
		Height:		Number of lines of a given feature map

		ConvOper:	Type of convolution, Regular convolution: KOP_CONV, Regular convolution with double precision output: KOP_CONV_DP, Depth wise convolution: KOP_CONV_DW
		Fcx:		Convolution filter x dimension
		Fcy:		Convolution filter y dimension
		Dcx:		Convolution filter dilation factor, x dimension
		Dcy:		Convolution filter dilation factor, y dimension
		Scx:		Convolution filter stride x dimension
		Scy:		Convolution filter stride y dimension
		ConvPad:	0: No padding, 1: Zero padding

		PoolOper:	Type of Pooling, Max Pooling: KOP_MAXPOOL, Average Pooling: KOP_AVGPOOL
		Fpx:		Pooling filter x dimension
		Fpy:		Pooling filter y dimension
		Dpx:		Pooling filter dilation factor, x dimension
		Dpy:		Pooling filter dilation factor, y dimension
		Spx:		Pooling filter stride x dimension
		Spy:		Pooling filter stride y dimension
		PoolPad:	0: No padding, 1: Zero padding

		ActOper:        Optional activation function: KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU

		Signature:	Name(In, Filter, Bias, Out)

	CNN_ConvolutionPoolAct_fp16
	
*********************************************************************************************************************************************************************/

Kernel_T *CNN_ConvolutionPoolAct_fp16_Internal(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
        int Log=1;
        int ParFeat = 1, HWC = 0;
        float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        AT_PadType PadType = PAD_BALANCED_LEFT;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
	int LBSet = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
                if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
                if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
                if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
		if (Ctrl->HWC != -1) HWC = Ctrl->HWC;
                if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
        }
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
        if (ConvOper == KOP_CONV && Width  == 1 && Fcy > 1 && Fcx == 1) {
                // It's a 1D so swap x and y dimensions
                int Temp;
                Temp = Fcx; Fcx = Fcy; Fcy = Temp;
                Temp = Scx; Scx = Scy; Scy = Temp;
                Temp = Dcx; Dcx = Dcy; Dcy = Temp;
                Temp = Fpx; Fpx = Fpy; Fpy = Temp;
                Temp = Spx; Spx = Spy; Spy = Temp;
                Temp = Dpx; Dpx = Dpy; Dpy = Temp;
                Temp = Width; Width = Height; Height = Temp;
        }

        if (ConvOper==KOP_NONE) {
                if (PoolOper!=KOP_NONE)
                        return CNN_PoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
                else if (ActOper!=KOP_NONE)
                        return CNN_Act_fp16_Internal(Name, Ctrl, InFeat, Width, Height, ActOper);
                else GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, All requested operations are KOP_NONE", Name);
        } else if (HWC) {
                if (ConvOper == KOP_CONV_DW)
                        return CNN_HWC_DWConvolutionPoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height,
                                                                 ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad,
                                                                 PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
                else
                        return CNN_MM_ConvolutionPoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height,
                                                              ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad,
                                                              PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        } else if (ConvOper==KOP_CONV && ((Fcx > 1 && Fcy == 1))) {
                //AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
                Kernel_T *Ok = CNN_MM_ConvolutionPoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height,
                                                        ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad,
                                                        PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
                //AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
                if (Ok!=0) return Ok;
                if (Log) GenTilingDebug("Mapping this convolution to im2col scheme failed, reverting to standard implementation\n");
        }
        if (PoolOper==KOP_NONE) {
                Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
        }
	int F = O_FLOAT;
        int OverlapC, OverlapP;
        int TileCons;
        int Wo, Ho, Wc, Hc;
        int PadCw=0, PadCh=0, PadPw=0, PadPh=0;
        v4s PadInp  = (v4s){0,0,0,0}, PadInc  = (v4s){0,0,0,0}, PadIncT = (v4s){0,0,0,0};
        char *ConvKerName=0, *PoolKerName=0, *ActKerName=0, *SetBiasKerName=0;
        int DWConv=(ConvOper==KOP_CONV_DW);
        int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy, NeedFpx, NeedFpy, NeedDpx, NeedDpy, NeedSpx, NeedSpy;
        KernelIteratorT Os=(DWConv?D0:D1);
        int UsedWidth, UsedHeight, UsedWc, UsedHc;
        int InTileCons = 4;
        int StandAloneAct = (ActOper!=KOP_NONE);
	KernelOper_T KernelOper = CNN_CompositeKernel(ConvOper, PoolOper, ActOper);
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
        if (!(ConvOper == KOP_NONE || ConvOper == KOP_CONV || ConvOper == KOP_CONV_DW))
                GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, ConvOper, expecting KOP_NONE, KOP_CONV or KOP_CONV_DW", Name);
        if (!(PoolOper == KOP_NONE || PoolOper == KOP_MAXPOOL || PoolOper == KOP_AVGPOOL))
                GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, PoolOper, expecting KOP_NONE, KOP_MAXPOOL or KOP_AVGPOOL", Name);
        if (!(ActOper == KOP_NONE  || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
                GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

        if (DWConv && (InFeat != OutFeat)) GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, Depth wise convolution requested with InFeat:%d != OutFeat:%d", Name, InFeat, OutFeat);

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
        TileCons = (TileOrientation==TILE_HOR)?CNN_Scm(Scy, Spy):CNN_Scm(Scx, Spx);

        /* Re evaluate now that we know exactly what is used */
        PadInc[1] = Max(0, PadInc[1]-(Width-UsedWidth)); PadInc[3] = Max(0, PadInc[3]-(Height-UsedHeight));
        PadInp[1] = Max(0, PadInp[1]-(Wc-UsedWc)); PadInp[3] = Max(0, PadInp[3]-(Hc-UsedHc));
        PadIncT = (v4s) {PadInp[0]*Scx+PadInc[0], PadInp[1]*Scx+PadInc[1], PadInp[2]*Scy+PadInc[2], PadInp[3]*Scy+PadInc[3]};
        UsedWc = (Wo-1)*Spx+(Dpx*(Fpx-1)+1)-PadInp[0]-PadInp[1]; UsedHc = (Ho-1)*Spy+(Dpy*(Fpy-1)+1)-PadInp[2]-PadInp[3];
        UsedWidth  = (UsedWc-1)*Scx+(Dcx*(Fcx-1)+1) -PadInc[0]-PadInc[1]; UsedHeight = (UsedHc-1)*Scy+(Dcy*(Fcy-1)+1)-PadInc[2]-PadInc[3];
        Wc = UsedWc; Hc = UsedHc;

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);

        /* Layer number of operations and memory bandwidth requirements */
        LayerOp += Wc*Hc*Fcx*Fcy*OutFeat;
        if (!DWConv) LayerOp *= InFeat;
        if (PoolOper) LayerOp += OutFeat*Wo*Ho*Fpx*Fpy;
        if (ActOper) LayerOp += OutFeat*Wo*Ho;
        LayerBandwidth += Width*Height*Abs(Ds)*InFeat;
        LayerBandwidth += Wo*Ho*Abs(Ds)*OutFeat;
        LayerBandwidth += Fcx*Fcy*Abs(Ds)*InFeat*(DWConv?1:OutFeat);
        LayerBandwidth += Abs(Ds)*OutFeat;

        /* Basic Kernel Matching */
        if (!DWConv) {
                SetBiasKerName = CNN_FindMatchingKernelAttr(KOP_SETBIAS, KOP_NONE, ParFeat, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                if (SetBiasKerName==0) GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching Set Bias basic kernel", Name);
        }

        ConvKerName = CNN_FindMatchingKernelAttr(ConvOper, KOP_NONE, ParFeat, FAttr, Ds, Ds, DWConv?Ds:0, 0, Ds, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
                                             &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
        if (ConvKerName==0) GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching Convolution basic kernel", Name);

        if (PoolOper!=KOP_NONE) {
                PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, ActOper, ParFeat, FAttr, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
                                                     &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
                if (PoolKerName==0)
                        PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, KOP_NONE, ParFeat, FAttr, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
                                                             &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
                else if (ActOper) StandAloneAct = 0;
                if (PoolKerName==0) GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching Pooling %s basic kernel", Name, ActOper?"with linear rectification":"");
        }
        if (ActOper && StandAloneAct) {
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_ConvolutionPoolAct_fp16: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, ParFeat, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_ConvolutionPoolAct_fp16 Kernel: %s, Can't find a matching Activation basic kernel", Name);
                }
        }
        if (Log) {
		GenTilingDebug("CNN_ConvolutionPoolAct_fp16_Internal\n");
		GenTilingDebug("InFeat: %d, OutFeat: %d%s - TileOrientation: %s\n", InFeat, OutFeat, HWC?", HWC":", CHW", TileOrientation==TILE_HOR?"TILE_HOR":"TILE_VER");
                GenTilingDebug("Conv => W:  %d, Pad:[%d,%d] PadT:[%d,%d] => Wc: %d, Filter:[%d,%d]\n", Width,  PadInc[0], PadInc[1], PadIncT[0], PadIncT[1], Wc, Fcx, Fcy);
                GenTilingDebug("     => H:  %d, Pad:[%d,%d] PadT:[%d,%d] => Hc: %d\n", Height, PadInc[2], PadInc[3], PadIncT[2], PadIncT[3], Hc);
                GenTilingDebug("Pool => Wc: %d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d]\n", Wc, PadInp[0], PadInp[1], Wo, Fpx, Fpy);
                GenTilingDebug("     => Hc: %d, Pad:[%d,%d] => Ho: %d\n", Hc, PadInp[2], PadInp[3], Ho);
                GenTilingDebug("OverlapC: %d\n", OverlapC);
                GenTilingDebug("OverlapP: %d\n", OverlapP);
                GenTilingDebug("TileCons: %d\n", TileCons);
                GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
                GenTilingDebug("UsedC   : [%d x %d]\n", UsedWc, UsedHc);
                if (SetBiasKerName) GenTilingDebug("%20s: %s\n", "SetBiasKerName", SetBiasKerName);
                if (ConvKerName) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName);
                if (PoolKerName) GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
                if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
                GenTilingDebug("Nb Oper : %lld\n", LayerOp);

        }
        if (Ctrl && (Ctrl->EnableIm2Col==1) && (ConvOper==KOP_CONV) && (PoolOper==KOP_NONE) && (Fcx==1) && (Fcy==1) && (Dcx==1) && (Dcy==1)) {
                AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
		CNN_GenControl_T InternalCtrl = *Ctrl;
		if (Compressed[1]) {
			unsigned char NewCompressed[4] = {Compressed[1], Compressed[0], Compressed[2], Compressed[3]};
			InternalCtrl.CompressedInputBits = (int) (Compressed[1] | (Compressed[0]<<8) | (Compressed[2]<<16) | (Compressed[3]<<24));
		}
                if ((InFeat+OutFeat)<100) {
                        if (Log) GenTilingDebug("Mapping this convolution to matrix multiplication with small first operand\n");
                        Kernel_T *Ok = CNN_MatMulSmallM1Act_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width*Height, InFeat, Width, Height, Scx, Scy, KOP_MATMUL_SM1, ActOper);
                        if (!Ok&&Log) GenTilingDebug("Mapping this convolution to matrix multiplication with small first operand FAILED, trying with standard mult implementation\n");
                        if (Ok) return Ok;
                }
                if (Log) GenTilingDebug("Mapping this convolution to matrix multiplication\n");
                Kernel_T *Ok = CNN_MatMulAct_fp16_Internal(Name, &InternalCtrl, 1, InFeat, OutFeat, Width*Height, InFeat, Width, Height, Scx, Scy, KOP_MATMUL, ActOper, 1);
                AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
                if (Ok) return Ok;
                if (Log) GenTilingDebug("Mapping this convolution to matrix multiplication FAILED, reverting to standard implementation\n");
        }

	/* User kernel C arguments */
	CKernel_Arg_T **KCArgs = AllocateCArgs(4+((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;

	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),     "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Filter");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),   "Bias");
       	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),    "Out");

	/* User kernel kernel arguments */
	Object_T **KArgs = AllocateKerArgs(4+(PoolOper!=0)+((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;

	KArgs[Ka++] = KerArgP("In",     KerArgSpace(2,D0,T0), F|O_IN|O_DB,         Width, Height, UsedWidth, UsedHeight, PadIncT, PadInc, Abs(Ds), 	   OverlapC, 0, TileCons, "In");
	KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,Os),    F|O_IN|O_DB|O_CONST, 1,     1,                       		 	  Abs(Ds),         0,        0,        0, "Bias");

	if (DWConv)
	{
	if (Compressed[1])
	KArgs[Ka++] = KerArgC ("Filter", KerArgSpace(1,Os),    F|O_IN|O_DB|O_CONST, 1,     1,                       			Fcx*Fcy*Abs(Ds),
				LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),
																		   0,        0,        0, "Filter");
	else
	KArgs[Ka++] = KerArg ("Filter", KerArgSpace(1,Os),    F|O_IN|O_DB|O_CONST, 1,     1,                       			Fcx*Fcy*Abs(Ds), 0,        0,        0, "Filter");
	}
	else
	{
	if (Compressed[1])
	KArgs[Ka++] = KerArgC ("Filter", KerArgSpace(2,Os,D0), F|O_IN|O_DB|O_CONST, 1,     1,                       			Fcx*Fcy*Abs(Ds),
				LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),
																		   0,        0,        0, "Filter");
	else
	KArgs[Ka++] = KerArg ("Filter", KerArgSpace(2,Os,D0), F|O_IN|O_DB|O_CONST, 1,     1,                       			Fcx*Fcy*Abs(Ds), 0,        0,        0, "Filter");
	}

       	KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,Os,T0), F|O_OUT|O_DB,        Wo,    Ho,                      			Abs(Ds),         0,        0,        0, "Out");

	if (PoolOper) {
		if (ParFeat) {
	KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(2,Os,T0), F|O_BUFF|O_ONETILE,  Wc,    Hc,     UsedWc, UsedHc, PadInp, PadInp, 	Abs(Ds),         OverlapP, 0,        0,  "");
		} else {
	KArgs[Ka++] = KerArgP("ConvOut",KerArgSpace(1,T0),    F|O_BUFF|O_ONETILE,  Wc,    Hc,     UsedWc, UsedHc, PadInp, PadInp, 	Abs(Ds),         OverlapP, 0,        0,  "");
		}
	}

        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 			/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);			/* Output tile */
		CABindings[CAbind++] = ParFeat?K_ArgPar("Out", KER_ARG_PARTILE_SIZE, Os):Imm(1);	/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);						/* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);						/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}

        Kernel_T *Kernel = UserKernel(Name,
		ParFeat?
		(DWConv?
		KernelIterSpace(2, IterParSpace(D0, InFeat, 8), IterTiledSpace(T0)):
		KernelIterSpace(3, IterParSpace(D1, OutFeat, 8), IterTiledSpace(T0), IterParSpace(D0, InFeat, InTileCons))):
		(DWConv?
		KernelIterSpace(2, IterFixedSpace(D0, InFeat), IterTiledSpace(T0)):
		KernelIterSpace(3, IterFixedSpace(D1, OutFeat), IterTiledSpace(T0), IterFixedSpace(D0, InFeat))),
                TileOrientation,
		KCArgs,
                Calls(4,
			(SetBiasKerName==0)?AT_NO_CALL:
                        Call(SetBiasKerName, LOC_D0_PROLOG,
                                Bindings(5,
					K_Arg((PoolOper)?"ConvOut":"Out", KER_ARG_TILE),				/* SetBias output tile */
					K_Arg((PoolOper)?"ConvOut":"Out", KER_ARG_TILE_W),				/* SetBias output tile width */
                                        K_Arg((PoolOper)?"ConvOut":"Out", KER_ARG_TILE_H),				/* SetBias output tile height */
					ParFeat?K_ArgPar((PoolOper)?"ConvOut":"Out", KER_ARG_PARTILE_SIZE, Os):Imm(1),	/* Number of output features in this tile */
					K_Arg("Bias", KER_ARG_TILE)							/* SetBias Bias tile */
					)),
                        Call(ConvKerName, DWConv?LOC_LOOP:LOC_D0,
                                Bindings(19, 
					K_Arg("In", KER_ARG_TILE),							/* Conv input tile */
					K_Arg("In", KER_ARG_TILE_W),							/* Conv input tile width */
					K_Arg("In", KER_ARG_TILE_USEDW),						/* Conv input tile width, used part of it */
					K_Arg("In", KER_ARG_TILE_H),							/* Conv input tile height */
					K_Arg("In", KER_ARG_TILE_USEDH),						/* Conv input tile height, used part of it */
					K_ArgPar("Filter", KER_ARG_PARTILE_SIZE, D0),					/* Number of input features in this tile */
					ParFeat?K_ArgPar((PoolOper)?"ConvOut":"Out", KER_ARG_PARTILE_SIZE, Os):Imm(1),  /* Number of output features in this tile */
					K_ArgPar("Filter", KER_ARG_LOADEDPARTILE_SIZE, D0),                     	/* Total number of input features currently in L1 memory, argument promotion */
					K_Arg("Filter", KER_ARG_TILE),							/* Conv filter */
					DWConv?K_Arg("Bias", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,			/* Conv Bias when Conv depth wise */
					K_Arg((PoolOper)?"ConvOut":"Out", KER_ARG_TILE),				/* Conv output */
					K_Arg("In", KER_ARG_TILE_PAD),							/* Conv Padding */
					ParFeat?AT_IGNORE_ARG_BINDING:Imm((TileOrientation==TILE_HOR)?1:0),     	/* Orientation when feature parallel */
					NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,						/* Conv Fx */
					NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,						/* Conv Stridex */
					NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,						/* Conv Dx */
					NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,						/* Conv Fy */
					NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,						/* Conv Stridey */
					NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING						/* Conv Dy */
					)
			),
			(PoolKerName==0)?AT_NO_CALL:
			Call(PoolKerName, DWConv?LOC_LOOP:LOC_D0_EPILOG,
				Bindings(16,
					K_Arg("ConvOut", KER_ARG_TILE),							/* Pooling input tile */
					K_Arg("ConvOut", KER_ARG_TILE_W),						/* Pooling input tile width */
					K_Arg("ConvOut", KER_ARG_TILE_USEDW),						/* Pooling input tile width, used part of it */
					K_Arg("ConvOut", KER_ARG_TILE_H),						/* Pooling input tile height */
					K_Arg("ConvOut", KER_ARG_TILE_USEDH),						/* Pooling input tile height, used part of it */
					ParFeat?K_ArgPar("ConvOut", KER_ARG_PARTILE_SIZE, Os):Imm(1),			/* Number of output features in this tile */
					K_Arg("Out", KER_ARG_TILE),							/* Pooling output tile */
					K_Arg("ConvOut", KER_ARG_TILE_PAD),						/* Pooling Pad */
					NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,						/* Pooling Fx */
					NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,						/* Pooling Stridex */
					NeedDpx?Imm(Dpx):AT_IGNORE_ARG_BINDING,						/* Pooling Dx */
					NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,						/* Pooling Fy */
					NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,						/* Pooling Stridey */
					NeedDpy?Imm(Dpy):AT_IGNORE_ARG_BINDING,						/* Pooling Dy */
					Imm(CNN_EncodePoolOperation(PoolOper, ActOper)),				/* MaxPool or AvgPool, with optional ReLU */
					Imm((TileOrientation==TILE_HOR)?1:0)						/* Pooling Orientation */
				)
			),
                        (ActKerName==0)?AT_NO_CALL:
                        Call(ActKerName, DWConv?LOC_LOOP:LOC_D0_EPILOG,
                                CABindings
                        )
                     ),
		KArgs
        );
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", FloatType, 4, InFeat, Height, Width, Abs(Ds));
		if (DWConv)
                AddKernelArgDimExplicit(Name, "Filter", FloatType, 4, InFeat, Fcx, Fcy, Abs(Ds));
                else
                AddKernelArgDimExplicit(Name, "Filter", FloatType, 5, OutFeat, InFeat, Fcx, Fcy, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, OutFeat, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 4, OutFeat, Ho, Wo, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
		AT_PrepareForTest(Name,
				  (v4s) {2, 2, 2, 2},
				  (v4s) {0,0,0,0},
				  InFeat, OutFeat, Width, Height,
				  Fcx, Fcy, Scx, Scy, Dcx, Dcy, PadInc, Fpx, Fpy, Spx, Spy, Dpx, Dpy, PadInp, KernelOper,
				  0, 0);
	}
	return Kernel;
}

/*********************************************************************************************************************************************************************
 	Generator for Grouped Convolutions, followed by an optional pooling (Max or Average), followed by an optional linear rectification (ReLU).

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features, Use double precision convolution, Use HWCE), Def=(TILE_HOR, 1, 0, 0)

		GroupIn:	Size of the group for input features
		GroupOut:	Size of the group for output features

		InFeat:		Number of input feature's maps
		OutFeat:	Number of output feature's maps
		Width:		Number of columns of a given feature map
		Height:		Number of lines of a given feature map

		ConvOper:	Type of convolution, Regular convolution: KOP_CONV, Regular convolution with double precision output: KOP_CONV_DP, Depth wise convolution: KOP_CONV_DW
		Fcx:		Convolution filter x dimension
		Fcy:		Convolution filter y dimension
		Dcx:		Convolution filter dilation factor, x dimension
		Dcy:		Convolution filter dilation factor, y dimension
		Scx:		Convolution filter stride x dimension
		Scy:		Convolution filter stride y dimension
		ConvPad:	0: No padding, 1: Zero padding

		PoolOper:	Type of Pooling, Max Pooling: KOP_MAXPOOL, Average Pooling: KOP_AVGPOOL
		Fpx:		Pooling filter x dimension
		Fpy:		Pooling filter y dimension
		Dpx:		Pooling filter dilation factor, x dimension
		Dpy:		Pooling filter dilation factor, y dimension
		Spx:		Pooling filter stride x dimension
		Spy:		Pooling filter stride y dimension
		PoolPad:	0: No padding, 1: Zero padding

		ActOper:	Optional activation function: KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU

		Signature:	Name(In, Filter, Bias, Out)

	CNN_GroupedConvolutionPoolAct_fp16
	
*********************************************************************************************************************************************************************/

int CNN_GroupedConvolutionPoolAct_fp16(
			char         *Name,

			CNN_GenControl_T *Ctrl,

			int GroupIn,
			int GroupOut,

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
	char *BodyName = AppendNames(Name, "Body");
	KernelGroup_T *UKGroup;
	int g, Wc, Hc, Wo, Ho;
	int NGroups = InFeat/GroupIn;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		ExtraArgs = Ctrl->ExtraActivationArgs;
	}

        if (!(ConvOper == KOP_CONV))
                GenTilingError("CNN_GroupedConvolutionPoolAct_fp16: Kernel: %s, ConvOper, expecting KOP_NONE, KOP_CONV or KOP_CONV_DW", Name);
        if (!(PoolOper == KOP_NONE || PoolOper == KOP_MAXPOOL || PoolOper == KOP_AVGPOOL))
                GenTilingError("CNN_GroupedConvolutionPoolAct_fp16: Kernel: %s, PoolOper, expecting KOP_NONE, KOP_MAXPOOL or KOP_AVGPOOL", Name);
        if (!(ActOper == KOP_NONE  || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
                GenTilingError("CNN_GroupedConvolutionPoolAct_fp16: Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

	CNN_LayerOutputDim(Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad,
		   		  PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad,
				  &Wc, &Hc, &Wo, &Ho, 0, 0, 0, 0);

	if ((InFeat%GroupIn)||(OutFeat%GroupOut)||((InFeat/GroupIn)!=(OutFeat/GroupOut)))
		GenTilingError("CNN_GroupedConvolutionPoolAct_fp16: %s cannot divide In(%d)/Out(%d) feature spaces with these group parameters: GroupIn %d, GroupOut: %d",
				Name, InFeat, OutFeat, GroupIn, GroupOut);

	OpenKernelGroup(Name);
	CNN_ConvolutionPoolAct_fp16(BodyName,
			Ctrl,
                        GroupIn, GroupOut, Width, Height,
			ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad,
			PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad,
			ActOper
			);
	CloseKernelGroup();

        int Ds = GetDataSize(FloatType);
	CKernel_Arg_T **KCArgs = AllocateCArgs(4 + ((ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),     "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Filter");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),   "Bias");
       	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),    "Out");

	Object_T **KArgs = AllocateKerArgs(4 + ((ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
	KArgs[Ka++] = KerGroupArg("In",	    O_IN,  GroupIn*Width*Height,     2,     "In");
	KArgs[Ka++] = KerGroupArg("Filter", O_IN,  GroupIn*GroupOut*Fcx*Fcy, 2, "Filter");
	KArgs[Ka++] = KerGroupArg("Bias",   O_IN,  GroupOut,                 2,   "Bias");
	KArgs[Ka++] = KerGroupArg("Out",    O_OUT, GroupOut*Wo*Ho,           2,    "Out");

	KerDynamicSymbols(8, US_Int("GroupIn", GroupIn), US_Int("GroupOut", GroupOut), US_Int("Width", Width), US_Int("Height", Height),
                             US_Int("Wo", Wo), US_Int("Ho", Ho),
                             US_Int("Fcx", Fcx), US_Int("Fcy", Fcy));

	ArgBindingDescr_T ** KGBindings = 0;
	int KGbind = 0;
	KGBindings = AllocateBindings(4 + ((ExtraArgs)?ExtraArgs->NumArgs:0));
	KGBindings[KGbind++] = BindKGExpr("KArg(In, Name) + GroupIn*Width*Height * KArg(In, TileIndex)");
	KGBindings[KGbind++] = BindKGExpr("KArg(Filter, Name) + GroupIn*GroupOut*Fcx*Fcy * KArg(Filter, TileIndex)");
	KGBindings[KGbind++] = BindKGExpr("KArg(Bias, Name) + GroupOut * KArg(Bias, TileIndex)");
	KGBindings[KGbind++] = BindKGExpr("KArg(Out, Name) + GroupOut*Wo*Ho * KArg(Out, TileIndex)");

	if (ExtraArgs) {
		for (int i=0; i<ExtraArgs->NumArgs; i++) {
			char * ArgName = ExtraArgs->Args[i].ArgName;
			int ArgLen = ExtraArgs->Args[i].ArgLen;
			int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
			int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
			KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
	        	KArgs[Ka++] = KerGroupArg(ArgName, O_IN|O_NTILED, ArgLen, ArgSize, ArgName);
			KGBindings[KGbind++] = KG_ArgOper(ArgName, '+', 0);
		}
	}

        UKGroup = UserKernelGroupK(Name,
		NGroups,
		KCArgs,
		0,
		Calls(1,
		      UserKernelCall(BodyName, LOC_GROUP, KGBindings)
		),
                KArgs
	);
	return (UKGroup!=0);
}

/*********************************************************************************************************************************************************************
 	Generator for Pooling (Max or Average) followed by an optional activation

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)

		InFeat:		Number of input feature's maps
		OutFeat:	Number of output feature's maps (InFeat has to be equal to OutFeat for these generators
		Width:		Number of columns of a given feature map
		Height:		Number of lines of a given feature map

		PoolOper:	KOP_MAXPOOL or KOP_AVGPOOL or KOP_NONE
		Fpx:		Size of the pooling filter, x dimension
		Fpy:		Size of the pooling filter, y dimension
		Dpx:		Dilation factor, x dimension
		Dpy:		Dilation factor, y dimension
		Spx:		Pooling stride, x dimension
		Spy:		Pooling stride, y dimension

		ActOper:	Optional activation function: if (PoolOper!=KOP_NONE) KOP_RELU or KOP_NONE
				else Optional activation function: KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU

		Signature:	Name(In, Out)

	CNN_PoolAct_fp16
		
*********************************************************************************************************************************************************************/

Kernel_T *CNN_PoolAct_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

        int InFeat,
        int OutFeat,
        int Width,
        int Height,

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
        if (PoolOper==KOP_NONE && ActOper!=KOP_NONE) return CNN_Act_fp16_Internal(Name, Ctrl, InFeat, Width, Height, ActOper);

        Tile_Orientation_T TileOrientation = TILE_HOR;
        int ParFeat = 1, HWC = 0;
        float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
        AT_PadType PadType = PAD_BALANCED_LEFT;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;
	int LBSet = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
                if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
                if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
                if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
		if (Ctrl->HWC) HWC = 1;
                if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
        }
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	int F = O_FLOAT;
        int TileCons, NeedFpx=0, NeedFpy=0, NeedDpx=0, NeedDpy=0, NeedSpx=0, NeedSpy=0, OverlapP;
        int Wo, Ho;
        int UsedWidth, UsedHeight;
        int PadPw=0, PadPh=0;
        v4s PadInp = (v4s){0,0,0,0};
        char *PoolKerName=0, *ActKerName=0;
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
        int StandAloneAct = (ActOper!=KOP_NONE);
	KernelOper_T KernelOper = CNN_CompositeKernel(PoolOper, ActOper, KOP_NONE);
        int Log=1;

        if (!(PoolOper == KOP_MAXPOOL || PoolOper == KOP_AVGPOOL))
                GenTilingError("CNN_Pool_fp16 Kernel: %s, PoolOper, expecting KOP_MAXPOOL or KOP_AVGPOOL", Name);
        if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
                GenTilingError("CNN_Pool_fp16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

        /* Set Kernel characteristics */
        CNN_LayerOutputDim(Width, Height, KOP_NONE, 1, 1, 1, 1, 1, 1, 1, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, 0, 0, &Wo, &Ho, 0, 0, &PadPw, &PadPh);
        PadInp = CNN_EdgePaddingValue(PadType, PadPw, PadPh);
        CNN_TileOverlap(TileOrientation, 1, 1, 1, 1, 1, 1, Fpx, Fpy, Dpx, Dpy, Spx, Spy, 0, &OverlapP);
        UsedWidth  = CNN_UsedInputDimension(Wo, Fpx, Spx, Dpx, PadPw);
        UsedHeight = CNN_UsedInputDimension(Ho, Fpy, Spy, Dpy, PadPh);
        TileCons = (TileOrientation==TILE_HOR)?(Spy):(Spx);
        /* Re evaluate truly used width/height and update padding accordingly */
        PadInp[1] = Max(0, PadInp[1]-(Width-UsedWidth)); PadInp[3] = Max(0, PadInp[3]-(Height-UsedHeight));

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	int KerLayout = FAttr|(HWC?CALL_HWC_KER:0);
        PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, ActOper, ParFeat, KerLayout, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
						 &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
        if (PoolKerName==0) PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, KOP_NONE, ParFeat, KerLayout, Ds, 0, 0, 0, Ds, Fpx, Fpy, Dpx, Dpy, Spx, Spy,
								     &NeedFpx, &NeedFpy, &NeedDpx, &NeedDpy, &NeedSpx, &NeedSpy, 0);
        else if (ActOper) StandAloneAct = 0;
        if (PoolKerName==0) GenTilingError("CNN_Pool_fp16 Kernel: %s, Can't find a matching Pooling basic kernel", Name);

        if (ActOper && StandAloneAct) {
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_MM_ConvolutionPoolAct_fp16: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_Pool_fp16 Kernel: %s, Can't find a matching Activation basic kernel", Name);
                }
        }

        if (PoolOper) LayerOp += InFeat*Wo*Ho*Fpx*Fpy;
        if (ActOper) LayerOp += InFeat*Wo*Ho;

        LayerBandwidth += Width*Height*Abs(Ds)*InFeat;
        LayerBandwidth += Wo*Ho*Abs(Ds)*InFeat;

        if (Log) {
                GenTilingDebug("Pool => W: %d, Pad:[%d,%d] => Wo: %d%s\n", Width,  PadInp[0], PadInp[1], Wo, HWC?", HWC":", CHW");
                GenTilingDebug("     => H: %d, Pad:[%d,%d] => Ho: %d\n", Height, PadInp[2], PadInp[3], Ho);
                GenTilingDebug("OverlapP: %d\n", OverlapP);
                GenTilingDebug("TileCons: %d\n", TileCons);
                GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
                if (PoolKerName) GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
                if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
                GenTilingDebug("Nb Oper : %lld\n", LayerOp);
        }

	CKernel_Arg_T **KCArgs = AllocateCArgs(2 + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),     "In");
       	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),    "Out");

	Object_T **KArgs = AllocateKerArgs(2 + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
	if (HWC==0) {
		KArgs[Ka++] = KerArgP("In",  KerArgSpace(2,D0,T0), F|OBJ_IN_DB,   Width, Height, UsedWidth, UsedHeight, PadInp,PadInp, Abs(Ds),  OverlapP, 0, TileCons, "In");
		KArgs[Ka++] = KerArg ("Out", KerArgSpace(2,D0,T0), F|OBJ_OUT_DB,     Wo,     Ho,                     		       Abs(Ds),         0, 0,        0, "Out");
	} else {
		KArgs[Ka++] = KerArgP("In",  KerArgSpace(2,T0,D0), F|OBJ_IN_DB,   Width, Height, UsedWidth, UsedHeight, PadInp,PadInp, Abs(Ds),  OverlapP, 0, TileCons, "In");
		KArgs[Ka++] = KerArg ("Out", KerArgSpace(2,T0,D0), F|OBJ_OUT_DB,     Wo,     Ho,                     		       Abs(Ds),         0, 0,        0, "Out");
	}

        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 			/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);			/* Output tile */
		CABindings[CAbind++] = ParFeat?K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0):Imm(1);	/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);						/* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);						/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}

        Kernel_T *Kernel = UserKernel(Name,
		ParFeat?
		KernelIterSpace(2, IterParSpace(D0, InFeat, 8), IterTiledSpace(T0)):
		KernelIterSpace(2, IterFixedSpace(D0, InFeat), IterTiledSpace(T0)),
                TileOrientation,
                KCArgs,
                Calls(2,
			Call(PoolKerName, LOC_LOOP,
				(HWC==0)?
				Bindings(16,
					K_Arg("In", KER_ARG_TILE),
					K_Arg("In", KER_ARG_TILE_W),
					K_Arg("In", KER_ARG_TILE_USEDW),
					K_Arg("In", KER_ARG_TILE_H),
					K_Arg("In", KER_ARG_TILE_USEDH),
					ParFeat?K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0):Imm(1),	/* Number of output features in this tile */
					K_Arg("Out", KER_ARG_TILE),
					K_Arg("In", KER_ARG_TILE_PAD),
					NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,				/* Pooling Fx */
					NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,				/* Pooling Stridex */
					NeedDpx?Imm(Dpx):AT_IGNORE_ARG_BINDING,				/* Pooling Dx */
					NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,				/* Pooling Fy */
					NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,				/* Pooling Stridey */
					NeedDpy?Imm(Dpy):AT_IGNORE_ARG_BINDING,				/* Pooling Dy */
					Imm(CNN_EncodePoolOperation(PoolOper, ActOper)),		/* MaxPool or AvgPool */
					Imm((TileOrientation==TILE_HOR)?1:0)				/* Pooling Orientation */
				):
				Bindings(13,
					K_Arg("In", KER_ARG_TILE),					/* Input tile */
					K_Arg("In", KER_ARG_TILE_W),					/* Input tile width */
					K_Arg("In", KER_ARG_TILE_H),					/* Input tile height */
					NeedFpx?Imm(Fpx):AT_IGNORE_ARG_BINDING,				/* Pool Fx */
					NeedFpy?Imm(Fpy):AT_IGNORE_ARG_BINDING,				/* Pool Fy */
					NeedSpx?Imm(Spx):AT_IGNORE_ARG_BINDING,				/* Pool Stridex */
					NeedSpy?Imm(Spy):AT_IGNORE_ARG_BINDING,				/* Pool Stridey */
					K_ArgPred("In", KER_ARG_TILEFIRST, T0), 			/* First Tile */
					K_Arg("In", KER_ARG_TILE_PAD),					/* Pool Padding */
					K_Arg("Out", KER_ARG_TILE),					/* Pooling output tile */
					ParFeat?K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0):Imm(1),	/* In Features */
					K_Arg("Out", KER_ARG_TILE_W),					/* Output tile width */
					K_Arg("Out", KER_ARG_TILE_H)					/* Output tile height */
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_LOOP,
                                CABindings
		        )
                     ),
                KArgs
        );
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", FloatType, 4, InFeat, Height, Width, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 4, OutFeat, Ho, Wo, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}

		AT_PrepareForTest(Name,
				  (v4s) {2, 0, 0, 2},
				  (v4s) {0,0,0,0},
				  InFeat, OutFeat, Width, Height,
				  0,0, 0,0, 0,0, (v4s) 0,
				  Fpx, Fpy, Spx, Spy, Dpx, Dpy, PadInp,
				  KernelOper,
				  0, 0);
	}
	return Kernel;
}


/*********************************************************************************************************************************************************************
 	Generator for Global Pooling (Max or Average)

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)

		InFeat:		Number of input feature's maps
		OutFeat:	Number of output feature's maps (InFeat has to be equal to OutFeat for these generators
		Width:		Number of columns of a given feature map
		Height:		Number of lines of a given feature map

		PoolOper:	KOP_GLOBAL_MAXPOOL or KOP_GLOBAL_AVGPOOL
		ActOper:        Optional activation function: KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU

		Signature:	Name(In, Out)

	CNN_GlobalPoolAct_fp16
		
*********************************************************************************************************************************************************************/

static Kernel_T *CNN_GlobalPoolAct_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int InFeat,
	int OutFeat,
	int Width,
	int Height,

	KernelOper_T PoolOper,
	KernelOper_T ActOper
	)

{
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int ParFeat = OutFeat >= 8, HWC = 0;
	int F = O_FLOAT;
	int Wo, Ho;
	char *PoolKerName=0, *ActKerName=0;
	float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
	KernelOper_T KernelOper = CNN_CompositeKernel(PoolOper, KOP_NONE, KOP_NONE);
	int StandAloneAct = (ActOper!=0);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
	int Log=1;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;
	int LBSet = 0, IDs = 2;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->HWC) HWC = 1;
                if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		if (Ctrl->InternalDataSize != 0) IDs = Ctrl->InternalDataSize;
		ExtraArgs = Ctrl->ExtraActivationArgs;
        }
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	int KerLayout = CALL_FLOAT_KER|(HWC?CALL_HWC_KER:0);

	if (!(PoolOper == KOP_GLOBAL_MAXPOOL || PoolOper == KOP_GLOBAL_AVGPOOL || PoolOper == KOP_GLOBAL_SUMPOOL))
		GenTilingError("CNN_GlobalPoolAct_fp16 Kernel: %s, PoolOper should be KOP_GLOBAL_MAXPOOL or KOP_GLOBAL_AVGPOOL", Name);
	if (InFeat != OutFeat) GenTilingError("CNN_GlobalPool Kernel: %s, InFeat:%d != OutFeat:%d", Name, InFeat, OutFeat);

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	if (IDs == 2) IDs = Ds;
	int ODs = (ActOper == KOP_NONE)?IDs:Ds;
	PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, ActOper, ParFeat, FAttr, Ds, 0, 0, 0, ODs, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        if (PoolKerName) StandAloneAct = 0;
        else if (StandAloneAct) PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, KOP_NONE, ParFeat, FAttr, Ds, 0, 0, 0, IDs, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        if (PoolKerName==0) GenTilingError("CNN_GlobalPoolAct_fp16 Kernel: %s, Can't find a matching Pooling basic kernel", Name);

        if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
                GenTilingError("CNN_GlobalPoolAct_fp16 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);
        if (StandAloneAct) {
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_GlobalPoolAct_fp16: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, IDs, 0, 0, 0, ODs, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                        if (ActKerName==0) GenTilingError("CNN_GlobalPoolAct_fp16 Kernel: %s, Can't find a matching Activation basic kernel", Name);
                }
        }

        Wo = 1; Ho = 1;

	if (PoolOper) LayerOp += OutFeat*Wo*Ho*Width*Height;
	LayerBandwidth += Width*Height*Abs(Ds)*InFeat;
	LayerBandwidth += Wo*Ho*Abs(Ds)*OutFeat;

	if (Log) {
        	GenTilingDebug("Global Pool => W: %d => Wo: %d\n", Width,  Wo);
        	GenTilingDebug("            => H: %d => Ho: %d\n", Height, Ho);
        	GenTilingDebug("            => Feat: %d\n", OutFeat);
		if (PoolKerName)      GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
		if (ActKerName)      GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	CKernel_Arg_T **KCArgs = AllocateCArgs(2 + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(ODs),1,1,FloatType), "Out");

	Object_T **KArgs = AllocateKerArgs(2 + (IDs!=ODs?1:0) + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
	KArgs[Ka++] = KerArg("In",     KerArgSpace(2,D0,T0), F|OBJ_IN_DB,   Width, Height, Abs(Ds),  0, 0, 0, "In");
	KArgs[Ka++] = KerArg("Out",    KerArgSpace(1,D0),    F|OBJ_OUT_DB,      1,      1, Abs(ODs),  0, 0, 0, "Out");
	if (IDs!=ODs)
	KArgs[Ka++] = KerArg("OutInt",    KerArgSpace(1,D0),    F|O_BUFF|O_ONETILE,      1,      1, Abs(IDs),  0, 0, 0, "");

        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		if (IDs!=ODs)
			CABindings[CAbind++] = K_Arg("OutInt", KER_ARG_TILE); 			/* Input tile */
		else
			CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 			/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);			/* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0);	/* Number of features in this tile */
		CABindings[CAbind++] = Imm(1);						/* Tile width */
		CABindings[CAbind++] = Imm(1);						/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}
        Kernel_T *Kernel = 
      	UserKernel(Name,
		KernelIterSpace(2, IterParSpace(D0, InFeat, 8), IterTiledSpace(T0)),
               	TileOrientation,
               	KCArgs,
		Calls(2,
			Call(PoolKerName, LOC_LOOP,
				Bindings(8,
					K_Arg("In", KER_ARG_TILE),				/* In tile */
					K_Arg("In", KER_ARG_TILE_W),				/* In tile width */
					K_Arg("In", KER_ARG_TILE_H),				/* In Tile Height */
                                        Imm(Width * Height),
					K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0),		/* Number of output features in this tile */
					(IDs!=ODs)?K_Arg("OutInt", KER_ARG_TILE):K_Arg("Out", KER_ARG_TILE),				/* Output tile */
					(PoolOper == KOP_GLOBAL_MAXPOOL)?AT_IGNORE_ARG_BINDING:K_Arg("In", KER_ARG_TILELAST),				/* In Tile Index */
					K_Arg("In", KER_ARG_TILEINDEX)				/* In Tile Index */
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_LOOP_EPILOG,
                                CABindings
		        )
                ),
                KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", FloatType, 4, InFeat, Height, Width, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 4, OutFeat, 1, 1, Abs(ODs));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
		AT_PrepareForTest(Name,
				  (v4s) {2, 0, 0, 2},
				  (v4s) {0,0,0,0},
				  InFeat, OutFeat, Width, Height,
				  0,0, 0,0, 0,0, (v4s) 0,
				  0, 0, 0, 0, 0, 0, (v4s) 0,
				  KernelOper,
				  0, 0);
	}
	return Kernel;
}


static Kernel_T *CNN_LayerNorm_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int InFeat,
	int OutFeat,
	int Width,
	int Height,

	KernelOper_T PoolOper,
	KernelOper_T ActOper
	)
{
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int ParFeat = 1, HWC = 0;
	int F = O_FLOAT;
	int Wo, Ho;
	char *PoolKerName=0, *ActKerName=0;
	float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0; // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	KernelOper_T KernelOper = CNN_CompositeKernel(PoolOper, KOP_NONE, KOP_NONE);
	int StandAloneAct = (ActOper!=0);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
	int Log=1;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->HWC) HWC = 1;
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
        }
	int KerLayout = CALL_FLOAT_KER|(HWC?CALL_HWC_KER:0);

	if (!(PoolOper == KOP_GLOBAL_MAXPOOL || PoolOper == KOP_GLOBAL_AVGPOOL))
		GenTilingError("CNN_LayerNorm_fp16 Kernel: %s, PoolOper should be KOP_GLOBAL_MAXPOOL or KOP_GLOBAL_AVGPOOL", Name);
	if (InFeat != OutFeat) GenTilingError("CNN_LayerNorm Kernel: %s, InFeat:%d != OutFeat:%d", Name, InFeat, OutFeat);

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	PoolKerName = CNN_FindMatchingKernelAttr(PoolOper, KOP_NONE, ParFeat, FAttr, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        if (PoolKerName==0) GenTilingError("CNN_LayerNorm_fp16 Kernel: %s, Can't find a matching Pooling basic kernel", Name);

        Wo = 1; Ho = 1;

	LayerOp += 2*OutFeat*Wo*Ho*Width*Height;
	LayerOp += 2*OutFeat*Wo*Ho;
        LayerOp += OutFeat + 2*OutFeat*Wo*Ho;
	LayerBandwidth += Width*Height*Abs(Ds)*InFeat;
	LayerBandwidth += Wo*Ho*Abs(Ds)*OutFeat;
	LayerBandwidth += Wo*Ho*Abs(Ds);

	if (Log) {
        	GenTilingDebug("Global Pool => W: %d => Wo: %d\n", Width,  Wo);
        	GenTilingDebug("            => H: %d => Ho: %d\n", Height, Ho);
        	GenTilingDebug("            => Feat: %d\n", OutFeat);
		if (PoolKerName)      GenTilingDebug("%20s: %s\n", "PoolKerName", PoolKerName);
		if (ActKerName)      GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	CKernel_Arg_T **KCArgs = AllocateCArgs(3);
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Weights");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out");

	Object_T **KArgs = AllocateKerArgs(4);
	int Ka=0;
	KArgs[Ka++] = KerArg("In",     KerArgSpace(2,D0,T0), F|OBJ_IN_DB,   Width*Height, 1, Abs(Ds),  0, 0, 0, "In");
        KArgs[Ka++] = KerArg("Weights",KerArgSpace(1,T0),    F|O_IN,        Width*Height, 1, Abs(Ds),  0, 0, 0, "Weights");
        KArgs[Ka++] = KerArg("Buff",   KerArgSpace(1,D0),    F|O_BUFF,                 1, 1, Abs(Ds),  0, 0, 0, "");
	KArgs[Ka++] = KerArg("Out",    KerArgSpace(2,D0,T0), F|OBJ_OUT_DB,  Width*Height, 1, Abs(Ds),  0, 0, 0, "Out");

        UserSymbols(1, US_Float("UB", UB));

        Kernel_T *Kernel = 
      	UserKernel(Name,
		KernelIterSpace(2, IterParSpace(D0, InFeat, 8), IterTiledSpace(T0)),
               	TileOrientation,
               	KCArgs,
		Calls(4,
			Call(PoolKerName, LOC_LOOP,
				Bindings(8,
					K_Arg("In", KER_ARG_TILE),				/* In tile */
					K_Arg("In", KER_ARG_TILE_W),				/* In tile width */
					K_Arg("In", KER_ARG_TILE_H),				/* In Tile Height */
                                        Imm(Width * Height),
					K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0),		/* Number of output features in this tile */
					K_Arg("Buff", KER_ARG_TILE),				/* Output tile */
					(PoolOper == KOP_GLOBAL_MAXPOOL)?AT_IGNORE_ARG_BINDING:K_Arg("In", KER_ARG_TILELAST),				/* In Tile Index */
					K_Arg("In", KER_ARG_TILEINDEX)				/* In Tile Index */
				)
			),
                        Call("KerSubPowInplace_fp16", LOC_LOOP,
                                Bindings(6,
					K_Arg("In", KER_ARG_TILE),				/* In tile */
					K_Arg("Buff", KER_ARG_TILE),				/* Output tile */
                                        AT_IGNORE_ARG_BINDING,
					K_Arg("Out", KER_ARG_TILE),				/* Output tile */
                                        Imm(Width * Height),
					K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0)		/* Number of output features in this tile */
				)
                        ),
			Call(PoolKerName, LOC_LOOP,
				Bindings(8,
					K_Arg("Out", KER_ARG_TILE),				/* In tile */
					K_Arg("Out", KER_ARG_TILE_W),				/* In tile width */
					K_Arg("Out", KER_ARG_TILE_H),				/* In Tile Height */
                                        Imm(Width * Height),
					K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0),		/* Number of output features in this tile */
					K_Arg("Buff", KER_ARG_TILE),				/* Output tile */
					(PoolOper == KOP_GLOBAL_MAXPOOL)?AT_IGNORE_ARG_BINDING:K_Arg("Out", KER_ARG_TILELAST),				/* In Tile Index */
					K_Arg("Out", KER_ARG_TILEINDEX)				/* In Tile Index */
				)
			),
                        Call("KerAddAndRSqrt_fp16", LOC_LOOP,
                                Bindings(6,
					K_Arg("In", KER_ARG_TILE),				/* In tile */
					K_Arg("Buff", KER_ARG_TILE),				/* Output tile */
                                        K_Arg("Weights", KER_ARG_TILE),
					K_Arg("Out", KER_ARG_TILE),				/* Output tile */
                                        Imm(Width * Height),
					K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0)		/* Number of output features in this tile */
				)
                        )
                ),
                KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", FloatType,      4, InFeat, Height, Width, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Weights", FloatType, 4, InFeat, Height, Width, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType,     4, InFeat, Height, Width, Abs(Ds));
	}
	return Kernel;

}

Kernel_T *CNN_LayerNorm1D_fp16(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int Channels,
	int Spatial,
	int Complex
	)
{
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int Log=1;

	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
        }
        int Ds = GetDataSize(FloatType);

	char *KerGlobalAverage1D, *KerGlobalMeanNormRStd1D, *KerGlobalSubMean1D;

	if (FloatType == ARG_IEEE16) {
		if (Complex) {
			KerGlobalAverage1D = "KerGlobalCplxAverage1D_f16";
			KerGlobalMeanNormRStd1D = "KerGlobalCplxMeanNormRStd1D_f16";
			KerGlobalSubMean1D = "KerGlobalCplxMulStd1D_f16";
		} else {
			KerGlobalAverage1D = "KerGlobalAverage1D_f16";
			KerGlobalMeanNormRStd1D = "KerGlobalMeanNormRStd1D_f16";
			KerGlobalSubMean1D = "KerGlobalMulStd1D_f16";
		}
	} else if (FloatType == ARG_FLOAT32) {
		if (Complex) {
			KerGlobalAverage1D = "KerGlobalCplxAverage1D_fp32";
			KerGlobalMeanNormRStd1D = "KerGlobalCplxMeanNormRStd1D_fp32";
			KerGlobalSubMean1D = "KerGlobalCplxMulStd1D_fp32";
		} else {
			KerGlobalAverage1D = "KerGlobalAverage1D_fp32";
			KerGlobalMeanNormRStd1D = "KerGlobalMeanNormRStd1D_fp32";
			KerGlobalSubMean1D = "KerGlobalMulStd1D_fp32";
		}
	} else GenTilingError("CNN_LayerNorm1D_fp16 Currently only supported in ieee16/32");

	LayerOp += 5*Channels*Spatial;
	LayerBandwidth += 2*Channels*Spatial;

	if (Log) {
        	GenTilingDebug("LayerNorm1D => Spatial: %d\n", Spatial);
        	GenTilingDebug("            => Channels: 	%d\n", Channels);
		GenTilingDebug("%20s: %s\n", "Average1D", KerGlobalAverage1D);
		GenTilingDebug("%20s: %s\n", "MeanNormRStd1D", KerGlobalMeanNormRStd1D);
		GenTilingDebug("%20s: %s\n", "SubMean1D", KerGlobalSubMean1D);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	CKernel_Arg_T **KCArgs = AllocateCArgs(2);
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out");

	Object_T **KArgs = AllocateKerArgs(4);
	int Ka=0;
	KArgs[Ka++] = KerArg("In",     	 KerArgSpace(1,T0),    O_FLOAT|OBJ_IN_DB,   	Spatial, Channels, 	Abs(Ds)*(Complex?2:1), 0, 0, 0, "In");
        KArgs[Ka++] = KerArg("Reduct",   KerArgSpace(1,T0),    O_FLOAT|O_BUFF,  	8, Channels, 		4*(Complex?2:1), 0, 0, 0, "");
        KArgs[Ka++] = KerArg("Mean",   	 KerArgSpace(1,T0),    O_FLOAT|O_BUFF, 		1, Channels, 		Abs(Ds)*(Complex?2:1), 0, 0, 0, "");
	KArgs[Ka++] = KerArg("Out",      KerArgSpace(1,T0),    O_FLOAT|OBJ_OUT_DB,  	Spatial, Channels, 	Abs(Ds)*(Complex?2:1), 0, 0, 0, "Out");

        Kernel_T *Kernel = 
      	UserKernel(Name,
		KernelIterSpace(1, IterTiledSpace(T0)),
               	TileOrientation,
               	KCArgs,
		Calls(3,
			Call(KerGlobalAverage1D, LOC_LOOP,
				Bindings(7,
					K_Arg("In", KER_ARG_TILE),				/* In tile */
					K_Arg("In", KER_ARG_TILE_H),				/* In tile features */
					K_Arg("In", KER_ARG_TILE_W),				/* In tile spatial */
					K_Arg("Reduct", KER_ARG_TILE),				/* Reduction Buffer */
                                        AT_IGNORE_ARG_BINDING,					/* Output */
                                        AT_IGNORE_ARG_BINDING,					/* MeanIn */
					K_Arg("Mean", KER_ARG_TILE)				/* MeanOut */
				)
			),
			Call(KerGlobalMeanNormRStd1D, LOC_LOOP,
				Bindings(7,
					K_Arg("In", KER_ARG_TILE),				/* In tile */
					K_Arg("In", KER_ARG_TILE_H),				/* In tile features */
					K_Arg("In", KER_ARG_TILE_W),				/* In tile spatial */
					K_Arg("Reduct", KER_ARG_TILE),				/* In Tile Height */
                                        K_Arg("Out", KER_ARG_TILE),
                                        K_Arg("Mean", KER_ARG_TILE),
					K_Arg("Mean", KER_ARG_TILE)				/* Mean */
				)
			),
			Call(KerGlobalSubMean1D, LOC_LOOP,
				Bindings(7,
					K_Arg("Out", KER_ARG_TILE),				/* In tile */
					K_Arg("Out", KER_ARG_TILE_H),				/* In tile features */
					K_Arg("Out", KER_ARG_TILE_W),				/* In tile spatial */
					K_Arg("Reduct", KER_ARG_TILE),				/* In Tile Height */
                                        K_Arg("Out", KER_ARG_TILE),
                                        K_Arg("Mean", KER_ARG_TILE),
                                        AT_IGNORE_ARG_BINDING
				)
			)
                ),
                KArgs
	);

	AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
	AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

	AddKernelArgDimExplicit(Name, "In", FloatType,      3, Channels, Spatial, Abs(Ds)*(Complex?2:1));
	AddKernelArgDimExplicit(Name, "Out", FloatType,     3, Channels, Spatial, Abs(Ds)*(Complex?2:1));

	return Kernel;
}

/*********************************************************************************************************************************************************************
        Generator for Activation with tensor centric scaling

        Template:
                Name:           Name of the generated user kernel

                Ctrl:           Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)

                Feat:           Number of feature's maps
                Width:          Number of columns of a given feature map
                Height:         Number of lines of a given feature map

                ActOper:        KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU

                Signature:      Name(In, Out, Infos)

        CNN_Act_fp16

*********************************************************************************************************************************************************************/

Kernel_T *CNN_Act_fp16_Internal(
        char *Name,

        CNN_GenControl_T *Ctrl,

        int Feat,
        int Width,
        int Height,

        KernelOper_T ActOper
        )

{
        Tile_Orientation_T TileOrientation = TILE_HOR;
        int ParFeat = 1;
        float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
        ArgType_T FloatType = ARG_FLOAT;
	int LBSet = 0;

	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
                if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
                if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
                if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
        }
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	int F = O_FLOAT;
        int TileCons = 0;
        char *ActKerName=0;
        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
        int StandAloneAct = (ActOper!=KOP_NONE);
        int Log=1;

        if (!(ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
                GenTilingError("CNN_Act_fp16 Kernel: %s, ActOper, expecting KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
        if (ActKerName==0) GenTilingError("CNN_Act_fp16 Kernel: %s, Can't find a matching Activation basic kernel", Name);

        LayerOp += Feat*Width*Height;

        LayerBandwidth += Width*Height*Abs(Ds)*Feat;
        LayerBandwidth += Width*Height*Abs(Ds)*Feat;

        if (Log) {
                GenTilingDebug("Act  => W: %d, Wo: %d\n", Width,  Width);
                GenTilingDebug("     => H: %d, Ho: %d\n", Height, Height);
                GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
                GenTilingDebug("Nb Oper : %lld\n", LayerOp);
        }
        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));
        Kernel_T *Kernel = UserKernel(Name,
                ParFeat?
                KernelIterSpace(2, IterParSpace(D0, Feat, 8), IterTiledSpace(T0)):
                KernelIterSpace(2, IterFixedSpace(D0, Feat), IterTiledSpace(T0)),
                TileOrientation,
                CArgs(2,
                      TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In"),
                      TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out")
                ),
                Calls(1,
                        Call(ActKerName, LOC_LOOP,
                                Bindings(7,
                                        K_Arg("In",  KER_ARG_TILE),                                     /* Input tile */
                                        K_Arg("Out", KER_ARG_TILE),                                     /* Output tile */
                                        ParFeat?K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0):Imm(1),        /* Number of features in this tile */
                                        K_Arg("In", KER_ARG_TILE_W),                                    /* Tile width */
                                        K_Arg("In", KER_ARG_TILE_H),                                    /* Tile height */
                                        BindKExpr("UB"),                                                /* Activation upper bound, if ReLUNM */
                                        BindKExpr("LB")                                                 /* Activation upper bound, if ReLUNM */
                                )
                        )
                     ),
                KerArgs(2,
                        KerArg("In",     KerArgSpace(2,D0,T0), F|OBJ_IN_DB,                         Width, Height, Abs(Ds), 0, 0, 0, "In"),
                        KerArg("Out",    KerArgSpace(2,D0,T0), F|OBJ_OUT_DB,                        Width, Height, Abs(Ds), 0, 0, 0, "Out")
                )
        );
        if (Kernel) {
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDimExplicit(Name, "In", FloatType, 4, Feat, Height, Width, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Out", FloatType, 4, Feat, Height, Width, Abs(Ds));

		AT_PrepareForTest(Name,
				  (v4s) {2, 0, 0, 2},
				  (v4s) {0,0,0,0},
				  Feat, Feat, Width, Height,
				  0,0, 0,0, 0,0, (v4s) 0,
				  0,0, 0,0, 0,0, (v4s) 0,
				  ActOper,
				  0, 0);
        }
        return Kernel;
}

/*********************************************************************************************************************************************************************
 	Generator for Linear layers followed by an optional activation

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 0)

		InDim:		Number of inputs
		OutDim:		Number of outputs

		LinearOper	Should always be KOP_LINEAR
		ActOper		Optional activation function: KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU

		Signature:	Name(In, Filter, Bias, Out)
				Name(In, Filter, Bias, ReLUN, Out)

	CNN_LinearAct_fp16
	
*********************************************************************************************************************************************************************/

static Kernel_T *CNN_LinearAct_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int InDim,
	int OutDim,
        int NLines,

	KernelOper_T LinearOper,
	KernelOper_T ActOper,
	int DynamicQuantization
	)

{
	int Log = 1;
	int Iter;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int ParFeat = 1;
	float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
	int LBSet = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
		if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	int F = O_FLOAT;
	KernelOper_T KernelOper = CNN_CompositeKernel(LinearOper, ActOper, KOP_NONE);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

	if (LinearOper != KOP_LINEAR) GenTilingError("CNN_LinearAct_fp16 Kernel: %s, only KOP_LINEAR should be used as LinearOper argument", Name);

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
        ArgType_T FilterType = DynamicQuantization ? ARG_INT : FloatType;
        int Fs = DynamicQuantization ? 1 : Ds;
	char *ActKerName = 0;
	char *LinearKerName = CNN_FindMatchingKernelAttr(LinearOper, (ActOper==KOP_CUSTOM)?KOP_NONE:ActOper, ParFeat, FAttr, Ds, Fs, Ds, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);


	if (LinearKerName==0) GenTilingError("CNN_LinearAct_fp16 Kernel: %s, Can't find a matching %s basic kernel", Name, ActOper?"with activation":"");

        if (ActOper == KOP_CUSTOM) {
                if (!CustomActKerName) GenTilingError("CNN_LinearAct_fp16: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                ActKerName = CustomActKerName;
        }

	LayerOp += InDim*OutDim;
	if (ActOper) LayerOp += OutDim;
	LayerBandwidth += InDim*Abs(Ds);
	LayerBandwidth += OutDim*Abs(Ds);
	LayerBandwidth += InDim*OutDim*Abs(Fs);
	LayerBandwidth += Abs(Ds)*OutDim;

	if (Log) {
		GenTilingDebug("Linear Layer %s, %s: InDim: %d, OutDim: %d, Activation: %s\n", Name, CNN_KernelOperImage(LinearOper), InDim, OutDim, CNN_KernelOperImage(ActOper));
		if (LinearKerName) GenTilingDebug("Linear Kernel: %s\n", LinearKerName);
	}
	Kernel_T *Kernel;

	CKernel_Arg_T **KCArgs = AllocateCArgs(4 + (DynamicQuantization ? 1 : 0) + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0) + (NLines ? 1 : 0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),      "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Fs),1,1,FilterType), "Filter");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),    "Bias");
       	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),     "Out");
        if (DynamicQuantization)
       	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "WScales");
        if (NLines)
        KCArgs[Ca++] = TCArg(CNN_ArgDataType        (4,0,0),	              "NLines");

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);

	Object_T **KArgs = AllocateKerArgs(4 + (DynamicQuantization ? 1 : 0) + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
        if (NLines)
	KArgs[Ka++] = KerArg("In",      KerArgSpace(2,D1,T0),F|O_IN|O_BUFF|O_NTILED,1, 1,      InDim*Abs(Ds), 0, 0, 0, "In");
        else
	KArgs[Ka++] = KerArg("In",      KerArgSpace(1,T0), F|O_IN|O_BUFF|O_NTILED,  1, 1,      InDim*Abs(Ds), 0, 0, 0, "In");

	if (Compressed[1])
	KArgs[Ka++] = KerArgC("Filter", KerArgSpace(1,D0), F|O_IN|O_DB|O_CONST,     1, 1,      InDim*Abs(Fs),
					LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),                   0, 0, 0, "Filter");
	else
	KArgs[Ka++] = KerArg("Filter",  KerArgSpace(1,D0), F|OBJ_IN_DB|O_CONST,     1, 1,      InDim*Abs(Fs), 0, 0, 0, "Filter");
	KArgs[Ka++] = KerArg("Bias",    KerArgSpace(1,D0), F|OBJ_IN_DB|O_CONST,     1, 1,      Abs(Ds),       0, 0, 0, "Bias");
        if (NLines)
	KArgs[Ka++] = KerArg("Out",     KerArgSpace(2,D1,D0),F|OBJ_OUT_DB,          1, 1,      Abs(Ds),       0, 0, 0, "Out");
        else
	KArgs[Ka++] = KerArg("Out",     KerArgSpace(1,D0), F|OBJ_OUT_DB,            1, 1,      Abs(Ds),       0, 0, 0, "Out");
        if (DynamicQuantization)
        KArgs[Ka++] = KerArg("WScales", KerArgSpace(1,D0), F|OBJ_IN_DB|O_CONST,     1, 1,      Abs(Ds),       0, 0, 0, "WScales");

        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 			/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);			/* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0);	/* Number of features in this tile */
		CABindings[CAbind++] = Imm(1);						/* Tile width */
		CABindings[CAbind++] = Imm(1);						/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}
        Kernel = UserKernel(Name,
                NLines>0?
		KernelIterSpace(3, IterFixedSpace(D1, NLines), IterParSpace(D0, OutDim, 16), IterTiledSpace(T0)):
                (NLines<0?
                KernelIterSpace(3, IterFixedSpaceDynBound(D1, Abs(NLines), "NLines"), IterParSpace(D0, OutDim, 16), IterTiledSpace(T0)):(
		KernelIterSpace(2, IterParSpace(D0, OutDim, 16), IterTiledSpace(T0)))
                ),
                TileOrientation,
                KCArgs,
                Calls(2,
			Call(LinearKerName, LOC_LOOP,
				Bindings(11,
					K_Arg("In", KER_ARG_TILE),				/* Input tile */
					K_Arg("Filter", KER_ARG_TILE),				/* Filter tile */
					K_Arg("Bias", KER_ARG_TILE),				/* Bias tile */
					K_Arg("Out", KER_ARG_TILE),				/* Output tile */
					Imm(InDim),						/* Input tile size */
					Imm(InDim),						/* Input tile size */
					K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0),		/* Output tile size */
					BindKExpr("UB"),					/* ReLUN upper bound */
					BindKExpr("LB"),					/* ReLUM lower bound */
					Imm(0),							/* Tile index */
                                        DynamicQuantization ? K_Arg("WScales", KER_ARG_TILE) : AT_IGNORE_ARG_BINDING /* WScales tile */
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_LOOP,
                                CABindings
		        )
		),
                KArgs
	);
	if (Kernel==0) {
		if (Log) {
			GenTilingDebug("Linear Layer %s, %s: InDim: %d, OutDim: %d, Activation: %s, output parallel failed, switching to feature parallel form\n",
				Name, CNN_KernelOperImage(LinearOper), InDim, OutDim, CNN_KernelOperImage(ActOper));
			if (LinearKerName) GenTilingDebug("Linear Kernel   : %s\n", LinearKerName);
			if (ActKerName)    GenTilingDebug("Act Kernel: %s\n", ActKerName);
		}
		/* First try with Input as a buffer in */
		free(KArgs);
		Object_T **KArgs = AllocateKerArgs(4 + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
		int Ka=0;
                if (NLines)
		KArgs[Ka++] = KerArg("In",      KerArgSpace(2,D1,T0), 	F|OBJ_BUFFER_IN,          1, InDim,  Abs(Ds), 0, 0, 0, "In");
                else
		KArgs[Ka++] = KerArg("In",      KerArgSpace(1,T0), 	F|OBJ_BUFFER_IN,          1, InDim,  Abs(Ds), 0, 0, 0, "In");
		if (Compressed[1])
		KArgs[Ka++] = KerArgC("Filter", KerArgSpace(2,D0,T0),   F|O_IN|O_DB|O_CONST,      1, InDim,  Abs(Fs),
					LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),                           0, 0, 0, "Filter");
		else
		KArgs[Ka++] = KerArg("Filter",  KerArgSpace(2,D0,T0), 	F|OBJ_IN_DB|O_CONST, 	  1, InDim,  Abs(Fs), 0, 0, 0, "Filter");
		KArgs[Ka++] = KerArg("Bias",    KerArgSpace(1,D0), 	F|OBJ_BUFFER_IN|O_CONST,  1, 1,      Abs(Ds), 0, 0, 0, "Bias");
                if (NLines)
		KArgs[Ka++] = KerArg("Out",     KerArgSpace(2,D1,D0), 	F|OBJ_BUFFER_OUT,         1, 1,      Abs(Ds), 0, 0, 0, "Out");
                else
		KArgs[Ka++] = KerArg("Out",     KerArgSpace(1,D0), 	F|OBJ_BUFFER_OUT,         1, 1,      Abs(Ds), 0, 0, 0, "Out");

		if (CABindings) free(CABindings);
		ArgBindingDescr_T ** CABindings = 0;
		int CAbind = 0;
		if (ActKerName) {
			CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
			CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 		/* Input tile */
			CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);		/* Output tile */
			CABindings[CAbind++] = Imm(1);					/* Number of features in this tile */
			CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);		/* Tile width */
			CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);		/* Tile height */
			if (ActOper!=KOP_CUSTOM) {
				CABindings[CAbind++] = BindKExpr("UB");
				CABindings[CAbind++] = BindKExpr("LB");
			}
			if (ExtraArgs) {
				for (int i=0; i<ExtraArgs->NumArgs; i++) {
					char * ArgName = ExtraArgs->Args[i].ArgName;
					int ArgLen = ExtraArgs->Args[i].ArgLen;
					int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
					int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
					KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
					CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
				}
			}
		}
	        Kernel = UserKernel(Name,
                        NLines>0?
                        KernelIterSpace(3, IterFixedSpace(D1, NLines), IterParSpace(D0, OutDim, 1), IterTiledSpace(T0)):
                        (NLines<0?
                        KernelIterSpace(3, IterFixedSpaceDynBound(D1, Abs(NLines), "NLines"), IterParSpace(D0, OutDim, 1), IterTiledSpace(T0)):(
                        KernelIterSpace(2, IterParSpace(D0, OutDim, 1), IterTiledSpace(T0)))
                        ),
	                TileOrientation,
                	KCArgs,
	                Calls(2,
				Call(LinearKerName, LOC_LOOP,
					Bindings(11,
						K_Arg("In", KER_ARG_TILE),				/* Input tile */
						K_Arg("Filter", KER_ARG_TILE),				/* Filter tile */
						K_Arg("Bias", KER_ARG_TILE),				/* Bias tile */
						K_Arg("Out", KER_ARG_TILE),				/* Output tile */
						K_Arg("Filter", KER_ARG_TILE_H),			/* Input tile size */
						K_Arg("Filter", KER_ARG_TILE_H),			/* Input tile size */
						K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0),		/* Output tile size */
						BindKExpr("UB"),					/* Activation upper bound, if ReLUN */
						BindKExpr("LB"),					/* Activation lower bound, if ReLUNM */
						Ker_IteratorIndex(T0),					/* Which tile index */
                                                DynamicQuantization ? K_Arg("WScales", KER_ARG_TILE) : AT_IGNORE_ARG_BINDING /* WScales tile */
					)
				),
                                (ActKerName==0)?AT_NO_CALL:
                                Call(ActKerName, LOC_LOOP,
                                        CABindings
                                )
			),
	                KArgs
		);

		AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);

                int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
                int Ds = GetDataSize(FloatType);
		if (Kernel==0) {
			LinearKerName = CNN_FindMatchingKernelAttr(LinearOper, KOP_NONE, ParFeat, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
			if (LinearKerName==0) GenTilingError("CNN_LinearAct_fp16 Kernel: %s, Can't find a Linear matching basic kernel", Name);
                        if ((ActOper!=KOP_NONE) && (ActOper!=KOP_CUSTOM)) {
                                ActKerName    = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                                if (ActKerName==0) GenTilingError("CNN_LinearAct_fp16 Kernel: %s, Can't find an Activation matching basic kernel", Name);
                        }

			if (Log) {
				GenTilingDebug("Linear Layer %s, %s: InDim: %d, OutDim: %d, Activation: %s, Feature parallel with in buffered failed, switching to non buffered in form\n",
					Name, CNN_KernelOperImage(LinearOper), InDim, OutDim, CNN_KernelOperImage(ActOper));
				if (LinearKerName) GenTilingDebug("Linear Kernel   : %s\n", LinearKerName);
				if (ActKerName)    GenTilingDebug("Act Kernel: %s\n", ActKerName);
			}
			free(KArgs);
			Object_T **KArgs = AllocateKerArgs(4 + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
			int Ka=0;
                        if (NLines)
			KArgs[Ka++] = KerArg("In",      KerArgSpace(2,D1,T0), F|OBJ_IN_DB,          1, InDim,  Abs(Ds),  0, 0, 0, "In");
                        else
			KArgs[Ka++] = KerArg("In",      KerArgSpace(1,T0), F|OBJ_IN_DB,             1, InDim,  Abs(Ds),  0, 0, 0, "In");
			KArgs[Ka++] = KerArg("Filter",  KerArgSpace(2,D0,T0), F|OBJ_IN_DB|O_CONST,  1, InDim,  Abs(Fs),  0, 0, 0, "Filter");
			KArgs[Ka++] = KerArg("Bias",    KerArgSpace(1,D0), F|OBJ_BUFFER_IN|O_CONST, 1, 1,      Abs(Ds),  0, 0, 0, "Bias");
                        if (NLines)
			KArgs[Ka++] = KerArg("Out",     KerArgSpace(2,D1,D0), F|OBJ_BUFFER_OUT,     1, 1,      Abs(Ds),  0, 0, 0, "Out");
                        else
			KArgs[Ka++] = KerArg("Out",     KerArgSpace(1,D0), F|OBJ_BUFFER_OUT,        1, 1,      Abs(Ds),  0, 0, 0, "Out");
			if (ActKerName) {
				if (ExtraArgs) {
					for (int i=0; i<ExtraArgs->NumArgs; i++) {
						char * ArgName = ExtraArgs->Args[i].ArgName;
						int ArgLen = ExtraArgs->Args[i].ArgLen;
						int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
						int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
						KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
					}
				}
			}
		        Kernel = UserKernel(Name,
                                NLines>0?
				KernelIterSpace(3, IterFixedSpace(D1, NLines), IterFixedSpace(D0, OutDim), IterTiledSpace(T0)):
                                (NLines<0?
                                KernelIterSpace(3, IterFixedSpaceDynBound(D1, Abs(NLines), "NLines"), IterFixedSpace(D0, OutDim), IterTiledSpace(T0)):
				KernelIterSpace(2, IterFixedSpace(D0, OutDim), IterTiledSpace(T0))),
		                TileOrientation,
	                	KCArgs,
		                Calls(2,
					Call(LinearKerName, LOC_LOOP,
                                                Bindings(11,
                                                        K_Arg("In", KER_ARG_TILE),				/* Input tile */
                                                        K_Arg("Filter", KER_ARG_TILE),				/* Filter tile */
                                                        K_Arg("Bias", KER_ARG_TILE),				/* Bias tile */
                                                        K_Arg("Out", KER_ARG_TILE),				/* Output tile */
                                                        K_Arg("In", KER_ARG_TILE_H),			/* Input tile size */
                                                        K_Arg("In", KER_ARG_TILE_H),						/* Total input dim */
                                                        K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0),		/* Output tile size */
                                                        BindKExpr("UB"),					/* Activation upper bound, if ReLUN */
                                                        BindKExpr("LB"),					/* Activation lower bound, if ReLUNM */
                                                        Ker_IteratorIndex(T0),					/* Which tile index */
                                                        DynamicQuantization ? K_Arg("WScales", KER_ARG_TILE) : AT_IGNORE_ARG_BINDING /* WScales tile */
						)
					),
                                        (ActKerName==0)?AT_NO_CALL:
					Call(ActKerName, LOC_LOOP_EPILOG,
                                		CABindings
		        		)
				),
		                KArgs
			);
		}
	}

	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                if (NLines)
		AddKernelArgDimExplicit(Name, "In", FloatType, 3, Abs(NLines), InDim, Abs(Ds));
                else
		AddKernelArgDimExplicit(Name, "In", FloatType, 2, InDim, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Filter", FilterType, 3, OutDim, InDim, Abs(Fs));
		AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, OutDim, Abs(Ds));
                if (NLines)
		AddKernelArgDimExplicit(Name, "Out", FloatType, 3, Abs(NLines), OutDim, Abs(Ds));
                else
		AddKernelArgDimExplicit(Name, "Out", FloatType, 2, OutDim, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
	}
	return Kernel;
}

/*********************************************************************************************************************************************************************
 	Generator for SoftMax layers 

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation), Def=(TILE_HOR)

		Dim:		Number of inputs

		SoftMaxOper:	Should always be KOP_SOFTMAX

		Signature:	Name(In, Out)

	CNN_SoftMax_fp16
                Input and output are assumed to fit within given shared L1 memory. Dim is partitionned into subsets of inputs and each subset is given to
                a different code. By definition Output contains value is the [0.0 .. 1.0] range with sum(Output)=1.0. Results are always represented in Q15
                if DataSize is half word or in Q7 is DataSize is byte while for Input the point position must be provided (Norm)
	
*********************************************************************************************************************************************************************/

static Kernel_T *CNN_SoftMax2D_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int Feat,
	int Dim,

	KernelOper_T SoftMaxOper
	)

{
	int ParFeat = 0;
	int F = O_FLOAT;
	KernelOper_T KernelOper = CNN_CompositeKernel(SoftMaxOper, KOP_NONE, KOP_NONE);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
        }
        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	char *SoftMaxKerName = CNN_FindMatchingKernelAttr(SoftMaxOper, KOP_NONE, ParFeat, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);

	if (SoftMaxKerName==0) GenTilingError("CNN_SoftMax_fp16 Kernel: %s, Can't find a matching basic kernel, warning 16 bits output only, Q15 output", Name);

	LayerOp += Feat*Dim;
	LayerBandwidth += (int64_t) Feat*(Dim*Abs(Ds) + Dim*Abs(Ds));
        Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(1, IterTiledSpace(T0)),
                TILE_HOR,
                CArgs(2,
                      TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In"),
                      TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out")
                     ),
                Calls(1,
			Call(SoftMaxKerName, LOC_LOOP,
				Bindings(4,
					K_Arg("In", KER_ARG_TILE),	/* Input tile */
					K_Arg("In", KER_ARG_TILE_H), /* Number of features in this tile */
					K_Arg("In", KER_ARG_TILE_W),	/* Number of inputs */
					K_Arg("Out", KER_ARG_TILE)	/* Output tile */
				)
			)
		),
                KerArgs(2,
                        KerArg("In",  KerArgSpace(1,T0), F|OBJ_IN_DB,  Dim, Feat, Abs(Ds), 0, 0, 8, "In"),
                        KerArg("Out", KerArgSpace(1,T0), F|OBJ_OUT_DB, Dim, Feat, Abs(Ds), 0, 0, 0, "Out")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", FloatType,  3, Feat, Dim, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 3, Feat, Dim, Abs(Ds));
	}
	return Kernel;
}


/*********************************************************************************************************************************************************************
 	Generator for Matrix Addition layers 

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)

		InFeat:		Number of input features
		OutFeat:	Number of input features, should always be equal to InFeat
		Width:		Width of a given feature
		Height:		Height of a given feature

		AddMatOper:	Should always be KOP_MATADD
		ActOper	Optional activation function: KOP_RELU or KOP_NONE for no activation

		Signature:	Name(In1, In2, Out)

	CNN_MatAddAct_fp16
	
*********************************************************************************************************************************************************************/


static Kernel_T *CNN_MatAddAct_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int InFeat,
	int OutFeat,
	int Width,
	int Height,

	KernelOper_T AddMatOper,
	KernelOper_T ActOper
)

{
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int ParFeat = 1;
	unsigned char Compressed[4] = {0, 0, 0, 0};
	float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
	ArgType_T FloatType = ARG_FLOAT;
	int LBSet = 0;

	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	int F = O_FLOAT;
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
	KernelOper_T KernelOper = CNN_CompositeKernel(AddMatOper, ActOper, KOP_NONE);

	if (AddMatOper != KOP_MATADD) GenTilingError("CNN_MatAddAct_fp16 Kernel: %s, AddMatOper should be KOP_MATADD", Name);

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	char *MatAddKerName = CNN_FindMatchingKernelAttr(AddMatOper, ActOper, ParFeat, FAttr, Ds, Ds, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
	// if (MatAddKerName==0) GenTilingError("CNN_MatAdd Kernel: %s, Can't find a matching basic kernel", Name);

	char *ActKerName = 0;
	if (ActOper != KOP_NONE && !MatAddKerName) {
                MatAddKerName = CNN_FindMatchingKernelAttr(AddMatOper, KOP_NONE, ParFeat, FAttr, Ds, Ds, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
		ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, Ds, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
		if ((ActKerName==0) || (MatAddKerName==0)) GenTilingError("CNN_MatAdd Kernel: %s, Can't find a matching activation basic kernel", Name);
	}

	LayerOp += OutFeat * Width * Height;
	LayerBandwidth += Width*Height*Abs(Ds)*InFeat;
	LayerBandwidth += Width*Height*Abs(Ds)*InFeat;
	LayerBandwidth += Width*Height*Abs(Ds)*OutFeat;

	Object_T **KA = AllocateKerArgs(3);
	int KAIdx=0;
	KA[KAIdx++] = Compressed[0]?
	        KerArgC("In1", KerArgSpace(2,D0,T0), F|O_IN|O_DB|O_CONST, Width, Height,  Abs(Ds), LUTInfo(Compressed[0]&0x7f, 2, Compressed[0]&0x80), 0, 0, 0, "In1"):
	        KerArg ("In1", KerArgSpace(2,D0,T0), F|O_IN|O_DB,         Width, Height,  Abs(Ds),                                                     0, 0, 0, "In1");
	KA[KAIdx++] = Compressed[1]?
		KerArgC("In2", KerArgSpace(2,D0,T0), F|O_IN|O_DB|O_CONST, Width, Height,  Abs(Ds), LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80), 0, 0, 0, "In2"):
		KerArg ("In2", KerArgSpace(2,D0,T0), F|O_IN|O_DB,         Width, Height,  Abs(Ds),                                                     0, 0, 0, "In2");
	KA[KAIdx++] = KerArg("Out",  KerArgSpace(2,D0,T0), F|O_OUT|O_DB,  Width, Height,  Abs(Ds), 0, 0, 0, "Out");


        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));
        Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(2, IterParSpace(D0, InFeat, 8), IterTiledSpace(T0)),
                TileOrientation,
                CArgs(3,
                      TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In1"),
                      TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In2"),
                      TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out")
                     ),
                Calls(2,
			Call(MatAddKerName, LOC_LOOP,
				Bindings(6,
					K_Arg("In1", KER_ARG_TILE),			/* First input tile */
					K_Arg("In2", KER_ARG_TILE),			/* Second input tile */
					K_Arg("Out", KER_ARG_TILE),			/* Output tile */
					K_Arg("In1", KER_ARG_TILE_W),			/* Input tile width */
					K_Arg("In1", KER_ARG_TILE_H),			/* Input tile height */
					K_ArgPar("In1", KER_ARG_PARTILE_SIZE, D0)	/* Number of Matrices involved */
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_LOOP,
                             	Bindings(7,
                               		K_Arg("Out", KER_ARG_TILE),                                     /* Input tile */
                                      	K_Arg("Out", KER_ARG_TILE),                                     /* Output tile */
                                       	ParFeat?K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0):Imm(1),       /* Number of features in this tile */
                                       	K_Arg("Out", KER_ARG_TILE_W),                                   /* Tile width */
                                       	K_Arg("Out", KER_ARG_TILE_H),                                   /* Tile height */
					BindKExpr("UB"),						/* Activation upper bound, if ReLUN */
					BindKExpr("LB")							/* Activation lower bound, if ReLUNM */
                                	)
		        	)
		),
		KA
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In1", FloatType, 4, InFeat,  Height, Width, Abs(Ds));
		AddKernelArgDimExplicit(Name, "In2", FloatType, 4, InFeat,  Height, Width, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 4, OutFeat, Height, Width, Abs(Ds));

		AT_PrepareForTest(Name,
				  (v4s) {2, 2, 0, 2},
				  (v4s) {0,0,0,0},
				  InFeat, OutFeat, Width, Height,
				  0,0, 0,0, 0,0, (v4s) 0,
				  0,0, 0,0, 0,0, (v4s) 0,
				  KernelOper,
				  0, 0);
	}
	return Kernel;
}

/*********************************************************************************************************************************************************************
    Generator for Channel Padded Matrix Addition layers with input scale adjustment (tensor centric), output scaling (tensor centric) and optional activation

    Template:
        Name:       Name of the generated user kernel
        Ctrl:       Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)

        Feat:       Number of features
        Width:      Width of a given feature
        Height:     Height of a given feature
        PadTop:     Top channel padding added to InIdxPaddedIn
        PadBot:     Bottom channel padding added to InIdxPaddedIn
        IdxPaddedIn:    Which input is padded

        AddMatOper: Should always be KOP_MATADD
        ActOper:    Optional activation
        Signature:  Name(In1, In2, Out, Infos, InfosPad)

    CNN_MatAddPaddedAct_fp16

*********************************************************************************************************************************************************************/

int CNN_MatAddPaddedAct_fp16(
        char *Name,
        CNN_GenControl_T *Ctrl,

        int Feat,
        int Width,
        int Height,
        int PadTop,
        int PadBot,
        int IdxPaddedIn,

        KernelOper_T AddMatOper,
        KernelOper_T ActOper
)

{
        if (PadBot == 0 && PadTop == 0) return CNN_MatAddAct_fp16(Name, Ctrl, Feat, Feat, Width, Height, AddMatOper, ActOper);
        if (PadTop + PadBot > Feat) GenTilingError("int CNN_MatAddPaddedAct_fp16 Kernel: %s, Padding exceeds channel size", Name);
        int FeatBody = Feat - PadTop - PadBot;
        int Ok = 1;

	ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
        }
        int Ds = GetDataSize(FloatType);

        unsigned long long int LayerOp = 0;
        unsigned long long int LayerBandwidth = 0;
        LayerOp += (Feat-PadTop-PadBot) * Width * Height;
        LayerBandwidth += Width*Height*Abs(Ds)*(Feat);        // In1
        LayerBandwidth += Width*Height*Abs(Ds)*(Feat-PadTop-PadBot);  // In2
        LayerBandwidth += Width*Height*Abs(Ds)*(Feat);        // Out

        OpenKernelGroup(Name);
        char *TopName = NULL, *BotName = NULL, *BodyName = NULL;
        if (PadTop && ActOper != KOP_NONE) {
                Ok = Ok && CNN_Act_fp16(TopName = AppendNames(Name, "PadTop"), Ctrl, PadTop, Width, Height, ActOper);
        }
        Ok = Ok && CNN_MatAddAct_fp16(BodyName = AppendNames(Name, "Body"), Ctrl, FeatBody, FeatBody, Width, Height, AddMatOper, ActOper);
        if (PadBot && ActOper != KOP_NONE) {
                Ok = Ok && CNN_Act_fp16(BotName = AppendNames(Name, "PadBot"), Ctrl, PadBot, Width, Height, ActOper);
        }
        CloseKernelGroupNoMerge();
        if (Ok==0) return 0;

        int A = 0;
        CKernel_Arg_T **GroupCArgs = AllocateCArgs(3);
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In1");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In2");
        GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out");
        char *PaddedInput    = IdxPaddedIn==0?"In1":"In2";
        char *NonPaddedInput = IdxPaddedIn==0?"In2":"In1";
        A = 0;
        CKernelCall_T **GroupCCalls;
        GroupCCalls = AllocateCalls(1+((PadTop!=0 && ActOper != KOP_NONE)?1:0)+((PadBot!=0 && ActOper != KOP_NONE)?1:0));
        if (PadTop && ActOper != KOP_NONE) {
                GroupCCalls[A++] = UserKernelCall(TopName, LOC_GROUP,
                        Bindings(2,
                                C_Arg(PaddedInput),
                                C_Arg("Out")
                                )
                        );
                GroupCCalls[A++] = UserKernelCall(BodyName, LOC_GROUP,
                        Bindings(3,
                                IdxPaddedIn==0?KG_ArgOper("In1", '+', PadTop*Width*Height*2):C_Arg("In1"),
                                IdxPaddedIn==0?C_Arg("In2"):KG_ArgOper("In2", '+', PadTop*Width*Height*2),
                                KG_ArgOper("Out", '+', PadTop*Width*Height*2)
                                )
                        );
        } else {
                GroupCCalls[A++] = UserKernelCall(BodyName, LOC_GROUP,
                        Bindings(3,
                                C_Arg("In1"),
                                C_Arg("In2"),
                                C_Arg("Out")
                                )
                        );
        }
        if (PadBot && ActOper != KOP_NONE) {
                GroupCCalls[A++] = UserKernelCall(BotName, LOC_GROUP,
                        Bindings(2,
                                KG_ArgOper(PaddedInput, '+', (PadTop + FeatBody)*Width*Height*2),
                                KG_ArgOper("Out", '+', (PadTop + FeatBody)*Width*Height*2)
                                )
                        );
        }
        A = 0;
        int Sz  = Feat*Width*Height;
        int Sz2 = Width*Height*(Feat-PadTop-PadBot);
        Object_T **GroupKerArgs = AllocateKerArgs(3);
        GroupKerArgs[A++] = KerGroupArg("In1", O_IN,  Sz,  2, "In1");
        GroupKerArgs[A++] = KerGroupArg("In2", O_IN,  Sz2, 2, "In2");
        GroupKerArgs[A++] = KerGroupArg("Out", O_OUT, Sz,  2, "Out");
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


/*********************************************************************************************************************************************************************
 	Generator for Matrix Multiplication layers.

	Can be used for 1x1 convolutions with Filters in In1 [OutFeat x InFeat] and Features in In2 [InFeat x W*H]
	When non unit strides are used they apply to In2, produced output is [OutFeat x Floor((W+Scx-1)/Scx)*Floor((H+Scy-1)/Scy)]
	Bias [OutFeat x 1] is added to each individual features

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (ReluN), Def=(6)

		ColM1:		Number of colums for matrix In1, for 1x1 convolution this is InFeat
		LineM1:		Number of lines for matrix In1, for 1x1 convolution this is OutFeat
		ColM2:		Number of colums for matrix In2, for 1x1 convolution this is W*H
		LineM2:		Number of lines for matrix In2, for 1x1 convolution this is InFeat

		Width		For 1x1 convolution, width of an input feature map
		Height		For 1x1 convolution, height of an input feature map
		Scx:		stride x dimension for In2
		Scy:		stride y dimension for In2

		MatMulOper:	Should always be KOP_MATMUL
		ActOper:	Optionnal Activation (KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU)

		Signature:	Name(In2, In1, Bias, Out)
				Name(In2, In1, Bias, ReLUN, Out)

	CNN_MatMulAct_fp16
	
*********************************************************************************************************************************************************************/

Kernel_T *CNN_MatMulAct_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int NBatches,
	int ColM1,
	int LineM1,
	int ColM2,
	int LineM2,

	int Width,
	int Height,
	int Scx,
	int Scy,

        KernelOper_T MatMulOper,
        KernelOper_T ActOper,
        int InvertInputs
)

{
	int Log = 1;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int F = O_FLOAT;
	int NeedScx, NeedScy;
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
        int LineO = LineM1, ColO = ColM2;
	float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
	int ConsT0 = Scx;
	int Nbuff;
	int NoBias = (MatMulOper == KOP_MATMUL_NOBIAS || MatMulOper == KOP_MATMUL_NOBIAS_TRANSPOSED);
        int SAxis = (MatMulOper == KOP_MATMUL)?LineO:ColO;
	int Transposed = (MatMulOper == KOP_MATMUL_TRANSPOSED);
        int TA = (MatMulOper == KOP_MATMUL)?T0:T1;
        int TB = (MatMulOper == KOP_MATMUL)?T1:T0;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
	int LBSet = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	if (!(MatMulOper == KOP_MATMUL) && !(MatMulOper == KOP_MATMUL_TRANSPOSED) && !(MatMulOper == KOP_MATMUL_NOBIAS) && !(MatMulOper == KOP_MATMUL_NOBIAS_TRANSPOSED)) GenTilingError("CNN_MatMulAct_fp16 Kernel: %s, MatMulOper should be KOP_MATMUL or KOP_MATMUL_TRANSPOSED or KOP_MATMUL_NOBIAS or KOP_MATMUL_NOBIAS_TRANSPOSED", Name);

	if (!(ActOper == KOP_NONE  || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
		GenTilingError("CNN_MatMulAct_fp16 Kernel: %s, ActOper should be KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

	KernelOper_T KernelOper = CNN_CompositeKernel(MatMulOper, ActOper, KOP_NONE);
	if (ColM1 != LineM2) GenTilingError("CNN_MatMulAct_fp16: %s, Incorrect input matrices dimensions for a matrix multiplication: [%d x %d]*[%d x %d]", Name, LineM1, ColM1, LineM2, ColM2);
	if (Width==0||Height==0) {
		Width = ColM2; Height=1; Scx = 1; Scy = 1;
	}
	if ((Width*Height) != ColM2) GenTilingError("CNN_MatMulAct_fp16: %s, ColM2: %d should always be equal to Width: %d * Height: %d", Name, ColM2, Width, Height);

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	char *MatMulKerName = CNN_FindMatchingKernelAttr(MatMulOper, ActOper, 1, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,Scx,Scy, 0,0,0,0, &NeedScx, &NeedScy, 0);

	char *ActKerName = 0;
	if (ActOper != KOP_NONE && MatMulKerName == 0) {
		MatMulKerName = CNN_FindMatchingKernelAttr(MatMulOper, KOP_NONE, 1, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,Scx,Scy, 0,0,0,0, &NeedScx, &NeedScy, 0);
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_MatMulAct_fp16_Internal: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, Ds, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_MatMulAct_fp16_Internal Kernel: %s, Can't find a matching activation basic kernel", Name);
                }
	} 
	if (MatMulKerName==0) GenTilingError("CNN_MatMulAct_fp16 Kernel: %s, Can't find a matching basic kernel", Name);

	int ColFirst = ((LineM1*ColM1)<(LineM2*ColM2));

	Nbuff = 4;

	ColO = ((Width+Scx-1)/Scx) * ((Height+Scy-1)/Scy);
	LayerOp += NBatches*ColM1*ColO*LineM1;
	LayerBandwidth += NBatches*LineM1*(ColM1*ColM2*(Abs(Ds)+Abs(Ds)));
	LayerBandwidth += NBatches*LineM1*ColM2*Abs(Ds);
	LayerBandwidth += LineM1*Abs(Ds);

	if (Scy!=1) ConsT0 = Width*Scy; else ConsT0 = 2;
	
	if (Log) {
		GenTilingDebug("CNN_MatMulAct_fp16: %s\n", Name);
		GenTilingDebug("In1  => W: %4d, H: %4d\n", ColM1, LineM1);
		GenTilingDebug("In2  => W: %4d, H: %4d, w: %4d, h: %4d, Sx: %1d, Sy: %1d\n", ColM2, LineM2, Width, Height, Scx, Scy);
		GenTilingDebug("Out  => W: %4d, H: %4d => %s\n", ColO, LineO, ColFirst?"Column first":"Line First");
		if (MatMulKerName) GenTilingDebug("%20s: %s\n", "MatMulKerName", MatMulKerName);
		if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Act: %s\n", CNN_KernelOperImage(ActOper));
		// GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	int ObjCons = !Transposed?OBJ_CONSTRAINTS_TILE_VER:0;
	if (Transposed) {
		LineM2 = ColM2; ColM2 = ColM1;
	}

	CKernel_Arg_T **KCArgs = AllocateCArgs(3 + (NoBias?0:1) + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  InvertInputs?"In2":"In1");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  InvertInputs?"In1":"In2");
	if (!NoBias)
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Bias");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  "Out");

	Object_T **KArgs = AllocateKerArgs(3 + (Transposed?0:1) + (NoBias?0:1) + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
	if (ColFirst) {
		if (!Transposed)
		KArgs[Ka++] = KerArg("KerBuff",KerArgSpace(1, T1), F|O_BUFF|O_NTILED,    Nbuff*ColM1,1,  Abs(Ds),  0, 0,                                                0, 0);
		KArgs[Ka++] = Compressed[0]?
			      KerArgC("In1",   (NBatches>1)?KerArgSpace(2,D0,T0):KerArgSpace(1,T0), F|O_IN|O_DB|O_CONST, ColM1,  LineM1, Abs(Ds),   LUTInfo(Compressed[0]&0x7f, 2, Compressed[0]&0x80),
												                   0, OBJ_CONSTRAINTS_PAD_REM,                           8, "In1"):
			      KerArg("In1",    (NBatches>1)?KerArgSpace(2,D0,T0):KerArgSpace(1,T0), F|O_IN|O_DB,         ColM1,  LineM1, Abs(Ds),   0, OBJ_CONSTRAINTS_PAD_REM,                           8, "In1");
		KArgs[Ka++] = Compressed[1]?
			      KerArgC("In2",   (NBatches>1)?KerArgSpace(2,D0,T1):KerArgSpace(1,T1), F|O_IN|O_DB|O_CONST, ColM2,  LineM2, Abs(Ds),   LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),
												                   0, ObjCons|OBJ_CONSTRAINTS_PAD_REM,		     ConsT0, "In2"):
			      KerArg("In2",    (NBatches>1)?KerArgSpace(2,D0,T1):KerArgSpace(1,T1), F|O_IN|O_DB|O_CONST, ColM2,  LineM2, Abs(Ds),   0, ObjCons|OBJ_CONSTRAINTS_PAD_REM,		     ConsT0, "In2");
		if (!NoBias)
		KArgs[Ka++] = KerArg("Bias",   KerArgSpace(1, TA), F|O_IN|O_DB|O_CONST,      1,  SAxis,  Abs(Ds),  0, OBJ_CONSTRAINTS_PAD_REM,                          0, "Bias");
		KArgs[Ka++] = KerArg("Out",    (NBatches>1)?KerArgSpace(2,D0,T1):KerArgSpace(1, T1), F|O_OUT|O_DB,          ColO,  LineO,  Abs(Ds),  0, OBJ_CONSTRAINTS_TILE_VER|OBJ_CONSTRAINTS_PAD_REM, 0, "Out");
	} else {
		if (!Transposed)
		KArgs[Ka++] = KerArg("KerBuff",KerArgSpace(1, T0), F|O_BUFF|O_NTILED,    Nbuff*ColM1,1,  Abs(Ds),  0, 0,                                                0, 0);
		KArgs[Ka++] = Compressed[0]?
			      KerArgC("In1",   (NBatches>1)?KerArgSpace(2,D0,T1):KerArgSpace(1,T1), F|O_IN|O_DB|O_CONST,  ColM1,  LineM1, Abs(Ds),  LUTInfo(Compressed[0]&0x7f, 2, Compressed[0]&0x80),
				   									           0, OBJ_CONSTRAINTS_PAD_REM,                          8, "In1"):
			      KerArg("In1",    (NBatches>1)?KerArgSpace(2,D0,T1):KerArgSpace(1,T1), F|O_IN|O_DB,          ColM1,  LineM1, Abs(Ds),  0, OBJ_CONSTRAINTS_PAD_REM,                          8, "In1");
		KArgs[Ka++] = Compressed[1]?
			      KerArgC("In2",   (NBatches>1)?KerArgSpace(2,D0,T0):KerArgSpace(1,T0), F|O_IN|O_DB|O_CONST,  ColM2,  LineM2, Abs(Ds),  LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),
													           0, ObjCons|OBJ_CONSTRAINTS_PAD_REM, 	     ConsT0, "In2"):
   			      KerArg("In2",    (NBatches>1)?KerArgSpace(2,D0,T0):KerArgSpace(1,T0), F|O_IN|O_DB|O_CONST,  ColM2,  LineM2, Abs(Ds),  0, ObjCons|OBJ_CONSTRAINTS_PAD_REM, 	     ConsT0, "In2");
		if (!NoBias)
		KArgs[Ka++] = KerArg("Bias",   KerArgSpace(1, TB), F|O_IN|O_DB|O_CONST,      1,  SAxis,  Abs(Ds),  0, OBJ_CONSTRAINTS_PAD_REM,                          0, "Bias");
		KArgs[Ka++] = KerArg("Out",    (NBatches>1)?KerArgSpace(2,D0,T1):KerArgSpace(1, T1), F|O_OUT|O_DB,          ColO,  LineO,  Abs(Ds),  0, OBJ_CONSTRAINTS_PAD_REM,                          0, "Out");
	}
        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 		/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);		/* Output tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);		/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);		/* Tile width */
		CABindings[CAbind++] = Imm(1);					/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}

	Kernel_T *Kernel = UserKernel(Name,
		(NBatches>1)?
		KernelIterSpace(3, IterFixedSpace(D0, NBatches), IterTiledSpace(T1), IterTiledSpace(T0)):
		KernelIterSpace(2, IterTiledSpace(T1), IterTiledSpace(T0)),
                TILE_HOR,
		KCArgs,
		Calls(2,
			Call(MatMulKerName, LOC_LOOP,
				Bindings(17,
					K_Arg("In1",  KER_ARG_TILE), K_Arg("In1",  KER_ARG_TILE_W), K_Arg("In1",  KER_ARG_TILE_H),
					K_Arg("In2",  KER_ARG_TILE), Transposed?K_Arg("In2",  KER_ARG_TILE_H):K_Arg("In2",  KER_ARG_TILE_W),
					!NoBias?K_Arg("Bias", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("Out",  KER_ARG_TILE),  K_Arg("Out", KER_ARG_TILE_W),
					K_Arg(ColFirst?"In1":"In2",  KER_ARG_TILE_BASE),
					!Transposed?K_Arg("KerBuff", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					Imm(ColFirst),
					NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,
					NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,
					(NeedScx||NeedScy)?Imm(Width):AT_IGNORE_ARG_BINDING,
					(NeedScx||NeedScy)?Imm(Height):AT_IGNORE_ARG_BINDING,
					BindKExpr("UB"),
					BindKExpr("LB")
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_LOOP,
                             	CABindings)
		),
		KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In1", FloatType, 4, NBatches, LineM1, ColM1, Abs(Ds));
		AddKernelArgDimExplicit(Name, "In2", FloatType, 5, NBatches, LineM2, Height, Width, Abs(Ds));
		if (!NoBias)
                AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, SAxis, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 4, NBatches, LineO, ColO, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
		AT_PrepareForTest(Name,
			  	(v4s) {2, 2, 2, 2},
			  	(v4s) {0,0,0,0},
			  	ColM1, LineM1, ColM2, LineM2,
			  	0,0, Scx,Scy, 0,0, (v4s) Width,
			  	0,0, 0,0, 0,0, (v4s) Height,
			  	KernelOper,
			  	0, 0);
	}
	return Kernel;
}

Kernel_T *CNN_MatMulActPar_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int ColM1,
	int LineM1,
	int ColM2,
	int LineM2,

	int Width,
	int Height,
	int Scx,
	int Scy,

        KernelOper_T MatMulOper,
        KernelOper_T ActOper,
        int InvertInputs
)

{
	int Log = 1;
        int ParFeat = 2;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int F = O_FLOAT;
	int NeedScx, NeedScy;
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
        int LineO = LineM1, ColO = ColM2;
	float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
	int ConsT0 = Scx;
	int Nbuff;
	int NoBias = (MatMulOper == KOP_MATMUL_NOBIAS || MatMulOper == KOP_MATMUL_NOBIAS_TRANSPOSED);
        int SAxis = (MatMulOper == KOP_MATMUL)?LineO:ColO;
	int Transposed = (MatMulOper == KOP_MATMUL_TRANSPOSED) || (MatMulOper == KOP_MATMUL_NOBIAS_TRANSPOSED);
        int BiasAx = Transposed ? D1 : D0;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
	int LBSet = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	if (!(MatMulOper == KOP_MATMUL) && !(MatMulOper == KOP_MATMUL_TRANSPOSED) && !(MatMulOper == KOP_MATMUL_NOBIAS) && !(MatMulOper == KOP_MATMUL_NOBIAS_TRANSPOSED)) GenTilingError("CNN_MatMulAct_fp16 Kernel: %s, MatMulOper should be KOP_MATMUL or KOP_MATMUL_TRANSPOSED or KOP_MATMUL_NOBIAS or KOP_MATMUL_NOBIAS_TRANSPOSED", Name);

	if (!(ActOper == KOP_NONE  || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
		GenTilingError("CNN_MatMulAct_fp16 Kernel: %s, ActOper should be KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

	if (ColM1 != LineM2) GenTilingError("CNN_MatMulAct_fp16: %s, Incorrect input matrices dimensions for a matrix multiplication: [%d x %d]*[%d x %d]", Name, LineM1, ColM1, LineM2, ColM2);
	if (Width==0||Height==0) {
		Width = ColM2; Height=1; Scx = 1; Scy = 1;
	}
	if ((Width*Height) != ColM2) GenTilingError("CNN_MatMulAct_fp16: %s, ColM2: %d should always be equal to Width: %d * Height: %d", Name, ColM2, Width, Height);

        if (ParFeat == 2) {
                /* Not set by the user */
                ParFeat = LineM1 < 8 ? 0 : 1;
        }
        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	char *MatMulKerName = CNN_FindMatchingKernelAttr(MatMulOper, ActOper, ParFeat, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,Scx,Scy, 0,0,0,0, &NeedScx, &NeedScy, 0);
	char *ActKerName = 0;
	if (ActOper != KOP_NONE && MatMulKerName == 0) {
		MatMulKerName = CNN_FindMatchingKernelAttr(MatMulOper, KOP_NONE, ParFeat, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,Scx,Scy, 0,0,0,0, &NeedScx, &NeedScy, 0);
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_MatMulAct_fp16_Internal: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, Ds, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_MatMulAct_fp16_Internal Kernel: %s, Can't find a matching activation basic kernel", Name);
                }
	} 
	if (MatMulKerName==0) GenTilingError("CNN_MatMulAct_fp16 Kernel: %s, Can't find a matching basic kernel", Name);

	int ColFirst = ((LineM1*ColM1)<(LineM2*ColM2));

        Nbuff = 4 * (ParFeat ? 1 : 8);

	ColO = ((Width+Scx-1)/Scx) * ((Height+Scy-1)/Scy);
	LayerOp += ColM1*ColO*LineM1;
	LayerBandwidth += LineM1*(ColM1*ColM2*(Abs(Ds)+Abs(Ds)));
	LayerBandwidth += LineM1*ColM2*Abs(Ds);
	LayerBandwidth += LineM1*Abs(Ds);

	if (Scy!=1) ConsT0 = Width*Scy; else ConsT0 = 2;
	
	if (Log) {
		GenTilingDebug("CNN_MatMulAct_fp16: %s\n", Name);
		GenTilingDebug("In1  => W: %4d, H: %4d\n", ColM1, LineM1);
		GenTilingDebug("In2  => W: %4d, H: %4d, w: %4d, h: %4d, Sx: %1d, Sy: %1d\n", ColM2, LineM2, Width, Height, Scx, Scy);
		GenTilingDebug("Out  => W: %4d, H: %4d => %s\n", ColO, LineO, ColFirst?"Column first":"Line First");
		if (MatMulKerName) GenTilingDebug("%20s: %s\n", "MatMulKerName", MatMulKerName);
		if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Act: %s\n", CNN_KernelOperImage(ActOper));
		// GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	int ObjCons = !Transposed?OBJ_CONSTRAINTS_TILE_VER:0;
	// if (Transposed) {
	// 	LineM2 = ColM2; ColM2 = ColM1;
	// }

	CKernel_Arg_T **KCArgs = AllocateCArgs(3 + (NoBias?0:1) + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  InvertInputs?"In2":"In1");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  InvertInputs?"In1":"In2");
	if (!NoBias)
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Bias");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  "Out");

	Object_T **KArgs = AllocateKerArgs(3 + (Transposed?0:1) + (NoBias?0:1) + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;

        if (!Transposed)
        KArgs[Ka++] =   KerArg("KerBuff",KerArgSpace(1,T0), F|O_BUFF|O_NTILED, Nbuff*ColM1,1, Abs(Ds),  0, 0,                                               0, 0);
        KArgs[Ka++] = Compressed[0]?
                        KerArgC("In1",   KerArgSpace(2,D0,T0), F|O_IN|O_DB,         ColM1, 1, Abs(Ds),  LUTInfo(Compressed[0]&0x7f, 2, Compressed[0]&0x80), 0, 0, 0, "In1"):
                        KerArg("In1",    KerArgSpace(2,D0,T0), F|O_IN|O_DB,         ColM1, 1, Abs(Ds),                                                      0, 0, 0, "In1");
        if (Transposed) {
        KArgs[Ka++] = Compressed[1]?
                        KerArgC("In2",   KerArgSpace(2,D1,T0), F|O_IN|O_DB,         ColM1, 1, Abs(Ds),  LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80), 0, 0,	0, "In2"):
                        KerArg("In2",    KerArgSpace(2,D1,T0), F|O_IN|O_DB,         ColM1, 1, Abs(Ds),                                                      0, 0, 0, "In2");
        } else {
        KArgs[Ka++] = Compressed[1]?
                        KerArgC("In2",   KerArgSpace(2,T0,D1), F|O_IN|O_DB,         ColM1, 1, Abs(Ds),  LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80), 0, 0,	0, "In2"):
                        KerArg("In2",    KerArgSpace(2,T0,D1), F|O_IN|O_DB,         ColM1, 1, Abs(Ds),                                                      0, 0, 0, "In2");
        }
        if (!NoBias)
        KArgs[Ka++] =   KerArg("Bias",   KerArgSpace(1,BiasAx), F|O_IN|O_DB|O_CONST,    1, 1, Abs(Ds),  0,                                                0, 0, "Bias");
        KArgs[Ka++] =   KerArg("Out",    KerArgSpace(2,D0,D1), F|O_OUT|O_DB,            1, 1, Abs(Ds),  0, OBJ_CONSTRAINTS_TILE_VER|OBJ_CONSTRAINTS_PAD_REM, 0, "Out");

        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 		/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);		/* Output tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);		/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);		/* Tile width */
		CABindings[CAbind++] = Imm(1);					/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}

        int D0D1 = ColFirst;
	Kernel_T *Kernel = UserKernel(Name,
		D0D1?
                KernelIterSpace(3, IterParSpace(D0, LineM1, 16), IterTiledSpace(T0), IterParSpace(D1, ColM2, 2)):
                KernelIterSpace(3, IterParSpace(D1, ColM2, 2), IterTiledSpace(T0), IterParSpace(D0, LineM1, 16)),
                TILE_HOR,
		KCArgs,
		Calls(2,
			Call(MatMulKerName, D0D1?LOC_D1:LOC_D0,
				Bindings(17,
					K_Arg("In1",  KER_ARG_TILE),
                                        K_Arg("In1",  KER_ARG_TILE_W),
                                        K_ArgPar("In1", KER_ARG_PARTILE_SIZE, D0),
					K_Arg("In2",  KER_ARG_TILE),
                                        K_ArgPar("In2", KER_ARG_PARTILE_SIZE, D1),
                                        // Transposed?K_Arg("In2",  KER_ARG_TILE_H):K_Arg("In2",  KER_ARG_TILE_W),
					!NoBias?K_Arg("Bias", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("Out",  KER_ARG_TILE),
                                        K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1),
                                        // K_Arg("Out", KER_ARG_TILE_W),
					K_Arg(ColFirst?"In1":"In2",  KER_ARG_TILE_BASE),
					!Transposed?K_Arg("KerBuff", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					Imm(ColFirst),
					NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,
					NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,
					(NeedScx||NeedScy)?Imm(Width):AT_IGNORE_ARG_BINDING,
					(NeedScx||NeedScy)?Imm(Height):AT_IGNORE_ARG_BINDING,
					BindKExpr("UB"),
					BindKExpr("LB")
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, D0D1?LOC_D1:LOC_D0, CABindings)
		),
		KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In1", FloatType, 3, LineM1, ColM1, Abs(Ds));
		AddKernelArgDimExplicit(Name, "In2", FloatType, 4, LineM2, Height, Width, Abs(Ds));
		if (!NoBias)
                AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, SAxis, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 3, LineO, ColO, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
	}
	return Kernel;
}

/*********************************************************************************************************************************************************************
 	Generator for Matrix Multiplication layers. Special form to handle small form factor In1 (InFeat x OutFeat)

	Can be used for 1x1 convolutions with Filters in In1 [OutFeat x InFeat] and Features in In2 [InFeat x W*H]
	When non unit strides are used they apply to In2, produced output is [OutFeat x Floor((W+Scx-1)/Scx)*Floor((H+Scy-1)/Scy)]
	Bias [OutFeat x 1] is added to each individual features
	Line x Col sum of products are evaluated on 32 bits therefore, when used for 1x1 convolution, this generator is equivalent to KOP_CONV_DP
	This generator assumes that the whole In1 and Bias can be accomodated into shared L1. Expecting to be used for us to 32 InFeat x 32 OutFeat

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (ReluN), Def=(6)

		ColM1:		Number of colums for matrix In1, for 1x1 convolution this is InFeat
		LineM1:		Number of lines for matrix In1, for 1x1 convolution this is OutFeat
		ColM2:		Number of colums for matrix In2, for 1x1 convolution this is W*H
		LineM2:		Number of lines for matrix In2, for 1x1 convolution this is InFeat

		Width		For 1x1 convolution, width of an input feature map
		Height		For 1x1 convolution, height of an input feature map
		Scx:		stride x dimension for In2
		Scy:		stride y dimension for In2

        	MatMulOper	Should always be KOP_MATMUL_SM1
        	ActOper		Optionnal Activation (KOP_RELU, KOP_RELUN, KOP_SWISH, KOP_SIGMOID, KOP_TANH, KOP_LEAKYRELU)

		Signature:	Name(In2, In1, Bias, Out)

	CNN_MatMulSmallM1Act_fp16
	
*********************************************************************************************************************************************************************/

Kernel_T *CNN_MatMulSmallM1Act_fp16_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int ColM1,
	int LineM1,
	int ColM2,
	int LineM2,

	int Width,
	int Height,
	int Scx,
	int Scy,

        KernelOper_T MatMulOper,
        KernelOper_T ActOper
)

{
	int Log = 1;
	Tile_Orientation_T TileOrientation = TILE_VER;
	int NeedScx, NeedScy;
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
        int LineO = LineM1, ColO = ColM2;
	float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
	      LB = 0.0;
	int ConsT0 = Scx;
	int TileCons = 8;
	int F = O_FLOAT;

	CNN_ExtraActivationArgs_T * ExtraArgs = 0;
        char * CustomActKerName = 0;

	unsigned char Compressed[4] = {0, 0, 0, 0};
	int LBSet = 0;

        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}
	if (!(MatMulOper == KOP_MATMUL_SM1)) GenTilingError("CNN_MatMulSmallM1Act_fp16 Kernel: %s, MatMulOper should be KOP_MATMUL_SM1_fp16", Name);

	if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_SIGMOID || ActOper == KOP_TANH || ActOper == KOP_SWISH || ActOper == KOP_HSIGMOID || ActOper == KOP_HTANH || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU))
		GenTilingError("CNN_MatMulSmallM1Act_fp16 Kernel: %s, ActOper should be KOP_NONE, KOP_RELU, KOP_RELUN, KOP_SIGMOID, KOP_TANH, KOP_SWISH, KOP_HSIGMOID, KOP_HTANH, KOP_HSWISH or KOP_RELUN", Name);

	KernelOper_T KernelOper = CNN_CompositeKernel(MatMulOper, ActOper, KOP_NONE);
	if (ColM1 != LineM2) GenTilingError("CNN_MatMulSmallM1Act_fp16: %s, Incorrect input matrices dimensions for a matrix multiplication: [%d x %d]*[%d x %d] %s", Name, LineM1, ColM1, LineM2, ColM2);
	if (Width==0||Height==0) {
		Width = ColM2; Height=1; Scx = 1; Scy = 1;
	} else if (Scy != 1) TileCons = Width*Scy;
	if ((Width*Height) != ColM2) GenTilingError("CNN_MatMulSmallM1Act_fp16: %s, ColM2: %d should always be equal to Width: %d * Height: %d", Name, ColM2, Width, Height);

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	char *MatMulKerName = CNN_FindMatchingKernelAttr(MatMulOper, ActOper, 1, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,1,1, 0,0,0,0, &NeedScx, &NeedScy, 0);
	char *ActKerName = 0;
	if (ActOper != KOP_NONE && MatMulKerName == 0) {
		MatMulKerName = CNN_FindMatchingKernelAttr(MatMulOper, KOP_NONE, 1, FAttr, Ds, Ds, Ds, 0, Ds, 0,0,0,0,Scx,Scy, 0,0,0,0, &NeedScx, &NeedScy, 0);
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_MatMulSmallM1Act_fp16_Internal: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, Ds, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_MatMulSmallM1Act_fp16 Kernel: %s, Can't find a matching activation basic kernel", Name);
                }
	} 
	if (MatMulKerName==0) GenTilingError("CNN_MatMulSmallM1Act_fp16 Kernel: %s, Can't find a matrix multiplication matching basic kernel", Name);

	char *MatTransKerName = CNN_FindMatchingKernel(KOP_MATTRANSP, KOP_NONE, 0, 2, 0, 0, 0, 2, 0,0,0,0,Scx,Scy, 0,0,0,0, &NeedScx, &NeedScy, 0);
	if (MatTransKerName==0) GenTilingError("CNN_MatMulSmallM1Act_fp16 Kernel: %s, Can't find a matrix transpose matching basic kernel", Name);

	ColO = ((Width+Scx-1)/Scx) * ((Height+Scy-1)/Scy);
	LayerOp += ColM1*ColO*LineM1;
	LayerBandwidth += LineM1*(ColM1*ColM2*(Abs(Ds)+Abs(Ds)));
	LayerBandwidth += LineM1*ColM2*Abs(Ds);
	LayerBandwidth += LineM1*Abs(Ds);

	if (Log) {
		GenTilingDebug("CNN_MatMulSmallM1Act_fp16: %s\n", Name);
		GenTilingDebug("In1  => W: %4d, H: %4d\n", ColM1, LineM1);
		GenTilingDebug("In2  => W: %4d, H: %4d, w: %4d, h: %4d, Sx: %1d, Sy: %1d, TileCons: %d\n", ColM2, LineM2, Width, Height, Scx, Scy, TileCons);
		GenTilingDebug("Out  => W: %4d, H: %4d\n", ColO, LineO);
		if (MatMulKerName) GenTilingDebug("%20s: %s\n", "MatMulKerName", MatMulKerName);
		if (MatTransKerName) GenTilingDebug("%20s: %s\n", "MatTransKerName", MatTransKerName);
		if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Act: %s\n", CNN_KernelOperImage(ActOper));
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	CKernel_Arg_T **KCArgs = AllocateCArgs(4 + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  "In2");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  "In1");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Bias");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType),  "Out");

	Object_T **KArgs = AllocateKerArgs(5 + ((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;

	KArgs[Ka++] = Compressed[0]?
		KerArgC("In1",     KerArgSpace(1, T0), F|O_IN|O_BUFF|O_NTILED|O_CONST,  ColM1, LineM1,       Abs(Ds),  LUTInfo(Compressed[0]&0x7f, 2, Compressed[0]&0x80),
														       0, 0, 0, "In1"):
		KerArg("In1",      KerArgSpace(1, T0), F|O_IN|O_BUFF|O_NTILED|O_CONST,  ColM1, LineM1,       Abs(Ds),  0, 0, 0, "In1");
	KArgs[Ka++] = Compressed[1]?
		KerArgC("In2",     KerArgSpace(1, T0), F|O_IN|O_DB|O_CONST,             ColM2, LineM2,       Abs(Ds),  LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80),
													               0, 0, TileCons, "In2"):
		KerArg("In2",      KerArgSpace(1, T0), F|O_IN|O_DB,                     ColM2, LineM2,       Abs(Ds),  0, 0, TileCons, "In2");
	KArgs[Ka++] = KerArg("TransIn2", KerArgSpace(1, T0), F|O_BUFF|O_ONETILE,               ColO, LineM2, Abs(Ds),  0, 0, 0,  "");
	KArgs[Ka++] = KerArg("Bias",     KerArgSpace(1, T0), F|O_BUFF|O_IN|O_NTILED|O_CONST,      1, LineM1, Abs(Ds),  0, 0, 0, "Bias");
	KArgs[Ka++] = KerArg("Out",      KerArgSpace(1, T0), F|O_OUT|O_DB,                     ColO, LineM1, Abs(Ds),  0, 0, 0, "Out");

        UserSymbols(2, US_Float("UB", UB), US_Float("LB", LB));

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 		/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);		/* Output tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);		/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);		/* Tile width */
		CABindings[CAbind++] = Imm(1);					/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}
		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg (ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}
	Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(1, IterTiledSpace(T0)),
                TILE_VER,
		KCArgs,
		Calls(3,
			Call(MatTransKerName, LOC_LOOP,
				Bindings(7,
					K_Arg("In2", KER_ARG_TILE),			/* Input tile */
					K_Arg("TransIn2", KER_ARG_TILE),		/* Transposed input tile */
					Imm(1),						/* A single matrix */
					K_Arg("In2", KER_ARG_TILE_W),			/* Input tile width */
					K_Arg("In2", KER_ARG_TILE_H),			/* Input tile height */
					NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,
					NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING
				)
			),
			Call(MatMulKerName, LOC_LOOP,
				Bindings(17,
					K_Arg("In1",  KER_ARG_TILE), Imm(ColM1), Imm(LineM1),
					K_Arg("TransIn2",  KER_ARG_TILE), K_Arg("TransIn2",  KER_ARG_TILE_W),
					K_Arg("Bias",KER_ARG_TILE),
					K_Arg("Out", KER_ARG_TILE),  AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING,
					BindKExpr("UB"),
					BindKExpr("LB")
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_LOOP, CABindings)
		),
		KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In1", FloatType, 3, LineM1, ColM1, Abs(Ds));
		AddKernelArgDimExplicit(Name, "In2", FloatType, 4, LineM2, Height, Width, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, LineO, Abs(Ds));
		AddKernelArgDimExplicit(Name, "Out", FloatType, 3, LineO, ColO, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
		AT_PrepareForTest(Name,
			  	(v4s) {2, 2, 2, 2},
			  	(v4s) {0,0,0,0},
			  	ColM1, LineM1, ColM2, LineM2,
			  	0,0, Scx,Scy, 0,0, (v4s) Width,
			  	0,0, 0,0, 0,0, (v4s) Height,
			  	KernelOper,
			  	0, 0);
	}
	return Kernel;

}


static Kernel_T *CNN_ConvTransposedAct_fp16_Internal(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
        int OutPadW,
        int OutPadH,
        int PadL,
        int PadR,
        int PadT,
        int PadB,

	KernelOper_T ActOper
	)

{
        // Only HWC supported
	int ParFeat = 2, HWC = 1;
        float UB = (ActOper==KOP_HSIGMOID)?3.0:6.0, // In Case of HSIGMOID, UB is the Offset (default: 3.0)
              LB = 0.0;

        char * CustomActKerName = 0;
	CNN_ExtraActivationArgs_T * ExtraArgs = 0;

	Tile_Orientation_T TileOrientation = TILE_HOR;
	AT_PadType PadType = PAD_BALANCED_LEFT;
	// In HWC only you can have cases where you must tile also the input feature, in CHW if you fail the entire infeat solution then go back to the normal (non-MM) implementation

	unsigned char Compressed[4] = {0, 0, 0, 0};
        ArgType_T FloatType = ARG_FLOAT;
	int LBSet = 0;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->CompressedInputBits) *((int *)&Compressed[0]) = Ctrl->CompressedInputBits;
		if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
                if (Ctrl->ReluN != -1) UB = Ctrl->ReluN;
                if (Ctrl->ReluM != INT32_MIN) {
			LB = Ctrl->ReluM;
			LBSet = 1;
		}
		if (ActOper == KOP_CUSTOM) {
                        CustomActKerName = Ctrl->CustomActivationName;
                }
		ExtraArgs = Ctrl->ExtraActivationArgs;
	}
	if (ActOper==KOP_LEAKYRELU) {
		LB = (LBSet)?LB/1000.0f:0.1f;
	}

	KernelOper_T COper = ConvOper;
	int OverlapC;
	int TileCons;
	int Wo, Ho;
        int PadCw=0, PadCh=0;
        v4s PadInc  = (v4s){0,0,0,0};
	char *ConvKerName=0, *ActKerName=0;
	int NeedFcx, NeedFcy, NeedDcx, NeedDcy, NeedScx, NeedScy;
	int UsedWidth, UsedHeight;
	int StandAloneAct = (ActOper!=KOP_NONE);
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
	int Log=1;

	if ((ConvOper != KOP_TRANSPOSED_CONV))
		GenTilingError("CNN_MM_ConvolutionPoolAct_SQ8 Kernel: %s, ConvOper, expecting KOP_TRANSPOSED_CONV", Name);
	if (!(ActOper == KOP_NONE || ActOper == KOP_CUSTOM || ActOper == KOP_RELU || ActOper == KOP_RELUN || ActOper == KOP_RELUM || ActOper == KOP_RELUMN || ActOper == KOP_HSIGMOID || ActOper == KOP_HSWISH || ActOper == KOP_LEAKYRELU || ActOper == KOP_SIGMOID || ActOper == KOP_TANH))
		GenTilingError("CNN_MM_ConvolutionPoolAct_SQ8 Kernel: %s, ActOper, expecting KOP_NONE, KOP_RELU, KOP_RELUN, KOP_HSIGMOID, KOP_TANH, KOP_HSWISH or KOP_LEAKYRELU", Name);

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

        if (ParFeat == 2) {
                // Not set by the user with Ctrl
                if (InFeat < 8) ParFeat = 0;
                else ParFeat = 1;
        }

	int BuffS = 2*ALIGN(InFeat*Fcx*Fcy, 2);
        if (!ParFeat) BuffS *= 8;

        int FAttr = CALL_FLOAT_KER|((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
        int Ds = GetDataSize(FloatType);
	int KerLayout = FAttr|(HWC?CALL_HWC_KER:0);

	/* Layer number of operations and memory bandwidth requirements */
	LayerOp += (int64_t) Wo*Ho*Fcx*Fcy*OutFeat*InFeat;
	if (ActOper) LayerOp += (int64_t) OutFeat*Wo*Ho;
	LayerBandwidth += (int64_t) Abs(Ds)*Width*Height*InFeat;
	LayerBandwidth += (int64_t) Abs(Ds)*Wo*Ho*OutFeat;
	LayerBandwidth += (int64_t) Abs(Ds)*Fcx*Fcy*InFeat*OutFeat;
	LayerBandwidth += (int64_t) Abs(Ds)*OutFeat;
	if (Log) {
		GenTilingDebug("InFeat: %d, OutFeat: %d%s - TileOrientation: %s\n", InFeat, OutFeat, HWC?", HWC":", CHW", TileOrientation==TILE_HOR?"TILE_HOR":"TILE_VER");
        	GenTilingDebug("Conv => W:  %d ZH: %d, Pad:[%d,%d] => Wo: %d, Filter:[%d,%d] (ParallelFeature: %d)\n", Width, WAfterZeroInsert, PadInc[0], PadInc[1], Wo, Fcx, Fcy, ParFeat);
        	GenTilingDebug("     => H:  %d ZW: %d, Pad:[%d,%d] => Ho: %d\n", Height, HAfterZeroInsert, PadInc[2], PadInc[3], Ho);
        	GenTilingDebug("OverlapC: %d\n", OverlapC);
        	GenTilingDebug("TileCons: %d\n", TileCons);
		GenTilingDebug("UsedIn  : [%d x %d]\n", UsedWidth, UsedHeight);
        }

	ConvKerName = CNN_FindMatchingKernelAttr(ConvOper, ActOper, ParFeat, KerLayout, Ds, Ds, Ds, 0, Ds, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
				     	     	 &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
	if (ConvKerName) 
                StandAloneAct = 0;
	else 
                ConvKerName = CNN_FindMatchingKernelAttr(ConvOper, KOP_NONE, ParFeat, KerLayout, Ds, Ds, Ds, 0, Ds, Fcx, Fcy, Dcx, Dcy, Scx, Scy,
	 				            	 &NeedFcx, &NeedFcy, &NeedDcx, &NeedDcy, &NeedScx, &NeedScy, 0);
	if (ConvKerName==0) GenTilingError("CNN_ConvTransposedAct_fp16_Internal Kernel: %s, Can't find a matching Convolution basic kernel  (ParFeatConv: %d)", Name, ParFeat);

	if (ActOper && StandAloneAct) {
                if (ActOper == KOP_CUSTOM) {
                        if (!CustomActKerName) GenTilingError("CNN_ConvTransposedAct_fp16_Internal: %s, ActOper is KOP_CUSTOM but no kernel name supplied", Name);
                        ActKerName = CustomActKerName;
                } else {
                        ActKerName = CNN_FindMatchingKernelAttr(ActOper, KOP_NONE, 0, FAttr, Ds, 0, 0, 0, Ds, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
                        if (ActKerName==0) GenTilingError("CNN_ConvTransposedAct_fp16_Internal Kernel: %s, Can't find a matching Activation basic kernel", Name);
                }
	}

	if (Log) {
		if (ConvKerName) GenTilingDebug("%20s: %s\n", "ConvKerName", ConvKerName);
		if (ActKerName) GenTilingDebug("%20s: %s\n", "ActKerName", ActKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
		GenTilingDebug("Extra Args : %d\n", (ExtraArgs)?ExtraArgs->NumArgs:0);
	}
        // If TILE_VER you cannot have the out features tiled in HWC
	int OutTileCons = (TileOrientation==TILE_VER && HWC && Ho > 1) ? OutFeat : 8;
	int TileFirst = 0; // ((InFeat*OutFeat*Fcx*Fcy) < (InFeat*Width*Height));
	UserSymbols(4,
                US_Float("UB", UB), US_Float("LB", LB),
                US_Int("S", TileOrientation==TILE_HOR?Scy:Scx),
                US_Int("Pad", TileOrientation==TILE_HOR?PadT:PadL)
        );

        /* User kernel C arguments */
	CKernel_Arg_T **KCArgs = AllocateCArgs(4+(ExtraArgs?ExtraArgs->NumArgs:0));
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Filter");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Bias");
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(Abs(Ds),1,1,FloatType), "Out");

	Object_T **KArgs = AllocateKerArgs(5+((ActKerName&&ExtraArgs)?ExtraArgs->NumArgs:0));
	int Ka=0;
        KArgs[Ka++] = KerArg ("KerBuff",KerArgSpace(1,T0),    O_BUFF|O_NTILED, BuffS,      1,                             	       Abs(Ds),          0, 0,        0, 0);
        KArgs[Ka++] = KerArgP("In",     KerArgSpace(2,T0,D0), O_IN|O_DB|O_HWC, Width, Height,         Width, Height, PadInc, PadInc,   Abs(Ds),   OverlapC, 0, TileCons, "In");
        KArgs[Ka++] = KerArg ("Bias",   KerArgSpace(1,D1),    O_IN|O_DB|O_CONST,   1,      1,                                          Abs(Ds),          0, 0,        0, "Bias");
        KArgs[Ka++] = Compressed[1]?
                      KerArgC("Filter", KerArgSpace(2,D1,D0), O_IN|O_DB|O_CONST, Fcx,    Fcy,                       		       Abs(Ds), LUTInfo(Compressed[1]&0x7f, 2, Compressed[1]&0x80), 0, 0, 0, "Filter"):
                      KerArg ("Filter", KerArgSpace(2,D1,D0), O_IN|O_DB|O_CONST, Fcx,    Fcy,                                          Abs(Ds),          0, 0,        0, "Filter");
        KArgs[Ka++] = KerArg ("Out",    KerArgSpace(2,T0,D1), O_OUT|O_DB|O_HWC,   Wo,     Ho,                                          Abs(Ds),          0, 0,        0, "Out");

	ArgBindingDescr_T ** CABindings = 0;
	int CAbind = 0;
	if (ActKerName) {
		CABindings = AllocateBindings(5 + (ActOper!=KOP_CUSTOM?2:0) + (ExtraArgs?ExtraArgs->NumArgs:0));
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE); 			/* Input tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE);			/* Output tile */
		CABindings[CAbind++] = K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1);	/* Number of features in this tile */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_W);						/* Tile width */
		CABindings[CAbind++] = K_Arg("Out", KER_ARG_TILE_H);						/* Tile height */
		if (ActOper!=KOP_CUSTOM) {
			CABindings[CAbind++] = BindKExpr("UB");
			CABindings[CAbind++] = BindKExpr("LB");
		}

		if (ExtraArgs) {
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				char * ArgName = ExtraArgs->Args[i].ArgName;
				int ArgLen = ExtraArgs->Args[i].ArgLen;
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
				int IsUnsigned = ExtraArgs->Args[i].ArgSize<0;
				KCArgs[Ca++] = TCArg(IsUnsigned?CNN_ArgDataTypeUns(ArgSize,1,1):CNN_ArgDataType(ArgSize,1,1),  ArgName);
				KArgs[Ka++] = KerArg(ArgName, KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED|O_CONST,  ArgLen, 1, ArgSize, 0, 0, 0, ArgName);
				CABindings[CAbind++] = K_Arg(ArgName, KER_ARG_TILE);
			}
		}
	}

        Kernel_T *Kernel = UserKernel(Name,
		TileFirst?
		KernelIterSpace(3, IterTiledSpace(T0), IterParSpace(D1, OutFeat, OutTileCons), IterParSpace(D0|SPACE_PROP_ONE_TILE, InFeat, InFeat)):
		KernelIterSpace(3, IterParSpace(D1, OutFeat, OutTileCons), IterTiledSpace(T0), IterParSpace(D0|SPACE_PROP_ONE_TILE, InFeat, InFeat)),
                TileOrientation,
                KCArgs,
		Calls(2,
			Call(ConvKerName, LOC_D0,
				Bindings(20,
					K_Arg("In", KER_ARG_TILE),
					K_Arg("In", KER_ARG_TILE_W),
					K_Arg("In", KER_ARG_TILE_H),
					NeedFcx?Imm(Fcx):AT_IGNORE_ARG_BINDING,					/* Conv Fx */
					NeedFcy?Imm(Fcy):AT_IGNORE_ARG_BINDING,					/* Conv Fy */
					NeedScx?Imm(Scx):AT_IGNORE_ARG_BINDING,					/* Conv Stridex */
					NeedScy?Imm(Scy):AT_IGNORE_ARG_BINDING,					/* Conv Stridey */
					NeedDcx?Imm(Dcx):AT_IGNORE_ARG_BINDING,					/* Conv x dilation */
					NeedDcy?Imm(Dcy):AT_IGNORE_ARG_BINDING,					/* Conv y dilation */
					K_ArgPred("In", KER_ARG_TILEFIRST, T0), 				/* First Tile */
                                        // BindKExpr("KArg(Out, TileBase, T0) * S - Pad"),
					K_Arg("In", KER_ARG_TILE_PAD),						/* Conv Padding */
					K_Arg("Filter", KER_ARG_TILE),
					K_Arg("Bias", KER_ARG_TILE),
					K_Arg("Out", KER_ARG_TILE),
					Imm(InFeat),								/* In Features */
					K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D1),	/* Out Features */
					K_Arg("Out", KER_ARG_TILE_W),
					K_Arg("Out", KER_ARG_TILE_H),
					K_Arg("KerBuff", KER_ARG_TILE),
                                        Imm(TileOrientation)
				)
			),
			(ActKerName==0)?AT_NO_CALL:
			Call(ActKerName, LOC_D0_EPILOG,
				CABindings
			)
		),
		KArgs
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
                AddKernelArgDimExplicit(Name, "In", FloatType, 4, Height, Width, InFeat, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Filter", FloatType, 5, OutFeat, InFeat, Fcx, Fcy, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Bias", FloatType, 2, OutFeat, Abs(Ds));
                AddKernelArgDimExplicit(Name, "Out", FloatType, 4, Ho, Wo, OutFeat, Abs(Ds));
		if (ExtraArgs)
			for (int i=0; i<ExtraArgs->NumArgs; i++) {
				int ArgSize = Abs(ExtraArgs->Args[i].ArgSize);
		                AddKernelArgDim(Name, ExtraArgs->Args[i].ArgName, 2, ExtraArgs->Args[i].ArgLen, ArgSize);
			}
		if (Ctrl && (Ctrl->Out_L3)) SetKerArgInL3(Name, "Out");
	}
	return Kernel;
}


/* ============================================================================================================================================================== */
/* ============================================================================================================================================================== */
/* ============================================================================================================================================================== */
/* ============================================================================================================================================================== */
/* ============================================================================================================================================================== */
/* ============================================================================================================================================================== */
/* ============================================================================================================================================================== */

int CNN_MM_ConvolutionPoolAct_fp16(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
	Kernel_T *Ker = 0, *Sol1 = 0, *Sol2 = 0;
        float K = 0.9;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->TileOrientation != -1) {
			GenTilingDebug("TileOrientation set by user\n");
			Ker = CNN_MM_ConvolutionPoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
			if (Ker!=0) return 1;
			else GenTilingError("CNN_MM_ConvolutionPoolAct_fp16: %s, Failed to gen with set tiling orientation, try to let the Autotiler set it for you", Name);
		}
	}

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);

	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;

	GenTilingDebug("\n\n=============================== Trying Tile Orientation: TILE_HOR ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(0));
        Ker = CNN_MM_ConvolutionPoolAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        if (Ker) Sol1 = CopyAndPopUserKernel(Ker);

	GenTilingDebug("\n=============================== Trying Tile Orientation: TILE_VER ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(1));
        Ker = CNN_MM_ConvolutionPoolAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        if (Ker) Sol2 = CopyAndPopUserKernel(Ker);

        if (Sol1 && Sol2) {
		int TakeSol1 = ((K*Sol1->Cost->TileOverhead) < Sol2->Cost->TileOverhead);  // K close to 1.0if (TakeSol1) {
		GenTilingDebug(">>>>>>>>>>>>>>>>>> %s is better: %.3f vs %.3f \n\n\n", TakeSol1?"TILE_HOR":"TILE_VER", Sol1->Cost->TileOverhead, Sol2->Cost->TileOverhead);
		if (TakeSol1) {
                    PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
                } else {
                    PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
                }
        } else if (Sol1) {
                PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
	} else if (Sol2) {
                PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
	} else {
		GenTilingError("Failed to Generate code for Kernel: %s", Name);
	}
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
        return 1;
}

int CNN_HWC_DWConvolutionPoolAct_fp16(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
	Kernel_T *Ker = 0, *Sol1 = 0, *Sol2 = 0;
        float K = 0.9;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->TileOrientation != -1) {
			GenTilingDebug("TileOrientation set by user\n");
			Ker = CNN_HWC_DWConvolutionPoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
			if (Ker!=0) return 1;
			else GenTilingError("CNN_MM_ConvolutionPoolAct_fp16: %s, Failed to gen with set tiling orientation, try to let the Autotiler set it for you", Name);
		}
	}

	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);

	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;

	GenTilingDebug("\n\n=============================== Trying Tile Orientation: TILE_HOR ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(0));
        Ker = CNN_HWC_DWConvolutionPoolAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        if (Ker) Sol1 = CopyAndPopUserKernel(Ker);

	GenTilingDebug("\n=============================== Trying Tile Orientation: TILE_VER ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(1));
        Ker = CNN_HWC_DWConvolutionPoolAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        if (Ker) Sol2 = CopyAndPopUserKernel(Ker);

        if (Sol1 && Sol2) {
		int TakeSol1 = ((K*Sol1->Cost->TileOverhead) < Sol2->Cost->TileOverhead);  // K close to 1.0if (TakeSol1) {
		GenTilingDebug(">>>>>>>>>>>>>>>>>> %s is better: %.3f vs %.3f \n\n\n", TakeSol1?"TILE_HOR":"TILE_VER", Sol1->Cost->TileOverhead, Sol2->Cost->TileOverhead);
		if (TakeSol1) {
                    PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
                } else {
                    PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
                }
        } else if (Sol1) {
                PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
	} else if (Sol2) {
                PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
	} else {
		GenTilingError("Failed to Generate code for Kernel: %s", Name);
	}
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
        return 1;
}

int CNN_ConvolutionPoolAct_fp16(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
        if (PoolOper==KOP_NONE) {
                if ( ConvOper != KOP_CONV_DW && ( ((Fcy==1 && Height==1) && (Fcx==1 && Width==1) && ConvPad==0) || (Height==Fcy && Fcx==Width && !ConvPad) ) && (!Ctrl || !Ctrl->AvoidConvToLinear) )  {
                        GenTilingInfo("%s is a pointwise on 1x1 input --> Mapping to CNN_Linear_fp16\n", Name);
                        return CNN_LinearAct_fp16(Name, Ctrl, InFeat*Fcx*Fcy, OutFeat, KOP_LINEAR, ActOper);
                }
                Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
        }
	Kernel_T *Ker = 0, *Sol1 = 0, *Sol2 = 0;
        float K = 0.9;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->TileOrientation != -1) {
			GenTilingDebug("TileOrientation set by user\n");
			Ker = CNN_ConvolutionPoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
			if (Ker!=0) return 1;
			else GenTilingError("CNN_ConvolutionPoolAct_fp16: %s, Failed to gen with set tiling orientation, try to let the Autotiler set it for you", Name);
		}
	}
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);

	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;

	GenTilingDebug("\n\n=============================== Trying Tile Orientation: TILE_HOR ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(0));
        Ker = CNN_ConvolutionPoolAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        if (Ker) Sol1 = CopyAndPopUserKernel(Ker);

	GenTilingDebug("\n=============================== Trying Tile Orientation: TILE_VER ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(1));
        Ker = CNN_ConvolutionPoolAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, ConvPad, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper);
        if (Ker) Sol2 = CopyAndPopUserKernel(Ker);

        if (Sol1 && Sol2) {
		int TakeSol1 = ((K*Sol1->Cost->TileOverhead) < Sol2->Cost->TileOverhead);  // K close to 1.0if (TakeSol1) {
		GenTilingDebug(">>>>>>>>>>>>>>>>>> %s is better: %.3f vs %.3f \n\n\n", TakeSol1?"TILE_HOR":"TILE_VER", Sol1->Cost->TileOverhead, Sol2->Cost->TileOverhead);
		if (TakeSol1) {
                    PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
                } else {
                    PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
                }
        } else if (Sol1) {
                PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
	} else if (Sol2) {
                PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
	} else {
		GenTilingError("Failed to Generate code for Kernel: %s", Name);
	}
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
        return 1;
}

int CNN_ConvolutionPoolActDynQ_fp16(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
        if (PoolOper==KOP_NONE) {
                if ( ConvOper != KOP_CONV_DW && ( ((Fcy==1 && Height==1) && (Fcx==1 && Width==1) && ConvPad==0) || (Dcx==1 && Dcy==1 && Scx==1 && Scy==1 && Height==Fcy && Fcx==Width && !ConvPad) ) && (!Ctrl || !Ctrl->AvoidConvToLinear) )  {
                        GenTilingInfo("%s is a pointwise on 1x1 input --> Mapping to CNN_Linear_fp16\n", Name);
                        return CNN_LinearActDynQ_fp16(Name, Ctrl, InFeat*Fcx*Fcy, OutFeat, KOP_LINEAR, ActOper);
                }
                Fpx=1; Dpx=1; Spx=1; Fpy=1; Dpy=1; Spy=1;
        }
        GenTilingError("Dynamic quantization supported only on Linear layers !!\n");
        return -1;
}

int CNN_ConvTransposedAct_fp16(
	char         *Name,

	CNN_GenControl_T *Ctrl,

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
        float K = 0.9;
        Tile_Orientation_T TileOrientation = TILE_HOR;
        ArgType_T FloatType = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->TileOrientation != -1) {
			GenTilingDebug("TileOrientation set by user\n");
			Ker = CNN_ConvTransposedAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, OutPadW, OutPadH, PadL, PadR, PadT, PadB, ActOper);
			if (Ker!=0) return 1;
			else GenTilingError("CNN_ConvolutionPoolAct_fp16: %s, Failed to gen with set tiling orientation, try to let the Autotiler set it for you", Name);
		}
	}
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);

	CNN_GenControl_T InternalCtrl;
	if (!Ctrl) CNN_InitGenCtrl(&InternalCtrl);
    	else 	   InternalCtrl = *Ctrl;

	GenTilingDebug("\n\n=============================== Trying Tile Orientation: TILE_HOR ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(0));
        Ker = CNN_ConvTransposedAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, OutPadW, OutPadH, PadL, PadR, PadT, PadB, ActOper);
        if (Ker) Sol1 = CopyAndPopUserKernel(Ker);

	GenTilingDebug("\n=============================== Trying Tile Orientation: TILE_VER ===============================\n\n");
    	CNN_SetGenCtrl(&InternalCtrl, "TILEORIENTATION", AT_OPT_VAL(1));
        Ker = CNN_ConvTransposedAct_fp16_Internal(Name, &InternalCtrl, InFeat, OutFeat, Width, Height, ConvOper, Fcx, Fcy, Dcx, Dcy, Scx, Scy, OutPadW, OutPadH, PadL, PadR, PadT, PadB, ActOper);
        if (Ker) Sol2 = CopyAndPopUserKernel(Ker);

        if (Sol1 && Sol2) {
		int TakeSol1 = ((K*Sol1->Cost->TileOverhead) < Sol2->Cost->TileOverhead);  // K close to 1.0if (TakeSol1) {
		GenTilingDebug(">>>>>>>>>>>>>>>>>> %s is better: %.3f vs %.3f \n\n\n", TakeSol1?"TILE_HOR":"TILE_VER", Sol1->Cost->TileOverhead, Sol2->Cost->TileOverhead);
		if (TakeSol1) {
                    PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
                } else {
                    PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
                }
        } else if (Sol1) {
                PushBackUserKernel(Sol1); ReleaseUserKerne(Sol2);
	} else if (Sol2) {
                PushBackUserKernel(Sol2); ReleaseUserKerne(Sol1);
	} else {
		GenTilingError("Failed to Generate code for Kernel: %s", Name);
	}
        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
        return 1;
}

int CNN_PoolAct_fp16(char *Name, CNN_GenControl_T *Ctrl, int InFeat, int OutFeat, int Width, int Height, KernelOper_T PoolOper, int Fpx, int Fpy, int Dpx, int Dpy, int Spx, int Spy, int PoolPad, KernelOper_T ActOper)
{
	return (CNN_PoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, PoolOper, Fpx, Fpy, Dpx, Dpy, Spx, Spy, PoolPad, ActOper)!=0);
}

int CNN_Act_fp16(char *Name, CNN_GenControl_T *Ctrl, int Feat, int Width, int Height,KernelOper_T ActOper) {
	return (CNN_Act_fp16_Internal(Name, Ctrl, Feat, Width, Height, ActOper)!=0);
}

int CNN_GlobalPoolAct_fp16(char *Name, CNN_GenControl_T *Ctrl, int InFeat, int OutFeat, int Width, int Height, KernelOper_T PoolOper, KernelOper_T ActOper) {
	return (CNN_GlobalPoolAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, PoolOper, ActOper)!=0);
}

int CNN_LayerNorm_fp16(char *Name, CNN_GenControl_T *Ctrl, int InFeat, int OutFeat, int Width, int Height, KernelOper_T PoolOper, KernelOper_T ActOper) {
	return (CNN_LayerNorm_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, PoolOper, ActOper)!=0);
}

int CNN_LinearAct_fp16(char *Name, CNN_GenControl_T *Ctrl, int InDim, int OutDim, KernelOper_T LinearOper, KernelOper_T ActOper)
{
	return (CNN_LinearAct_fp16_Internal(Name, Ctrl, InDim, OutDim, 0, LinearOper, ActOper, 0)!=0);
}

int CNN_MultiLinearAct_fp16(char *Name, CNN_GenControl_T *Ctrl, int InDim, int OutDim, int NLines, KernelOper_T LinearOper, KernelOper_T ActOper)
{
	return (CNN_LinearAct_fp16_Internal(Name, Ctrl, InDim, OutDim, NLines, LinearOper, ActOper, 0)!=0);
}

int CNN_LinearActDynQ_fp16(char *Name, CNN_GenControl_T *Ctrl, int InDim, int OutDim, KernelOper_T LinearOper, KernelOper_T ActOper)
{
	return (CNN_LinearAct_fp16_Internal(Name, Ctrl, InDim, OutDim, 0, LinearOper, ActOper, 1)!=0);
}

int CNN_SoftMax_fp16(char *Name, CNN_GenControl_T *Ctrl, int Dim, KernelOper_T SoftMaxOper) {
	return (CNN_SoftMax2D_fp16_Internal(Name, Ctrl, 1, Dim, SoftMaxOper)!=0);
}

int CNN_SoftMax2D_fp16(char *Name, CNN_GenControl_T *Ctrl, int Feat, int Dim, KernelOper_T SoftMaxOper) {
	return (CNN_SoftMax2D_fp16_Internal(Name, Ctrl, Feat, Dim, SoftMaxOper)!=0);
}

int CNN_MatAddAct_fp16(char *Name, CNN_GenControl_T *Ctrl, int InFeat, int OutFeat, int Width, int Height, KernelOper_T AddMatOper, KernelOper_T ActOper) {
	return (CNN_MatAddAct_fp16_Internal(Name, Ctrl, InFeat, OutFeat, Width, Height, AddMatOper, ActOper)!=0);
}

int CNN_MatMulAct_fp16(char *Name, CNN_GenControl_T *Ctrl, int ColM1, int LineM1, int ColM2, int LineM2, int Width, int Height, int Scx, int Scy, KernelOper_T MatMulOper, KernelOper_T ActOper) {
	return (CNN_MatMulActPar_fp16_Internal(Name, Ctrl, ColM1, LineM1, ColM2, LineM2, Width, Height, Scx, Scy, MatMulOper, ActOper, 1)!=0);
}

int CNN_BatchedMatMulAct_fp16(char *Name, CNN_GenControl_T *Ctrl, int NBatches, int ColM1, int LineM1, int ColM2, int LineM2, int Width, int Height, int Scx, int Scy, KernelOper_T MatMulOper, KernelOper_T ActOper) {
        // MatMulActPar uses parametric spaces which is slightly more efficient but doesn't support batches
        if (NBatches == 1)
                return (CNN_MatMulActPar_fp16_Internal(Name, Ctrl, ColM1, LineM1, ColM2, LineM2, Width, Height, Scx, Scy, MatMulOper, ActOper, 1)!=0);
	return (CNN_MatMulAct_fp16_Internal(Name, Ctrl, NBatches, ColM1, LineM1, ColM2, LineM2, Width, Height, Scx, Scy, MatMulOper, ActOper, 1)!=0);
}

int CNN_MatMulSmallM1Act_fp16(char *Name, CNN_GenControl_T *Ctrl, int ColM1, int LineM1, int ColM2, int LineM2, int Width, int Height, int Scx, int Scy, KernelOper_T MatMulOper, KernelOper_T ActOper) {
	return (CNN_MatMulSmallM1Act_fp16_Internal(Name, Ctrl, ColM1, LineM1, ColM2, LineM2, Width, Height, Scx, Scy, MatMulOper, ActOper)!=0);
}

/*********************************************************************************************************************************************************************
 	Generator for Attention Norm layers 

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options

		Heigth:		Number of rows

		Width:		Number of columns

		Signature:	Name(In, Out)
*********************************************************************************************************************************************************************/
Kernel_T * CNN_AttnNorm_fp16(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int Height,
	int Width
	)

{
	int InBytes = 2, OutBytes = 2, Log = 1;

	ArgType_T FloatType = ARG_FLOAT;
        int Ds = 2;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->InDataSize != 0) InBytes = Ctrl->InDataSize;
		if (Ctrl->OutDataSize != 0) OutBytes = Ctrl->OutDataSize;
	}
	if (OutBytes!=InBytes) GenTilingError("CNN_AttnNorm_fp16 Kernel: %s, InDataSize must equal OutDataSize", Name);

	char *RowKerName = CNN_FindMatchingKernelAttr(KOP_ATTN_NORM_ROWSUM, KOP_NONE, 0, CALL_FLOAT_KER, InBytes, 0, 0, 0, OutBytes, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);
	char *ColKerName = CNN_FindMatchingKernelAttr(KOP_ATTN_NORM_COLSUM, KOP_NONE, 0, CALL_FLOAT_KER, InBytes, 0, 0, 0, OutBytes, 0,0,0,0,0,0, 0,0,0,0,0,0, 0);

	if (RowKerName==0||ColKerName==0) GenTilingError("CNN_AttnNorm_fp16 Kernel: %s, Can't find a matching basic kernels In %d Out %d", Name, InBytes, OutBytes);

	unsigned long long int LayerOp = Height*Width*4;
	unsigned long long int LayerBandwidth = 0;

	if (Log) {
		GenTilingDebug("CNN_AttnNorm_SQ8: %s\n", Name);
		GenTilingDebug("KerRow %s KerCol: %s\n", RowKerName, ColKerName);
		GenTilingDebug("InOut  => W: %4d, H: %4d\n", Width, Height);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	Kernel_T *Kernel = 0;
	int Solution=0;
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	while (!Kernel) {
		if (Solution == 0) {
			// Try fitting every thing in L1
			LayerBandwidth += (int64_t) Height*Width*Abs(Ds);
			Kernel = UserKernel(Name,
				KernelIterSpace(1, IterTiledSpace(T0)),
				TILE_HOR,
				CArgs(2,
					TCArg(CNN_ArgDataTypeExplicit(Abs(InBytes),1,1,FloatType), "In"),
					TCArg(CNN_ArgDataTypeExplicit(Abs(InBytes),1,1,FloatType), "Out")
				),
				Calls(2,
					Call(RowKerName, LOC_LOOP,
						Bindings(5,
							K_Arg("In", KER_ARG_TILE),				/* Input tile */
							K_Arg("RowBuf", KER_ARG_TILE),				/* RowBuffer */
							K_Arg("ColBuf", KER_ARG_TILE),				/* ColBuffer */
							K_Arg("In", KER_ARG_W),					/* Width */
							K_Arg("In", KER_ARG_H)					/* Height */
						)
					),
					Call(ColKerName, LOC_LOOP,
						Bindings(5,
							K_Arg("In", KER_ARG_TILE),				/* Input tile */
							K_Arg("RowBuf", KER_ARG_TILE),				/* RowBuffer */
							K_Arg("ColBuf", KER_ARG_TILE),				/* ColBuffer */
							K_Arg("In", KER_ARG_W),					/* Width */
							K_Arg("In", KER_ARG_H)					/* Height */
						)
					)
				),
				KerArgs(4,
					KerArg("In",      KerArgSpace(1,T0),   O_IN|O_BUFF|O_NTILED,     Width, Height, Abs(InBytes), 0, 0, 0, "In"),
					KerArgAliased("Out", KerArgSpace(1,T0),0, O_OUT|O_BUFF|O_NTILED, Width, Height, Abs(InBytes), 0, 0, 0, "Out"),
					KerArg("RowBuf", KerArgSpace(1,T0), O_BUFF|O_NTILED, 		 1,     Height, Abs(InBytes), 0, 0, 0, ""),
					KerArg("ColBuf", KerArgSpace(1,T0), O_BUFF|O_NTILED, 		 8,     Height, Abs(InBytes), 0, 0, 0, "")
				)
			);
			AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
			if (Kernel) {
				AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
				AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

				AddKernelArgDimExplicit(Name, "In", FloatType, 3, Height, Width, Abs(InBytes));
				AddKernelArgDimExplicit(Name, "Out", FloatType, 3, Height, Width, Abs(InBytes));
			} else Solution++;
		} else { // Tile both as separate user kernels in a group
			OpenKernelGroup(Name);
			char *RowName, *ColName;
			Kernel_T *KernelRow = UserKernel(RowName = AppendNames(Name, "Row"),
				KernelIterSpace(1, IterTiledSpace(T0)),
				TILE_HOR,
				CArgs(1,
					TCArg(CNN_ArgDataTypeExplicit(Abs(InBytes),1,1,FloatType), "In")
				),
				Calls(1,
					Call(RowKerName, LOC_LOOP,
						Bindings(5,
							K_Arg("In", KER_ARG_TILE),				/* Input tile */
							K_Arg("RowBuf", KER_ARG_TILE),				/* RowBuffer */
							K_Arg("ColBuf", KER_ARG_TILE),				/* ColBuffer */
							K_Arg("In", KER_ARG_TILE_W),				/* Width */
							K_Arg("In", KER_ARG_TILE_H)				/* Height */
						)
					)
				),
				KerArgs(2,
					KerArg("RowBuf", KerArgSpace(1,T0), O_BUFF|O_NTILED, 	1,     Height, 	  Abs(InBytes), 0, 0, 0, ""),
					KerArg("In",  	 KerArgSpace(1,T0), O_IN|O_DB|O_TILED, Width, Height, 	  Abs(InBytes), 0, 0, 0, "In")
				)
			);
			if (KernelRow) {
				LayerOp = Height*Width;
				LayerBandwidth += (int64_t) Height*Width*Abs(Ds);
				AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
				AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

				AddKernelArgDimExplicit(Name, "In", FloatType, 3, Height, Width, Abs(InBytes));
			}
			Kernel_T *KernelCol = UserKernel(ColName = AppendNames(Name, "Row"),
				KernelIterSpace(1, IterTiledSpace(T0)),
				TILE_VER,
				CArgs(2,
					TCArg(CNN_ArgDataTypeExplicit(Abs(InBytes),1,1,FloatType), "In"),
					TCArg(CNN_ArgDataTypeExplicit(Abs(InBytes),1,1,FloatType), "Out")
				),
				Calls(1,
					Call(ColKerName, LOC_LOOP,
						Bindings(5,
							K_Arg("In", KER_ARG_TILE),				/* Input tile */
							K_Arg("RowBuf", KER_ARG_TILE),				/* RowBuffer */
							K_Arg("ColBuf", KER_ARG_TILE),				/* ColBuffer */
							K_Arg("In", KER_ARG_TILE_W),				/* Width */
							K_Arg("In", KER_ARG_TILE_H)				/* Height */
						)
					)
				),
				KerArgs(4,
					KerArg("RowBuf",     KerArgSpace(1,T0),	  O_BUFF|O_NTILED, 			  1,     Height, 	  Abs(InBytes), 0, 0, 0, ""),
					KerArg("In",  	     KerArgSpace(1,T0),   O_IN|O_DB|O_TILED, 			  Width, Height, 	  Abs(InBytes), 0, 0, 0, "In"),
					KerArgAliased("Out", KerArgSpace(1,T0),2, O_OUT|O_DB|O_TILED, 			  Width, Height, 	  Abs(InBytes), 0, 0, 0, "Out"),
					KerArg("ColBuf",     KerArgSpace(1,T0),   O_BUFF|O_NTILED, 			  8,     Height, 	  Abs(InBytes), 0, 0, 0, "")
				)
			);
			if (KernelCol) {
				LayerOp = Height*Width*3;
				LayerBandwidth += (int64_t) Height*Width*Abs(Ds);
				AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
				AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

				AddKernelArgDimExplicit(Name, "In", FloatType, 3, Height, Width, Abs(InBytes));
				AddKernelArgDimExplicit(Name, "Out", FloatType, 3, Height, Width, Abs(InBytes));
			}
			CloseKernelGroupNoMerge();
			if (!KernelRow||!KernelCol) return 0;

			int A = 0;
			CKernel_Arg_T **GroupCArgs = AllocateCArgs(2);
			GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(InBytes),1,1,FloatType), "In");
			GroupCArgs[A++] = TCArg(CNN_ArgDataTypeExplicit(Abs(InBytes),1,1,FloatType), "Out");

			A = 0;
			CKernelCall_T **GroupCCalls;
			GroupCCalls = AllocateCalls(2);
			GroupCCalls[A++] = UserKernelCall(RowName, LOC_GROUP,
					Bindings(1,
						C_Arg("In")
						)
					);
			GroupCCalls[A++] = UserKernelCall(ColName, LOC_GROUP,
					Bindings(2,
						C_Arg("In"),
						C_Arg("Out")
						)
					);
			A = 0;
			Object_T **GroupKerArgs = AllocateKerArgs(2);
			GroupKerArgs[A++] = KerGroupArg("In", 	 O_IN,  Height * Width,       Abs(InBytes), "In");
			GroupKerArgs[A++] = KerGroupArg("Out", 	 O_OUT, Height * Width,       Abs(InBytes), "Out");
			Kernel = (Kernel_T *)UserKernelGroupK(
				Name,
				1,
				GroupCArgs,
				0,
				GroupCCalls,
				GroupKerArgs
			);
		}

	}
	return Kernel;
}