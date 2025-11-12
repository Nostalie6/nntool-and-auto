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
#include <string.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include "AutoTilerLib.h"
#include "SSD_Generators_fp16.h"
#include "at_api.h"

#define SIZE_OF_BBOX_F16_T 12

static char * FStr(char const *fmt, ...) {
        va_list arg;
        int length;
        va_start(arg, fmt);

        static char GlobalString[100];
        vsprintf(GlobalString, fmt, arg);

        va_end(arg);
        return strdup(GlobalString);
}

static void LoadSSDLibrary_fp16_internal(int F16Type){

	char DTypeStr[5];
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
        }
	char PtrStr[80];
	sprintf(PtrStr, "%s * __restrict__", DTypeStr);

	LibKernel(FStr("KerSSDInit_%s", PStr), CALL_SEQUENTIAL_STRUCT,
		CArgs(3,
			TCArg("short int *"  , "bbox_idx"),
			TCArg(FStr("bbox_%s_t *", PStr), "bbox_buf"),
			TCArg("short int"    , "n_max_bb")
			),
		FStr("KerSSDInit_%s_T", PStr), NULL
	);
	LibKernel(FStr("KerSSDDecoder_%s", PStr), CALL_PARALLEL,
		CArgs(9,
			TCArg(PtrStr              , "boxes_in"  ),
			TCArg(PtrStr              , "classes_in"),
			TCArg(PtrStr              , "anchors_in"),
			TCArg(FStr("bbox_%s_t *", PStr), "bbox_buf"),
			TCArg("short int "        , "N_Classes" ),
			TCArg("short int "	  , "N_Anchors" ),
			TCArg("short int "	  , "n_max_bb"  ),
                        TCArg(PStr                , "ScoreThr"  ),
			TCArg("short int *"	  , "bbox_idx"  )
			),
		FStr("KerSSDDecoder_%s_T", PStr), NULL
	);

	LibKernel(FStr("KerSSDNMS_%s", PStr), CALL_SEQUENTIAL_STRUCT,
		CArgs(8,
			TCArg(FStr("bbox_%s_t *", PStr), "bbox_buf"),
			TCArg("short int"    , "n_out_box" ),
			TCArg(PtrStr         , "bbox_out"  ),
			TCArg(PtrStr         , "scores_out"),
			TCArg(PtrStr         , "class_out" ),
			TCArg("short int "   , "n_max_bb"  ),
                        TCArg(PStr           , "NMSThr"    ),
			TCArg("short int *"  , "bbox_idx"  )
			),
		FStr("KerSSDNms_%s_T", PStr), NULL
	);

}

void LoadSSDLibrary_fp16(){
        LoadSSDLibrary_fp16_internal(0);
        LoadSSDLibrary_fp16_internal(1);
        LoadSSDLibrary_fp16_internal(2);
}

// Q and info parameters
//uint8_t SSD_Inscales = [scale_x, scale_x_anc, scale_y, scale_y_anc, scale_h, scale_w, scale_ao, scale_score] uint8
//uint8_t norms		= [norm_x, norm_x_anc, norm_y, norm_y_anc, norm_h, norm_w, norm_ao, norm_score] uint8
//infos  = [IOU threshold (Q7), score threshold (Q of output), max detection (Q0), max detection per class (Q0)]
int CNN_SSD_PostProcess_fp16(
        char *Name,
        CNN_GenControl_T *Ctrl,
        int n_anchors,
        int n_classes,
        int n_outbox,
        int max_bb_before_nn_max,
        float DecScoreThr,
        float NMSThr)
{

        ArgType_T Float16Type = ARG_FLOAT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) Float16Type = Ctrl->ArgDType;
        }

        int64_t LayerOp = max_bb_before_nn_max * 8 + max_bb_before_nn_max*max_bb_before_nn_max;
        int64_t LayerBandwidth = n_anchors*(n_classes + 4 + 4) + n_outbox*(4+2);
	Kernel_T *Kernel;
        UserSymbols(2, US_Float("DecScoreThr", DecScoreThr), US_Float("NMSThr", NMSThr));
   	Kernel = UserKernel(Name,
		KernelIterSpace(2, IterFixedSpace(KER_ITER_D0, 1),IterTiledSpace(KER_ITER_TILE0)),
		TILE_HOR,
		CArgs(6,
                        TCArg(CNN_ArgDataTypeExplicit(2,1,1,Float16Type), "boxes_in"  ),
                        TCArg(CNN_ArgDataTypeExplicit(2,1,1,Float16Type), "classes_in"),
                        TCArg(CNN_ArgDataTypeExplicit(2,1,1,Float16Type), "anchors_in"),
                        TCArg(CNN_ArgDataTypeExplicit(2,1,1,Float16Type), "bbox_out"  ),
                        TCArg(CNN_ArgDataTypeExplicit(2,1,1,Float16Type), "class_out" ),
                        TCArg(CNN_ArgDataTypeExplicit(2,1,1,Float16Type), "scores_out")
                        ),
                Calls(3,
                        Call("KerSSDInit_fp16", LOC_LOOP_PROLOG,
                                Bindings(3,
                                        K_Arg("bbox_idx",KER_ARG),
                                        K_Arg("bbox_buf",KER_ARG),
                                        Imm(max_bb_before_nn_max)
                                        )
                                ),
                        Call("KerSSDDecoder_fp16", LOC_LOOP,
                                Bindings(9,
                                        K_Arg("boxes_in"  , KER_ARG_TILE  ),
                                        K_Arg("classes_in", KER_ARG_TILE  ),
                                        K_Arg("anchors_in", KER_ARG_TILE  ),
                                        K_Arg("bbox_buf"  , KER_ARG       ),
                                        K_Arg("classes_in", KER_ARG_TILE_W),
                                        K_Arg("classes_in", KER_ARG_TILE_H),
                                        Imm(max_bb_before_nn_max          ),
                                        BindKExpr("DecScoreThr"           ),
                                        K_Arg("bbox_idx"  , KER_ARG       )
                                        )
                                ),
                        Call("KerSSDNMS_fp16", LOC_LOOP_EPILOG,
                                Bindings(8,
                                        K_Arg("bbox_buf",   KER_ARG),
                                        Imm(n_outbox               ),
                                        K_Arg("bbox_out",   KER_ARG),
                                        K_Arg("scores_out", KER_ARG),
                                        K_Arg("class_out",  KER_ARG),
                                        Imm(max_bb_before_nn_max   ),
                                        BindKExpr("NMSThr"         ),
                                        K_Arg("bbox_idx",   KER_ARG)
                                        )
                                )
                ),
		KerArgs(8,
                        KerArg("boxes_in"  , KerArgSpace(1,KER_ITER_TILE0), O_IN|O_DB            , 4                   , n_anchors, sizeof(short) , 0, 0, 0, "boxes_in"   ),
			KerArg("classes_in", KerArgSpace(1,KER_ITER_TILE0), O_IN|O_DB            , n_classes           , n_anchors, sizeof(short) , 0, 0, 0, "classes_in" ),
			KerArg("anchors_in", KerArgSpace(1,KER_ITER_TILE0), O_IN|O_CONST|O_DB    , 4                   , n_anchors, sizeof(short) , 0, 0, 0, "anchors_in" ),
			KerArg("bbox_buf",   KerArgSpace(1,KER_ITER_D0)   , O_BUFF|O_NDB|O_NTILED, max_bb_before_nn_max, 1        , SIZE_OF_BBOX_F16_T,0,0,0,""           ),
                        KerArg("bbox_out",   KerArgSpace(1,KER_ITER_D0)   , O_OUT                , n_outbox            , 4        , sizeof(short) , 0, 0, 0, "bbox_out"   ),
                        KerArg("scores_out", KerArgSpace(1,KER_ITER_D0)   , O_OUT                , n_outbox            , 1        , sizeof(short) , 0, 0, 0, "scores_out" ),
                        KerArg("class_out",  KerArgSpace(1,KER_ITER_D0)   , O_OUT                , n_outbox            , 1        , sizeof(short) , 0, 0, 0, "class_out"  ),
			KerArg("bbox_idx"  , KerArgSpace(1,KER_ITER_D0)   , O_BUFF|O_NDB|O_NTILED, 1                   , 1        , sizeof(short) , 0, 0, 0, ""           )
                )
        );

        if (Kernel) {
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDimExplicit(Name, "boxes_in", Float16Type  , 3, 4,         n_anchors, 2);
                AddKernelArgDimExplicit(Name, "classes_in", Float16Type, 3, n_classes, n_anchors, 2);
                AddKernelArgDimExplicit(Name, "anchors_in", Float16Type, 3, 4,         n_anchors, 2);
                AddKernelArgDimExplicit(Name, "bbox_out", Float16Type  , 3, 4,         n_outbox,  2);
                AddKernelArgDimExplicit(Name, "scores_out", Float16Type, 3, 1,         n_outbox,  2);
                AddKernelArgDimExplicit(Name, "class_out", Float16Type , 3, 1,         n_outbox,  2);
        }
        return (Kernel!=0);
}
