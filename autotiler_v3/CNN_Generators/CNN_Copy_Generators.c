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
#include <stdlib.h>
#include <stdarg.h>
#include "AutoTilerLib.h"
#include "CNN_Copy_Generators.h"
// #include "at_api.h"

#define MaxS(a, b) (((int)(a)>(int)(b))?(a):(b))
#define Max(a, b) (((a)>(b))?(a):(b))
#define Min(a, b) (((a)<(b))?(a):(b))
#define Abs(x) (((x)<0)?-(x):(x))

#define D0	KER_ITER_D0
#define D1	KER_ITER_D1
#define D2	KER_ITER_D2
#define D3	KER_ITER_D3
#define T0	KER_ITER_TILE0
#define T1	KER_ITER_TILE1
#define T2	KER_ITER_TILE2

static int copy_library_loaded = 0;

void LoadCNN_Copy_Library()

{
	if (copy_library_loaded) return;
	copy_library_loaded = 1;

	LibKernelTemplate("KerCopy_void_T",
		  CArgs(3,
		  	TCArg("void *__restrict__", "In"),
		  	TCArg("void *__restrict__", "Out"),
		  	TCArg("unsigned int", "Size")
		       )
	);
	LibKernelTemplate("CNN_Quantize_T",
			CArgs(5,
			TCArg("void *__restrict__", "In"),
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpUFp_T",
			CArgs(5,
			TCArg("signed short *__restrict__", "In"),
			TCArg("unsigned short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpFp_T",
			CArgs(5,
			TCArg("unsigned short *__restrict__", "In"),
			TCArg("signed short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpFps_T",
			CArgs(5,
			TCArg("signed short *__restrict__", "In"),
			TCArg("signed char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpUFps_T",
			CArgs(5,
			TCArg("signed short *__restrict__", "In"),
			TCArg("unsigned char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpFps_T",
			CArgs(5,
			TCArg("unsigned short *__restrict__", "In"),
			TCArg("signed char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpUFps_T",
			CArgs(5,
			TCArg("unsigned short *__restrict__", "In"),
			TCArg("unsigned char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpUFp_T",
			CArgs(5,
			TCArg("unsigned short *__restrict__", "In"),
			TCArg("unsigned short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);


	LibKernelTemplate("CNN_FpsUFps_T",
			CArgs(5,
			TCArg("signed char *__restrict__", "In"),
			TCArg("unsigned char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpsFps_T",
			CArgs(5,
			TCArg("unsigned char *__restrict__", "In"),
			TCArg("signed char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpsUFps_T",
			CArgs(5,
			TCArg("unsigned char *__restrict__", "In"),
			TCArg("unsigned char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpsFps_T",
			CArgs(5,
			TCArg("signed char *__restrict__", "In"),
			TCArg("signed char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpFp_T",
			CArgs(5,
			TCArg("signed short *__restrict__", "In"),
			TCArg("signed short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpsFp_T",
			CArgs(5,
			TCArg("signed char *__restrict__", "In"),
			TCArg("signed short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpsFp_T",
			CArgs(5,
			TCArg("unsigned char *__restrict__", "In"),
			TCArg("signed short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpsUFp_T",
			CArgs(5,
			TCArg("signed char *__restrict__", "In"),
			TCArg("unsigned short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpsUFp_T",
			CArgs(5,
			TCArg("unsigned char *__restrict__", "In"),
			TCArg("unsigned short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float16Fp_T",
			CArgs(5,
			TCArg("void *__restrict__", "In"),
			TCArg("signed short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float16UFp_T",
			CArgs(5,
			TCArg("void *__restrict__", "In"),
			TCArg("unsigned short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float16Fps_T",
			CArgs(5,
			TCArg("F16 *__restrict__", "In"),
			TCArg("signed char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float16UFps_T",
			CArgs(5,
			TCArg("F16 *__restrict__", "In"),
			TCArg("unsigned char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpFloat16_T",
			CArgs(5,
			TCArg("signed short *__restrict__", "In"),
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpFloat16_T",
			CArgs(5,
			TCArg("unsigned short *__restrict__", "In"),
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpsFloat16_T",
			CArgs(5,
			TCArg("signed char *__restrict__", "In"),
			TCArg("F16 *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpsFloat16_T",
			CArgs(5,
			TCArg("unsigned char *__restrict__", "In"),
			TCArg("F16 *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float32Fp_T",
			CArgs(5,
			TCArg("float *__restrict__", "In"),
			TCArg("signed short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float32UFp_T",
			CArgs(5,
			TCArg("float *__restrict__", "In"),
			TCArg("unsigned short *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float32Fps_T",
			CArgs(5,
			TCArg("float *__restrict__", "In"),
			TCArg("signed char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_Float32UFps_T",
			CArgs(5,
			TCArg("float *__restrict__", "In"),
			TCArg("unsigned char *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpFloat32_T",
			CArgs(5,
			TCArg("signed short *__restrict__", "In"),
			TCArg("float *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpFloat32_T",
			CArgs(5,
			TCArg("unsigned short *__restrict__", "In"),
			TCArg("float *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_FpsFloat32_T",
			CArgs(5,
			TCArg("signed char *__restrict__", "In"),
			TCArg("float *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("CNN_UFpsFloat32_T",
			CArgs(5,
			TCArg("unsigned char *__restrict__", "In"),
			TCArg("float *__restrict__", "Out"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("signed char *__restrict__", "Infos")
			)
	);
	LibKernelTemplate("KerMatTranspose_fp_T",
		CArgs(7,
			TCArg("void *__restrict__", "In"),
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned short int", "Feat"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned char", "Sx"),
			TCArg("unsigned char", "Sy")
			)
	);
	LibKernelTemplate("CNN_Concat_Width_Arg_T",
			CArgs(11,
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned short int", "H"),
			TCArg("void *__restrict__", "In1"),
			TCArg("unsigned short int", "W1"),
			TCArg("void *__restrict__", "In2"),
			TCArg("unsigned short int", "W2"),
			TCArg("void *__restrict__", "In3"),
			TCArg("unsigned short int", "W3"),
			TCArg("void *__restrict__", "In4"),
			TCArg("unsigned short int", "W4"),
			TCArg("unsigned char", "DataSize")
			)
	);
	LibKernelTemplate("CNN_Split_Width_Arg_T",
			CArgs(11,
			TCArg("void *__restrict__", "In"),
			TCArg("unsigned short int", "H"),
			TCArg("void *__restrict__", "Out1"),
			TCArg("unsigned short int", "W1"),
			TCArg("void *__restrict__", "Out2"),
			TCArg("unsigned short int", "W2"),
			TCArg("void *__restrict__", "Out3"),
			TCArg("unsigned short int", "W3"),
			TCArg("void *__restrict__", "Out4"),
			TCArg("unsigned short int", "W4"),
			TCArg("unsigned char", "DataSize")
			)
	);

	LibKernelTemplate("CNN_Padding_Arg_T",
			CArgs(8,
			TCArg("void *__restrict__", "In"),
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned short int", "Features"),
			TCArg("unsigned short int", "H"),
			TCArg("unsigned short int", "W"),
                        TCArg("v4s", "Pad"),
			TCArg("int", "PadValueI"),
			TCArg("float", "PadValueF")
			)
	);


	/****************************************************************************************************************/
	/* Kernels generic copy  */
	/****************************************************************************************************************/

	LibKernel("CNN_Copy_void", CALL_PARALLEL,
		  CArgs(3,
		  	TCArg("void *__restrict__", "In"),
		  	TCArg("void *__restrict__", "Out"),
		  	TCArg("unsigned int", "N")
		       ),
		  "KerCopy_void_T", NULL
	);
	LibKernel("CNN_Repeat_void", CALL_PARALLEL,
		  CArgs(4,
			TCArg("void *__restrict__", "In"),
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned int", "NRepeat"),
			TCArg("unsigned int", "NTile")
		       ),
		  "KerRepeat_void_T", NULL
	);
	LibKernel("CNN_NormRGB565_offset_fps", CALL_PARALLEL,
		CArgs(6,
			TCArg("unsigned short *__restrict__", "In"),
			TCArg("signed char *__restrict__", "Out0"),
			TCArg("signed char *__restrict__", "Out1"),
			TCArg("signed char *__restrict__", "Out2"),
			TCArg("unsigned short int", "W"),
			TCArg("unsigned short int", "H")
		     ),
		"KerNormRGB565_fps_T", NULL
	);

	LibKernel("CNN_NormRGB565_shift_fps", CALL_PARALLEL,
			CArgs(6,
				TCArg("unsigned short *__restrict__", "In"),
				TCArg("signed char *__restrict__", "Out0"),
				TCArg("signed char *__restrict__", "Out1"),
				TCArg("signed char *__restrict__", "Out2"),
				TCArg("unsigned short int", "W"),
				TCArg("unsigned short int", "H")
			     ),
			"KerNormRGB565_fps_T", NULL
		 );

	LibKernel("CNN_NormRGB888_offset_fps", CALL_PARALLEL,
			CArgs(6,
				TCArg("unsigned char *__restrict__", "In"),
				TCArg("signed char *__restrict__", "Out0"),
				TCArg("signed char *__restrict__", "Out1"),
				TCArg("signed char *__restrict__", "Out2"),
				TCArg("unsigned short int", "W"),
				TCArg("unsigned short int", "H")
			     ),
			"KerNormRGB888_fps_T", NULL
		 );

	LibKernel("CNN_NormRGB888_shift_fps", CALL_PARALLEL,
			CArgs(6,
				TCArg("unsigned char *__restrict__", "In"),
				TCArg("signed char *__restrict__", "Out0"),
				TCArg("signed char *__restrict__", "Out1"),
				TCArg("signed char *__restrict__", "Out2"),
				TCArg("unsigned short int", "W"),
				TCArg("unsigned short int", "H")
			     ),
			"KerNormRGB888_fps_T", NULL
		 );
	
	LibKernel("CNN_NormRGB16_fp", CALL_PARALLEL,
			CArgs(6,
				TCArg("unsigned char *__restrict__", "In"),
				TCArg("signed short int *__restrict__", "Out0"),
				TCArg("signed short int *__restrict__", "Out1"),
				TCArg("signed short int *__restrict__", "Out2"),
				TCArg("unsigned short int", "W"),
				TCArg("unsigned short int", "H")
			     ),
			"KerNormRGB16_fp_T", NULL
		 );

	LibKernel("CNN_NormBW_offset_fps", CALL_PARALLEL,
			CArgs(4,
				TCArg("unsigned char *__restrict__", "In"),
				TCArg("signed char *__restrict__", "Out"),
				TCArg("unsigned short int", "W"),
				TCArg("unsigned short int", "H")
			     ),
			"KerNormBW_fps_T", NULL
		 );

	LibKernel("CNN_NormBW_shift_fps", CALL_PARALLEL,
			CArgs(4,
				TCArg("unsigned char *__restrict__", "In"),
				TCArg("signed char *__restrict__", "Out"),
				TCArg("unsigned short int", "W"),
				TCArg("unsigned short int", "H")
			     ),
			"KerNormBW_fps_T", NULL
		 );

	LibKernel("CNN_NormBW_fp", CALL_PARALLEL,
			CArgs(4,
				TCArg("unsigned char *__restrict__", "In"),
				TCArg("signed short int *__restrict__", "Out"),
				TCArg("unsigned short int", "W"),
				TCArg("unsigned short int", "H")
			     ),
			"KerNormBW_fp_T", NULL
		 );

	LibKernelTemplate("CNN_Gather_T",
		CArgs(7,
			TCArg("void *__restrict__", "In"),
			TCArg("void *__restrict__", "Indexes"),
			TCArg("void *__restrict__", "Out"),
			TCArg("unsigned int", "InnerDim"),
			TCArg("unsigned int", "InnerStride"),
			TCArg("unsigned int", "IndexLength"),
			TCArg("unsigned int", "OuterDim")
		)
	);

	/****************************************************************************************************************/
	/* Kernels Gather functions  */
	/****************************************************************************************************************/

	LibKernel("CNN_Gather_8_8_1D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(1,-1,0,0,1), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_16_8_1D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(2,-1,0,0,2), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_8_16_1D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(1,-2,0,0,1), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_16_16_1D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(2,-2,0,0,2), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_8_32_1D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(1,-4,0,0,1), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_16_32_1D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(2,-4,0,0,2), 1,1,0,0,0,0));

	LibKernel("CNN_Gather_8_8_2D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(1,-1,0,0,1), 2,1,0,0,0,0));
	LibKernel("CNN_Gather_8_16_2D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(1,-2,0,0,1), 2,1,0,0,0,0));
	LibKernel("CNN_Gather_8_32_2D", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 0, CNN_Type(1,-4,0,0,1), 2,1,0,0,0,0));

	LibKernel("CNN_Gather_8_8_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(1,-1,0,0,1), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_16_8_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(2,-1,0,0,2), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_8_16_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(1,-2,0,0,1), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_16_16_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(2,-2,0,0,2), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_8_32_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(1,-4,0,0,1), 1,1,0,0,0,0));
	LibKernel("CNN_Gather_16_32_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(2,-4,0,0,2), 1,1,0,0,0,0));

	LibKernel("CNN_Gather_8_8_2D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(1,-1,0,0,1), 2,1,0,0,0,0));
	LibKernel("CNN_Gather_8_16_2D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(1,-2,0,0,1), 2,1,0,0,0,0));
	LibKernel("CNN_Gather_8_32_2D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),				0, 1, CNN_Type(1,-4,0,0,1), 2,1,0,0,0,0));

	LibKernel("CNN_Gather_8_8_Batched_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(1,-1,0,0,1), 1,2,0,0,0,0));
	LibKernel("CNN_Gather_16_8_Batched_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(2,-1,0,0,2), 1,2,0,0,0,0));
	LibKernel("CNN_Gather_8_16_Batched_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(1,-2,0,0,1), 1,2,0,0,0,0));
	LibKernel("CNN_Gather_16_16_Batched_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(2,-2,0,0,2), 1,2,0,0,0,0));
	LibKernel("CNN_Gather_8_32_Batched_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(1,-4,0,0,1), 1,2,0,0,0,0));
	LibKernel("CNN_Gather_16_32_Batched_1D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(2,-4,0,0,2), 1,2,0,0,0,0));

	LibKernel("CNN_Gather_8_8_Batched_2D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(1,-1,0,0,1), 2,2,0,0,0,0));
	LibKernel("CNN_Gather_8_16_Batched_2D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(1,-2,0,0,1), 2,2,0,0,0,0));
	LibKernel("CNN_Gather_8_32_Batched_2D_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER),			0, 1, CNN_Type(1,-4,0,0,1), 2,2,0,0,0,0));

	LibKernel("CNN_GatherElements_8_8_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(1,-1,0,0,1), 2,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_8_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(2,-1,0,0,2), 2,0,0,0,0,0));
	LibKernel("CNN_GatherElements_8_16_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(1,-2,0,0,1), 2,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_16_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(2,-2,0,0,2), 2,0,0,0,0,0));
	LibKernel("CNN_GatherElements_8_32_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(1,-4,0,0,1), 2,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_32_Outer", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(2,-4,0,0,2), 2,0,0,0,0,0));

	LibKernel("CNN_GatherElements_8_8_Middle", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(1,-1,0,0,1), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_8_Middle", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(2,-1,0,0,2), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_8_16_Middle", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(1,-2,0,0,1), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_16_Middle", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(2,-2,0,0,2), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_8_32_Middle", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(1,-4,0,0,1), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_32_Middle", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 0, CNN_Type(2,-4,0,0,2), 1,0,0,0,0,0));

	LibKernel("CNN_GatherElements_8_8_MiddlePar", CALL_PARALLEL, 0, "CNN_Gather_T",	CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 1, CNN_Type(1,-1,0,0,1), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_8_MiddlePar", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 1, CNN_Type(2,-1,0,0,2), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_8_16_MiddlePar", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 1, CNN_Type(1,-2,0,0,1), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_16_MiddlePar", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),	0, 1, CNN_Type(2,-2,0,0,2), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_8_32_MiddlePar", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),		0, 1, CNN_Type(1,-4,0,0,1), 1,0,0,0,0,0));
	LibKernel("CNN_GatherElements_16_32_MiddlePar", CALL_PARALLEL, 0, "CNN_Gather_T",CNN_Match(CNN_OperList(1, KOP_GATHER_ELEMENTS),	0, 1, CNN_Type(2,-4,0,0,2), 1,0,0,0,0,0));

	/****************************************************************************************************************/
	/* Kernels tensor type, scale and zeropoint conversions  */
	/****************************************************************************************************************/

	LibKernel("CNN_FpsUFps", CALL_PARALLEL, 0, "CNN_FpsUFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_ZEROPOINT),        0, 1, CNN_Type(1,0,0,0,-1), 0,0,0,0,1,1));
	LibKernel("CNN_FpsFp", CALL_PARALLEL, 0, "CNN_FpsFp_T",	                CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP),                  0, 1, CNN_Type(1,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_FpsFpScaled", CALL_PARALLEL, 0, "CNN_FpsFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(1,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_FpsUFpScaled", CALL_PARALLEL, 0, "CNN_FpsUFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(1,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_FpsUFpsScaled", CALL_PARALLEL, 0, "CNN_FpsUFps_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(1,0,0,0,-1), 0,0,0,0,1,1));
	LibKernel("CNN_FpsFpsScaled", CALL_PARALLEL, 0, "CNN_FpsFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_UFpsUFpsScaled", CALL_PARALLEL, 0, "CNN_UFpsUFps_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-1,0,0,0,-1), 0,0,0,0,1,1));

	LibKernel("CNN_UFpsFps", CALL_PARALLEL, 0, "CNN_UFpsFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_ZEROPOINT),        0, 1, CNN_Type(-1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_UFpsFp", CALL_PARALLEL, 0, "CNN_FpsFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP),                  0, 1, CNN_Type(-1,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpsFpScaled", CALL_PARALLEL, 0, "CNN_UFpsFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-1,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpsUFpScaled", CALL_PARALLEL, 0, "CNN_FpsUFp_T",        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-1,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpsUFp", CALL_PARALLEL, 0, "CNN_UFpsUFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP),                  0, 1, CNN_Type(-1,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpsFpsScaled", CALL_PARALLEL, 0, "CNN_UFpsFps_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-1,0,0,0,1), 0,0,0,0,1,1));

	LibKernel("CNN_FpUFp", CALL_PARALLEL, 0, "CNN_FpUFp_T",	                CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_ZEROPOINT),        0, 1, CNN_Type(2,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_FpFps", CALL_PARALLEL, 0, "CNN_FpFps_T",	                CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP),                  0, 1, CNN_Type(2,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_FpFpsScaled", CALL_PARALLEL, 0, "CNN_FpFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(2,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_FpUFpsScaled", CALL_PARALLEL, 0, "CNN_FpUFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(2,0,0,0,-1), 0,0,0,0,1,1));
	LibKernel("CNN_FpUFpScaled", CALL_PARALLEL, 0, "CNN_FpUFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(2,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_FpFpScaled", CALL_PARALLEL, 0, "CNN_FpFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_UFpFp", CALL_PARALLEL, 0, "CNN_UFpFp_T",	                CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_ZEROPOINT),        0, 1, CNN_Type(-2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpFps", CALL_PARALLEL, 0, "CNN_UFpFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP),                  0, 1, CNN_Type(-2,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_UFpUFps", CALL_PARALLEL, 0, "CNN_UFpUFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP),                  0, 1, CNN_Type(-2,0,0,0,-1), 0,0,0,0,1,1));
	LibKernel("CNN_UFpFpsScaled", CALL_PARALLEL, 0, "CNN_UFpFps_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-2,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_UFpUFpsScaled", CALL_PARALLEL, 0, "CNN_UFpUFps_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-2,0,0,0,-1), 0,0,0,0,1,1));
	LibKernel("CNN_UFpUFpScaled", CALL_PARALLEL, 0, "CNN_UFpUFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-2,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpFpScaled", CALL_PARALLEL, 0, "CNN_UFpFp_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FP_SCALE),            0, 1, CNN_Type(-2,0,0,0,2), 0,0,0,0,1,1));

        /* f16/f16a --> short */
	LibKernel("CNN_IEEE16FpSym", CALL_PARALLEL, 0, "CNN_Float16Fp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_IEEE16FpASym", CALL_PARALLEL, 0, "CNN_Float16Fp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP),                 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_BFloat16FpSym", CALL_PARALLEL, 0, "CNN_Float16Fp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_BFloat16FpASym", CALL_PARALLEL, 0, "CNN_Float16Fp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP),                 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_IEEE16UFpSym", CALL_PARALLEL, 0, "CNN_Float16UFp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_IEEE16UFpASym", CALL_PARALLEL, 0, "CNN_Float16UFp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP),                 0, 1, CNN_Type(2,0,0,0,-2), 0,0,0,0,1,1));

	LibKernel("CNN_BFloat16UFpSym", CALL_PARALLEL, 0, "CNN_Float16UFp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_BFloat16UFpASym", CALL_PARALLEL, 0, "CNN_Float16UFp_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP),                 0, 1, CNN_Type(2,0,0,0,-2), 0,0,0,0,1,1));

        /* f16/f16a --> char */
	LibKernel("CNN_Float16Fps", CALL_PARALLEL, 0, "CNN_Float16Fps_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_FP),                  0, 1, CNN_Type(2,0,0,0,1), 0,0,0,0,1,1));

	// LibKernel("CNN_IEEE16FpsSym", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_IEEE16Fps", CALL_PARALLEL, 0, "CNN_Quantize_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP),                 0, 1, CNN_Type(2,0,0,0,1), 0,0,0,0,1,1));

	// LibKernel("CNN_BFloat16FpsSym", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_BFloat16Fps", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP),                 0, 1, CNN_Type(2,0,0,0,1), 0,0,0,0,1,1));

	LibKernel("CNN_Float16UFps", CALL_PARALLEL, 0, "CNN_Float16UFps_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_FP),                  0, 1, CNN_Type(2,0,0,0,-1), 0,0,0,0,1,1));

	// LibKernel("CNN_IEEE16UFpsSym", CALL_PARALLEL, 0, "CNN_Quantize_T", 	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,-1), 0,0,0,0,1,1));
	LibKernel("CNN_IEEE16UFps", CALL_PARALLEL, 0, "CNN_Quantize_T", 	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FP),                 0, 1, CNN_Type(2,0,0,0,-1), 0,0,0,0,1,1));

	// LibKernel("CNN_BFloat16UFpsSym", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP_SYM),             0, 1, CNN_Type(2,0,0,0,-1), 0,0,0,0,1,1));
	LibKernel("CNN_BFloat16UFps", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FP),                 0, 1, CNN_Type(2,0,0,0,-1), 0,0,0,0,1,1));

        /* short --> f16/f16a */
	LibKernel("CNN_UFpIEEE16Sym", CALL_PARALLEL, 0, "CNN_UFpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL_SYM),             0, 1, CNN_Type(-2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpIEEE16ASym", CALL_PARALLEL, 0, "CNN_UFpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL),                 0, 1, CNN_Type(-2,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_UFpBFloat16Sym", CALL_PARALLEL, 0, "CNN_UFpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL_SYM),             0, 1, CNN_Type(-2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_UFpBFloat16ASym", CALL_PARALLEL, 0, "CNN_UFpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL),                 0, 1, CNN_Type(-2,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_FpIEEE16Sym", CALL_PARALLEL, 0, "CNN_FpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL_SYM),             0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_FpIEEE16ASym", CALL_PARALLEL, 0, "CNN_FpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL),                 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_FpBFloat16Sym", CALL_PARALLEL, 0, "CNN_FpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL_SYM),             0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_FpBFloat16ASym", CALL_PARALLEL, 0, "CNN_FpFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL),                 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));

        /* char --> f16/f16a */
	LibKernel("CNN_FpsFloat16", CALL_PARALLEL, 0, "CNN_FpsFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FL),                  0, 1, CNN_Type(1,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_FpsIEEE16", CALL_PARALLEL, 0, "CNN_Quantize_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL),                 0, 1, CNN_Type(1,0,0,0,2), 0,0,0,0,1,1));
	// LibKernel("CNN_FpsIEEE16Sym", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL_SYM),             0, 1, CNN_Type(1,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_FpsBFloat16", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL),                 0, 1, CNN_Type(1,0,0,0,2), 0,0,0,0,1,1));
	// LibKernel("CNN_FpsBFloat16Sym", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL_SYM),             0, 1, CNN_Type(1,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_UFpsFloat16", CALL_PARALLEL, 0, "CNN_UFpsFloat16_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FL),                  0, 1, CNN_Type(-1,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_UFpsIEEE16", CALL_PARALLEL, 0, "CNN_Quantize_T",	        CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL),                 0, 1, CNN_Type(-1,0,0,0,2), 0,0,0,0,1,1));
	// LibKernel("CNN_UFpsIEEE16Sym", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_IFL_SYM),             0, 1, CNN_Type(-1,0,0,0,2), 0,0,0,0,1,1));

	LibKernel("CNN_UFpsBFloat16", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL),                 0, 1, CNN_Type(-1,0,0,0,2), 0,0,0,0,1,1));
	// LibKernel("CNN_UFpsBFloat16Sym", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_BFL_SYM),             0, 1, CNN_Type(-1,0,0,0,2), 0,0,0,0,1,1));

        /* f32 --> char/short */
	LibKernel("CNN_Float32Fp", CALL_PARALLEL, 0, "CNN_Float32Fp_T",         CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_FP),                  0, 1, CNN_Type(4,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_Float32UFp", CALL_PARALLEL, 0, "CNN_Float32UFp_T",       CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_FP),                  0, 1, CNN_Type(4,0,0,0,-2), 0,0,0,0,1,1));
	LibKernel("CNN_Float32Fps", CALL_PARALLEL, 0, "CNN_Float32Fps_T",       CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_FP),                  0, 1, CNN_Type(4,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_Float32UFps", CALL_PARALLEL, 0, "CNN_Float32UFps_T",     CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_FP),                  0, 1, CNN_Type(4,0,0,0,-1), 0,0,0,0,1,1));

        /* char/short --> f32 */
	LibKernel("CNN_FpFloat32", CALL_PARALLEL, 0, "CNN_FpFloat32_T",         CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FL),                  0, 1, CNN_Type(2,0,0,0,4), 0,0,0,0,1,1));
	LibKernel("CNN_UFpFloat32", CALL_PARALLEL, 0, "CNN_UFpFloat32_T",       CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FL),                  0, 1, CNN_Type(-2,0,0,0,4), 0,0,0,0,1,1));
	LibKernel("CNN_FpsFloat32", CALL_PARALLEL, 0, "CNN_FpsFloat32_T",       CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FL),                  0, 1, CNN_Type(1,0,0,0,4), 0,0,0,0,1,1));
	LibKernel("CNN_UFpsFloat32", CALL_PARALLEL, 0, "CNN_UFpsFloat32_T",     CNN_Match(CNN_OperList(1, KOP_CONVERT_FP_FL),                  0, 1, CNN_Type(-1,0,0,0,4), 0,0,0,0,1,1));

        /* f16/f16a --> f16/f16a */
	LibKernel("CNN_BFloat16IEEE16", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_IFL),                0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_IEEE16BFloat16", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_BFL),                0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));

        /* f16/f32 --> f16/f32 */
	LibKernel("CNN_IEEE16Float32", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_IFL_FL),                0, 1, CNN_Type(2,0,0,0,4), 0,0,0,0,1,1));
	LibKernel("CNN_Float32IEEE16", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_IFL),                0, 1, CNN_Type(4,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_BFloat16Float32", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_BFL_FL),                0, 1, CNN_Type(2,0,0,0,4), 0,0,0,0,1,1));
	LibKernel("CNN_Float32BFloat16", CALL_PARALLEL, 0, "CNN_Quantize_T",	CNN_Match(CNN_OperList(1, KOP_CONVERT_FL_BFL),                0, 1, CNN_Type(4,0,0,0,2), 0,0,0,0,1,1));

	/****************************************************************************************************************/
	/* Kernels tensor/matrix transposes and permutations  */
	/****************************************************************************************************************/

	/* Matrix Transposition, byte, no scaling */
	LibKernel("CNN_ParTranspose_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_ParTransposeSxSy_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,-1,-1));
	LibKernel("CNN_Transpose_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 0, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_TransposeSxSy_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 0, CNN_Type(1,0,0,0,1), 0,0,0,0,-1,-1));

	/* Tensor Permutation (CHW), byte, no scaling */
	LibKernel("CNN_MatPermCHW2CWH_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2CWH), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2HWC_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2HWC), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2WHC_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2WHC), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2WCH_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2WCH), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2HCW_fps", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",	CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2HCW), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));

	/* Tensor Permutation (HWC), byte, no scaling */
	LibKernel("CNN_MatPermHWC2HCW_fps", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2HCW), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2WCH_fps", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2WCH), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2WHC_fps", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2WHC), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2CHW_fps", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2CHW), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2CWH_fps", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2CWH), 0, 1, CNN_Type(1,0,0,0,1), 0,0,0,0,1,1));

	/* Matrix Transposition, short */
	LibKernel("CNN_ParTranspose_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_ParTransposeSxSy_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,-1,-1));
	LibKernel("CNN_Transpose_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",			CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 0, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_TransposeSxSy_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATTRANSP), 0, 0, CNN_Type(2,0,0,0,2), 0,0,0,0,-1,-1));

	/* Tensor Permutation (CHW), short */
	LibKernel("CNN_MatPermCHW2CWH_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2CWH), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2HWC_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2HWC), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2WHC_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2WHC), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2WCH_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2WCH), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermCHW2HCW_fp", CALL_PARALLEL, 0, "KerMatTranspose_fp_T",		CNN_Match(CNN_OperList(1, KOP_MATPERM_CHW2HCW), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));

	/* Tensor Permutation (HCW), short, no scaling */
	LibKernel("CNN_MatPermHWC2HCW_fp", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2HCW), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2WCH_fp", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2WCH), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2WHC_fp", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2WHC), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2CHW_fp", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2CHW), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));
	LibKernel("CNN_MatPermHWC2CWH_fp", CALL_PARALLEL|CALL_HWC_KER, 0, "KerMatTranspose_fp_T",
											CNN_Match(CNN_OperList(1, KOP_MATPERM_HWC2CWH), 0, 1, CNN_Type(2,0,0,0,2), 0,0,0,0,1,1));

	/****************************************************************************************************************/
	/* Kernels matrix Concatenations over axis 1 (width)  */
	/****************************************************************************************************************/

	LibKernel("CNN_Concat_Width",    CALL_PARALLEL, 0, "CNN_Concat_Width_Arg_T", CNN_Match(CNN_OperList(1, KOP_CONCAT), 0, 0, CNN_Type(1,0,0,0,1),-1,-1,-1,-1,0,0));
	LibKernel("CNN_Concat_Width3",   CALL_PARALLEL, 0, "CNN_Concat_Width_Arg_T", CNN_Match(CNN_OperList(1, KOP_CONCAT), 0, 0, CNN_Type(1,0,0,0,1), 3, 3, 3, 3,0,0));
	LibKernel("CNN_ParConcat_Width", CALL_PARALLEL, 0, "CNN_Concat_Width_Arg_T", CNN_Match(CNN_OperList(1, KOP_CONCAT), 0, 1, CNN_Type(1,0,0,0,1),-1,-1,-1,-1,0,0));
	LibKernel("CNN_Split_Width",     CALL_PARALLEL, 0, "CNN_Split_Width_Arg_T" , CNN_Match(CNN_OperList(1, KOP_SPLIT),  0, 0, CNN_Type(1,0,0,0,1),-1,-1,-1,-1,0,0));
	LibKernel("CNN_Split_Width3",    CALL_PARALLEL, 0, "CNN_Split_Width_Arg_T" , CNN_Match(CNN_OperList(1, KOP_SPLIT),  0, 0, CNN_Type(1,0,0,0,1), 3, 3, 3, 3,0,0));
	LibKernel("CNN_ParSplit_Width",  CALL_PARALLEL, 0, "CNN_Split_Width_Arg_T" , CNN_Match(CNN_OperList(1, KOP_SPLIT),  0, 1, CNN_Type(1,0,0,0,1),-1,-1,-1,-1,0,0));

	/****************************************************************************************************************/
	/* Kernels 3D matrix explicit padding  */
	/****************************************************************************************************************/

        LibKernel("CNN_PadHWC_int8",  CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 0, CNN_Type( 1,0,0,0, 1), 0,0,0,0,0,0));
        LibKernel("CNN_PadHWC_uint8", CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 0, CNN_Type(-1,0,0,0,-1), 0,0,0,0,0,0));
        LibKernel("CNN_PadHWC_int16", CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 0, CNN_Type( 2,0,0,0, 2), 0,0,0,0,0,0));
        LibKernel("CNN_PadHWC_uint16",CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 0, CNN_Type(-2,0,0,0,-2), 0,0,0,0,0,0));
        LibKernel("CNN_PadHWC_fp16",  CALL_PARALLEL|CALL_FLOAT_KER, 0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 0, CNN_Type( 2,0,0,0, 2), 0,0,0,0,0,0));

        LibKernel("CNN_PadCHW_int8",  CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 1, CNN_Type( 1,0,0,0, 1), 0,0,0,0,0,0));
        LibKernel("CNN_PadCHW_uint8", CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 1, CNN_Type(-1,0,0,0,-1), 0,0,0,0,0,0));
        LibKernel("CNN_PadCHW_int16", CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 1, CNN_Type( 2,0,0,0, 2), 0,0,0,0,0,0));
        LibKernel("CNN_PadCHW_uint16",CALL_PARALLEL,                0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 1, CNN_Type(-2,0,0,0,-2), 0,0,0,0,0,0));
        LibKernel("CNN_PadCHW_fp16",  CALL_PARALLEL|CALL_FLOAT_KER, 0, "CNN_Padding_Arg_T" , CNN_Match(CNN_OperList(1, KOP_PAD),0, 1, CNN_Type( 2,0,0,0, 2), 0,0,0,0,0,0));

}

int CNN_Copy(
	char *Name,
	CNN_GenControl_T *Ctrl,
	int Sz,
	int FeatureSize
)

{
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

	int Fs = Abs(FeatureSize);

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
	}

	LayerOp = Sz;
	LayerBandwidth += Sz*2;

	GenTilingDebug("CNN_Copy: %s\n", Name);
	GenTilingDebug("In  => Feat: 1  Sz: %4d, FeatureSize: %4d\n", Sz, Fs);
	GenTilingDebug("Out => Feat: 1, Sz: %4d\n", Sz);
	GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	Kernel_T *Kernel = 0;
        if (!GraphControl.GraphL1Promotion) {
                int TileCons = ((Sz * Fs) > 1024)? (Sz * Fs / 4) : 4;
                while (!Kernel) {
                        if (TileCons > 4) {
                                AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
                                SetKernelOpts(KER_OPT_PRIVILEGE_MIN_MEMORY, KER_OPT_BUFFER_PROMOTE|KER_OPT_PARTIAL_BUFFER_PROMOTE);
                        }
                        Object_T **PKerArgs = AllocateKerArgs(2);
                        PKerArgs[0] = KerArg       ("In",   KerArgSpace(1,D0),   O_IN|O_DB,  1, 1, 1,  0, 0, 0, "In");
                        PKerArgs[1] = KerArgAliased("Out",  KerArgSpace(1,D0),0, O_OUT|O_DB, 1, 1, 1,  0, 0, 0, "Out");
                        Kernel = UserKernel(
                                Name,
                                KernelIterSpace(1, IterParSpace(D0, Sz * Fs, TileCons)),
                                TILE_HOR,
                                CArgs(2,
                                        TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),  "In"),
                                        TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "Out")
                                ),
                                Calls(0),
                                PKerArgs
                        );
                        TileCons /= 2;
                        SetKernelOpts(KER_OPT_BUFFER_PROMOTE|KER_OPT_PARTIAL_BUFFER_PROMOTE, KER_OPT_PRIVILEGE_MIN_MEMORY);
                        AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
                }
        } else {
                Object_T **PKerArgs = AllocateKerArgs(2);
                PKerArgs[0] = KerArg("In",   KerArgSpace(1,D0), O_IN|O_DB,  1, 1, 1,  0, 0, 0, "In");
                PKerArgs[1] = KerArg("Out",  KerArgSpace(1,D0), O_OUT|O_DB, 1, 1, 1,  0, 0, 0, "Out");
                Kernel = UserKernel(
                        Name,
                        KernelIterSpace(1, IterParSpace(D0, Sz * Fs, 4)),
                        TILE_HOR,
                        CArgs(2,
                                TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),  "In"),
                                TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "Out")
                        ),
                        Calls(1,
                                Call("CNN_Copy_void", LOC_D0,
                                        Bindings(3,
                                                K_Arg("In", KER_ARG_TILE),      /* Input tile */
                                                K_Arg("Out", KER_ARG_TILE),    	/* Output tile */
                                                K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0)    /* Input tile size */
                                        )
                                )
                        ),
                        PKerArgs
                );
        }
        if (Kernel) {
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
                AddKernelArgDimExplicit(Name, "In", ArgDType, 2, Sz, Fs);
                AddKernelArgDimExplicit(Name, "Out", ArgDType, 2, Sz, Fs);
        }
	return (Kernel!=0);
}

int CNN_Repeat(
	char *Name,
	CNN_GenControl_T *Ctrl,
	int Sz,
	int FeatureSize,
	int NRepeat
)

{
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;

	int Fs = Abs(FeatureSize);

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
	}

	LayerOp = Sz*NRepeat;
	LayerBandwidth += (Sz + Sz*NRepeat)*Fs;

	GenTilingDebug("CNN_Repeat: %s\n", Name);
	GenTilingDebug("In  => Feat: 1  Sz: %4d, Fs: %4d\n", Sz, Fs);
	GenTilingDebug("Out => Feat: 1, Sz: %4d\n", Sz*NRepeat);
	GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	Kernel_T *Kernel = UserKernel(
		Name,
		KernelIterSpace(2, IterParSpace(D0, NRepeat, 1), IterTiledSpace(T0)),
		TILE_VER,
		CArgs(2,
			TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),  "In"),
			TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "Out")
		),
		Calls(1,
			Call("CNN_Repeat_void", LOC_LOOP,
				Bindings(4,
					K_Arg("In", KER_ARG_TILE),      /* Input tile */
					K_Arg("Out", KER_ARG_TILE),     /* Output tile */
					K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0), /* Number of repetitions */
					K_Arg("In", KER_ARG_TILE_W)     /* Number of elements in this tile */
				)
			)
		),
		KerArgs(2,
			KerArg("In",   KerArgSpace(1,T0)   , O_IN|O_DB,  Sz*Fs, 1, 1,  0, 0, 8, "In"),
			KerArg("Out",  KerArgSpace(2,D0,T0), O_OUT|O_DB, Sz*Fs, 1, 1,  0, 0, 0, "Out")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
		AddKernelArgDimExplicit(Name, "In", ArgDType, 2, Sz, Fs);
		AddKernelArgDimExplicit(Name, "Out", ArgDType, 3, NRepeat, Sz, Fs);
	}
	return (Kernel!=0);
}

#if defined(__GNUC__) && __GNUC__ > 9
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif
int CNN_ConcatLastAxis_Generator2(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int Height,
	int NIns,
	KernelOper_T ConcatOper,
	...
)
{
	// NOTE: This generator relies on NNTOOL to generate basic kernels with more than 4 Inputs

	int ParFeat = 0, Fs = Abs(FeatureSize), Widths[(NIns<4)?4:NIns], OutWidth = 0, Unused = 0;

	va_list args;
	va_start(args, ConcatOper);
	for (int i=0; i<NIns; i++)
	{
		Widths[i] = va_arg(args, int);
		OutWidth += Widths[i];
	}
	va_end(args);
	for (int i=NIns; i<4; i++)
	{
		Widths[i] = 0;
	}

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
	}

	if (!(ConcatOper == KOP_CONCAT)) GenTilingError("CNN_ConcatLastAxis_Generator Kernel: %s, ConcatOper should be KOP_CONCAT", Name);

	char *ConcatKerName, ConcatKerTemp[255];
	if (NIns<=4) {
		ConcatKerName = CNN_FindMatchingKernel(
			ConcatOper, KOP_NONE, ParFeat,
			1, 0, 0, 0, 1,
			Widths[0]*Fs, Widths[1]*Fs, Widths[2]*Fs, Widths[3]*Fs, 0, 0,
			0, 0, 0, 0, 0, 0, 0
		);
		if (ConcatKerName==0) GenTilingError("CNN_ConcatLastAxis_Generator Kernel: %s, Can't find a matching basic kernel for Concatenate layer", Name);
	} else {
		snprintf(ConcatKerTemp, 255, "CNN_Concat_Width_In%d", NIns);
		ConcatKerName = &ConcatKerTemp[0];
	}

	unsigned long long int LayerOp = (int64_t) Height * OutWidth;
	unsigned long long int LayerBandwidth = (int64_t) 2*Height*OutWidth*Fs;

	GenTilingDebug("CNN_ConcatLastAxis_Generator: %s Size: %d\n", Name, Fs);
	for (int i=0; i<NIns; i++) {
		GenTilingDebug("In%d => H: %4d, W: %4d\n", i, Height, Widths[i]);
	}
	GenTilingDebug("Out   => H: %4d, W: %4d\n", Height, OutWidth);
	GenTilingDebug("%20s: %s\n", "ConcatKerName", ConcatKerName);
	GenTilingDebug("Nb Oper : %lld\n", LayerOp);

	CKernel_Arg_T **KCArgs = AllocateCArgs(1 + NIns);
	Object_T **KArgs = AllocateKerArgs(1 + NIns);
	ArgBindingDescr_T ** KBinds = AllocateBindings(1 + (1 + ((NIns<4)?4:NIns)) * 2);

	int Ca=0, Ka=0, Kb = 0;
	char ArgTemp[10];

	KBinds[Kb++] = K_Arg("Out", KER_ARG_TILE);
	KBinds[Kb++] = K_Arg("Out", KER_ARG_TILE_H);

	for (int i=0; i<NIns; i++) {
		snprintf(ArgTemp, 10, "In%d", i+1);
		KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), ArgTemp);
		if (i==0) {
			Ka++;
		} else {
			KArgs[Ka++] = KerArg(ArgTemp, KerArgSpace(1,T0), O_IN|O_DB,  Widths[i], Height, Fs, 0, 0, 0, ArgTemp);
		}
		KBinds[Kb++] = K_Arg(ArgTemp, KER_ARG_TILE);
		KBinds[Kb++] = K_Arg(ArgTemp, KER_ARG_TILE_W);
	}

	if (NIns<4) {
		for (int i=NIns; i<4; i++) {
			KBinds[Kb++] = AT_IGNORE_ARG_BINDING;
			KBinds[Kb++] = Imm(0);
		}
	}
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "Out");
	KArgs[Ka++] = KerArg("Out",   KerArgSpace(1,T0), O_OUT|O_DB,     OutWidth, Height, Fs, 0, 0, 0, "Out");

	KBinds[Kb++] = Imm(Fs);

	Kernel_T *Kernel = 0;
	int TileCons = 8;
	while (!Kernel) {
		GenTilingDebug("Trying find solution with TileCons: %d\n", TileCons);
		if (TileCons > 1) AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
		KArgs[0] = KerArg("In1", KerArgSpace(1,T0), O_IN|O_DB,  Widths[0], Height, Fs, 0, 0, TileCons, "In1");
		Kernel =
			UserKernel(Name,
				KernelIterSpace(1, IterTiledSpace(T0)),
				TILE_HOR,
				KCArgs,
				Calls(1, Call(ConcatKerName, LOC_LOOP, KBinds)),
				KArgs
			);
		if (TileCons > 1) AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
		TileCons /= 2;
	}
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		for (int i=0; i<NIns; i++) {
			snprintf(ArgTemp, 10, "In%d", i+1);
			AddKernelArgDimExplicit(Name, ArgTemp, ArgDType, 3, Height, Widths[i], Fs);
		}
		AddKernelArgDimExplicit(Name, "Out", ArgDType,   3, Height, OutWidth,   Fs);
	}
	return (Kernel!=0);
}
#if defined(__GNUC__) && __GNUC__ > 9
#pragma GCC diagnostic pop
#endif

int CNN_ConcatLastAxis_Generator(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int Height,

	int In1Width,
	int In2Width,
	int In3Width,
	int In4Width,

	KernelOper_T ConcatOper
)

{
	if (!In3Width) {
		return CNN_ConcatLastAxis_Generator2(Name, Ctrl, FeatureSize, Height, 2, ConcatOper, In1Width, In2Width);
	}
	if (!In4Width) {
		return CNN_ConcatLastAxis_Generator2(Name, Ctrl, FeatureSize, Height, 3, ConcatOper, In1Width, In2Width, In3Width);
	}

	return CNN_ConcatLastAxis_Generator2(Name, Ctrl, FeatureSize, Height, 4, ConcatOper, In1Width, In2Width, In3Width, In4Width);
}

#if defined(__GNUC__) && __GNUC__ > 9
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif
int CNN_SplitLastAxis_Generator2(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int Height,
	int NOuts,
	KernelOper_T SplitOper,
	...
)
{
	// NOTE: This generator relies on NNTOOL to generate basic kernels with more than 4 outputs
	// or where outputs are unused

	int ParFeat = 0, Fs = Abs(FeatureSize), Widths[(NOuts<4)?4:NOuts], InWidth = 0, Unused = 0;

	va_list args;
	va_start(args, SplitOper);
	for (int i=0; i<NOuts; i++)
	{
		Widths[i] = va_arg(args, int);
		// Width less than zero indicates unused. CArg/KArg will not be created.
		if (Widths[i]<0) {
			Unused++;
			InWidth += -Widths[i];
		} else {
			InWidth += Widths[i];
		}
	}
	va_end(args);
	for (int i=NOuts; i<4; i++)
	{
		Widths[i] = 0;
	}

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
	}

	if (!(SplitOper == KOP_SPLIT)) GenTilingError("CNN_SplitLastAxis_Generator Kernel: %s, SplitOper should be KOP_SPLIT", Name);

	char *SplitKerName, SplitKerTemp[255];
	if (NOuts<=4&&!Unused) {
		SplitKerName = CNN_FindMatchingKernel(
			SplitOper, KOP_NONE, ParFeat,
			1, 0, 0, 0, 1,
			Widths[0]*Fs, Widths[1]*Fs, Widths[2]*Fs, Widths[3]*Fs, 0, 0,
			0, 0, 0, 0, 0, 0, 0
		);
		if (SplitKerName==0) GenTilingError("CNN_SplitLastAxis_Generator Kernel: %s, Can't find a matching basic kernel for Concatenate layer", Name);
	} else {
		int c = snprintf(SplitKerTemp, 255, "CNN_Split_Width_In%d", NOuts);
		if (Unused) {
			c += snprintf(&SplitKerTemp[c], 255-c, "_Unused");
			for (int i=0; i<NOuts; i++)
			{
				if (Widths[i]<0)
				{
					c += snprintf(&SplitKerTemp[c], 255-c, "_%d", i);
				}
			}
		}
		SplitKerName = &SplitKerTemp[0];
	}

	unsigned long long int LayerOp = (int64_t) Height * InWidth;
	unsigned long long int LayerBandwidth = (int64_t) 2*Height*InWidth*Fs;

	GenTilingDebug("CNN_SplitLastAxis_Generator: %s Size: %d\n", Name, Fs);
	GenTilingDebug("In   => H: %4d, W: %4d\n", Height, InWidth);
	for (int i=0; i<NOuts; i++) {
		GenTilingDebug("Out%d => H: %4d, W: %4d%s\n", i, Height, (Widths[i]<0)?-Widths[i]:Widths[i], (Widths[i]<0)?" unused":"");
	}
	GenTilingDebug("%20s: %s\n", "SplitKerName", SplitKerName);
	GenTilingDebug("Nb Oper : %lld\n", LayerOp);

	CKernel_Arg_T **KCArgs = AllocateCArgs(1 + NOuts - Unused);
	Object_T **KArgs = AllocateKerArgs(1 + NOuts - Unused);
	ArgBindingDescr_T ** KBinds = AllocateBindings(1 + (1 + ((NOuts<4&&!Unused)?4:NOuts)) * 2);

	int Ca=0, Ka=0, Kb = 0;
	char ArgTemp[10];

	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "In");
	KArgs[Ka++] = KerArg("In",   KerArgSpace(1,T0), O_IN|O_DB,     InWidth, Height, Fs, 0, 0, 8, "In");
	KBinds[Kb++] = K_Arg("In", KER_ARG_TILE);
	KBinds[Kb++] = K_Arg("In", KER_ARG_TILE_H);

	for (int i=0; i<NOuts; i++) {
		if (Widths[i] > 0) {
			snprintf(ArgTemp, 10, "Out%d", i+1);
			KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), ArgTemp);
			KArgs[Ka++] = KerArg(ArgTemp, KerArgSpace(1,T0), O_OUT|O_DB,  Widths[i], Height, Fs, 0, 0, 0, ArgTemp);
			KBinds[Kb++] = K_Arg(ArgTemp, KER_ARG_TILE);
			KBinds[Kb++] = K_Arg(ArgTemp, KER_ARG_TILE_W);
		} else {
			// If unused width is still supplied
			// Generated kernel will skip the output
			KBinds[Kb++] = AT_IGNORE_ARG_BINDING;
			KBinds[Kb++] = Imm(-Widths[i]);
		}
	}

	if (NOuts<4&&!Unused) {
		for (int i=NOuts; i<4; i++) {
			KBinds[Kb++] = AT_IGNORE_ARG_BINDING;
			KBinds[Kb++] = Imm(0);
		}
	}

	KBinds[Kb++] = Imm(Fs);

	Kernel_T *Kernel =
		UserKernel(Name,
			KernelIterSpace(1, IterTiledSpace(T0)),
			TILE_HOR,
			KCArgs,
			Calls(1, Call(SplitKerName, LOC_LOOP, KBinds)),
			KArgs
		);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", ArgDType,   3, Height, InWidth,   Fs);
		for (int i=0; i<NOuts; i++) {
			if (Widths[i]<0) {
				continue;
			}
			snprintf(ArgTemp, 10, "Out%d", i+1);
			AddKernelArgDimExplicit(Name, ArgTemp, ArgDType, 3, Height, Widths[i], Fs);
		}
	}
	return (Kernel!=0);
}
#if defined(__GNUC__) && __GNUC__ > 9
#pragma GCC diagnostic pop
#endif

int CNN_SplitLastAxis_Generator(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int Height,

	int Out1Width,
	int Out2Width,
	int Out3Width,
	int Out4Width,

	KernelOper_T SplitOper
)

{
	if (!Out3Width) {
		return CNN_SplitLastAxis_Generator2(Name, Ctrl, FeatureSize, Height, 2, SplitOper, Out1Width, Out2Width);
	}
	if (!Out4Width) {
		return CNN_SplitLastAxis_Generator2(Name, Ctrl, FeatureSize, Height, 3, SplitOper, Out1Width, Out2Width, Out3Width);
	}

	return CNN_SplitLastAxis_Generator2(Name, Ctrl, FeatureSize, Height, 4, SplitOper, Out1Width, Out2Width, Out3Width, Out4Width);
}

static int CNN_MatTranspose_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,

	int Feat,
	int Width,
	int Height,

	KernelOper_T MatTransOper
)

{
	int Log = 1;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	unsigned int OutTileOrientation;
	int ParFeat = 2, HWC = 0;
	int Fs = Abs(FeatureSize);

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->TileOrientation != -1) TileOrientation = (Ctrl->TileOrientation==0)?TILE_HOR:TILE_VER;
		if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
		if (Ctrl->HWC != -1) HWC = Ctrl->HWC;
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
	}
	if (HWC) {
		return CNN_3DTensorPermute(Name, Ctrl, Feat, Fs, Width, Height, KOP_MATPERM_HWC2WHC);
	}

	unsigned long long int LayerOp = Width*Height*Feat*Fs;
	unsigned long long int LayerBandwidth = 0;

	if (!(MatTransOper == KOP_MATTRANSP)) GenTilingError("CNN_MatTranspose_Internal Kernel: %s, MatTransOper should be KOP_MATTRANSP", Name);

	if ((ParFeat == 2) && (Feat < 8))
		ParFeat = 0;
	else
		ParFeat = 1;

	char *MatTransKerName = CNN_FindMatchingKernel(MatTransOper, KOP_NONE, ParFeat, Fs, 0, 0, 0, Fs, 0,0,0,0,0,0, 0,0,0,0, 0, 0, 0);
	if (MatTransKerName==0) GenTilingError("CNN_MatTranspose_Internal Kernel: %s, Can't find a matching basic kernel for Matrix Transpose", Name);

	if (TileOrientation==TILE_HOR) OutTileOrientation = OBJ_CONSTRAINTS_TILE_VER; else OutTileOrientation = OBJ_CONSTRAINTS_TILE_HOR;
	LayerBandwidth += (int64_t) Width*Height*Fs;
	LayerBandwidth += (int64_t) Width*Height*Fs;
	if (Log) {
		GenTilingDebug("CNN_MatTranspose: %s %s%s, %d\n", Name, ParFeat?"Par Feat":"", HWC?", HWC":", CHW", Fs);
		GenTilingDebug("In  => Feat: %4d, W: %4d, H: %4d\n", Feat, Width, Height);
		GenTilingDebug("Out => Feat: %4d, W: %4d, H: %4d\n", Feat, Width, Height);
		if (MatTransKerName) GenTilingDebug("%20s: %s\n", "MatTransKerName", MatTransKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	Kernel_T *Kernel =
		UserKernel(Name,
			(ParFeat)?
			KernelIterSpace(2, IterParSpace(D0, Feat, 8), IterTiledSpace(T0)):
			KernelIterSpace(2, IterFixedSpace(D0, Feat), IterTiledSpace(T0)),
			TileOrientation,
			CArgs(2,
				TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),  "In"),
				TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "Out")
			),
			Calls(1,
				Call(MatTransKerName, LOC_LOOP,
					Bindings(7,
						K_Arg("In", KER_ARG_TILE),                      /* Input tile */
						K_Arg("Out", KER_ARG_TILE),                     /* Output tile */
						(ParFeat)?
						K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0):       /* Number of Matrices involved */
						Imm(1),                                         /* A single matrix */
						K_Arg("In", KER_ARG_TILE_W),                    /* Input tile width */
						K_Arg("In", KER_ARG_TILE_H),                    /* Input tile height */
						AT_IGNORE_ARG_BINDING,                          /* StrideX */
						AT_IGNORE_ARG_BINDING                           /* StrideY */
					)
				)
			),
			KerArgs(2,
				KerArg("In",   KerArgSpace(2,D0,T0), O_IN|O_DB,  Width, Height, Fs, 0, 0, 0, "In"),
				KerArg("Out",  KerArgSpace(2,D0,T0), O_OUT|O_DB, Height, Width, Fs, 0, OutTileOrientation, 0, "Out")
			)
		);
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
	if (!Kernel) {
		return CNN_3DTensorPermute(Name, Ctrl, FeatureSize, Feat, Width, Height, KOP_MATPERM_CHW2CWH);
	}
	AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
	AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

	AddKernelArgDimExplicit(Name, "In", ArgDType,  4, Feat, Height, Width, Fs);
	AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Feat, Width, Height, Fs);
	AT_PrepareForTest(Name,
				(v4s) {Fs, 0, 0, Fs},
				(v4s) {0,0,0,0},
				Feat, Feat, Width, Height,
				0,0, 0,0, 0,0, (v4s) 0,
				0,0, 0,0, 0,0, (v4s) 0,
				MatTransOper,
				0, 0);
	return 1;
}

/*********************************************************************************************************************************************************************
 	Generator for Matrix Transposition

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)

		FeatureSize:	1: byte, 2: half word, negative indicates unsigned

		InFeat		Number of matrices
		Width		For 1x1 convolution, width of an input feature map
		Height		For 1x1 convolution, height of an input feature map

		Signature:	Name(In, Out)

	CNN_MatTranspose
	
*********************************************************************************************************************************************************************/

int CNN_MatTranspose(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,

	int Feat,
	int Width,
	int Height,

	KernelOper_T MatTransOper
)

{
	if (Ctrl && Ctrl->HWC) return CNN_3DTensorPermute(Name, Ctrl, FeatureSize, Feat, Width, Height, KOP_MATPERM_HWC2WHC);
	else     	       return CNN_MatTranspose_Internal(Name, Ctrl, FeatureSize, Feat, Width, Height, MatTransOper);
}

/*********************************************************************************************************************************************************************
 	Generator for 3D Tensor permutations:  CHW => {CWH, HWC, WHC, WCH, HCW}, HWC => {HCW, WCH, CWH, CHW, WHC}

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)
		Size		Size in bytes of In/Out tensors

		Feat		Number of channels of the tensor
		Width		Tensor width
		Height		Tensor height

		MatPermOper	Permutation oper:  KOP_MATPERM_CHW2CWH, KOP_MATPERM_CHW2HWC, KOP_MATPERM_CHW2WHC, KOP_MATPERM_CHW2WCH, KOP_MATPERM_CHW2HCW
						   KOP_MATPERM_HWC2HCW, KOP_MATPERM_HWC2WCH, KOP_MATPERM_HWC2CWH, KOP_MATPERM_HWC2CHW, KOP_MATPERM_HWC2WHC

		Signature:	Name(In, Out)

	CNN_3DTensorPermute
	
*********************************************************************************************************************************************************************/

int CNN_3DTensorPermute(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,

	int Feat,
	int Width,
	int Height,

	KernelOper_T MatPermOper
)

{
	int Log = 1;
	int ParFeat = 1, HWC = 0;
	unsigned long long int LayerOp = (int64_t) Width*Height*Feat;
	unsigned long long int LayerBandwidth = 0;

	int Fs = Abs(FeatureSize);


	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->HWC != -1) HWC = Ctrl->HWC;
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
	}
	int KerLayout = HWC?CALL_HWC_KER:0;

	if (HWC==0) {
		if (!(MatPermOper == KOP_MATPERM_CHW2CWH || MatPermOper == KOP_MATPERM_CHW2HWC || MatPermOper == KOP_MATPERM_CHW2WHC ||
	      	      MatPermOper == KOP_MATPERM_CHW2WCH || MatPermOper == KOP_MATPERM_CHW2HCW))
			GenTilingError("CNN_3DTensorPermute Kernel: %s, CHW MatTransOper should be KOP_MATPERM_CHW2CWH, KOP_MATPERM_CHW2HWC, KOP_MATPERM_CHW2WHC, KOP_MATPERM_CHW2WCH or KOP_MATPERM_CHW2HCW", Name);
	} else {
		if (!(MatPermOper == KOP_MATPERM_HWC2CWH || MatPermOper == KOP_MATPERM_HWC2CHW || MatPermOper == KOP_MATPERM_HWC2WHC ||
	      	      MatPermOper == KOP_MATPERM_HWC2WCH || MatPermOper == KOP_MATPERM_HWC2HCW))
			GenTilingError("CNN_3DTensorPermute Kernel: %s, HWC MatTransOper should be KOP_MATPERM_HWC2CWH, KOP_MATPERM_HWC2HWC, KOP_MATPERM_HWC2WHC, KOP_MATPERM_HWC2WCH or KOP_MATPERM_HWC2HCW", Name);
	}
	char *MatPermKerName = CNN_FindMatchingKernelAttr(MatPermOper, KOP_NONE, ParFeat, KerLayout, Fs, 0, 0, 0, Fs, 0,0,0,0,0,0, 0,0,0,0, 0, 0, 0);
	if (MatPermKerName==0) GenTilingError("CNN_3DTensorPermute Kernel: %s, Can't find a matching basic kernel for 3D Tensor Permutation %d", Name, Fs);

	LayerBandwidth += (int64_t) Feat*Width*Height*1;
	if (Log) {
		GenTilingDebug("CNN_MatPermute: %s %s%s, %d\n", Name, ParFeat?"Par Feat":"", HWC?", HWC":", CHW", Fs);
		GenTilingDebug("In  => Feat: %4d, W: %4d, H: %4d\n", Feat, Width, Height);
		GenTilingDebug("Out => Feat: %4d, W: %4d, H: %4d\n", Feat, Width, Height);
		if (MatPermKerName) GenTilingDebug("%20s: %s\n", "MatPermKerName", MatPermKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	Object_T **PKerArgs = AllocateKerArgs(2);
	if (HWC==0) PKerArgs[0] = KerArg("In",   KerArgSpace(1,T0), O_IN|O_DB,  Width, Height*Feat, Fs,  0, 0, 0, "In");
	else        PKerArgs[0] = KerArg("In",   KerArgSpace(1,T0), O_IN|O_DB,  Feat, Width*Height, Fs,  0, 0, 0, "In");
	switch (MatPermOper) {
		case KOP_MATPERM_HWC2HCW:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Feat*Width, Height, Fs, 0, OBJ_CONSTRAINTS_TILE_VER, 0, "Out");
			break;
		case KOP_MATPERM_CHW2CWH:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Width*Height, Feat, Fs, 0, OBJ_CONSTRAINTS_TILE_VER, 0, "Out");
			break;
		case KOP_MATPERM_HWC2WCH:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Feat*Height, Width, Fs, 0, OBJ_CONSTRAINTS_TILE_VER, 0, "Out");
			break;
		case KOP_MATPERM_CHW2HWC:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Width*Feat, Height, Fs, 0, OBJ_CONSTRAINTS_TILE_VER, 0, "Out");
			break;
		case KOP_MATPERM_HWC2CWH:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Width*Height, Feat, Fs, 0, OBJ_CONSTRAINTS_TILE_HOR, 0, "Out");
			break;
		case KOP_MATPERM_CHW2WHC:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Height*Feat, Width, Fs, 0, OBJ_CONSTRAINTS_TILE_HOR, 0, "Out");
			break;
		case KOP_MATPERM_HWC2CHW:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Width*Height, Feat, Fs, 0, OBJ_CONSTRAINTS_TILE_HOR, 0, "Out");
			break;
		case KOP_MATPERM_CHW2WCH:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Height*Feat, Width, Fs, 0, OBJ_CONSTRAINTS_TILE_HOR, 0, "Out");
			break;
		case KOP_MATPERM_HWC2WHC:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Feat, Width*Height, Fs, 0, OBJ_CONSTRAINTS_TILE_VER, 0, "Out");
			break;
		case KOP_MATPERM_CHW2HCW:
			PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Width, Height*Feat, Fs, 0, OBJ_CONSTRAINTS_TILE_VER, 0, "Out");
			break;
	}
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
	Kernel_T *Kernel = UserKernel(Name,
			KernelIterSpace(1, IterTiledSpace(T0)),
			TILE_VER,
			CArgs(2, TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),  "In"), TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "Out")),
			Calls(1,
				Call(MatPermKerName, LOC_LOOP,
					Bindings(7,
						K_Arg("In", KER_ARG_TILE),	/* Input tile */
						K_Arg("Out", KER_ARG_TILE),	/* Output tile */
						Imm(Feat), 			/* Number of Channels */
						K_Arg("In", KER_ARG_TILE_W),	/* Input tile width */
						Imm(Height),			/* Input tile height */
						AT_IGNORE_ARG_BINDING,		/* StrideX */
						AT_IGNORE_ARG_BINDING		/* StrideY */
					)
				)
			),
			PKerArgs
		);
	AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
	if (Kernel==0) {
		GenTilingDebug("NEW SCHEME\n");
		PKerArgs[0] = KerArg("In", KerArgSpace(3,D2,D1,D0), O_IN|O_DB,  1, 1,  Fs,  0, 0, 0, "In");
		switch (MatPermOper) {
			case KOP_MATPERM_CHW2CWH:
			case KOP_MATPERM_HWC2HCW:
				PKerArgs[1] = KerArg("Out", KerArgSpace(3,D2,D0,D1), O_OUT|O_DB, 1, 1,  Fs,  0, 0, 0, "Out");
				break;
			case KOP_MATPERM_CHW2HWC:
			case KOP_MATPERM_HWC2WCH:
				PKerArgs[1] = KerArg("Out", KerArgSpace(3,D1,D0,D2), O_OUT|O_DB, 1, 1,  Fs,  0, 0, 0, "Out");
				break;
			case KOP_MATPERM_CHW2WHC:
			case KOP_MATPERM_HWC2CWH:
				PKerArgs[1] = KerArg("Out", KerArgSpace(3,D0,D1,D2), O_OUT|O_DB, 1, 1,  Fs,  0, 0, 0, "Out");
				break;
			case KOP_MATPERM_CHW2WCH:
			case KOP_MATPERM_HWC2CHW:
				PKerArgs[1] = KerArg("Out", KerArgSpace(3,D0,D2,D1), O_OUT|O_DB, 1, 1,  Fs,  0, 0, 0, "Out");
				break;
			case KOP_MATPERM_CHW2HCW:
			case KOP_MATPERM_HWC2WHC:
				PKerArgs[1] = KerArg("Out", KerArgSpace(3,D1,D2,D0), O_OUT|O_DB, 1, 1,  Fs,  0, 0, 0, "Out");
				break;
		}
		Kernel = UserKernel(Name,
				(HWC==0)?
				KernelIterSpace(3, IterParSpace(D2, Feat, 1), IterParSpace(D1, Height, 1), IterParSpace(D0, Width, Width)):
				KernelIterSpace(3, IterParSpace(D2, Height, 1), IterParSpace(D1, Width, Width), IterParSpace(D0, Feat, 1)),
				TILE_HOR,
				CArgs(2, TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),  "In"), TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType), "Out")),
				Calls(1,
					Call(MatPermKerName, LOC_D0,
						Bindings(7,
							K_Arg("In", KER_ARG_TILE),			/* Input tile */
							K_Arg("Out", KER_ARG_TILE),			/* Output tile */
							K_ArgPar("In", KER_ARG_PARTILE_SIZE, D2),	/* Number of Channels */
							K_Arg("In", KER_ARG_TILE_W),			/* Input tile width */
							K_Arg("In", KER_ARG_TILE_H),			/* Input tile height */
							AT_IGNORE_ARG_BINDING,				/* StrideX */
							AT_IGNORE_ARG_BINDING				/* StrideY */
						)
					)
				),
				PKerArgs
		);
	}
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", ArgDType, 4, Feat, Height, Width, Fs);
		switch (MatPermOper) {
			case KOP_MATPERM_CHW2CWH:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Feat, Width, Height, Fs);
				break;
			case KOP_MATPERM_CHW2HWC:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Height, Width, Feat, Fs);
				break;
			case KOP_MATPERM_CHW2WHC:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Width, Height, Feat, Fs);
				break;
			case KOP_MATPERM_CHW2WCH:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Width, Feat, Height, Fs);
				break;
			case KOP_MATPERM_CHW2HCW:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Height, Feat, Width, Fs);
				break;

			case KOP_MATPERM_HWC2HCW:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Height, Feat, Width, Fs);
				break;
			case KOP_MATPERM_HWC2WCH:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Width, Feat, Height, Fs);
				break;
			case KOP_MATPERM_HWC2WHC:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Width, Height, Feat, Fs);
				break;
			case KOP_MATPERM_HWC2CHW:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Feat, Height, Width, Fs);
				break;
			case KOP_MATPERM_HWC2CWH:
				AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, Feat, Width, Height, Fs);
				break;
		}
		AT_PrepareForTest(Name,
				  (v4s) {Fs, 0, 0, Fs},
				  (v4s) {0,0,0,0},
				  Feat, Feat, Width, Height,
				  0,0, 0,0, 0,0, (v4s) 0,
				  0,0, 0,0, 0,0, (v4s) 0,
				  MatPermOper,
				  0, 0);
	}
	return (Kernel!=0);
}


/*********************************************************************************************************************************************************************
  Generator for RGB565 image preprocessing:

Template:
Name:		Name of the generated user kernel

Width		Image width
Height		Image height

DoOffset    If true offset pixel by -128

Signature:	Name(In, Out)

Kop: KOP_NORM_RGB16, KOP_NORM_RGB565, KOP_NORM_RGB888

 *********************************************************************************************************************************************************************/

int CNN_NormRGB(
	char *Name,
	int Width,
	int Height,
	int DoOffset,
	KernelOper_T kop
       )

{
	int Log = 1;
	char *BodyName = AppendNames(Name, "Body");
	unsigned long long int LayerOp = (Width*Height*4) + (Width*Height*(DoOffset?2:1))/4;
	unsigned long long int LayerBandwidth = 0;

	char *NormRGBKerName = (kop==KOP_NORM_RGB16?"CNN_NormRGB16_fp":(kop==KOP_NORM_RGB565?(DoOffset?"CNN_NormRGB565_offset_fps":"CNN_NormRGB565_shift_fps"):(DoOffset?"CNN_NormRGB888_offset_fps":"CNN_NormRGB888_shift_fps")));

	LayerBandwidth += 2*Width*Height*1;
	LayerBandwidth += 3*Width*Height*1;

	if (Log) {
		GenTilingDebug("CNN_NormRGB%d: %s\n", (kop==KOP_NORM_RGB16?16:(kop==KOP_NORM_RGB565?565:888)), Name);
		GenTilingDebug("In  => Feat: %d W: %4d, H: %4d\n", (kop==KOP_NORM_RGB565?1:3), Width, Height);
		GenTilingDebug("Out => Feat: 3, W: %4d, H: %4d\n", Width, Height);
		if (NormRGBKerName) GenTilingDebug("%20s: %s\n", "KerName", NormRGBKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	Object_T **PKerArgs = AllocateKerArgs(4);
	PKerArgs[0] = KerArg("In",   KerArgSpace(1,T0), O_IN|O_DB,  Width*(kop==KOP_NORM_RGB565?1:3), Height, (kop==KOP_NORM_RGB565?2:1),  0, 0, 0, "In");
	PKerArgs[1] = KerArg("Out0", KerArgSpace(1,T0), O_OUT|O_DB, Width, Height, (kop==KOP_NORM_RGB16?2:1),  0, 0, 0, "Out0");
	PKerArgs[2] = KerArg("Out1", KerArgSpace(1,T0), O_OUT|O_DB, Width, Height, (kop==KOP_NORM_RGB16?2:1),  0, 0, 0, "Out1");
	PKerArgs[3] = KerArg("Out2", KerArgSpace(1,T0), O_OUT|O_DB, Width, Height, (kop==KOP_NORM_RGB16?2:1),  0, 0, 0, "Out2");
	OpenKernelGroup(Name);
	UserKernel(BodyName,
			KernelIterSpace(1, IterTiledSpace(T0)),
			TILE_HOR,
			CArgs(4, TCArg(CNN_ArgDataTypeUns((kop==KOP_NORM_RGB565?2:1),1,1),  "In"),
					 TCArg(CNN_ArgDataType((kop==KOP_NORM_RGB16?2:1),1,1), "Out0"),
					 TCArg(CNN_ArgDataType((kop==KOP_NORM_RGB16?2:1),1,1), "Out1"),
					 TCArg(CNN_ArgDataType((kop==KOP_NORM_RGB16?2:1),1,1), "Out2")
				 ),
			Calls(1,
				Call(NormRGBKerName, LOC_LOOP,
					Bindings(6,
						K_Arg("In", KER_ARG_TILE),	/* Input tile */
						K_Arg("Out0", KER_ARG_TILE),	/* Output tile */
						K_Arg("Out1", KER_ARG_TILE),	/* Output tile */
						K_Arg("Out2", KER_ARG_TILE),	/* Output tile */
						K_Arg((kop==KOP_NORM_RGB565?"In":"Out0"), KER_ARG_TILE_W),	/* tile width */
						K_Arg((kop==KOP_NORM_RGB565?"In":"Out0"), KER_ARG_TILE_H)	/* tile height */
						)
				    )
			     ),
			PKerArgs
		  );
	AddKernelInfos(BodyName, AT_KERINFO_OPER, LayerOp, 0);
	AddKernelInfos(BodyName, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
	AddKernelArgDim(BodyName, "In",   4, (kop==KOP_NORM_RGB565?1:3), Height, Width, (kop==KOP_NORM_RGB565?2:1));
	AddKernelArgDim(BodyName, "Out0", 4, 1, Height, Width, (kop==KOP_NORM_RGB16?2:1));
	AddKernelArgDim(BodyName, "Out1", 4, 1, Height, Width, (kop==KOP_NORM_RGB16?2:1));
	AddKernelArgDim(BodyName, "Out2", 4, 1, Height, Width, (kop==KOP_NORM_RGB16?2:1));
	CloseKernelGroup();
	CKernel_Arg_T **KCArgs = AllocateCArgs(2);
	int Ca=0;
	KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns((kop==KOP_NORM_RGB565?2:1),1,1),   "In");
	KCArgs[Ca++] = TCArg(CNN_ArgDataType(   (kop==KOP_NORM_RGB16?2:1), 1,1),  "Out");
	Object_T **KArgs = AllocateKerArgs(7);
	int Ka=0;
	KArgs[Ka++] = KerGroupArg("In",     O_IN,  Width*Height*(kop==KOP_NORM_RGB565?1:3), (kop==KOP_NORM_RGB565?2:1), "In");
	KArgs[Ka++] = KerGroupArg("Out",    O_OUT, Width*Height*3,                            (kop==KOP_NORM_RGB16?2:1), "Out");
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

int CNN_NormBW(
	char *Name,
	int Width,
	int Height,
	int DoOffset,
	KernelOper_T kop
       )
{
	int Log = 1;
	unsigned long long int LayerOp = Width*Height;
	unsigned long long int LayerBandwidth = 0;
	char *NormBWKerName = (kop==KOP_NORM_BW16?"CNN_NormBW_fp":(DoOffset?"CNN_NormBW_offset_fps":"CNN_NormBW_shift_fps"));

	LayerBandwidth += Width*Height*1;
	LayerBandwidth += Width*Height*1;

	if (Log) {
		GenTilingDebug("CNN_NormBW: %s\n", Name);
		GenTilingDebug("In  => Feat: 1 W: %4d, H: %4d\n", Width, Height);
		GenTilingDebug("Out => Feat: 1, W: %4d, H: %4d\n", Width, Height);
		if (NormBWKerName) GenTilingDebug("%20s: %s\n", "KerName", NormBWKerName);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

	Object_T **PKerArgs = AllocateKerArgs(2);
	PKerArgs[0] = KerArg("In",   KerArgSpace(1,T0), O_IN|O_DB,  Width, Height, 1,  0, 0, 0, "In");
	PKerArgs[1] = KerArg("Out",  KerArgSpace(1,T0), O_OUT|O_DB, Width, Height, (kop==KOP_NORM_BW16?2:1),  0, 0, 0, "Out");
	UserKernel(Name,
			KernelIterSpace(1, IterTiledSpace(T0)),
			TILE_HOR,
			CArgs(2, TCArg(CNN_ArgDataTypeUns(1,1,1),  "In"), TCArg(CNN_ArgDataType((kop==KOP_NORM_BW16?2:1),1,1), "Out")),
			Calls(1,
				Call(NormBWKerName, LOC_LOOP,
					Bindings(4,
						K_Arg("In", KER_ARG_TILE),      /* Input tile */
						K_Arg("Out", KER_ARG_TILE),    /* Output tile */
						K_Arg("In", KER_ARG_TILE_W),    /* Input tile width */
						K_Arg("In", KER_ARG_TILE_H)     /* Input tile width */
						)
				    )
			     ),
			PKerArgs
		  );
	AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
	AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
	AddKernelArgDim(Name, "In", 4, 1, Height, Width, 1);
	AddKernelArgDim(Name, "Out", 4, 1, Height, Width, 1);
	return 0;
}

int CNN_Norm(
	char *Name,
	int Width,
	int Height,
	int DoOffset,
	KernelOper_T kop
       )
{
	if (kop == KOP_NORM_BW || kop == KOP_NORM_BW16) {
		return CNN_NormBW(Name, Width, Height, DoOffset, kop);
	} else {
		return CNN_NormRGB(Name, Width, Height, DoOffset, kop);
	}
}

int CNN_Convert(
	char *Name,
	int In_DataSize,
	int Out_DataSize,
	int Sz,
	KernelOper_T kop
)
{
	int Log = 1;
	unsigned long long int LayerOp = 1 * Sz;
	unsigned long long int LayerBandwidth = 0;
	char *ConvertKerName = CNN_FindMatchingKernel(
		kop, KOP_NONE, 1,
		In_DataSize, 0, 0, 0, Out_DataSize, 0,0,0,0,1,1, 0,0,0,0, 0, 0, 0);
	if (ConvertKerName==0) GenTilingError("CNN_Convert Kernel: %s, Can't find a matching basic kernel for tensor conversion", Name);

	int In_Unsigned = In_DataSize < 0, Out_Unsigned = Out_DataSize < 0;
	int Is = Abs(In_DataSize);
        int Os = Abs(Out_DataSize);
	int In_Float = KOP_IS_FLOAT_CONVERT_IN(kop);
	int Out_Float = KOP_IS_FLOAT_CONVERT_OUT(kop);

#ifdef __EMUL__
	if (In_Float) Is = 4;
	if (Out_Float) Os = 4;
#endif
	LayerBandwidth += Sz*(Is + Os);

	if (Log) {
		GenTilingDebug("CNN_Convert: %s\n", Name);
		GenTilingDebug("Kernel: %s\n", ConvertKerName);
		GenTilingDebug("In  => Feat: 1 N: %4d\n", Sz);
		GenTilingDebug("Out => Feat: 1, N: %4d\n", Sz);
		GenTilingDebug("Nb Oper : %lld\n", LayerOp);
	}

        int NoInfos = ( (kop==KOP_CONVERT_FP_FP) || KOP_IS_FLOAT_TO_FLOAT(kop) );
	// char *In_DataType = (In_Float?CNN_ArgDataTypeFEx(In_DataSize, 1, 1, KOP_FLOAT_TYPE_IN(kop)):(In_Unsigned?CNN_ArgDataTypeUns(In_DataSize, 1, 1):CNN_ArgDataType(In_DataSize, 1, 1)));
	// char *Out_DataType = (Out_Float?CNN_ArgDataTypeFEx(Out_DataSize, 1, 1, KOP_FLOAT_TYPE_OUT(kop)):(Out_Unsigned?CNN_ArgDataTypeUns(Out_DataSize, 1, 1):CNN_ArgDataType(Out_DataSize, 1, 1)));

	Object_T **PKerArgs = AllocateKerArgs(NoInfos?2:3);
	PKerArgs[0] = KerArg("In",   KerArgSpace(1,D0), O_IN|O_DB,            1, 1, Is,  0, 0, 0, "In");
	PKerArgs[1] = KerArg("Out",  KerArgSpace(1,D0), O_OUT|O_DB,           1, 1, Os,  0, 0, 0, "Out");
	if (!NoInfos)
	PKerArgs[2] = KerArg("Infos",KerArgSpace(1,T0), O_IN|O_BUFF|O_NTILED, 1, 1, 8,  0, 0, 0, "Infos");
	Kernel_T *Kernel = UserKernel(Name,
				KernelIterSpace(2, IterTiledSpace(T0), IterParSpace(D0, Sz, 8)),
				TILE_HOR,
				CArgs(3,
					TCArg(CNN_ArgDataTypeExplicit(In_DataSize, 1, 1, KOP_ARG_TYPE_IN(kop) ), "In"),
					TCArg(CNN_ArgDataTypeExplicit(Out_DataSize,1, 1, KOP_ARG_TYPE_OUT(kop)), "Out"),
					(NoInfos?AT_NO_C_ARG:TCArg(CNN_ArgDataType(1,1,1), "Infos"))
				),
				Calls(1,
					Call(ConvertKerName, LOC_D0,
						Bindings(5,
							K_Arg("In", KER_ARG_TILE),      /* Input tile */
							K_Arg("Out", KER_ARG_TILE),    	/* Output tile */
							K_ArgPar("In", KER_ARG_PARTILE_SIZE, D0),    /* Input tile width */
							Imm(1),    /* Input tile height */
							(NoInfos?AT_IGNORE_ARG_BINDING:K_Arg("Infos", KER_ARG_TILE))
						)
					)
				),
				PKerArgs
			);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
                AddKernelArgDimExplicit(Name, "In",  KOP_ARG_TYPE_IN(kop),  3, 1, Sz, Is);
                AddKernelArgDimExplicit(Name, "Out", KOP_ARG_TYPE_OUT(kop), 3, 1, Sz, Os);
		if (!NoInfos)
		AddKernelArgDim(Name, "Infos", 2, 8, 1);
	}
	return (Kernel!=0);
}

/*********************************************************************************************************************************************************************
 	Generator for Gather

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)
		FeatureSize	Size in bytes of In/Out tensors
		IndexSize	Size in bytes of index tensor (-1 or -2 i.e. always unsigned)

		OuterDim	Outer dimension of input. Gather is performed for each outer element.
		InnerDim	Size of the axis over which the gather is performed
		InnerStride	Size number of inner items indexes i.e. Inner dimension of axis InnerDim

		IsBatched	If 1 OuterDim indexes both input and indexes. i.e. indexes are (OuterDim, IndexLength)
				otherwise Indexes are 1D tensor of IndexLength length

		IndexLength	Length of index tensor in IndexSize items

		GatherOper	Gather oper:  KOP_GATHER

		Signature:	Name(In, Indexes, Out)

	CNN_Gather

	Kernels: 8bit or 16bit indexes, 1D, 2D or 3D Indexes

*********************************************************************************************************************************************************************/

int CNN_Gather(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int IndexSize,

	int OuterDim,
	int InnerDim,
	int InnerStride,

	int IsBatched,

	int IndexLength,

	KernelOper_T GatherOper
)

{
	int Log = 1, IsFloat=0;

	int Fs = Abs(FeatureSize);

	unsigned long long int LayerOp = (int64_t) OuterDim * IndexLength * InnerStride;
	unsigned long long int LayerBandwidth = (OuterDim * IndexLength * InnerStride * Fs) * 2 + OuterDim * InnerDim * InnerStride * Fs;

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
	}
        IsFloat = ARGTYPE_IS_FLOAT(ArgDType);


	int KerChoice = 0, Try=0;
	Kernel_T *Kernel = 0;
	while (1) {
		char *GatherKerName = CNN_FindMatchingKernelAttr(GatherOper, KOP_NONE, (OuterDim>1)?1:0, 0, (InnerStride==1)?Fs:1, IndexSize, 0, 0, (InnerStride==1)?Fs:1, (InnerStride==1)?1:2, (IsBatched)?2:1,0,0,0,0, 0,0,0,0, 0, 0, 0);
		if (!GatherKerName) GenTilingError("CNN_Gather Kernel: %s, Can't find a matching basic kernel for Tensor %dD Gather", Name, (InnerStride==1)?1:2);

		if (Log) {
			GenTilingDebug("CNN_Gather: %s Inner %dD Try: %d%s\n", Name, (InnerStride==1)?1:2, Try, KerChoice?" on FC":" on Cluster");
			GenTilingDebug("In  	 => Outer:  %4d%s, Inner: %4d, Stride: %4d Size: %4d%s\n", OuterDim, IsBatched?" BATCHED ":"", InnerDim, InnerStride, Fs, IsFloat?" Float":"");
			GenTilingDebug("Indexes  => Length: %4d  Size:  %4d\n", IndexLength, IndexSize);
			GenTilingDebug("Out 	 => Outer:  %4d, Inner: %4d, Stride: %4d\n", OuterDim, IndexLength, InnerStride);
			if (GatherKerName) GenTilingDebug("%20s: %s\n", "GatherKerName", GatherKerName);
			GenTilingDebug("Nb Oper : %lld\n", LayerOp);
		}
		if (KerChoice==0) {
			Object_T **PKerArgs = AllocateKerArgs(3);
			int PArgIdx=0;
			PKerArgs[PArgIdx++] = KerArg("In",	KerArgSpace(1,T0), O_IN|O_DB,		 InnerDim * InnerStride, 	OuterDim,		Fs,  0, 0, 0, "In");
			PKerArgs[PArgIdx++] = KerArg("Indexes",	KerArgSpace(1,T0), O_BUFF|O_IN|O_NTILED, IndexLength, 			IsBatched?OuterDim:1,	Abs(IndexSize), 0, 0, 0, "Indexes");
			PKerArgs[PArgIdx++] = KerArg("Out",	KerArgSpace(1,T0), O_OUT|O_DB,		 IndexLength * InnerStride,	OuterDim,		Fs,  0, 0, 0, "Out");

			AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
			Kernel = UserKernel(Name,
					KernelIterSpace(1, IterTiledSpace(T0)),
					TILE_HOR,
					CArgs(3,
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"In"),
						TCArg(CNN_ArgDataTypeUns(Abs(IndexSize),1,1),	"Indexes"),
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"Out")
					),
					Calls(1,
						Call(GatherKerName, LOC_LOOP,
							Bindings(7,
								K_Arg("In", KER_ARG_TILE),	/* Input */
								K_Arg("Indexes", KER_ARG_TILE),	/* Indexes */
								K_Arg("Out", KER_ARG_TILE),	/* Output */
								Imm(InnerDim), 			/* Inner Axis size */
								Imm(InnerStride * Fs), /* Inner Stride in bytes */
								Imm(IndexLength),
								K_Arg("In", KER_ARG_TILE_H)
							)
						)
					),
					PKerArgs
				);
			AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
			if (Kernel) break; else {
				Try++; KerChoice++;
				free(PKerArgs);
				continue;
			}
		} else if (KerChoice==1) {
			LayerBandwidth = 0;
			Object_T **PKerArgs = AllocateKerArgs(3);
			int PArgIdx=0;
			PKerArgs[PArgIdx++] = KerArg("In",	KerArgSpace(1,T0), O_BUFF|O_IN|O_NTILED,	InnerDim * InnerStride, 	OuterDim, 		Fs,  0, 0, 0, "In");
			PKerArgs[PArgIdx++] = KerArg("Indexes",	KerArgSpace(1,T0), O_BUFF|O_IN|O_NTILED,	IndexLength, 			IsBatched?OuterDim:1,	Abs(IndexSize),  0, 0, 0, "Indexes");
			PKerArgs[PArgIdx++] = KerArg("Out",	KerArgSpace(1,T0), O_BUFF|O_OUT|O_NTILED,	IndexLength * InnerStride, 	OuterDim, 		Fs,  0, 0, 0, "Out");

			Kernel = UserKernelFC(Name,
					KernelIterSpace(1, IterTiledSpace(T0)),
					TILE_HOR,
					CArgs(3,
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"In"),
						TCArg(CNN_ArgDataTypeUns(Abs(IndexSize),1,1),	"Indexes"),
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"Out")
					),
					Calls(1,
						Call(GatherKerName, LOC_LOOP,
							Bindings(7,
								K_Arg("In", KER_ARG_TILE),	/* Input */
								K_Arg("Indexes", KER_ARG_TILE),	/* Indexes */
								K_Arg("Out", KER_ARG_TILE),	/* Output */
								Imm(InnerDim), 			/* Inner Axis size */
								Imm(InnerStride * Fs), /* Inner Stride in bytes */
								Imm(IndexLength),
								Imm(OuterDim)
							)
						)
					),
					PKerArgs
				);
			break;
		}
	}
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", ArgDType, 3, OuterDim, InnerDim * InnerStride, Fs);
		AddKernelArgDim(Name, "Indexes", 3, IsBatched?OuterDim:1, IndexLength, IndexSize);
		AddKernelArgDimExplicit(Name, "Out", ArgDType, 3, OuterDim, IndexLength * InnerStride, Fs);
	}
	return (Kernel!=0);
}

/*********************************************************************************************************************************************************************
 	Generator for GatherElements

	Template:
		Name:		Name of the generated user kernel

		Ctrl:		Overide generator default options (TileOrientation, Parallel Features), Def=(TILE_HOR, 1)
		FeatureSize	Size in bytes of In/Out tensors
		IndexSize	Size in bytes of index tensor (-1 or -2 i.e. always unsigned)

		Dim0		Outer dimension of input.
		GatherDim	Dimension of the GatherElements axis.
				If Dim0 > 0 then shape is (Dim0/GatherDim, GatherDim, Dim1)
				If Dim0 == 0 then shape is (Dim1, GatherDim)
		Dim1		Inner dimension of input

		GatherOper	Gather oper:  KOP_GATHER_ELEMENTS

		Signature:	Name(In, Indexes, Out)

	CNN_GatherElements

	Kernels: 8bit or 16bit indexes

*********************************************************************************************************************************************************************/

int CNN_GatherElements(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int FeatureSize,
	int IndexSize,

	int Dim0,
	int GatherDim,
	int Dim1,

	KernelOper_T GatherOper
)
{
	// If gatherelements axis is already last axis this is just a batched gather
	if (Dim0==0) return CNN_Gather(Name, Ctrl, FeatureSize, IndexSize, Dim1, GatherDim, 1, 1, GatherDim, KOP_GATHER);
	if ((Dim0%GatherDim)!=0) GenTilingError("CNN_GatherElements Kernel: %s, Dim0 must be a multiple of GatherDim", Name);

	int Log = 1, IsFloat=0;

	int Fs = Abs(FeatureSize);

	unsigned long long int LayerOp = (int64_t) Dim0?Dim0*Dim1:Dim1*GatherDim;
	unsigned long long int LayerBandwidth = LayerOp * 3;

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
	}
        IsFloat = ARGTYPE_IS_FLOAT(ArgDType);

	int Try=0, IsOuter=((Dim0/GatherDim) == 1), PreferredDiv=(!IsOuter)?8:1, OnFC=0;
	Kernel_T *Kernel = 0;
	while (1) {
		
		char *GatherKerName = CNN_FindMatchingKernelAttr(KOP_GATHER_ELEMENTS, KOP_NONE, (PreferredDiv>1)?1:0, 0, Fs, IndexSize, 0, 0, Fs, IsOuter?2:1, 0,0,0,0,0, 0,0,0,0, 0, 0, 0);
		if (!GatherKerName) GenTilingError("CNN_GatherElements Kernel: %s, Can't find a matching basic kernel for GatherElements", Name);

		if (Log) {
			GenTilingDebug("CNN_GatherElements: %s Try %d%s\n", Name, Try, OnFC?" On FC":"", PreferredDiv>1?" Par":"");
			if (IsOuter)
				GenTilingDebug("In/Out	 => ([%4d], %4d) Size: %4d%s\n", GatherDim, Dim1, Fs, IsFloat?" Float":"");
			else
				GenTilingDebug("In/Out   => (%4d, [%4d], %4d) Size: %4d%s\n", Dim0/GatherDim, GatherDim, Dim1, Fs, IsFloat?" Float":"");

			GenTilingDebug("Indexes  => Length: %4d  Size:  %4d\n", Dim0*Dim1, IndexSize);
			if (GatherKerName) GenTilingDebug("%20s: %s\n", "GatherKerName", GatherKerName);
			GenTilingDebug("Nb Oper : %lld\n", LayerOp);
		}

		int InnerDim = (IsOuter)?Dim1:Dim1*GatherDim;
		int OuterDim = (IsOuter)?Dim0:Dim0/GatherDim;

		if (!OnFC) {
			int Tiled = (IsOuter)?(O_NTILED|O_BUFF):O_DB;
			Object_T **PKerArgs = AllocateKerArgs(3);
			int PArgIdx=0;
			PKerArgs[PArgIdx++] = KerArg("In",	KerArgSpace(1, T0), O_IN|Tiled,	 InnerDim, OuterDim, Fs,  0, 0, PreferredDiv, "In");
			PKerArgs[PArgIdx++] = KerArg("Indexes",	KerArgSpace(1, T0), O_IN|Tiled,  InnerDim, OuterDim, Abs(IndexSize), 0, 0, 0, "Indexes");
			PKerArgs[PArgIdx++] = KerArg("Out",	KerArgSpace(1, T0), O_OUT|Tiled, InnerDim, OuterDim, Fs,  0, 0, 0, "Out");

			AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
			Kernel = UserKernel(Name,
					KernelIterSpace(1, IterTiledSpace(T0)),
					TILE_HOR,
					CArgs(3,
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"In"),
						TCArg(CNN_ArgDataTypeUns(Abs(IndexSize),1,1),	"Indexes"),
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"Out")
					),
					Calls(1,
						Call(GatherKerName, LOC_LOOP,
							Bindings(7,
								K_Arg("In", KER_ARG_TILE),	/* Input */
								K_Arg("Indexes", KER_ARG_TILE),	/* Indexes */
								K_Arg("Out", KER_ARG_TILE),	/* Output */
								Imm(Dim1),			/* Inner Axis size */
								AT_IGNORE_ARG_BINDING, 		/* Inner Stride in bytes */
								Imm(GatherDim),
								(IsOuter)?Imm(OuterDim):K_Arg("In", KER_ARG_TILE_H)
							)
						)
					),
					PKerArgs
				);
			AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
			if (!Kernel) {
				if (PreferredDiv == 8) PreferredDiv = 1;
				else OnFC = 1;
				Try++;
				free(PKerArgs);
				continue;
			}
		} else {
			Object_T **PKerArgs = AllocateKerArgs(3);
			int PArgIdx=0;
			PKerArgs[PArgIdx++] = KerArg("In",	KerArgSpace(1, T0), O_IN|O_NTILED|O_BUFF, InnerDim, OuterDim,	Fs,  0, 0, 0, "In");
			PKerArgs[PArgIdx++] = KerArg("Indexes",	KerArgSpace(1, T0), O_IN|O_NTILED|O_BUFF, InnerDim, OuterDim,	Abs(IndexSize), 0, 0, 0, "Indexes");
			PKerArgs[PArgIdx++] = KerArg("Out",	KerArgSpace(1, T0), O_OUT|O_NTILED|O_BUFF,InnerDim, OuterDim,	Fs,  0, 0, 0, "Out");

			Kernel = UserKernel(Name,
					KernelIterSpace(1, IterTiledSpace(T0)),
					TILE_HOR,
					CArgs(3,
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"In"),
						TCArg(CNN_ArgDataTypeUns(Abs(IndexSize),1,1),	"Indexes"),
						TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"Out")
					),
					Calls(1,
						Call(GatherKerName, LOC_LOOP,
							Bindings(7,
								K_Arg("In", KER_ARG_TILE),	/* Input */
								K_Arg("Indexes", KER_ARG_TILE),	/* Indexes */
								K_Arg("Out", KER_ARG_TILE),	/* Output */
								Imm(Dim1),			/* Inner Axis size */
								AT_IGNORE_ARG_BINDING, 		/* Inner Stride in bytes */
								Imm(GatherDim),
								Imm(OuterDim)
							)
						)
					),
					PKerArgs
				);
		}
		break;
	}
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", ArgDType, 3, Dim0, Dim1, Fs);
		AddKernelArgDim(Name, "Indexes", 3, Dim0, Dim1, IndexSize);
		AddKernelArgDimExplicit(Name, "Out", ArgDType, 3, Dim0, Dim1, Fs);
	}
	return (Kernel!=0);
}

int CNN_StridedSlice(
	char *Name,
	CNN_GenControl_T *Ctrl,

        char *BasicKernelFunc,
	int FeatureSize,
	int InSize,
        int OutSize
)
{
	int Log = 1;

	int Fs = Abs(FeatureSize);

	unsigned long long int LayerOp = (int64_t) Fs * OutSize;
	unsigned long long int LayerBandwidth = Fs * (InSize + OutSize);

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
	}       
        Object_T **PKerArgs = AllocateKerArgs(3);
        int PArgIdx=0;

        long long int ObjType = 0;
        int DisableL2L2 = 0;
        if (!GraphControl.GraphL1Promotion) ObjType = O_L2_BUFFER;
        PKerArgs[0] = KerArg       ("In",   KerArgSpace(1,T0),   O_IN|ObjType|O_BUFF|O_NTILED,  InSize,  1, Fs,  0, 0, 4, "In");
        PKerArgs[1] = KerArg       ("Buff", KerArgSpace(1,T0),                O_BUFF|O_NTILED,  OutSize, 1, Fs,  0, 0, 0, "");
        PKerArgs[2] = KerArgAliased("Out",  KerArgSpace(1,T0),1, O_OUT|ObjType|O_BUFF|O_NTILED, OutSize, 1, Fs,  0, 0, 0, "Out");

	Kernel_T *Kernel = 0;

        Kernel = UserKernel(Name,
                KernelIterSpace(1, IterTiledSpace(T0)),
                TILE_HOR,
                CArgs(2,
                        TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"In"),
                        TCArg(CNN_ArgDataTypeExplicit(FeatureSize,1,1,ArgDType),	"Out")
                ),
                Calls(1,
                        Call(BasicKernelFunc, LOC_LOOP,
                                Bindings(3,
                                        K_Arg("In", KER_ARG_TILE),	/* Input */
                                        K_Arg("Buff", KER_ARG_TILE),	/* L1Buffer */
                                        K_Arg("Out", KER_ARG_TILE)	/* Output */
                                )
                        )
                ),
                PKerArgs
        );
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In", ArgDType,  2, InSize, Fs);
		AddKernelArgDimExplicit(Name, "Out", ArgDType, 2, OutSize, Fs);
	}
	return (Kernel!=0);
}

/*

        CNN_Padding_Generator:
                Dim1: H
                Dim2: W
                Dim3: C
                TILE_HOR: W is always in its entirety

*/

int CNN_Padding_Generator(
	char *Name,
	CNN_GenControl_T *Ctrl,

        float PadValue,
        int ItemSize,

        int ParSpaceDim,
        int Dim1,
        int Dim2,

        int PadBefore1,
        int PadAfter1,
        int PadBefore2,
        int PadAfter2
)
{
	int Log = 1, IsFloat=0;

	int Fs = Abs(ItemSize);
        int TotPad1 = PadBefore1 + PadAfter1;
        int TotPad2 = PadBefore2 + PadAfter2;
        Dim1 = Max(Dim1, 1);
        Dim2 = Max(Dim2, 1);
        int ParSpaceFirst = ParSpaceDim > 0;
        ParSpaceDim = Abs(ParSpaceDim);
        ParSpaceDim = Max(ParSpaceDim, 1);

	unsigned long long int LayerOp = (int64_t) Fs * ((Dim1+TotPad1)*(Dim2+TotPad2)*(ParSpaceDim));
	unsigned long long int LayerBandwidth = Fs * ((Dim1*Dim2*ParSpaceDim) + ((Dim1+TotPad1)*(Dim2+TotPad2)*(ParSpaceDim)));

	ArgType_T ArgDType = ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != -1) ArgDType = Ctrl->ArgDType;
		if (Ctrl->FloatDump != -1 && Ctrl->FloatDump) {
			IsFloat = 1;
		}
	}

        char *PadKerName = CNN_FindMatchingKernelAttr(KOP_PAD, KOP_NONE, ParSpaceFirst, IsFloat?CALL_FLOAT_KER:0, ItemSize,0,0,0,ItemSize, 0,0,0,0,0,0, 0,0,0,0, 0,0,0);
        if (PadKerName == 0) GenTilingError("Cannot find Basic kernel for layer %s with in/out size of %d\n", Name, ItemSize);

        Object_T **PKerArgs = AllocateKerArgs(2);
        int PArgIdx=0;
        v4s Pad = {PadBefore2, PadAfter2, PadBefore1, PadAfter1};

        KernelArgDimDescrT *KerArgSpaceDIn  = KerArgSpace(1,T0);
        KernelArgDimDescrT *KerArgSpaceDOut = KerArgSpace(1,T0);
        if (ParSpaceDim > 1) {
                KerArgSpaceDIn  = ParSpaceFirst?KerArgSpace(2,D0,T0):KerArgSpace(2,T0,D0);
                KerArgSpaceDOut = ParSpaceFirst?KerArgSpace(2,D0,T0):KerArgSpace(2,T0,D0);
        }

        PKerArgs[0] = KerArgP("In",  KerArgSpaceDIn,  O_IN|O_DB,   Dim2,         Dim1,         Dim2, Dim1, Pad, Pad, Fs, 0, 0, 4, "In");
        PKerArgs[1] = KerArg ("Out", KerArgSpaceDOut, O_OUT|O_DB,  Dim2+TotPad2, Dim1+TotPad1,                       Fs, 0, 0, 0, "Out");

        UserSymbols(4,
                US_Float("PadValueF", PadValue),
                US_Int("PadValueI", (int) PadValue),
                US_Int("PadBefore1", PadBefore1),
                US_Int("PadAfter1", PadAfter1)
        );

	Kernel_T *Kernel = 0;
        Kernel = UserKernel(Name,
                ParSpaceDim>1?
                KernelIterSpace(2, IterParSpace(D0, ParSpaceDim, 8), IterTiledSpace(T0)):
                KernelIterSpace(1, IterTiledSpace(T0)),
                TILE_HOR,
                CArgs(2,
                        TCArg(CNN_ArgDataTypeExplicit(ItemSize,1,1,ArgDType),	"In"),
                        TCArg(CNN_ArgDataTypeExplicit(ItemSize,1,1,ArgDType),	"Out")
                ),
                Calls(1,
                        Call(PadKerName, LOC_LOOP,
                                Bindings(8,
                                        K_Arg("In", KER_ARG_TILE),	/* Input */
                                        K_Arg("Out", KER_ARG_TILE),	/* Output */
                                        ParSpaceDim>1?K_ArgPar("Out", KER_ARG_PARTILE_SIZE, D0):Imm(1),	/* Input */
                                        K_Arg("In", KER_ARG_TILE_H),	/* Input */
                                        K_Arg("In", KER_ARG_TILE_W),	/* Input */
                                        K_Arg("In", KER_ARG_TILE_PAD),
                                        IsFloat?AT_IGNORE_ARG_BINDING:BindKExpr("PadValueI"),
                                        IsFloat?BindKExpr("PadValueF"):AT_IGNORE_ARG_BINDING
                                )
                        )
                ),
                PKerArgs
        );
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                if (ParSpaceFirst) {
                        AddKernelArgDimExplicit(Name, "In", ArgDType,  4, ParSpaceDim, Dim1,         Dim2,         Fs);
                        AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, ParSpaceDim, TotPad1+Dim1, TotPad2+Dim2, Fs);
                } else {
                        AddKernelArgDimExplicit(Name, "In", ArgDType,  4, Dim1,         Dim2,         ParSpaceDim, Fs);
                        AddKernelArgDimExplicit(Name, "Out", ArgDType, 4, TotPad1+Dim1, TotPad2+Dim2, ParSpaceDim, Fs);
                }
	}
	return (Kernel!=0);
}
