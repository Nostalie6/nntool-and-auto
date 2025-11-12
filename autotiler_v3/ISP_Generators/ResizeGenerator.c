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
#include <string.h>
#include "AutoTilerLib.h"
#include "ResizeGenerator.h"

#define D0	KER_ITER_D0
#define T0	KER_ITER_TILE0
#ifndef Abs
#define Abs(x) (((x)<0)?-(x):(x))
#endif

static int GetDataSize(int FloatType) {
        if (FloatType == ARG_FLOAT32)
                return 4;

        if ((FloatType == ARG_IEEE16) || (FloatType == ARG_FLOAT))
                return 2;

        return -2;
}

void LoadResizeLibrary()
{
	LibKernelTemplate("KerResize_ArgT",
		CArgs(12,
			TCArg("void * __restrict__", "In"),
			TCArg("unsigned int", "Win"),
			TCArg("unsigned int", "Hin"),
			TCArg("void * __restrict__", "Out"),
			TCArg("unsigned int", "Wout"),
			TCArg("unsigned int", "HTileIn"),
			TCArg("unsigned int", "HTileOut"),
			TCArg("unsigned int", "HTileInIndex"),
			TCArg("unsigned int", "HTileOutIndex"),
			TCArg("unsigned int", "WStep"),
			TCArg("unsigned int", "HStep"),
			TCArg("unsigned int", "Channels"))
	);

	/* Work on a single Plane (Grayscale) */
	LibKernel("KerResizeBilinear",                    CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type(-1,0,0,0,-1), -1,-1,0,0,0,0));
	LibKernel("KerResizeBilinearHalfPixel",           CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-1,0,0,0,-1), -1,-1,0,0,0,0));
	LibKernel("KerResizeLinear",                      CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type(-1,0,0,0,-1),  1,-1,0,0,0,0));
	LibKernel("KerResizeLinearHalfPixel",             CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-1,0,0,0,-1),  1,-1,0,0,0,0));
	LibKernel("KerResizeBilinearSigned",              CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type( 1,0,0,0, 1), -1,-1,0,0,0,0));
	LibKernel("KerResizeBilinearHalfPixelSigned",     CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 1,0,0,0, 1), -1,-1,0,0,0,0));
	LibKernel("KerResizeLinearSigned",                CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type( 1,0,0,0, 1),  1,-1,0,0,0,0));
	LibKernel("KerResizeLinearHalfPixelSigned",       CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 1,0,0,0, 1),  1,-1,0,0,0,0));
	LibKernel("KerResizeBilinearSigned_Q16",          CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeBilinearHalfPixelSigned_Q16", CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeLinearSigned_Q16",            CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
	LibKernel("KerResizeLinearHalfPixelSigned_Q16",   CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
	LibKernel("KerResizeBilinearUnsigned_Q16",        CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeBilinearHalfPixelUnsigned_Q16",CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeLinearUnsigned_Q16",          CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	       0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
	LibKernel("KerResizeLinearHalfPixelUnsigned_Q16", CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
        /* Float kernels */
	LibKernel("KerResizeBilinear_fp16",               CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeBilinear_f16",                CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeBilinear_f16a",               CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
        LibKernel("KerResizeBilinearHalfPixel_fp16",      CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeBilinearHalfPixel_f16",       CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeBilinearHalfPixel_f16a",      CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeLinear_fp16",                 CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeLinear_f16",                  CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeLinear_f16a",                 CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
        LibKernel("KerResizeLinearHalfPixel_fp16",        CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeLinearHalfPixel_f16",         CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeLinearHalfPixel_f16a",        CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));

	LibKernel("KerResizeNearestNeighbor",             CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-1,0,0,0,-1), -1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighbor1D",           CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-1,0,0,0,-1),  1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighborSigned",       CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 1,0,0,0, 1), -1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighbor1DSigned",     CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 1,0,0,0, 1),  1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighborSigned_Q16",   CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighbor1DSigned_Q16", CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighborUnsigned_Q16", CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighbor1DUnsigned_Q16",CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighbor_fp16",        CALL_FLOAT_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeNearestNeighbor1D_fp16",      CALL_FLOAT_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));

	/* Work on multiple Planes in HWC order */
	LibKernel("KerResizeHWCBilinear",                    CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type(-1,0,0,0,-1), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCBilinearHalfPixel",           CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type(-1,0,0,0,-1), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinear",                      CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type(-1,0,0,0,-1),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinearHalfPixel",             CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type(-1,0,0,0,-1),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCBilinearSigned",              CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type( 1,0,0,0, 1), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCBilinearHalfPixelSigned",     CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type( 1,0,0,0, 1), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinearSigned",                CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type( 1,0,0,0, 1),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinearHalfPixelSigned",       CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type( 1,0,0,0, 1),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCBilinearSigned_Q16",          CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCBilinearHalfPixelSigned_Q16", CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinearSigned_Q16",            CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinearHalfPixelSigned_Q16",   CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCBilinearUnsigned_Q16",        CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCBilinearHalfPixelUnsigned_Q16",CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinearUnsigned_Q16",          CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	     		 0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinearHalfPixelUnsigned_Q16", CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL),		 0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
        /* Float kernels */
	LibKernel("KerResizeHWCBilinear_fp16",               CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	        0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeHWCBilinear_f16",                CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	        0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeHWCBilinear_f16a",               CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),	        0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
        LibKernel("KerResizeHWCBilinearHalfPixel_fp16",      CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeHWCBilinearHalfPixel_f16",       CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
        LibKernel("KerResizeHWCBilinearHalfPixel_f16a",      CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCLinear_fp16",                 CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeHWCLinear_f16",                  CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeHWCLinear_f16a",                 CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE),           0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
        LibKernel("KerResizeHWCLinearHalfPixel_fp16",        CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL|CALL_GENERIC_F16, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeHWCLinearHalfPixel_f16",         CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
        LibKernel("KerResizeHWCLinearHalfPixel_f16a",        CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL,                  0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_BILINEAR_RESIZE_HALFPIXEL), 0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));

	LibKernel("KerResizeHWCNearestNeighbor",             CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-1,0,0,0,-1), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighbor1D",           CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-1,0,0,0,-1),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighborSigned",       CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 1,0,0,0, 1), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighbor1DSigned",     CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 1,0,0,0, 1),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighborSigned_Q16",   CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighbor1DSigned_Q16", CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighborUnsigned_Q16", CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-2,0,0,0,-2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighbor1DUnsigned_Q16",CALL_HWC_KER|CALL_PARALLEL, 		0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type(-2,0,0,0,-2),  1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighbor_fp16",        CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2), -1,-1,0,0,0,0));
	LibKernel("KerResizeHWCNearestNeighbor1D_fp16",      CALL_HWC_KER|CALL_FLOAT_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_NEAREST_NEIGHBOR_RESIZE), 0, 1, CNN_Type( 2,0,0,0, 2),  1,-1,0,0,0,0));

        /* Dilate Resize kernels */
        LibKernel("KerDilateResize2Dfps",      CALL_PARALLEL,              0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(1,0,0,0,1), -1,-1,0,0,0,0));
        LibKernel("KerDilateResize2Dfp",       CALL_PARALLEL,              0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(2,0,0,0,2), -1,-1,0,0,0,0));
        LibKernel("KerDilateResize1Dfps",      CALL_PARALLEL,              0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(1,0,0,0,1),  1,-1,0,0,0,0));
        LibKernel("KerDilateResize1Dfp",       CALL_PARALLEL,              0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(2,0,0,0,2),  1,-1,0,0,0,0));

        LibKernel("KerDilateResize2DHWCfps",   CALL_HWC_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(1,0,0,0,1), -1,-1,0,0,0,0));
        LibKernel("KerDilateResize2DHWCfp",    CALL_HWC_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(2,0,0,0,2), -1,-1,0,0,0,0));
        LibKernel("KerDilateResize1DHWCfps",   CALL_HWC_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(1,0,0,0,1),  1,-1,0,0,0,0));
        LibKernel("KerDilateResize1DHWCfp",    CALL_HWC_KER|CALL_PARALLEL, 0, "KerResize_ArgT", CNN_Match(CNN_OperList(1, KOP_DILATE_RESIZE), 0, 1, CNN_Type(2,0,0,0,2),  1,-1,0,0,0,0));

	LibKernel("KerResizeDilatePar1Dfps", CALL_PARALLEL,
		CArgs(5,
			TCArg("signed char * __restrict__", "In"),
			TCArg("unsigned int", "Hin"),
			TCArg("unsigned int", "Win"),
			TCArg("signed char * __restrict__", "Out"),
			TCArg("unsigned int", "Pad")),
		"KerResizeDilate1Dfps_ArgT",
		NULL
	);
	LibKernel("KerResizeDilatePar1Dfp", CALL_PARALLEL,
		CArgs(5,
			TCArg("signed short * __restrict__", "In"),
			TCArg("unsigned int", "Hin"),
			TCArg("unsigned int", "Win"),
			TCArg("signed short * __restrict__", "Out"),
			TCArg("unsigned int", "Pad")),
		"KerResizeDilate1Dfp_ArgT",
		NULL
	);
	LibKernel("KerResizeDilate1Dfps", CALL_PARALLEL,
		CArgs(5,
			TCArg("signed char * __restrict__", "In"),
			TCArg("unsigned int", "Hin"),
			TCArg("unsigned int", "Win"),
			TCArg("signed char * __restrict__", "Out"),
			TCArg("unsigned int", "Pad")),
		"KerResizeDilate1Dfps_ArgT",
		NULL
	);
	LibKernel("KerResizeDilate1Dfp", CALL_PARALLEL,
		CArgs(5,
			TCArg("signed short * __restrict__", "In"),
			TCArg("unsigned int", "Hin"),
			TCArg("unsigned int", "Win"),
			TCArg("signed short * __restrict__", "Out"),
			TCArg("unsigned int", "Pad")),
		"KerResizeDilate1Dfp_ArgT",
		NULL
	);
}

static int GenerateMultiChannelDilateResizeInternal_v2(char *Name, CNN_GenControl_T *Ctrl, unsigned int Channels, unsigned int Win, unsigned int Hin, InOut_t InOut_Type, int In_DataSize, int StrideW, int StrideH)
{
	char *ResizeKerName = 0;

	unsigned int Hout = (Hin-1) * StrideH + 1;
	unsigned int Wout = (Win-1) * StrideW + 1;

        int HWC = 0;
        ArgType_T FloatType = (InOut_Type==FLOAT_INOUT) ? ARG_FLOAT : ARG_INT;
	if (InOut_Type==UNSIGNED_INOUT&&In_DataSize>0) In_DataSize = -In_DataSize;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->HWC) HWC = 1;
	}
        int KerLayout = HWC?CALL_HWC_KER:0;

	int NeedH, NeedW;
	ResizeKerName = CNN_FindMatchingKernelAttr(KOP_DILATE_RESIZE, KOP_NONE, 1, KerLayout, Abs(In_DataSize),Abs(In_DataSize),0,0,0, Hin,Win,0,0,0,0, &NeedH,&NeedW,0,0,0,0, 0);
	if (!ResizeKerName) GenTilingError(
		"GenerateMultiChannelDilateResize: No kernel found for %s %d bits\n",
		(InOut_Type==FLOAT_INOUT?"Float":((InOut_Type==UNSIGNED_INOUT)?"Unsigned Int":"Int")),
		Abs(In_DataSize)*8
        );

	int LayerOp = Channels * Wout * Hout;
	int LayerBandwidth = Channels * Win * Hin + Channels * Hout * Wout;

	GenTilingDebug("%s\n", ResizeKerName);
	GenTilingDebug("InFeat: %d, Win: %d, Hin: %d, Wout: %d, Hout: %d, DataSize: %d\n", Channels, Win, Hin, Wout, Hout, In_DataSize);
	GenTilingDebug("Nb Oper : %lld\n", LayerOp);

        UserSymbols(1, US_Int("Channels", Channels));
	Kernel_T *Kernel = UserKernel(Name,
		HWC?
		// In HWC all the channels must fit in one tile
		KernelIterSpace(1, IterTiledSpace(T0)):
		KernelIterSpace(2, IterFixedSpace(D0, Channels), IterTiledSpace(T0)),
		TILE_HOR,
		CArgs(2,
			TCArg(CNN_ArgDataTypeExplicit(In_DataSize,1,1,FloatType), "In"),
                        TCArg(CNN_ArgDataTypeExplicit(In_DataSize,1,1,FloatType), "Out")
                ),
		Calls(1, Call(ResizeKerName, LOC_LOOP,
			Bindings(12,
				K_Arg("In", KER_ARG_TILE),
				K_Arg("In", KER_ARG_W),
				K_Arg("In", KER_ARG_H),
				K_Arg("Out", KER_ARG_TILE),
				K_Arg("Out", KER_ARG_W),
				K_Arg("In", KER_ARG_TILE_H),
				K_Arg("Out", KER_ARG_TILE_H),
				K_Arg("In", KER_ARG_TILE_BASE),
				K_Arg("Out", KER_ARG_TILE_BASE),
				Imm(StrideW),
				Imm(StrideH),
				HWC?Imm(Channels):AT_IGNORE_ARG_BINDING
				)
			)
		),
		KerArgs(2,
			// Overlap of 1 to keep next input row in input
			KerArg("In" , HWC?KerArgSpace(1,T0):KerArgSpace(2,D0,T0), OBJ_IN_DB,  Win,  Hin,  (HWC?Channels:1) * Abs(In_DataSize), 0, 0, 0, "In"),
			KerArgP("Out", HWC?KerArgSpace(1,T0):KerArgSpace(2,D0,T0), OBJ_OUT_DB, Wout, Hout, Wout, Hout, (v4s) {0, StrideW-1, 0, StrideH-1}, (v4s) {0, StrideW-1, 0, StrideH-1}, (HWC?Channels:1) * Abs(In_DataSize), 0, 0, 0, "Out")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In",  FloatType, 4, Channels, Hin, Win, In_DataSize);
		AddKernelArgDimExplicit(Name, "Out", FloatType, 4, Channels, Hout, Wout, In_DataSize);
	}
	return (Kernel!=0);

}

int DilateResizeGenerator(char *Name, CNN_GenControl_T *Ctrl, unsigned int Channels, unsigned int Win, unsigned int Hin, InOut_t InOut_Type, int In_DataSize, int StrideW, int StrideH)
{
        return GenerateMultiChannelDilateResizeInternal_v2(Name, Ctrl, Channels, Win, Hin, InOut_Type, In_DataSize, StrideW, StrideH);
}

int GenerateMultiChannelDilateResizeInternal(char *Name, unsigned int Channels, unsigned int Win, unsigned int Hin, InOut_t InOut_Type, int In_DataSize, int StrideW, int StrideH)
{

	char *ResizeKerName = 0;
	char* (*DTypeFunc)() = 0;
	void (*DTypeInfoFunc)(char *, char *, int, ...) = 0;
	if (Hin != 1) GenTilingError("GenerateMultiChannelDilateResize: Only 1D resizes supported\n");
	unsigned int Hout = 1;
	unsigned int Wout = Win * StrideW - StrideW + 1;
	switch (InOut_Type) {
		case FLOAT_INOUT:
			if (In_DataSize == 2) ResizeKerName = "KerResizeDilatePar1Dfp";
			DTypeFunc = CNN_ArgDataTypeF;
			DTypeInfoFunc = AddKernelFloatArgDim;
			break;
		case SIGNED_INOUT:
			if (In_DataSize == 1) ResizeKerName = "KerResizeDilatePar1Dfps";
			else if (In_DataSize == 2) ResizeKerName = "KerResizeDilatePar1Dfp";
			DTypeFunc = CNN_ArgDataType;
			DTypeInfoFunc = AddKernelArgDim;
			break;
		case UNSIGNED_INOUT:
			if (In_DataSize == 1) ResizeKerName = "KerResizeDilatePar1Dfps";
			else if (In_DataSize == 2) ResizeKerName = "KerResizeDilatePar1Dfp";
			DTypeFunc = CNN_ArgDataTypeUns;
			DTypeInfoFunc = AddKernelArgDim;
			break;
	}
	if (!ResizeKerName) GenTilingError(
		"GenerateMultiChannelDilateResize: No kernel found for %s %d bits\n",
		(InOut_Type==FLOAT_INOUT?"Float":((InOut_Type==UNSIGNED_INOUT)?"Unsigned Int":"Int")),
		In_DataSize*8);

	int LayerOp = 0;
	int LayerBandwidth = Channels * Win * Hin + Channels * Hout * Wout;

	GenTilingDebug("%s\n", ResizeKerName);
	GenTilingDebug("InFeat: %d, Win: %d,  Hin: %d,   Wout: %d,  Hout: %d\n", Channels, Win, Hin, Wout, Hout);

	int Constraint = 8;
	Kernel_T *Kernel = 0;
	while (!Kernel) {
		// First try to paralelize H
		if (Constraint == 8) {
			AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_OFF);
		} else {
			AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
			ResizeKerName = strcmp("KerResizeDilatePar1Dfp", ResizeKerName)?"KerResizeDilate1Dfps":"KerResizeDilate1Dfp";
		}
		Kernel = UserKernel(Name,
			KernelIterSpace(2, IterParSpace(KER_ITER_D0, Channels, Constraint),IterTiledSpace(KER_ITER_TILE0)),
			TILE_HOR,
			CArgs(2,
				TCArg(DTypeFunc(In_DataSize,1,1), "In"), TCArg(DTypeFunc(In_DataSize,1,1), "Out")),
			Calls(1, Call(ResizeKerName, LOC_LOOP,
				Bindings(5,
					K_Arg("In", KER_ARG_TILE),
					K_ArgPar("In", KER_ARG_PARTILE_SIZE, KER_ITER_D0),
					Imm(Hin*Win),
					K_Arg("Out", KER_ARG_TILE),
					Imm(StrideW - 1))
				)),
			KerArgs(2,
				KerArg("In" , KerArgSpace(2,KER_ITER_D0, KER_ITER_TILE0), OBJ_IN_DB,  1,  1,  Hin*Win * In_DataSize, 0, 0, 0, "In"),
				KerArg("Out", KerArgSpace(2,KER_ITER_D0, KER_ITER_TILE0), OBJ_OUT_DB, 1,  1,  Hout*Wout * In_DataSize, 0, 0, 0, "Out")
			)
		);
		if (Kernel) {
			AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
			AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

			DTypeInfoFunc(Name, "In", 4, Channels, Hin, Win, In_DataSize);
			DTypeInfoFunc(Name, "Out", 4, Channels, Hout, Wout, In_DataSize);
		} else {
			GenTilingDebug("GenerateMultiChannelDilateResize: No solution for parallelizing Features");
			Constraint = 1;
		}
	}
	return (Kernel!=0);
}

int GenerateMultiChannelDilateResize(char *Name, CNN_GenControl_T *Ctrl, unsigned int Channels, unsigned int Win, unsigned int Hin, int In_DataSize, int StrideW, int StrideH) {
	return GenerateMultiChannelDilateResizeInternal(Name, Channels, Win, Hin, In_DataSize<0?UNSIGNED_INOUT:SIGNED_INOUT, (In_DataSize<0)?-In_DataSize:In_DataSize, StrideW, StrideH);
}

int GenerateMultiChannelDilateResizeFloat(char *Name, CNN_GenControl_T *Ctrl, unsigned int Channels, unsigned int Win, unsigned int Hin, int StrideW, int StrideH) {
	return GenerateMultiChannelDilateResizeInternal(Name, Channels, Win, Hin, FLOAT_INOUT, 2, StrideW, StrideH);
}

int GenerateMultiChannelResize(char *Name, CNN_GenControl_T *Ctrl, unsigned int Win, unsigned int Hin, unsigned int Wout, unsigned int Hout, unsigned int Channels, InOut_t InOut_Type, int In_DataSize, KernelOper_T Type)
{
	int Is1D = 0;
	char *ResizeKerName = 0;
	int WStep, HStep;
	int HWC = 0;
        int HScale = 0;
        int WScale = 0;
        ArgType_T FloatType = (InOut_Type==FLOAT_INOUT) ? ARG_FLOAT : ARG_INT;
	if (Ctrl) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
		if (Ctrl->HWC) HWC = 1;
                if (Ctrl->ResizeHScale) HScale = Ctrl->ResizeHScale;
                if (Ctrl->ResizeWScale) WScale = Ctrl->ResizeWScale;
	}

	Is1D = Hin==1&&Hout==1;
        if (Type == KOP_BILINEAR_RESIZE_HALFPIXEL) {
                WStep = (Win==Wout)?(1<<16):WScale;
                HStep = Is1D?WStep:((Hin==Hout)?(1<<16):HScale);
        } else {
                WStep = (Win==Wout)?(1<<16):((Win-1)<<16)/(Wout-1);
                HStep = Is1D?WStep:((Hin==Hout)?(1<<16):((Hin-1)<<16)/(Hout-1));
        }
	int KerLayout = ( (InOut_Type==FLOAT_INOUT)?CALL_FLOAT_KER:0 ) | ( HWC?CALL_HWC_KER:0 );
        if (InOut_Type==FLOAT_INOUT)
                KerLayout |= ((FloatType == ARG_FLOAT)?CALL_GENERIC_F16:0);
	int NeedH, NeedW;
	ResizeKerName = CNN_FindMatchingKernelAttr(Type, KOP_NONE, 1, KerLayout, In_DataSize,In_DataSize,0,0,0, Hin,Win,0,0,0,0, &NeedH,&NeedW,0,0,0,0, 0);
	if (!ResizeKerName) GenTilingError(
		"GenerateMultiChannelResize: No kernel found for %s %d bits\n",
		(InOut_Type==FLOAT_INOUT?"Float":((InOut_Type==UNSIGNED_INOUT)?"Unsigned Int":"Int")),
		Abs(In_DataSize)*8);

	int IsLinear = (Type == KOP_BILINEAR_RESIZE) || (Type == KOP_BILINEAR_RESIZE_HALFPIXEL);
	int LayerOp = Channels * Wout * Hout * (IsLinear?(3 + 6 + 3):1);
	int LayerBandwidth = Channels * Win * Hin + Channels * Hout * Wout;

	GenTilingDebug("%s\n", ResizeKerName);
	GenTilingDebug("InFeat: %d, Win: %d, Hin: %d, Wout: %d, Hout: %d, DataSize: %d, Type: %s\n",
		Channels, Win, Hin, Wout, Hout, In_DataSize,
		InOut_Type==FLOAT_INOUT?"Float":(InOut_Type==SIGNED_INOUT?"Signed Int":"Unsigned Int"));
	GenTilingDebug("Nb Oper : %lld\n", LayerOp);

	if (Is1D) {
		Hin = Win; Hout = Wout; Win = 1; Wout = 1;
	}
        UserSymbols(1, US_Int("Channels", Channels));

        int Is = (InOut_Type==FLOAT_INOUT) ? Abs(In_DataSize) : In_DataSize;
	Kernel_T *Kernel = UserKernel(Name,
		HWC?
		// In HWC all the channels must fit in one tile
		KernelIterSpace(1, IterTiledSpace(T0)):
		KernelIterSpace(2, IterFixedSpace(D0, Channels), IterTiledSpace(T0)),
		TILE_HOR,
		CArgs(2,
			TCArg(CNN_ArgDataTypeExplicit(Is,1,1,FloatType), "In"),
                        TCArg(CNN_ArgDataTypeExplicit(Is,1,1,FloatType), "Out")
                ),
		Calls(1, Call(ResizeKerName, LOC_LOOP,
			Bindings(12,
				K_Arg("In", KER_ARG_TILE),
				Is1D?AT_IGNORE_ARG_BINDING:(HWC?BindKExpr("KArg(In, TileW) / Channels"):K_Arg("In", KER_ARG_W)),
				K_Arg("In", KER_ARG_H),
				K_Arg("Out", KER_ARG_TILE),
				Is1D?AT_IGNORE_ARG_BINDING:(HWC?BindKExpr("KArg(Out, TileW) / Channels"):K_Arg("Out", KER_ARG_W)),
				K_Arg("In", KER_ARG_TILE_H),
				K_Arg("Out", KER_ARG_TILE_H),
				K_Arg("In", KER_ARG_TILE_BASE),
				K_Arg("Out", KER_ARG_TILE_BASE),
				Is1D?AT_IGNORE_ARG_BINDING:Imm(WStep),
				Imm(HStep),
				HWC?Imm(Channels):AT_IGNORE_ARG_BINDING
				)
			)
		),
		KerArgs(2,
			// Overlap of 1 to keep next input row in input
			KerArg("In" , HWC?KerArgSpace(1,T0):KerArgSpace(2,D0,T0), OBJ_IN_DB,  (HWC?Channels:1) * Win,  Hin,  Abs(In_DataSize), 1, OBJ_CONSTRAINTS_DYNAMIC|OBJ_CONSTRAINTS_NOSCALE_OVERLAP, 0, "In"),
			KerArg("Out", HWC?KerArgSpace(1,T0):KerArgSpace(2,D0,T0), OBJ_OUT_DB, (HWC?Channels:1) * Wout, Hout, Abs(In_DataSize), 0, OBJ_CONSTRAINTS_DYNAMIC|OBJ_CONSTRAINTS_NOSCALE_OVERLAP, 0, "Out")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In",  FloatType, 4, Channels, Hin, Win, In_DataSize);
		AddKernelArgDimExplicit(Name, "Out", FloatType, 4, Channels, Hout, Wout, In_DataSize);
	}
	return (Kernel!=0);
}


int GenerateResizeMultiChannel(char *Name, CNN_GenControl_T *Ctrl, unsigned int Win, unsigned int Hin, unsigned int Wout, unsigned int Hout, unsigned int Channels, InOut_t InOut_Type, KernelOper_T Type)
{
	return GenerateMultiChannelResize(
		Name,
		Ctrl,
		Win,
		Hin,
		Wout,
		Hout,
		Channels,
		InOut_Type,
		InOut_Type==UNSIGNED_INOUT?-1:1,
		Type
	);
}

int GenerateResizeMultiChannelQ16(char *Name, CNN_GenControl_T *Ctrl, unsigned int Win, unsigned int Hin, unsigned int Wout, unsigned int Hout, unsigned int Channels, InOut_t InOut_Type, KernelOper_T Type)
{
	return GenerateMultiChannelResize(
		Name,
		Ctrl,
		Win,
		Hin,
		Wout,
		Hout,
		Channels,
		InOut_Type,
		InOut_Type==UNSIGNED_INOUT?-2:2,
		Type
	);
}


int GenerateResizeMultiChannel_fp16(char *Name, CNN_GenControl_T *Ctrl, unsigned int Win, unsigned int Hin, unsigned int Wout, unsigned int Hout, unsigned int Channels, InOut_t InOut_Type, KernelOper_T Type)
{
        ArgType_T FloatType = ARG_FLOAT;
        // NN resize does not have a specific float type
	if (Ctrl && Type != KOP_NEAREST_NEIGHBOR_RESIZE) {
		if (Ctrl->ArgDType != 0) FloatType = Ctrl->ArgDType;
        }
	return GenerateMultiChannelResize(
		Name,
		Ctrl,
		Win,
		Hin,
		Wout,
		Hout,
		Channels,
		FLOAT_INOUT,
		GetDataSize(FloatType),
		Type
	);
}

void ResizeConfiguration(unsigned int L1Memory)

{
	SetInlineMode(ALWAYS_INLINE); // SetInlineMode(NEVER_INLINE);
	SetSymbolNames("Resize_L1_Memory", "Resize_L2_Memory");
	SetSymbolDynamics();
	SetKernelOpts(KER_OPT_NONE, KER_OPT_BUFFER_PROMOTE);

	SetUsedFilesNames(0, 1, "ResizeBasicKernels.h");
	SetGeneratedFilesNames("ResizeKernels.c", "ResizeKernels.h");

	SetL1MemorySize(L1Memory);
}
