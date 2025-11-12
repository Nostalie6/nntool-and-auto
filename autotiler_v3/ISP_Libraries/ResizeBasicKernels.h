/*
 * Copyright (C) 2017,2022 GreenWaves Technologies
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD license.  See the LICENSE file for details.
 *
 */

#ifndef __IIBASICKERNELS_H__
#define __IIBASICKERNELS_H__

#include "at_api.h"

#if defined(__gap9__) || defined(__EMUL__)
#include "CNN_Defines_fp16.h"
#include "CNN_FloatType.h"
#endif

#ifndef Max
	#define Max(a, b)               (((a)>(b))?(a):(b))
#endif
#ifndef Min
	#define Min(a, b)               (((a)<(b))?(a):(b))
#endif

typedef struct {
	void * __restrict__ In;
	unsigned int Win;
	unsigned int Hin;
	void * __restrict__ Out;
	unsigned int Wout;
	unsigned int HTileIn;
	unsigned int HTileOut;
	unsigned int HTileInIndex;
	unsigned int HTileOutIndex;
	unsigned int WStep;
	unsigned int HStep;
	unsigned int Channels;
} KerResize_ArgT;

typedef struct {
	signed char * __restrict__ In;
	unsigned int Win;
	unsigned int Hin;
	signed char * __restrict__ Out;
	unsigned int Wout;
	unsigned int HTileIn;
	unsigned int HTileOut;
	unsigned int HTileInIndex;
	unsigned int HTileOutIndex;
	unsigned int WStep;
	unsigned int HStep;
	unsigned int Channels;
} KerResizeSigned_ArgT;

typedef struct {
	signed short * __restrict__ In;
	unsigned int Win;
	unsigned int Hin;
	signed short * __restrict__ Out;
	unsigned int Wout;
	unsigned int HTileIn;
	unsigned int HTileOut;
	unsigned int HTileInIndex;
	unsigned int HTileOutIndex;
	unsigned int WStep;
	unsigned int HStep;
	unsigned int Channels;
} KerResizeSigned16_ArgT;

typedef struct {
	signed char * __restrict__ In;
	unsigned int Hin;
	unsigned int Win;
	signed char * __restrict__ Out;
	unsigned int Pad;
} KerResizeDilate1Dfps_ArgT;

typedef struct {
	signed short * __restrict__ In;
	unsigned int Hin;
	unsigned int Win;
	signed short * __restrict__ Out;
	unsigned int Pad;
} KerResizeDilate1Dfp_ArgT;

void KerResizeDilatePar1Dfps(KerResizeDilate1Dfps_ArgT *Arg);
void KerResizeDilatePar1Dfp(KerResizeDilate1Dfp_ArgT *Arg);
void KerResizeDilate1Dfps(KerResizeDilate1Dfps_ArgT *Arg);
void KerResizeDilate1Dfp(KerResizeDilate1Dfp_ArgT *Arg);

/* New versions */
void KerDilateResize1Dfps(KerResize_ArgT *Arg);
void KerDilateResize1Dfp(KerResize_ArgT *Arg);
void KerDilateResize2Dfps(KerResize_ArgT *Arg);
void KerDilateResize2Dfp(KerResize_ArgT *Arg);
void KerDilateResize1DHWCfps(KerResize_ArgT *Arg);
void KerDilateResize1DHWCfp(KerResize_ArgT *Arg);
void KerDilateResize2DHWCfps(KerResize_ArgT *Arg);
void KerDilateResize2DHWCfp(KerResize_ArgT *Arg);

void KerResizeBilinear(KerResize_ArgT *Arg);
void KerResizeBilinearHalfPixel(KerResize_ArgT *Arg);
void KerResizeLinear(KerResize_ArgT *Arg);
void KerResizeLinearHalfPixel(KerResize_ArgT *Arg);
void KerResizeBilinearSigned(KerResize_ArgT *Arg);
void KerResizeBilinearHalfPixelSigned(KerResize_ArgT *Arg);
void KerResizeLinearSigned(KerResize_ArgT *Arg);
void KerResizeLinearHalfPixelSigned(KerResize_ArgT *Arg);
void KerResizeBilinearSigned_Q16(KerResize_ArgT *Arg);
void KerResizeBilinearHalfPixelSigned_Q16(KerResize_ArgT *Arg);
void KerResizeLinearSigned_Q16(KerResize_ArgT *Arg);
void KerResizeLinearHalfPixelSigned_Q16(KerResize_ArgT *Arg);
void KerResizeBilinearUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeBilinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeLinearUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeLinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg);

void KerResizeNearestNeighbor(KerResize_ArgT *Arg);
void KerResizeNearestNeighbor1D(KerResize_ArgT *Arg);
void KerResizeNearestNeighborSigned(KerResize_ArgT *Arg);
void KerResizeNearestNeighbor1DSigned(KerResize_ArgT *Arg);
void KerResizeNearestNeighborSigned_Q16(KerResize_ArgT *Arg);
void KerResizeNearestNeighbor1DSigned_Q16(KerResize_ArgT *Arg);
void KerResizeNearestNeighborUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeNearestNeighbor1DUnsigned_Q16(KerResize_ArgT *Arg);

void KerResizeBilinear_fp16(KerResize_ArgT *Arg);
void KerResizeBilinear_f16(KerResize_ArgT *Arg);
void KerResizeBilinear_f16a(KerResize_ArgT *Arg);
void KerResizeBilinearHalfPixel_fp16(KerResize_ArgT *Arg);
void KerResizeBilinearHalfPixel_f16(KerResize_ArgT *Arg);
void KerResizeBilinearHalfPixel_f16a(KerResize_ArgT *Arg);
void KerResizeLinear_fp16(KerResize_ArgT *Arg);
void KerResizeLinear_f16(KerResize_ArgT *Arg);
void KerResizeLinear_f16a(KerResize_ArgT *Arg);
void KerResizeLinearHalfPixel_fp16(KerResize_ArgT *Arg);
void KerResizeLinearHalfPixel_f16(KerResize_ArgT *Arg);
void KerResizeLinearHalfPixel_f16a(KerResize_ArgT *Arg);
void KerResizeNearestNeighbor_fp16(KerResize_ArgT *Arg);
void KerResizeNearestNeighbor1D_fp16(KerResize_ArgT *Arg);

void KerResizeHWCBilinear(KerResize_ArgT *Arg);
void KerResizeHWCBilinearHalfPixel(KerResize_ArgT *Arg);
void KerResizeHWCLinear(KerResize_ArgT *Arg);
void KerResizeHWCLinearHalfPixel(KerResize_ArgT *Arg);
void KerResizeHWCBilinearSigned(KerResize_ArgT *Arg);
void KerResizeHWCBilinearHalfPixelSigned(KerResize_ArgT *Arg);
void KerResizeHWCLinearSigned(KerResize_ArgT *Arg);
void KerResizeHWCLinearHalfPixelSigned(KerResize_ArgT *Arg);
void KerResizeHWCBilinearSigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCBilinearHalfPixelSigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCLinearSigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCLinearHalfPixelSigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCBilinearUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCBilinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCLinearUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCLinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg);

void KerResizeHWCNearestNeighbor(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighbor1D(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighborSigned(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighbor1DSigned(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighborSigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighbor1DSigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighborUnsigned_Q16(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighbor1DUnsigned_Q16(KerResize_ArgT *Arg);

void KerResizeHWCBilinear_fp16(KerResize_ArgT *Arg);
void KerResizeHWCBilinear_f16(KerResize_ArgT *Arg);
void KerResizeHWCBilinear_f16a(KerResize_ArgT *Arg);
void KerResizeHWCBilinearHalfPixel_fp16(KerResize_ArgT *Arg);
void KerResizeHWCBilinearHalfPixel_f16(KerResize_ArgT *Arg);
void KerResizeHWCBilinearHalfPixel_f16a(KerResize_ArgT *Arg);
void KerResizeHWCLinear_fp16(KerResize_ArgT *Arg);
void KerResizeHWCLinear_f16(KerResize_ArgT *Arg);
void KerResizeHWCLinear_f16a(KerResize_ArgT *Arg);
void KerResizeHWCLinearHalfPixel_fp16(KerResize_ArgT *Arg);
void KerResizeHWCLinearHalfPixel_f16(KerResize_ArgT *Arg);
void KerResizeHWCLinearHalfPixel_f16a(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighbor_fp16(KerResize_ArgT *Arg);
void KerResizeHWCNearestNeighbor1D_fp16(KerResize_ArgT *Arg);
#endif //__IIBASICKERNELS_H__
