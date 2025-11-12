/*
 * Copyright (C) 2017 GreenWaves Technologies
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD license.  See the LICENSE file for details.
 *
 */

#ifndef __ISPBASICKERNELS_H__
#define __ISPBASICKERNELS_H__

#include "at_api.h"

typedef struct {
    unsigned int* __restrict__ R_hist;
    unsigned int* __restrict__ G_hist;
    unsigned int* __restrict__ B_hist;
} KerWB_hist_prolog_HWC_ArgT;

typedef struct {
    unsigned char * __restrict__ In;
    unsigned int W;
    unsigned int H;
    unsigned int* __restrict__  R_hist;
    unsigned int* __restrict__  G_hist;
    unsigned int* __restrict__  B_hist;
    // unsigned char* R_norm;
    // unsigned char* G_norm;
    // unsigned char* B_norm;
    // unsigned int isTileLast;
}KerWB_hist_HWC_ArgT;



typedef struct {
    unsigned char Percentile;
    unsigned int* __restrict__ R_hist;
    unsigned int* __restrict__ G_hist;
    unsigned int* __restrict__ B_hist;
    unsigned char* R_norm;
    unsigned char* G_norm;
    unsigned char* B_norm;
    unsigned int IMG_W;
    unsigned int IMG_H;
}KerWB_hist_epilog_HWC_ArgT;


typedef struct {
    unsigned char * __restrict__ In;
    unsigned char * __restrict__ Out;
    unsigned int W;
    unsigned int H;
    unsigned char* R_norm;
    unsigned char* G_norm;
    unsigned char* B_norm;
}KerWB_norm_HWC_ArgT;



typedef struct {
    unsigned char * __restrict__ In;
    unsigned char * __restrict__ Out0;
    unsigned char * __restrict__ Out1;
    unsigned char * __restrict__ Out2;
    unsigned int W;
    unsigned int H;
    unsigned int isTileFirst;
	unsigned int isTileLast;
} KerDeMosaic_CHW_ArgT;

typedef struct {
    unsigned short * __restrict__ In;
    unsigned char * __restrict__ Out0;
    unsigned char * __restrict__ Out1;
    unsigned char * __restrict__ Out2;
    unsigned int W;
    unsigned int H;
    unsigned int isTileFirst;
	unsigned int isTileLast;
} KerDeMosaic_CHW_16bit_ArgT;

typedef struct {
    unsigned char * __restrict__ In;
    unsigned int W;
    unsigned int H;
    unsigned char * __restrict__ Out;
    unsigned int isTileFirst;
	unsigned int isTileLast;
} KerDeMosaic_HWC_ArgT;


typedef struct {
    unsigned short * __restrict__ In;
    unsigned int W;
    unsigned int H;
    unsigned char * __restrict__ Out;
    unsigned int isTileFirst;
	unsigned int isTileLast;
    unsigned char inputValueBits;
} KerDeMosaic_HWC_16bit_ArgT;

typedef struct {
    unsigned char * __restrict__ In;
    unsigned int W;
    unsigned int H;
    unsigned char * __restrict__ Out;
} KerDeMosaicAndResize_ArgT;


//void KerWB_HWC(KerWB_HWC_ArgT*Arg);

void KerWB_hist_prolog_HWC(KerWB_hist_prolog_HWC_ArgT *Arg);
void KerWB_hist_HWC(KerWB_hist_HWC_ArgT* Arg);
void KerWB_hist_epilog_HWC(KerWB_hist_epilog_HWC_ArgT* Arg);
void KerWB_norm_HWC(KerWB_norm_HWC_ArgT*Arg);
void KerWB_norm_HWC_L3(KerWB_norm_HWC_ArgT* Arg);

void KerDeMosaicAndResizeGRBG(KerDeMosaicAndResize_ArgT *Arg);
void KerDeMosaicAndResizeGBRG(KerDeMosaicAndResize_ArgT *Arg);
void KerDeMosaicAndResizeBGGR(KerDeMosaicAndResize_ArgT *Arg);
void KerDeMosaicAndResizeRGGB(KerDeMosaicAndResize_ArgT *Arg);

void KerDeMosaic_CHW_BGGR(KerDeMosaic_CHW_ArgT *Arg);
void KerDeMosaic_CHW_RGGB(KerDeMosaic_CHW_ArgT *Arg);
void KerDeMosaic_CHW_GBRG(KerDeMosaic_CHW_ArgT *Arg);
void KerDeMosaic_CHW_GRBG(KerDeMosaic_CHW_ArgT *Arg);

void KerDeMosaic_CHW_BGGR_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg);
void KerDeMosaic_CHW_RGGB_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg);
void KerDeMosaic_CHW_GBRG_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg);
void KerDeMosaic_CHW_GRBG_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg);

void KerDeMosaic_HWC_BGGR(KerDeMosaic_HWC_ArgT *Arg);
void KerDeMosaic_HWC_RGGB(KerDeMosaic_HWC_ArgT *Arg);
void KerDeMosaic_HWC_GBRG(KerDeMosaic_HWC_ArgT *Arg);
void KerDeMosaic_HWC_GRBG(KerDeMosaic_HWC_ArgT *Arg);

void KerDeMosaic_HWC_BGGR_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg);
void KerDeMosaic_HWC_RGGB_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg);
void KerDeMosaic_HWC_GBRG_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg);
void KerDeMosaic_HWC_GRBG_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg);

#endif //__ISPBASICKERNELS_H__
