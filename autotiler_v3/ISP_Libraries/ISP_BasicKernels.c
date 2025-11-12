/*
 * Copyright (C) 2023 GreenWaves Technologies
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD license.  See the LICENSE file for details.
 *
 */

#include <stdio.h>
#include <math.h>
#include "ISP_BasicKernels.h"


#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpointer-sign"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wswitch"
#pragma GCC diagnostic ignored "-Wstrict-aliasing"

#ifndef Max
    #define Max(a, b)               (((a)>(b))?(a):(b))
#endif
#ifndef Min
    #define Min(a, b)               (((a)<(b))?(a):(b))
#endif

static inline unsigned int __attribute__((always_inline)) ChunkSize(unsigned int X)

{
	unsigned int NCore;
	unsigned int Log2Core;
	unsigned int Chunk;

	NCore = gap_ncore();
	Log2Core = gap_fl1(NCore);
	Chunk = (X>>Log2Core) + ((X&(NCore-1))!=0);
	return Chunk;
}

static inline unsigned int __attribute__((always_inline)) Mod2ChunkSize(unsigned int X)

{
	unsigned int NCore;
	unsigned int Log2Core;
	unsigned int Chunk;

	NCore = gap_ncore();
	Log2Core = gap_fl1(NCore);
	Chunk = (X>>Log2Core) + ((X&(NCore-1))!=0);
	if(Chunk%2!=0) Chunk++;
	return Chunk;
}

void KerWB_hist_prolog_HWC(KerWB_hist_prolog_HWC_ArgT *Arg){

	unsigned int * __restrict__ r_hist  = Arg->R_hist;
	unsigned int * __restrict__ g_hist  = Arg->G_hist;
	unsigned int * __restrict__ b_hist  = Arg->B_hist;

	unsigned int CoreId = gap_coreid();
	//unsigned int ChunkCell = Mod2ChunkSize(256);
	//unsigned int First = CoreId*ChunkCell, Last  = Min(256, First+ChunkCell);

	for(int i=0;i<256;i++){
		r_hist[(CoreId*256)+i]=0;
		g_hist[(CoreId*256)+i]=0;
		b_hist[(CoreId*256)+i]=0;
	}
	
}


void KerWB_hist_HWC(KerWB_hist_HWC_ArgT* Arg){

	unsigned char * __restrict__ img   = Arg->In;
	unsigned int W                     = Arg->W;
	unsigned int H                     = Arg->H;
	unsigned int* __restrict__  r_hist = Arg->R_hist;
    unsigned int* __restrict__  g_hist = Arg->G_hist;
    unsigned int* __restrict__  b_hist = Arg->B_hist;
    
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H);
	unsigned int First = CoreId*ChunkCell, Last  = Min(H, First+ChunkCell);

    for(uint32_t j=First;j<Last;j++){
	    for(uint32_t i=0;i<W;i++){
            
            uint8_t r_i = img[3  *(j*W+i)];
            uint8_t g_i = img[1+3*(j*W+i)];
            uint8_t b_i = img[2+3*(j*W+i)];

            r_hist[(CoreId*256)+r_i]++;
            g_hist[(CoreId*256)+g_i]++;
            b_hist[(CoreId*256)+b_i]++;
        }
    }
    gap_waitbarrier(0);
}


void KerWB_hist_epilog_HWC(KerWB_hist_epilog_HWC_ArgT* Arg){
	unsigned int* __restrict__  r_hist = Arg->R_hist;
    unsigned int* __restrict__  g_hist = Arg->G_hist;
    unsigned int* __restrict__  b_hist = Arg->B_hist;
	unsigned char* r_bin= Arg->R_norm;
    unsigned char* g_bin= Arg->G_norm;
    unsigned char* b_bin= Arg->B_norm;
    unsigned char Percentile = Arg->Percentile;
    unsigned int IMG_W=Arg->IMG_W;
    unsigned int IMG_H=Arg->IMG_H;


    int32_t px = (int32_t)IMG_W*IMG_H;
    int32_t px_thres = (px*Percentile)/100;

    int32_t r_count=0;
    int32_t g_count=0;
    int32_t b_count=0;

    for(uint32_t j=0;j<256;j++){
    	for(uint32_t i=1;i<gap_ncore();i++){
    		r_hist[j]+=r_hist[(i*256)+j];
    		g_hist[j]+=g_hist[(i*256)+j];
    		b_hist[j]+=b_hist[(i*256)+j];
    	}
    }
	
    for(int a=0;a<256;a++){
    	if(r_count<=px_thres){ r_count+=r_hist[a]; *r_bin=a;}
        if(g_count<=px_thres){ g_count+=g_hist[a]; *g_bin=a;}
        if(b_count<=px_thres){ b_count+=b_hist[a]; *b_bin=a;}
    }

}

void KerWB_norm_HWC(KerWB_norm_HWC_ArgT* Arg){

	unsigned char * __restrict__  img    = Arg->In;
    unsigned int                  W      = Arg->W;
    unsigned int                  H      = Arg->H;
    unsigned char                 r_bin  = *(Arg->R_norm);
    unsigned char                 g_bin  = *(Arg->G_norm);
    unsigned char                 b_bin  = *(Arg->B_norm);

    unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(H);
	unsigned int First = CoreId*ChunkCell, Last  = Min(H, First+ChunkCell);

	uint16_t r_value,g_value,b_value;


	int32_t inv_r_bin=((1<<15)/r_bin)*255;
	int32_t inv_g_bin=((1<<15)/g_bin)*255;
	int32_t inv_b_bin=((1<<15)/b_bin)*255;

    for(uint32_t j=First;j<Last;j++){
	    for(uint32_t i=0;i<W;i++){
            // R
            img[3*(j*W+i)  ]= gap_clipu((img[3*(j*W+i)  ]*inv_r_bin)>>15, 8);
            // G
            img[3*(j*W+i)+1]= gap_clipu((img[3*(j*W+i)+1]*inv_g_bin)>>15, 8);
            // B
            img[3*(j*W+i)+2]= gap_clipu((img[3*(j*W+i)+2]*inv_b_bin)>>15, 8);
            
        }
    }
}




void KerWB_norm_HWC_L3(KerWB_norm_HWC_ArgT* Arg){

	unsigned char * __restrict__  img    = Arg->In;
	unsigned char * __restrict__  img_o    = Arg->Out;
    unsigned int                  W      = Arg->W;
    unsigned int                  H      = Arg->H;
    unsigned char                r_bin  = *(Arg->R_norm);
    unsigned char                g_bin  = *(Arg->G_norm);
    unsigned char                b_bin  = *(Arg->B_norm);

    unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);
	uint16_t r_value,g_value,b_value;


	int32_t inv_r_bin=((1<<15)/r_bin)*255;
	int32_t inv_g_bin=((1<<15)/g_bin)*255;
	int32_t inv_b_bin=((1<<15)/b_bin)*255;

    for(uint32_t j=0;j<H;j++){
        for(uint32_t i=First;i<Last;i++){
            // R
            img_o[3  *(j*W+i)]= gap_clipu((((img[3  *(j*W+i)]))*(inv_r_bin))>>15,8);
            // G
            img_o[1+3  *(j*W+i)]= gap_clipu((((img[1+3  *(j*W+i)]))*(inv_g_bin))>>15,8);
            // B
            img_o[2+3  *(j*W+i)]= gap_clipu((((img[2+3  *(j*W+i)]))*(inv_b_bin))>>15,8);
            
        }
    }
}


//.................   ____ _   ___        __  .................
//.................  / ___| | | \ \      / /  .................
//................. | |   | |_| |\ \ /\ / /   .................
//................. | |___|  _  | \ V  V /    .................
//.................  \____|_| |_|  \_/\_/     .................
//.................                           .................

void KerDeMosaic_CHW_BGGR_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg)

{
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i+W+1]>>2;
			R[(j*W+i+1)]    = In[j*W+i+W+1]>>2;
			R[(j*W+i+W)]    = In[j*W+i+W+1]>>2;
			R[(j*W+i+W+1)]  = In[j*W+i+W+1]>>2;

			G[(j*W+i)]      = (In[j*W+i+1]+In[j*W+i+W])>>3;
			G[(j*W+i+1)]    = (In[j*W+i+1]+In[j*W+i+W])>>3;
			G[(j*W+i+W)]    = (In[j*W+i+1]+In[j*W+i+W])>>3;
			G[(j*W+i+W+1)]  = (In[j*W+i+1]+In[j*W+i+W])>>3;

			B[(j*W+i)]      = In[j*W+i]>>2;
			B[(j*W+i+1)]    = In[j*W+i]>>2;
			B[(j*W+i+W)]    = In[j*W+i]>>2;
			B[(j*W+i+W+1)]  = In[j*W+i]>>2;
		}
	}
}

void KerDeMosaic_CHW_BGGR(KerDeMosaic_CHW_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i+W+1];
			R[(j*W+i+1)]    = In[j*W+i+W+1];
			R[(j*W+i+W)]    = In[j*W+i+W+1];
			R[(j*W+i+W+1)]  = In[j*W+i+W+1];

			G[(j*W+i)]      = (In[j*W+i+1]+In[j*W+i+W])>>1;
			G[(j*W+i+1)]    = (In[j*W+i+1]+In[j*W+i+W])>>1;
			G[(j*W+i+W)]    = (In[j*W+i+1]+In[j*W+i+W])>>1;
			G[(j*W+i+W+1)]  = (In[j*W+i+1]+In[j*W+i+W])>>1;

			B[(j*W+i)]      = In[j*W+i];
			B[(j*W+i+1)]    = In[j*W+i];
			B[(j*W+i+W)]    = In[j*W+i];
			B[(j*W+i+W+1)]  = In[j*W+i];
		}
	}
}

void KerDeMosaic_CHW_RGGB_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg)

{
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i]>>2;
			R[(j*W+i+1)]    = In[j*W+i]>>2;
			R[(j*W+i+W)]    = In[j*W+i]>>2;
			R[(j*W+i+W+1)]  = In[j*W+i]>>2;

			G[(j*W+i)]      = (In[j*W+i+1]+In[j*W+i+W])>>3;
			G[(j*W+i+1)]    = (In[j*W+i+1]+In[j*W+i+W])>>3;
			G[(j*W+i+W)]    = (In[j*W+i+1]+In[j*W+i+W])>>3;
			G[(j*W+i+W+1)]  = (In[j*W+i+1]+In[j*W+i+W])>>3;

			B[(j*W+i)]      = In[j*W+i+W+1]>>2;
			B[(j*W+i+1)]    = In[j*W+i+W+1]>>2;
			B[(j*W+i+W)]    = In[j*W+i+W+1]>>2;
			B[(j*W+i+W+1)]  = In[j*W+i+W+1]>>2;
		}
	}
}

void KerDeMosaic_CHW_RGGB(KerDeMosaic_CHW_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i];
			R[(j*W+i+1)]    = In[j*W+i];
			R[(j*W+i+W)]    = In[j*W+i];
			R[(j*W+i+W+1)]  = In[j*W+i];

			G[(j*W+i)]      = (In[j*W+i+1]+In[j*W+i+W])>>1;
			G[(j*W+i+1)]    = (In[j*W+i+1]+In[j*W+i+W])>>1;
			G[(j*W+i+W)]    = (In[j*W+i+1]+In[j*W+i+W])>>1;
			G[(j*W+i+W+1)]  = (In[j*W+i+1]+In[j*W+i+W])>>1;

			B[(j*W+i)]      = In[j*W+i+W+1];
			B[(j*W+i+1)]    = In[j*W+i+W+1];
			B[(j*W+i+W)]    = In[j*W+i+W+1];
			B[(j*W+i+W+1)]  = In[j*W+i+W+1];
		}
	}
}

void KerDeMosaic_CHW_GBRG_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg)

{
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i+W]>>2;
			R[(j*W+i+1)]    = In[j*W+i+W]>>2;
			R[(j*W+i+W)]    = In[j*W+i+W]>>2;
			R[(j*W+i+W+1)]  = In[j*W+i+W]>>2;

			G[(j*W+i)]      = (In[j*W+i]+In[j*W+i+W+1])>>3;
			G[(j*W+i+1)]    = (In[j*W+i]+In[j*W+i+W+1])>>3;
			G[(j*W+i+W)]    = (In[j*W+i]+In[j*W+i+W+1])>>3;
			G[(j*W+i+W+1)]  = (In[j*W+i]+In[j*W+i+W+1])>>3;

			B[(j*W+i)]      = In[j*W+i+1]>>2;
			B[(j*W+i+1)]    = In[j*W+i+1]>>2;
			B[(j*W+i+W)]    = In[j*W+i+1]>>2;
			B[(j*W+i+W+1)]  = In[j*W+i+1]>>2;
		}
	}
}

void KerDeMosaic_CHW_GBRG(KerDeMosaic_CHW_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i+W];
			R[(j*W+i+1)]    = In[j*W+i+W];
			R[(j*W+i+W)]    = In[j*W+i+W];
			R[(j*W+i+W+1)]  = In[j*W+i+W];

			G[(j*W+i)]      = (In[j*W+i]+In[j*W+i+W+1])>>1;
			G[(j*W+i+1)]    = (In[j*W+i]+In[j*W+i+W+1])>>1;
			G[(j*W+i+W)]    = (In[j*W+i]+In[j*W+i+W+1])>>1;
			G[(j*W+i+W+1)]  = (In[j*W+i]+In[j*W+i+W+1])>>1;

			B[(j*W+i)]      = In[j*W+i+1];
			B[(j*W+i+1)]    = In[j*W+i+1];
			B[(j*W+i+W)]    = In[j*W+i+1];
			B[(j*W+i+W+1)]  = In[j*W+i+1];
		}
	}
}

void KerDeMosaic_CHW_GRBG_16bit(KerDeMosaic_CHW_16bit_ArgT *Arg)

{
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i+1]>>2;
			R[(j*W+i+1)]    = In[j*W+i+1]>>2;
			R[(j*W+i+W)]    = In[j*W+i+1]>>2;
			R[(j*W+i+W+1)]  = In[j*W+i+1]>>2;

			G[(j*W+i)]      = (In[j*W+i]+In[j*W+i+W+1])>>3;
			G[(j*W+i+1)]    = (In[j*W+i]+In[j*W+i+W+1])>>3;
			G[(j*W+i+W)]    = (In[j*W+i]+In[j*W+i+W+1])>>3;
			G[(j*W+i+W+1)]  = (In[j*W+i]+In[j*W+i+W+1])>>3;

			B[(j*W+i)]      = In[j*W+i+W]>>2;
			B[(j*W+i+1)]    = In[j*W+i+W]>>2;
			B[(j*W+i+W)]    = In[j*W+i+W]>>2;
			B[(j*W+i+W+1)]  = In[j*W+i+W]>>2;
		}
	}
}

void KerDeMosaic_CHW_GRBG(KerDeMosaic_CHW_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ R = Arg->Out0;
	unsigned char * __restrict__ G = Arg->Out1;
	unsigned char * __restrict__ B = Arg->Out2;
	unsigned int isFirstTile = Arg->isTileFirst;
	unsigned int isLastTile = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	for(int j=0;j<H;j+=2){
		for(int i=First;i<Last;i+=2){
			//R
			R[(j*W+i)]      = In[j*W+i+1];
			R[(j*W+i+1)]    = In[j*W+i+1];
			R[(j*W+i+W)]    = In[j*W+i+1];
			R[(j*W+i+W+1)]  = In[j*W+i+1];

			G[(j*W+i)]      = (In[j*W+i]+In[j*W+i+W+1])>>1;
			G[(j*W+i+1)]    = (In[j*W+i]+In[j*W+i+W+1])>>1;
			G[(j*W+i+W)]    = (In[j*W+i]+In[j*W+i+W+1])>>1;
			G[(j*W+i+W+1)]  = (In[j*W+i]+In[j*W+i+W+1])>>1;

			B[(j*W+i)]      = In[j*W+i+W];
			B[(j*W+i+1)]    = In[j*W+i+W];
			B[(j*W+i+W)]    = In[j*W+i+W];
			B[(j*W+i+W+1)]  = In[j*W+i+W];
		}
	}
}

//.................  _   ___        ______  .................
//................. | | | \ \      / / ___| .................
//................. | |_| |\ \ /\ / | |     .................
//................. |  _  | \ V  V /| |___  .................
//................. |_| |_|  \_/\_/  \____| .................
//.................                         .................



void KerDeMosaic_HWC_BGGR_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg){
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	unsigned char shift              = Arg->inputValueBits-8;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);
	
	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
                //R
			    Out[3*(j*W+i)]      = In[(j+1)*W+i+1]>>shift;
			    Out[3*(j*W+i+1)]    = In[(j+1)*W+i+1]>>shift;
			    Out[3*(j*W+i+W)]    = In[(j+1)*W+i+1]>>shift;
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[j*W+i+1] + In[(j+1)*W+i])>>(1+shift);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]>>shift);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]>>shift);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(2+shift);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
                                //R
			    Out[3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+1)]    = In[(j+1)*W+i+1]>>shift;
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]>>(shift));
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]>>(shift));
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3)>>(shift);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[2+3*(j*W+i+W+1)]  = ((In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i])/3)>>(shift);

            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
                                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+W)]    = In[(j+1)*W+i+1]>>(shift);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>(shift);

			    //G
			    Out[1+3*(j*W+i)]      = ((In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3)>>(shift);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>(shift);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>(shift);
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] )/3)>>(shift);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = In[j*W+i]>>(shift) ;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>(shift+1);

            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>(shift);

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]>>(shift));
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>(shift);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i])>>(shift+1);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+W)]    = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+W+1)]  = In[j*W+i]>>(shift);

            }
            //top side
            else if(isTileFirst && j==0){
                //R
			    Out[3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+1)]    = In[(j+1)*W+i+1]>>(shift);
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>(shift);

			    //G
			    Out[1+3*(j*W+i)]      = ((In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])/3)>>(shift);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]>>(shift));
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]>>(shift));
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(shift+2);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
            //bottom side
            else if(isTileLast && j==H-2){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>(shift);

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]>>(shift));
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]>>(shift));
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2])/3)>>(shift);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>(shift+1);
            }
            //left side
            else if(i==0){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+W)]    = In[(j+1)*W+i+1]>>(shift);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>(shift);

			    //G
			    Out[1+3*(j*W+i)]      = ((In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3)>>(shift);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]>>(shift));
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>(shift);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(shift+2);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
            //right side
            else if(i==W-2){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>(shift);

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>(shift);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>(shift);
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3)>>(shift);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
            }
            else{
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>(shift);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>(shift);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(shift+2);
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i]>>(shift);
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
		}
	}
}


void KerDeMosaic_HWC_BGGR(KerDeMosaic_HWC_ArgT *Arg)
{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
                //R
			    Out[3*(j*W+i)]      = In[(j+1)*W+i+1];
			    Out[3*(j*W+i+1)]    = In[(j+1)*W+i+1];
			    Out[3*(j*W+i+W)]    = In[(j+1)*W+i+1];
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[j*W+i+1] + In[(j+1)*W+i])>>1;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
                                //R
			    Out[3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+1)]    = In[(j+1)*W+i+1];
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = In[j*W+i];
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i])/3;

            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
                                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+W)]    = In[(j+1)*W+i+1];
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] )/3;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[2+3*(j*W+i+W)]    = In[j*W+i] ;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>1;

            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i])>>1;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = In[j*W+i];
			    Out[2+3*(j*W+i+W)]    = In[j*W+i];
			    Out[2+3*(j*W+i+W+1)]  = In[j*W+i];

            }
            //top side
            else if(isTileFirst && j==0){
                //R
			    Out[3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+1)]    = In[(j+1)*W+i+1];
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])/3;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
            //bottom side
            else if(isTileLast && j==H-2){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2])/3;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[2+3*(j*W+i+W)]    = In[j*W+i];
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>1;
            }
            //left side
            else if(i==0){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+W)]    = In[(j+1)*W+i+1];
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
            //right side
            else if(i==W-2){
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = In[j*W+i];
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] + In[(j+2)*W+i])>>1;
            }
            else{
                //R
			    Out[3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //B
			    Out[2+3*(j*W+i)]      = In[j*W+i];
			    Out[2+3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[2+3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
		}
	}
}

void KerDeMosaic_HWC_RGGB_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg){
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	unsigned char shift              = Arg->inputValueBits-8;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
                //B
			    Out[2+3*(j*W+i)]      = In[(j+1)*W+i+1]>>shift;
			    Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i+1]>>shift;
			    Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i+1]>>shift;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[j*W+i+1] + In[(j+1)*W+i])>>(shift+1);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(shift+2);
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i+1]>>shift;
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3)>>shift;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = In[j*W+i]>>shift;
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[3*(j*W+i+W+1)]  = ((In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i])/3)>>shift;

            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
            	//B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i+1]>>shift;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] )/3)>>shift;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[3*(j*W+i+W)]    = In[j*W+i]>>shift;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>(shift+1);

            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i])>>(shift+1);
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = In[j*W+i]>>shift;
			    Out[3*(j*W+i+W)]    = In[j*W+i]>>shift;
			    Out[3*(j*W+i+W+1)]  = In[j*W+i]>>shift;

            }
            //top side
            else if(isTileFirst && j==0){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i+1]>>shift;
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = ((In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])/3)>>shift;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(shift+2);
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
            //bottom side
            else if(isTileLast && j==H-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2])/3)>>shift;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[3*(j*W+i+W)]    = In[j*W+i]>>shift;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>(shift+1);
            }
            //left side
            else if(i==0){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i+1]>>shift;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = ((In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3)>>shift;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(shift+2);
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
            //right side
            else if(i==W-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = ((In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3)>>shift;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = In[j*W+i]>>shift;
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
            }
            else{
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+2);
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>(shift+1);
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>(shift+1);
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>(shift+2);
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1])>>shift;
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i])>>shift;
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>(shift+2);
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i]>>shift;
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>(shift+1);
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>(shift+1);
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>(shift+2);
            }
		}
	}
}
void KerDeMosaic_HWC_RGGB(KerDeMosaic_HWC_ArgT *Arg)
{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
                //B
			    Out[2+3*(j*W+i)]      = In[(j+1)*W+i+1];
			    Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i+1];
			    Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i+1];
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[j*W+i+1] + In[(j+1)*W+i])>>1;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i+1];
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = In[j*W+i];
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i])/3;

            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
            	//B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i+1];
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] )/3;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[3*(j*W+i+W)]    = In[j*W+i] ;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>1;

            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i])>>1;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = In[j*W+i];
			    Out[3*(j*W+i+W)]    = In[j*W+i];
			    Out[3*(j*W+i+W+1)]  = In[j*W+i];

            }
            //top side
            else if(isTileFirst && j==0){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i+1];
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])/3;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
            //bottom side
            else if(isTileLast && j==H-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2])/3;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[3*(j*W+i+W)]    = In[j*W+i];
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2])>>1;
            }
            //left side
            else if(i==0){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i+1];
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[j*W+i+1] + In[(j+1)*W+i])/3;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
            //right side
            else if(i==W-2){
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+2)*W+i+1])/3;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = In[j*W+i];
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] + In[(j+2)*W+i])>>1;
            }
            else{
                //B
			    Out[2+3*(j*W+i)]      = (In[(j-1)*W+i-1] + In[(j-1)*W+i+1] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>2;
			    Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j+1)*W+i+1])>>1;
			    Out[2+3*(j*W+i+W)]    = (In[(j+1)*W+i-1] + In[(j+1)*W+i+1])>>1;
                            Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

			    //G
			    Out[1+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j)*W+i-1] + In[j*W+i+1] + In[(j+1)*W+i])>>2;
			    Out[1+3*(j*W+i+1)]    = (In[j*W+i+1]);
			    Out[1+3*(j*W+i+W)]    = (In[(j+1)*W+i]);
			    Out[1+3*(j*W+i+W+1)]  = (In[(j)*W+i+1] + In[(j+1)*W+i] + In[(j+1)*W+i+2] + In[(j+2)*W+i+1])>>2;
                
			    //R
			    Out[3*(j*W+i)]      = In[j*W+i];
			    Out[3*(j*W+i+1)]    = (In[j*W+i] + In[j*W+i+2])>>1;
			    Out[3*(j*W+i+W)]    = (In[j*W+i] + In[(j+2)*W+i])>>1;
			    Out[3*(j*W+i+W+1)]  = (In[j*W+i] +In[j*W+i+2]+ In[(j+2)*W+i]+In[(j+2)*W+i+2])>>2;
            }
		}
	}
}

void KerDeMosaic_HWC_GBRG_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg){
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	unsigned char shift              = Arg->inputValueBits-8;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+1);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3)>>(shift);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+1)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i]>>shift;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j+1)*W+i+1]) >>(shift+1);
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+1);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] ) >>(shift+1);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W+1)]  = In[j*W+i+1]>>shift;
            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i]>>shift;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = ((In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3)>>(shift);
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3)>>(shift);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+W+1)]  = In[j*W+i+1]>>shift;
            }
            //top side
            else if(isTileFirst && j==0){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+1);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = ((In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1])/3)>>(shift);
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
            }
            //bottom side
            else if(isTileLast && j==H-2){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+2);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3)>>(shift);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+W+1)]  = In[j*W+i+1]>>shift;
            }
            //left side
            else if(i==0){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+2);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3)>>(shift);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
            }
            //right side
            else if(i==W-2){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i]+ In[(j+1)*W+i])>>(shift+1);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i]>>shift;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = ((In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3)>>(shift);
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
            }
            else{
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+2);
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
            }
		}
	}
}

void KerDeMosaic_HWC_GBRG(KerDeMosaic_HWC_ArgT *Arg)
{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i];
				Out[3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>1;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = In[j*W+i+1];
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i];
				Out[3*(j*W+i+1)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i];
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j+1)*W+i+1]) >> 1;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i];
				Out[3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>1;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] ) >> 1;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = In[j*W+i+1];
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W+1)]  = In[j*W+i+1];
            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i];
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+W+1)]  = In[j*W+i+1];
            }
            //top side
            else if(isTileFirst && j==0){
				//R
				Out[3*(j*W+i)]      = In[(j+1)*W+i];
				Out[3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>1;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //bottom side
            else if(isTileLast && j==H-2){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>2;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+W+1)]  = In[j*W+i+1];
            }
            //left side
            else if(i==0){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>2;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = In[j*W+i+1];
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //right side
            else if(i==W-2){
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i]+ In[(j+1)*W+i])>>1;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = In[(j+1)*W+i];
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            else{
				//R
				Out[3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>2;
				Out[3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//B
				Out[2+3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[2+3*(j*W+i+1)]    = In[j*W+i+1];
				Out[2+3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[2+3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
		}
	}
}

void KerDeMosaic_HWC_GRBG_16bit(KerDeMosaic_HWC_16bit_ArgT *Arg){
	unsigned short * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	unsigned char shift              = Arg->inputValueBits-8;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+1);;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3)>>shift;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//G
				Out[3*(j*W+i)]      = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);;
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);;
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i]>>shift;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j+1)*W+i+1]) >>(shift+1);;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//G
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);;
            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+1);;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] ) >>(shift+1);;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//R
				Out[3*(j*W+i)]      = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W+1)]  = In[j*W+i+1]>>shift;
            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i]>>shift;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = ((In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3)>>shift;
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3)>>shift;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);;
				Out[3*(j*W+i+W+1)]  = In[j*W+i+1]>>shift;
            }
            //top side
            else if(isTileFirst && j==0){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+1);;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = ((In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1])/3)>>shift;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);;
            }
            //bottom side
            else if(isTileLast && j==H-2){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+2);
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3)>>shift;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);
				Out[3*(j*W+i+W+1)]  = In[j*W+i+1]>>shift;
            }
            //left side
            else if(i==0){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+2);
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = ((In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3)>>shift;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//R
				Out[3*(j*W+i)]      = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);
            }
            //right side
            else if(i==W-2){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i]+ In[(j+1)*W+i])>>(shift+1);;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i]>>shift;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = ((In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3)>>shift;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);;
            }
            else{
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>(shift+1);;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>(shift+2);
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i]>>shift;
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >>(shift+1);;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i])>>shift;
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >>(shift+2);
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >>(shift+2);
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1]>>shift;

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >>(shift+1);;
				Out[3*(j*W+i+1)]    = In[j*W+i+1]>>shift;
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >>(shift+2);
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >>(shift+1);;
            }
		}
	}
}

void KerDeMosaic_HWC_GRBG(KerDeMosaic_HWC_ArgT *Arg)
{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int W                   = Arg->W;
	unsigned int H                   = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;
	unsigned int isTileFirst         = Arg->isTileFirst;
	unsigned int isTileLast          = Arg->isTileLast;
	
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(W);
	unsigned int First = CoreId*ChunkCell, Last  = Min(W, First+ChunkCell);

	//Remove the padding that we need for calculations 
	if(!isTileFirst) In = In+W;

	for(unsigned int j=0;j<H;j+=2){
		for(unsigned int i=First;i<Last;i+=2){
            //Top Left corner
            if(isTileFirst && j==0 && i == 0){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i];
				Out[2+3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>1;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//G
				Out[3*(j*W+i)]      = In[j*W+i+1];
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //Top right corner
            else if(isTileFirst && j==0 && i == W-2){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i];
				Out[2+3*(j*W+i+1)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i];
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j+1)*W+i+1]) >> 1;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//G
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //Bottom left
            else if(isTileLast && j==H-2 && i == 0){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i];
				Out[2+3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>1;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] ) >> 1;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//R
				Out[3*(j*W+i)]      = In[j*W+i+1];
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = In[j*W+i+1];
				Out[3*(j*W+i+W+1)]  = In[j*W+i+1];
            }
            //Bottom right
            else if(isTileLast && j==H-2 && i == W-2){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i];
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+W+1)]  = In[j*W+i+1];
            }
            //top side
            else if(isTileFirst && j==0){
				//B
				Out[2+3*(j*W+i)]      = In[(j+1)*W+i];
				Out[2+3*(j*W+i+1)]    = (In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>1;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //bottom side
            else if(isTileLast && j==H-2){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>2;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+W+1)]  = In[j*W+i+1];
            }
            //left side
            else if(i==0){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>2;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i+1] + In[(j+2)*W+i])/3;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//R
				Out[3*(j*W+i)]      = In[j*W+i+1];
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            //right side
            else if(i==W-2){
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i]+ In[(j+1)*W+i])>>1;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = In[(j+1)*W+i];
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j+1)*W+i+1])/3;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
            else{
				//B
				Out[2+3*(j*W+i)]      = (In[(j-1)*W+i] + In[(j+1)*W+i])>>1;
				Out[2+3*(j*W+i+1)]    = (In[(j-1)*W+i] + In[(j-1)*W+i+2] + In[(j+1)*W+i]+ In[(j+1)*W+i+2])>>2;
				Out[2+3*(j*W+i+W)]    = In[(j+1)*W+i];
				Out[2+3*(j*W+i+W+1)]  = (In[(j+1)*W+i] + In[(j+1)*W+i+2]) >> 1;
				
				//G
				Out[1+3*(j*W+i)]      = (In[j*W+i]);
				Out[1+3*(j*W+i+1)]    = (In[(j-1)*W+i+1] + In[(j)*W+i] + In[(j)*W+i+2] + In[(j+1)*W+i+1]) >> 2;
				Out[1+3*(j*W+i+W)]    = (In[(j)*W+i] + In[(j+1)*W+i-1] + In[(j+1)*W+i+1] + In[(j+2)*W+i]) >> 2;
				Out[1+3*(j*W+i+W+1)]  = In[(j+1)*W+i+1];

				//R
				Out[3*(j*W+i)]      = (In[j*W+i-1] + In[j*W+i+1]) >> 1;
				Out[3*(j*W+i+1)]    = In[j*W+i+1];
				Out[3*(j*W+i+W)]    = (In[j*W+i-1] + In[j*W+i+1] + In[(j+2)*W+i-1] + In[(j+2)*W+i+1]) >> 2;
				Out[3*(j*W+i+W+1)]  = (In[j*W+i+1] + In[(j+2)*W+i+1]) >> 1;
            }
		}
	}
}



void KerDeMosaicAndResizeGBRG(KerDeMosaicAndResize_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int Wout                = Arg->W;
	unsigned int Hout                = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;

	unsigned int Win                 = Wout*2;
	unsigned int Hin                 = Hout*2;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(Wout);
	unsigned int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);


	for(int j=0;j<Hout;j++){
		for(int i=First;i<Last;i++){
			//R
			Out[(j*Wout+i)*3]  = In[j*2*Win+i*2+Win];
			//G
			Out[(j*Wout+i)*3+1]= (In[j*2*Win+i*2]>>1)+(In[j*2*Win+i*2+Win+1]>>1);
 			//B
 			Out[(j*Wout+i)*3+2]= In[(j*2*Win)+i*2+1];
		}
	}
}

void KerDeMosaicAndResizeGRBG(KerDeMosaicAndResize_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int Wout                = Arg->W;
	unsigned int Hout                = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;

	unsigned int Win                 = Wout*2;
	unsigned int Hin                 = Hout*2;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(Wout);
	unsigned int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);


	for(int j=0;j<Hout;j++){
		for(int i=First;i<Last;i++){
			//R
			Out[(j*Wout+i)*3]  = In[(j*2*Win)+i*2+1];
			//G
			Out[(j*Wout+i)*3+1]= (In[j*2*Win+i*2]>>1)+(In[j*2*Win+i*2+Win+1]>>1);
 			//B
 			Out[(j*Wout+i)*3+2]= In[j*2*Win+i*2+Win];
		}
	}
}


void KerDeMosaicAndResizeBGGR(KerDeMosaicAndResize_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int Wout                = Arg->W;
	unsigned int Hout                = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;

	unsigned int Win                 = Wout*2;
	unsigned int Hin                 = Hout*2;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = Mod2ChunkSize(Wout);
	unsigned int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);


	for(int j=0;j<Hout;j++){
		for(int i=First;i<Last;i++){
			//R
			Out[(j*Wout+i)*3]  = In[j*2*Win+i*2+Win+1];
			//G
			Out[(j*Wout+i)*3+1]= (In[j*2*Win+i*2+1]>>1)+(In[j*2*Win+i*2+Win]>>1);
 			//B
 			Out[(j*Wout+i)*3+2]= In[j*2*Win+i*2];
		}
	}
}

void KerDeMosaicAndResizeRGGB(KerDeMosaicAndResize_ArgT *Arg)

{
	unsigned char * __restrict__ In  = Arg->In;
	unsigned int Wout                = Arg->W;
	unsigned int Hout                = Arg->H;
	unsigned char * __restrict__ Out = Arg->Out;

	unsigned int Win                 = Wout*2;
	unsigned int Hin                 = Hout*2;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(Hout);
	unsigned int First = CoreId*ChunkCell, Last  = Min(Hout, First+ChunkCell);

	for(int j=First; j<Last; j++){
		for(int i=0; i<Wout; i++){
			//R
			Out[(j*Wout+i)*3]   =  In[(j*2  )*Win + (i*2  )];
			//G
			Out[(j*Wout+i)*3+1] = (In[(j*2  )*Win + (i*2+1)]>>1) + \
                                              (In[(j*2+1)*Win + (i*2  )]>>1);
 			//B
 			Out[(j*Wout+i)*3+2] =  In[(j*2+1)*Win + (i*2+1)];
		}
	}
}


#pragma GCC diagnostic pop
