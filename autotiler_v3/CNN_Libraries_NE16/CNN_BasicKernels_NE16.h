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

#ifndef __CNN_BASICKERNELS_NE16__
#define __CNN_BASICKERNELS_NE16__
#include "at_api.h"
#include "hal_ne16.h"
#include "../CNN_Libraries/CNN_Defines.h"
#include "CNN_BasicKernels_SQ8.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpointer-to-int-cast"

#define RESET_QUANTOUT 	(~(NE16_MASK_OUTQUANT << NE16_SHIFT_OUTQUANT)) & (~(NE16_MASK_NORM_SHIFT << NE16_SHIFT_NORM_SHIFT)) & (~(NE16_MASK_NORM_BIAS << NE16_SHIFT_NORM_BIAS))
#define SET_QUANTOUT 	(NE16_MASK_OUTQUANT << NE16_SHIFT_OUTQUANT) | (NE16_MASK_NORM_SHIFT << NE16_SHIFT_NORM_SHIFT) | (NE16_MASK_NORM_BIAS << NE16_SHIFT_NORM_BIAS)
#define SET_STREAMIN 	(NE16_MASK_STREAMIN << NE16_SHIFT_STREAMIN)

typedef struct {
	void * __restrict__ In;	/**< Pointer to input tile  */
	unsigned short * __restrict__ Filter;	/**< Pointer to convolution coefficients. (Nx x Ny) coeffs in Q15 */
	int * __restrict__ Bias;		/**< Pointer to bias tile, used when convolution is depth wise */
	void * __restrict__ Out;			/**< Pointer to output tile, this tile can have up to N-1 lines and N-1 column than In depending on Pad */
	unsigned char * __restrict__ Scale;	/**< Pointer to Scale tensor applied channel-wise on the output */
	unsigned char * __restrict__ ScaleN;	/**< Pointer to Scale Shift tensor applied channel-wise on the output */
	unsigned short int Tile_InFeat;		/**< Number of features in In tile */
	unsigned short int TotalInFeatures; 	/**< Number of loaded In features tile */
	unsigned short int Tile_InH;		/**< Number of rows in In tile */
	unsigned short int Tile_InW;		/**< Number of columns in In tile */
	unsigned short int Tile_OutFeat;	/**< Number of features in Out tile */
	unsigned short int Tile_OutH;		/**< Number of rows in Out tile */
	unsigned short int Tile_OutW;		/**< Number of columns in Out tile */
	unsigned short int FilterSize;		/**< Fcx * Fcy */
	unsigned short int Pad_Val;		/**< Only if the NE16 is set to 3x3 mode. Explicit padding forces the value of part of the input set. The padding value can be from 0 to 255 in basic mode and from 0 to 65535 in mode16 */
	v4s 		   Pad;			/**< Only if the NE16 is set to 3x3 mode. Paddding, 0: Left, 1: Right, 2: Top, 3: Bottom. It can be from 0 to 2 in each direction. */
	int 		   W_Offset;		/**< All weight tensors used by NE16 have to be stored as unsigned numbers (from 2 to 8 bits of range). This scalar signed 32-bit integer is used to set offset the stored tensor */
	unsigned char 	   Qw;			/**< Number of bits for filter */
	unsigned char 	   Mode16;
	unsigned char 	   FirstD0;
	unsigned char	   LastD0;
	unsigned int 	   Default_NE16_Job_Cfg;
	unsigned short     Fx;
	unsigned short     Fy;
	unsigned char	   Sx;
	unsigned char	   Sy;
	unsigned char	   Dx;
	unsigned char	   Dy;
	int * __restrict__ BuffOut;		/**< Pointer to output Buffer, used to store temporary outputs before applying the activation function in double buffering */
	unsigned char * __restrict__ Infos;	/**< Pointer to Infos tensor for fused activation */
	void * Extra;
} KerConv_NE16_T;

typedef struct {
	void * __restrict__ In;			/**< Pointer to input tile  */
	void * __restrict__ ColBuff;		/**< Pointer to Buffer for Im2Col  */
	unsigned short * __restrict__ Filter;	/**< Pointer to convolution coefficients. (Nx x Ny) coeffs in Q15 */
	int * __restrict__ Bias;		/**< Pointer to bias tile, used when convolution is depth wise */
	void * __restrict__ Out;		/**< Pointer to output tile, this tile can have up to N-1 lines and N-1 column than In depending on Pad */
	unsigned char * __restrict__ Scale;	/**< Pointer to Scale tensor applied channel-wise on the output */
	unsigned char * __restrict__ ScaleN;	/**< Pointer to Scale Shift tensor applied channel-wise on the output */
	unsigned short int Tile_InFeat;		/**< Number of features in In tile */
	unsigned short int TotalInFeatures; 	/**< Number of loaded In features tile */
	unsigned short int Tile_InH;		/**< Number of rows in In tile */
	unsigned short int Tile_InW;		/**< Number of columns in In tile */
	unsigned short int Tile_OutFeat;	/**< Number of features in Out tile */
	unsigned short int Tile_OutH;		/**< Number of rows in Out tile */
	unsigned short int Tile_OutW;		/**< Number of columns in Out tile */
	unsigned short int FilterSize;		/**< Fcx * Fcy */
	unsigned short int Pad_Val;		/**< Only if the NE16 is set to 3x3 mode. Explicit padding forces the value of part of the input set. The padding value can be from 0 to 255 in basic mode and from 0 to 65535 in mode16 */
	v4s 		   Pad;			/**< Only if the NE16 is set to 3x3 mode. Paddding, 0: Left, 1: Right, 2: Top, 3: Bottom. It can be from 0 to 2 in each direction. */
	int 		   W_Offset;		/**< All weight tensors used by NE16 have to be stored as unsigned numbers (from 2 to 8 bits of range). This scalar signed 32-bit integer is used to set offset the stored tensor */
	unsigned char 	   Qw;			/**< Number of bits for filter */
	unsigned char 	   Mode16;
	unsigned char 	   FirstD0;
	unsigned char	   LastD0;
	unsigned char 	   FirstTile;
	unsigned int 	   Default_NE16_Job_Cfg;
	unsigned short     Fx;
	unsigned short     Fy;
	unsigned char	   Sx;
	unsigned char	   Sy;
	unsigned char	   Dx;
	unsigned char	   Dy;
        unsigned char      Orientation;
	unsigned int       Semaphores[2];
} KerConv_MM_NE16_T;

typedef struct {
	void * __restrict__  In;
	unsigned short * __restrict__ Filter;
	int * __restrict__            Bias;
	void * __restrict__           Out;
	unsigned char * __restrict__  Scale;
	unsigned char * __restrict__  ScaleN;
	unsigned short int            Tile_InFeat;
	unsigned short int            Tile_OutFeat;
	unsigned short int            H;
	unsigned short int            W;
	unsigned char                 LastD0;
	unsigned char                 FirstD0;
	int                           W_Offset;
	unsigned char                 Qw;
	unsigned char 	   	      	  Mode16;
	unsigned int                  Default_NE16_Job_Cfg;
	int * __restrict__ BuffOut;		/**< Pointer to output Buffer, used to store temporary outputs before applying the activation function in double buffering */
	unsigned char * __restrict__ Infos;	/**< Pointer to Infos tensor for fused activation */
	void * Extra;
} KerLinear_NE16_T;

typedef struct {
	unsigned short * __restrict__  	In;
	unsigned char * __restrict__ 	Filter;
	int * __restrict__            	Bias;
	void * __restrict__  	 		Out;
	int * __restrict__  	 		Buf;
	unsigned char * __restrict__  	Scale;
	unsigned char * __restrict__  	ScaleN;
	unsigned short int            	Tile_InFeat;
	unsigned short int            	Tile_OutFeat;
	unsigned short int            	H;
	unsigned short int            	W;
	unsigned char                 	LastD0;
	unsigned char                 	FirstD0;
	unsigned char                 	LastD1;
	unsigned char                 	FirstD1;
	unsigned char                 	Qw;
	unsigned int                  	Default_NE16_Job_Cfg;
	unsigned int					Sem;
	signed char * 					Infos;
} KerLinear_NE16fp_T;

typedef struct {
	void * __restrict__ In1;
	unsigned short int W_In1;
	unsigned short int H_In1;
	void * __restrict__ In2;
	unsigned short int W_In2;
	void * __restrict__ Bias;
	unsigned char * __restrict__ Scale;
	unsigned char * __restrict__ ScaleN;
	void * __restrict__ Out;
	void * __restrict__ Buff;
	signed char * __restrict__ Infos;
	int W_Offset;
	unsigned int Semaphores[2];
	unsigned int Default_NE16_Job_Cfg;
} KerMatMul_NE16_T;


/** @brief Enable the NE16

Enable the NE16

Clock is released
*/
static inline void NE16_Enable() {
        // enable clock
        NE16_CG_ENABLE();

        // setup HCI
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
        NE16_RESET_MAXSTALL();   // reset maximum stall
        NE16_SET_MAXSTALL(8);    // set maximum consecutive stall to 8 cycles for cores, DMA side
}

/** @brief Disable the NE16

Disable the NE16
*/
static inline void NE16_Disable() {
	// disable clock
	NE16_CG_DISABLE();
	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

/** @brief Software reset the NE16

Software reset the NE16
*/
static inline void NE16_SoftReset() {
        // soft-clear NE16
        NE16_WRITE_CMD(NE16_SOFT_CLEAR, NE16_SOFT_CLEAR_ALL);
        for(volatile int kk=0; kk<10; kk++);
}

static inline void NE16_GvsocTrace(int TraceLevel) {
	NE16_WRITE_REG(NE16_SPECIAL_TRACE_REG, (int) TraceLevel);
}
static inline void NE16_GvsocPrintOpt(int PrintOpt) { /* 0: dec, 1: hex */
	NE16_WRITE_REG(NE16_SPECIAL_FORMAT_TRACE_REG, (int) PrintOpt);
}


static inline void NE16_FireJob() {
	// commit and trigger NE16 computation
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
}

static inline void NE16_WaitJob() {
	// wait for end of computation
	NE16_BARRIER();
}

static inline void SetNE16_InPointer(void *InPointer){
	NE16_WRITE_REG(NE16_REG_INFEAT_PTR, (int) InPointer);
}
static inline void SetNE16_OutPointer(void *OutPointer){
	NE16_WRITE_REG(NE16_REG_OUTFEAT_PTR, (int) OutPointer);
}
static inline void SetNE16_WeightsPointer(void *WeightsPointer){
	NE16_WRITE_REG(NE16_REG_WEIGHTS_PTR, (int) WeightsPointer);
}
static inline void SetNE16_BiasPointer(void *BiasPointer){
	NE16_WRITE_REG(NE16_REG_SCALE_BIAS_PTR, (int) BiasPointer);
}
static inline void SetNE16_ScalePointer(void *ScalePointer){
	NE16_WRITE_REG(NE16_REG_SCALE_PTR, (int) ScalePointer);
}
static inline void SetNE16_ScaleNPointer(void *ScaleNPointer){
	NE16_WRITE_REG(NE16_REG_SCALE_SHIFT_PTR, (int) ScaleNPointer);
}

static inline void SetNE16_Strides(unsigned short In_D0,
		     unsigned short In_D1,
		     unsigned short In_D2,

		     unsigned short Out_D0,
		     unsigned short Out_D1,
		     unsigned short Out_D2,

		     unsigned short Weights_D0,
		     unsigned short Weights_D1,
		     unsigned short Weights_D2)
{
	NE16_WRITE_REG(NE16_REG_INFEAT_D0_STRIDE, In_D0);
	NE16_WRITE_REG(NE16_REG_INFEAT_D1_STRIDE, In_D1);
	NE16_WRITE_REG(NE16_REG_INFEAT_D2_STRIDE, In_D2);
	NE16_WRITE_REG(NE16_REG_OUTFEAT_D0_STRIDE, Out_D0);
	NE16_WRITE_REG(NE16_REG_OUTFEAT_D1_STRIDE, Out_D1);
	NE16_WRITE_REG(NE16_REG_OUTFEAT_D2_STRIDE, Out_D2);
	NE16_WRITE_REG(NE16_REG_WEIGHTS_D0_STRIDE, Weights_D0);
	NE16_WRITE_REG(NE16_REG_WEIGHTS_D1_STRIDE, Weights_D1);
	NE16_WRITE_REG(NE16_REG_WEIGHTS_D2_STRIDE, Weights_D2);
}

static inline void SetNE16_Dim(unsigned short Nb_KI,
		 unsigned short Nb_KO,
		 unsigned short Nb_WO,
		 unsigned short Nb_HO)
{
	NE16_WRITE_REG(NE16_REG_NB_KO_KI,  ((Nb_KI  & NE16_MASK_NB_KI)  << NE16_SHIFT_NB_KI) |  /**< The Ki remainder must be the remainder of Ki / 16 if such remainder is not zero, otherwise must be 16 */
					   ((Nb_KO  & NE16_MASK_NB_KO)  << NE16_SHIFT_NB_KO));  /**< The number of Ko subtiles is Ko / 32, plus 1 if Ko / 32 has non-zero remainder */
	NE16_WRITE_REG(NE16_REG_NB_HO_WO,  ((Nb_WO  & NE16_MASK_NB_WO)  << NE16_SHIFT_NB_WO) |  /**< The number of Wo subtitles is Wo / 3, plus 1 if Wo / 3 has non-zero remainder */
					   ((Nb_HO  & NE16_MASK_NB_HO)  << NE16_SHIFT_NB_HO));  /**< The number of Ho subtitles is Ho / 3, plus 1 if Ho / 3 has non-zero remainder */
}

static inline void SetNE16_Reminders(unsigned short Rem_WI,
		       unsigned short Rem_HI,
		       unsigned short Rem_KI,
		       unsigned short Rem_KO,
		       unsigned short Rem_WO,
		       unsigned short Rem_HO)
{
	NE16_WRITE_REG(NE16_REG_REM_KO_KI, ((Rem_KI & NE16_MASK_REM_KI) << NE16_SHIFT_REM_KI) | /**< The Ki remainder must be the remainder of Ki / 16 if such remainder is not zero, otherwise must be 16 */
					   ((Rem_KO & NE16_MASK_REM_KO) << NE16_SHIFT_REM_KO)); /**< The Ko remainder must be the remainder of Ko / 32 if such remainder is not zero, otherwise must be 32 */
	NE16_WRITE_REG(NE16_REG_REM_HO_WO, ((Rem_WO & NE16_MASK_REM_WO) << NE16_SHIFT_REM_WO) | /**< The Wo remainder must be the remainder of Wo / 3 */
					   ((Rem_HO & NE16_MASK_REM_HO) << NE16_SHIFT_REM_HO)); /**< The Ho remainder must be the remainder of Ho / 3 */
	NE16_WRITE_REG(NE16_REG_REM_HI_WI, ((Rem_WI & NE16_MASK_REM_WI) << NE16_SHIFT_REM_WI) | /**< */
					   ((Rem_HI & NE16_MASK_REM_HI) << NE16_SHIFT_REM_HI)); /**< */
}

static inline void SetNE16_ConfigPad(v4s Pad, short int PadVal)
{
	NE16_WRITE_REG(NE16_REG_PADDING,     ((PadVal & NE16_MASK_PADDING_VALUE)    << NE16_SHIFT_PADDING_VALUE) | /**< Only if the NE16 is set to 3x3 mode. Explicit padding forces the value of part of the input set.  */
					     ((Pad[0]  & NE16_MASK_PADDING_LEFT)    << NE16_SHIFT_PADDING_LEFT)  |     /**< It can be from 0 to 2 in each direction (left/right/top/bottom) */
					     ((Pad[1]  & NE16_MASK_PADDING_RIGHT)   << NE16_SHIFT_PADDING_RIGHT) |     /**< The padding value can be from 0 to 255 in basic mode and from 0 to 65535 in mode16 */
					     ((Pad[2]  & NE16_MASK_PADDING_TOP)     << NE16_SHIFT_PADDING_TOP)   |
					     ((Pad[3]  & NE16_MASK_PADDING_BOTTOM)  << NE16_SHIFT_PADDING_BOTTOM));
}

static inline void SetNE16_ConfigFMask(v4s FilterMask)
{
	NE16_WRITE_REG(NE16_REG_FILTER_MASK, ((FilterMask[0] & NE16_MASK_FILTER_MASK_LEFT)   << NE16_SHIFT_FILTER_MASK_LEFT)   | /**< Only if the NE16 is set to 3x3 mode. */
					     ((FilterMask[1] & NE16_MASK_FILTER_MASK_RIGHT)  << NE16_SHIFT_FILTER_MASK_RIGHT)  | /**< Filter masking forces the value of part of the weights in the spatial direction */
					     ((FilterMask[2] & NE16_MASK_FILTER_MASK_TOP)    << NE16_SHIFT_FILTER_MASK_TOP)    | /**< It can be from 0 to 1 in each direction (left/right/top/bottom) */
					     ((FilterMask[3] & NE16_MASK_FILTER_MASK_BOTTOM) << NE16_SHIFT_FILTER_MASK_BOTTOM));
}

static inline void SetNE16_WOffset(int W_Offset){
	NE16_WRITE_REG(NE16_REG_WEIGHT_OFFSET, W_Offset);
}

static inline void SetNE16_GenConfig(unsigned int Cfg){
	NE16_WRITE_REG(NE16_REG_CONFIG, 0);
	NE16_WRITE_REG(NE16_REG_CONFIG, Cfg);
}

/* Basic Kernels functions */
void KerConv3x3Stride1_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride1ReLU_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride1Leaky_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride1Sigmoid_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride1ReLU_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride1Leaky_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride1Sigmoid_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride2_NE16(KerConv_NE16_T *Arg);
void KerConvDW3x3Stride1_NE16(KerConv_NE16_T *Arg);
void KerConvDW3x3Stride2_NE16(KerConv_NE16_T *Arg);
void KerConv3x3StrideSxxSy_NE16(KerConv_NE16_T *Arg);
void KerConv1x1Stride1_NE16(KerConv_NE16_T *Arg);
void KerConv1x1Stride1ReLU_NE16(KerConv_NE16_T *Arg);
void KerConv1x1Stride1Leaky_NE16(KerConv_NE16_T *Arg);
void KerConv1x1Stride1Sigmoid_NE16(KerConv_NE16_T *Arg);
void KerConv1x1Stride1ReLU_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv1x1Stride1Leaky_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv1x1Stride1Sigmoid_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv1x1StrideS_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_StrideS_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_Stride1_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_Stride1ReLU_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_Stride1Leaky_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_Stride1Sigmoid_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_Stride1ReLU_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_Stride1Leaky_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv1x1_SmallHW_Stride1Sigmoid_OutSigned_NE16(KerConv_NE16_T *Arg);
void KerConv1D_StrideS_NE16(KerConv_NE16_T *Arg);
void KerConv1D_StrideS_New_NE16(KerConv_NE16_T *Arg);
void KerConvNxMDxDy_StrideSxSy_NE16(KerConv_NE16_T *Arg);
void KerConv3x3Stride1_DxDy_NE16(KerConv_NE16_T *Arg);
void KerLinear_8a_NE16(KerLinear_NE16_T *Arg);
void KerLinear_8aReLU_NE16(KerLinear_NE16_T *Arg);
void KerLinear_8aLeaky_NE16(KerLinear_NE16_T * __restrict__ Arg);
void KerLinear_8aSigmoid_NE16(KerLinear_NE16_T * __restrict__ Arg);
void KerLinear_8aLeaky_OutSigned_NE16(KerLinear_NE16_T * __restrict__ Arg);
void KerLinear_8aSigmoid_OutSigned_NE16(KerLinear_NE16_T * __restrict__ Arg);
void KerLinear_16a_NE16(KerLinear_NE16_T *Arg);
void Ker_MM_Conv2D_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2D_16a_NE16(KerConv_MM_NE16_T *Arg);
// void Ker_MM_Conv2DSmall_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2Seq_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv3_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv3Seq_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2_DxDy_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2Seq_DxDy_NE16(KerConv_MM_NE16_T *Arg);
// void Ker_MM_Conv1DSmall_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2Seq_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2_DxDy_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2Seq_DxDy_NE16(KerConv_MM_NE16_T *Arg);
// void Ker_MM_Conv2DSmall_16a_NE16(KerConv_MM_NE16_T *Arg);
// void Ker_MM_Conv1DSmall_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2Seq_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2_DxDy_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv2DSmallv2Seq_DxDy_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2Seq_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2_DxDy_16a_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_Conv1DSmallv2Seq_DxDy_16a_NE16(KerConv_MM_NE16_T *Arg);

void Ker_MM_TransposedConv2D_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_TransposedConv2DSeq_NE16(KerConv_MM_NE16_T *Arg);

void Ker_MM_TransposedConv1D_NE16(KerConv_MM_NE16_T *Arg);
void Ker_MM_TransposedConv1DSeq_NE16(KerConv_MM_NE16_T *Arg);

// Seq Functions

void KerConv3x3Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int *__restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int Tile_InFeat,
                unsigned int Tile_InW,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
);
void KerConvDW3x3Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int *__restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int Tile_InFeat,
                unsigned int Tile_InW,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
);
void KerConv1x1Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int *__restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
);
void KerConv1x1StrideS_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int *__restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
);
void KerConv1D_StrideS_New_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int *__restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
);
void KerConv1x1_SmallHW_Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int * __restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
);

#pragma GCC diagnostic pop
#endif