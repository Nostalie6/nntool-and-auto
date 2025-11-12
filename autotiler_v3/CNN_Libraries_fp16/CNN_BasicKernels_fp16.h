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



#ifndef __CNN_BASIC_KERNELS_FP16_H__
#define __CNN_BASIC_KERNELS_FP16_H__
#include "at_api.h"
#include "CNN_Defines_fp16.h"
#include "CNN_FloatType.h"
#include "../CNN_Libraries_SQ8/CNN_AT_Misc.h"
#include "../CNN_Libraries/CNN_Copy.h"

static inline F16 LeakyReLU_fp16(F16 x, F16 leak_factor)

{
	if (x<0) x *= leak_factor;
	return x;
}

#define ACT_SWITCH_FP16(__acc, __act_type, __lb, __ub) \
({ \
	F16 __retval; \
	switch (__act_type) { \
		case ACT_NONE: \
                        __retval = __acc; \
			break; \
		case ACT_RELU: \
		case ACT_RELUN: \
			__retval = MaxF16(__acc, __lb); \
			break; \
		case ACT_RELUM: \
		case ACT_RELUMN: \
			__retval = MinF16(MaxF16(__acc, __lb), __ub); \
			break; \
		case ACT_HSIGMOID: \
			__retval = MinF16(MaxF16(__acc + __ub, (F16) 0.0), (F16)6.0) / (F16)6.0; \
			break; \
		case ACT_HSWISH: \
			__retval = MinF16(MaxF16(__acc + (F16) 3.0, (F16) 0.0), (F16) 6.0) / ((F16) 6.0); \
			break; \
		case ACT_LEAKYRELU: \
			__retval = (__acc < 0) ? (__acc * __lb) : __acc; \
			break; \
		case ACT_SIGMOID: \
			__retval = FastSigmoidF16(__acc); \
			break; \
                case ACT_SIGMOID_F32: \
			__retval = (F16) FastSigmoidF32((float) __acc); \
			break; \
		case ACT_TANH: \
			__retval = FastTanhF16(__acc); \
			break; \
                case ACT_TANH_F32: \
			__retval = (F16) FastTanhF32((float) __acc); \
			break; \
                case ACT_SWISH: \
			__retval = FastSwishF16(__acc); \
			break; \
                case ACT_SWISH_F32: \
			__retval = (F16) FastSwishF32((float) __acc); \
			break; \
		case ACT_HTANH: \
			__retval = MinF16(MaxF16(__acc, (F16)-1.0), (F16)1.0); \
                        break; \
                default: \
                        break; \
	} \
	__retval; \
})

#define ACT_SWITCH_FP16V(__accv, __act_type, __lbv, __ubv) \
({ \
	F16V __retval; \
	switch (__act_type) { \
		case ACT_NONE: \
                        __retval = __accv; \
			break; \
		case ACT_RELU: \
		case ACT_RELUN: \
			__retval = MaxF2(__accv, __lbv); \
			break; \
		case ACT_RELUM: \
		case ACT_RELUMN: \
			__retval = MinF2(MaxF2(__accv, __lbv), __ubv); \
			break; \
		case ACT_HSIGMOID: \
			__retval = MinF2(MaxF2(__accv + __ubv, ((F16V) {0.0, 0.0})), ((F16V) {6.0, 6.0})) / ((F16V) {6.0, 6.0}); \
			break; \
		case ACT_HSWISH: \
			__retval = MinF2(MaxF2(__accv + ((F16V) {3.0, 3.0}), ((F16V) {0.0, 0.0})), ((F16V) {6.0, 6.0})) / ((F16V) {6.0, 6.0}); \
			break; \
		case ACT_LEAKYRELU: \
                        { \
                                F16 r0 = (__accv[0] < 0) ? (__accv[0] * __lbv[0]) : __accv[0]; \
                                F16 r1 = (__accv[1] < 0) ? (__accv[1] * __lbv[1]) : __accv[1]; \
                                __retval = (F16V) {r0, r1}; \
                        } \
			break; \
		case ACT_SIGMOID: \
			__retval = FastSigmoidF16V(__accv); \
			break; \
                case ACT_SIGMOID_F32: \
			__retval = (F16V) {FastSigmoidF32((float) __accv[0]), FastSigmoidF32((float) __accv[1])}; \
			break; \
		case ACT_TANH: \
			__retval = FastTanhF16V(__accv); \
			break; \
                case ACT_TANH_F32: \
			__retval = (F16V) {FastTanhF32((float) __accv[0]), FastTanhF32((float) __accv[1])}; \
			break; \
                case ACT_SWISH: \
			__retval = FastSwishF16V(__accv); \
			break; \
                case ACT_SWISH_F32: \
			__retval = (F16V) {FastSwishF32((float) __accv[0]), FastSwishF32((float) __accv[1])}; \
			break; \
		case ACT_HTANH: \
			__retval = MinF2(MaxF2(__accv, ((F16V) {-1.0, -1.0})), ((F16V) {1.0, 1.0})); \
                        break; \
                default: \
                        break; \
	} \
	__retval; \
})


/********************************************************************************************************************************************************************/
/****************** Bias setting. ***********************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	F16 * __restrict__ Out;			/**< Output */
	unsigned short int W;			/**< Output width */
	unsigned short int H;			/**< Output height */
	unsigned short int OutFeatures;		/**< Number of features, used for channel parallel kernels */
	F16 * __restrict__ Bias;		/**< Bias */
} KerSetBias_fp16_T;

/********************************************************************************************************************************************************************/
/****************** Convolution. ************************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	F16 * __restrict__ In;    		/**< Pointer to input tile  */
	unsigned short int W;	   		/**< Width of the input tile */
	unsigned short int UsedW;	   	/**< Part of the input width to be used */
	unsigned short int H;	   		/**< Height of the input tile */
	unsigned short int UsedH;	   	/**< Part of the input height to be used */
	unsigned short int InFeatures;		/**< Number of input features, used for channel parallel kernels */
	unsigned short int OutFeatures;		/**< Number of output features, used for channel parallel kernels */
	F16 * __restrict__ Filter;		/**< Pointer to convolution coefficients. (Nx x Ny) coeffs in Q15 */
	F16 * __restrict__ Bias;   		/**< Pointer to bias tile, used when convolution is depth wise */
	F16 * __restrict__ Out;   		/**< Pointer to output tile, this tile can have up to N-1 lines and N-1 column than In depending on Pad */
	v4s Pad;				/**< Paddding, 0: Left, 1: Right, 2: Top, 3: Bottom */
	short int TotalInFeatures;		/**< For regular conv and conv dp total Input feature space in current tile. */
	unsigned short int N;	   		/**< Dimension of the convolution: Nx, NxN, used only for general versions */
	unsigned short int S;      		/**< Output stride, Sx, used only for general versions */
	unsigned char Orientation;      	/**< Tile orientation: 1 => Horizontal, 0 => Vertical, used only for feature parallel kernels */
	unsigned short int D;			/**< Dilation Dx */
	unsigned short int Ny;			/**< Filter Ny, used only if Nx!=Ny */
	unsigned short int Sy;			/**< Stride Sy, used only if Sx!=Sy */
	unsigned short int Dy;			/**< Dilation Dy, used only if Dx!=Dy */
} KerConv_fp16_T;
typedef KerConv_fp16_T KerConvDW_fp16_T;	/* Alias to separate regular conv from depth wise convolution */

typedef struct {
	F16 * __restrict__ In;			/**< Second input matrix tile, convolution features */
	unsigned short int W;		   	/**< Feature Width */
	unsigned short int H;		   	/**< Feature Height */
	unsigned short int Fx;		       	/**< Filter width */
	unsigned short int Fy;		       	/**< Filter height */
	unsigned short int Sx;		       	/**< Filter horizontal stride */
	unsigned short int Sy;		       	/**< Filter vertical stride */
	unsigned short int Dx;		       	/**< Filter horizontal dilation */
	unsigned short int Dy;		       	/**< Filter vertical dilation */
	unsigned char FirstTile;		/**< 1 if we are on the first tile */
	v4s Pad;				/**< Filter Pad */
	F16 * __restrict__ Filter;      	/**< First input matrix tile, convolution weights */
	F16 * __restrict__ Bias;		/**< Bias tensor */
	F16 * __restrict__ Out;	 		/**< Output tensor */
	unsigned short int InFeat;	      	/**< Input Features: First input matrix tile width */
	unsigned short int OutFeat;	     	/**< OutputFeatures: First input matrix tile height */
	unsigned short int Wo;		  	/**< Output tile width */
	unsigned short int Ho;		  	/**< Output tile height */
	F16 * __restrict__ ColBuff;     	/**< Temp Buffer, must be at least Align(InFeat*Fx, 8) */
	unsigned char Orientation;
} Ker_MM_Conv_fp16_T;

/********************************************************************************************************************************************************************/
/****************** Pooling/Linear rectification. *******************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	F16 * __restrict__ In;    	/**< Pointer to input tile  */
	unsigned short int W;	   	/**< Width of the input tile */
	unsigned short int UsedW;   	/**< Part of the input width to be used */
	unsigned short int H;	   	/**< Height of the input tile */
	unsigned short int UsedH;   	/**< Part of the input height to be used */
	unsigned short int OutFeatures;	/**< Number of features, used only for channel parallel kernels */
	F16 * __restrict__ Out;   	/**< Pointer to output tile */
	v4s Pad;			/**< Padding Left, Right, Top, Bottom */
	unsigned short int M;		/**< Pooling x dimension */
	unsigned short int S;	       	/**< Stride x */
	unsigned char Orientation;      /**< Tile orientation: 1 => Horizontal, 0 => Vertical */
	unsigned char Oper;		/**< Bit0: ReLU, Bit: MayPool/AvgPool. 0x0: MaxPool and NoReLU, 0x1: MaxPool and ReLU, 0x2: AvgPool, No ReLU, 0x3: AvgPool and ReLU */
	unsigned short int D;		/**< Dilation, Dx */
	unsigned short int My;		/**< Filter My, used only if Mx!=My */
	unsigned short int Sy;		/**< Stride Sy, used only if Sx!=Sy */
	unsigned short int Dy;		/**< Dilation Dy, used only if Dx!=Dy */
} KerPool_fp16_T;

/* For HWC forms */
typedef struct {
	F16 * __restrict__ In;		/**< input tensor tile */
	unsigned short int W;		/**< Feature Width */
	unsigned short int H;  		/**< Feature Height */
	unsigned short int Fx;      		/**< Filter width */
	unsigned short int Fy;       	/**< Filter height */
	unsigned short int Sx;              	/**< Filter horizontal stride */
	unsigned short int Sy;             	/**< Filter vertical stride */
	unsigned char FirstTile;      	/**< 1 if we are on the first tile */
	v4s Pad;                      	/**< Filter Pad */
	F16 * __restrict__ Out;		/**< Output tensor */
	unsigned short int Feat;       	/**< Input Features */
	unsigned short int Wo;         	/**< Output tile width */
	unsigned short int Ho;         	/**< Output tile height */
} Ker_MM_Pool_fp16_T;

typedef struct {
	F16 * __restrict__ In;   	/**< Pointer to input tile  */
	unsigned short int W;	   	/**< Width of the input tile */
	unsigned short int H;	   	/**< Height of the input tile */
	unsigned int FullHW;		/**< Is This the last tile */
	unsigned short int OutFeatures;	/**< Number of features, used only for channel parallel kernels */
	F16 * __restrict__ Out;  	/**< Pointer to output tile */
	unsigned int LastTile;		/**< Is This the last tile */
	unsigned int TileIndex;		/**< Tile Index */
} KerGlobalPool_fp16_T;

typedef struct {
	F16 * __restrict__ In;   	/**< Pointer to input tile  */
	unsigned short int W;	   	/**< Width of the input tile */
	unsigned short int H;	   	/**< Height of the input tile */
	unsigned int FullHW;		/**< Is This the last tile */
	unsigned short int OutFeatures;	/**< Number of features, used only for channel parallel kernels */
	float * __restrict__ Out;  	/**< Pointer to output tile */
	unsigned int LastTile;		/**< Is This the last tile */
	unsigned int TileIndex;		/**< Tile Index */
} KerGlobalPool_fp32_fp16_T;

typedef struct {
	F16 * __restrict__ InOut;   	/**< Pointer to input tile  */
	F16 * __restrict__ Mean;  	/**< Pointer to output tile */
	F16 * __restrict__ Weights;  	/**< Pointer to output tile */
	F16 * __restrict__ Out;  	/**< Pointer to output tile */
	unsigned short int OutFeatures;		/**< Is This the last tile */
	unsigned int InnerDim;	/**< Number of features, used only for channel parallel kernels */
} KerLayerNorm_fp16_T;

typedef struct {
	F16 * __restrict__ In;   	/**< Pointer to input tile  */
	unsigned short int H;		/**< Channels size of the input tile */
	unsigned short int W;		/**< Spatial size of the input tile */
	float * __restrict__ Reduct;	/**< Reduction buffer */
	F16 * __restrict__ Out;  	/**< Pointer to output tile */
	F16 * __restrict__ MeanIn;  	/**< Pointer to mean input */
	F16 * __restrict__ MeanOut;  	/**< Pointer to mean output */
} KerGlobalAverage1D_fp16_T;

typedef struct {
	F16 * __restrict__ InOut;   	/**< Pointer to input tile  */
	unsigned short int H;	   	/**< Channels in the input tile */
	unsigned short int W;	   	/**< Spatial size of the input tile */
	F16 * __restrict__ Reduct;	/**< Reduction buffer */
	F16 GainRange;  		/**< GainRange */
} KerGlobalGainNorm1D_fp16_T;

/********************************************************************************************************************************************************************/
/****************** Linear layer/Linear rectification. For both one output in parallel and several outputs evaluated in parallel ************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	F16 * __restrict__ In;			/**< Pointer to input tile */
	F16 * __restrict__ Filter;		/**< Pointer to filter tile, width is TotalInSize */
	F16 * __restrict__ Bias;		/**< Pointer to bias tile, size is OutSize */
	F16 * __restrict__ Out;			/**< Pointer to output tile, size if OutDim */
	unsigned short int InDim;		/**< Size of the the tile */
	unsigned short int TotalInDim;		/**< Total input size in case parallelization is performed on outputs */
	unsigned short int OutDim;		/**< Size of the output tile */
	F16 UB;					/**< For ReLUNM variant, upper bound */
	F16 LB;					/**< For ReLUNM variant, lower bound */
	unsigned short int TileIndex;		/**< Tile Number */
	F16 * WScales;		                /**< Weights Scales for dynamic quantization */
} KerLinear_fp16_T;

/******************************************************************************************************************************/
/******************* ACTIVATIONS  *********************************************************************************************/
/******************************************************************************************************************************/

typedef struct {
	F16 *__restrict__ In;			/**< Input tile */
	F16 *__restrict__ Out;			/**< Output tile */
	unsigned short int Feat;		/**< Number of features */
	unsigned short int W;			/**< Feature width */
	unsigned short int H;			/**< Feature height */
	F16 UB;					/**< For ReLUNM variant, upper bound */
	F16 LB;					/**< For ReLUNM variant, lower bound */
} KerActivation_fp16_T;

/******************************************************************************************************************************/
/******************* MAT ALGEBRA  *********************************************************************************************/
/******************************************************************************************************************************/

typedef struct {
	F16 *__restrict__ In1;			/**< First input of a matric diadic operation */
	F16 *__restrict__ In2;			/**< Second input of a matric diadic operation */
	F16 *__restrict__ Out;			/**< Out of a matric diadic operation */
	unsigned short int W;			/**< Input Width */
	unsigned short int H;			/**< Input Height */
	unsigned short int N;			/**< Number of (input, input, output) */
} KerMat3_fp16_T;

typedef struct {
	F16 * __restrict__ In1;			/**< First input matrix tile */
	unsigned short int W_In1;		/**< First input matrix tile width */
	unsigned short int H_In1;		/**< First input matrix tile height */
	F16 * __restrict__ In2;			/**< Second input matrix tile */
	unsigned short int W_In2;		/**< Second input matrix tile width, height is by construction H_In1 */
	F16 * __restrict__ Bias;		/**< Bias input tile, will be added to the product */
	F16 * __restrict__ Out;			/**< Output matrix tile, W=W_In2, H=H_In1 by construction */
	unsigned short int W_Out;		/**< Output matrix full width */
	unsigned short int OutFirstCol;       	/**< Equal M2FirstCol */
	F16 * __restrict__ BufferColIn2;	/**< In case vectorization is used will be used to copy a column of In2 into a line */
	unsigned char ColFirst;			/**< 1 if product is formed with a vertical tile from In1 and a horizontal from In2, 0 if Hor tile In1 Ver tile In2 */
	unsigned short int Sx;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], Sx applies to W and Sy to H */
	unsigned short int Sy;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], Sy applies to W and Sy to H */
	unsigned short int W;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], W */
	unsigned short int H;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], H */
	F16 UB;					/**< In case RELUNM */
	F16 LB;					/**< In case RELUNM */
} KerMatMul_fp16_T;

/******************************************************************************************************************************/
/******************* SOFT MAX *************************************************************************************************/
/******************************************************************************************************************************/

typedef struct {
	F16 *__restrict__ In;			/**< Pointer to input tile */
	unsigned short int Feat;                /**< Number of features of the tile */
	unsigned short int N;			/**< Size of the tile */
	F16 *__restrict__ Out;			/**< Pointer to output tile */
} KerSoftMax_fp16_T;

/******************************************************************************************************************************/
/******************* Recursive NN (RNN, LSTM, GRU) ****************************************************************************/
/******************************************************************************************************************************/

typedef struct {
	F16 *__restrict__ StateInOut;   	/**< Pointer to In/Out state, Dim=DimState   */
	F16 *__restrict__ State;        	/**< Pointer to to a copy of state with extra space for in (DimState+DimIn)   */
	F16 *__restrict__ Xin;          	/**< Pointer to In state, Dim=DimIn */
	unsigned short int DimState;            /**< State dimension */
	unsigned short int DimIn;               /**< Input dimension */
	F16 *__restrict__ Wf;           	/**< Pointer to Forget gate (whether to erase cell) weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Bf;                  /**< Pointer to Forget gate bias */
	F16 *__restrict__ Hout;         	/**< Pointer to Hout in case sequence must be exposed, null otherwise */
	unsigned short int Nout;                /**< Number of output produced in StateInOut */
	unsigned short int OutBase;             /**< Index of first output produced in StateInOut */
	char FirstOut;                          /**< 1 if first out of one cell to eval */
	char FirstCell;                         /**< 1 if first cell of a group of cell */
	char Reset;                             /**< 1 if RNN State has to be reset */
} KerRNN_fp16_T;

typedef struct {
	F16 *__restrict__ StateInOut;   	/**< Pointer to In/Out state, Dim=DimState   */
	F16 *__restrict__ CInOut;       	/**< Pointer to In/Out State C (LSTM), DimIn = DimOut = DimState */
	F16 *__restrict__ State;        	/**< Pointer to to a copy of state with extra space for in (2*DimState+DimIn)   */
	F16 *__restrict__ Xin;          	/**< Pointer to In state, Dim=DimIn */
	unsigned short int DimBatch;            /**< Batch dimension */
	unsigned short int NBatch;            	/**< Batch number */
	unsigned short int DimState;            /**< State dimension */
	unsigned short int DimIn;               /**< Input dimension */
	F16 *__restrict__ Wf;           	/**< Pointer to Forget gate (whether to erase cell) weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Bf;                  /**< Pointer to Forget gate bias */
	F16 *__restrict__ Wi;           	/**< Pointer to Input gate (whether to write cell) weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Bi;                  /**< Pointer to Input gate bias */
	F16 *__restrict__ Wg;           	/**< Pointer to Gate gate (how much to write to cell) weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Bg;                  /**< Pointer to Gate gate bias */
	F16 *__restrict__ Wo;           	/**< Pointer to Output gate (how much to reveal cell) weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Bo;                  /**< Pointer to Output gate bias */
	F16 *__restrict__ Hout;         	/**< Pointer to Hout in case sequence must be exposed, null otherwise */
	unsigned short int Nout;                /**< Number of output produced in StateInOut and CInOut */
	unsigned short int OutBase;             /**< Index of first output produced in StateInOut and CInOut*/
	char FirstOut;                          /**< 1 if first out of one cell to eval */
	char FirstCell;                         /**< 1 if first cell of a group of cell */
	char Reset;                             /**< If 1 LSTM State is reset */
} KerLSTM_fp16_T;

typedef struct {
	F16 *__restrict__ StateInOut;   	/**< Pointer to In/Out state, Dim=DimState   */
	F16 *__restrict__ Xin;         	 	/**< Pointer to In state, Dim=DimIn */
	F16 *__restrict__ State;        	/**< Pointer to to a copy of state with extra space for in (DimState+DimIn)   */
	unsigned short int DimState;            /**< State dimension */
	unsigned short int DimIn;               /**< Input dimension */
	F16 *__restrict__ Wr;           	/**< Pointer to R gate weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Br;                  /**< Pointer to R gate bias */
	F16 *__restrict__ Wz;           	/**< Pointer to Z gate weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Bz;                  /**< Pointer to Z gate bias */
	F16 *__restrict__ Wh;           	/**< Pointer to H gate weights, Dim=[DimState+DimIn,DimState] */
	F16 * __restrict__ Bwh;                  /**< Pointer to H gate bias */
	F16 * __restrict__ Brh;                  /**< Pointer to H gate bias */
	F16 *__restrict__ Sbuff;        	/**< Pointer to Ht buffer, Dim=[DimState] */
	F16 *__restrict__ Hout;         	/**< Pointer to Hout in case sequence must be exposed, null otherwise */
	unsigned short int Nout;                /**< Number of output produced in StateInOut */
	unsigned short int OutBase;             /**< Index of first output produced in StateInOut */
	char FirstOut;                          /**< 1 if first out of one cell to eval */
	char FirstCell;                         /**< 1 if first cell of a group of cell */
	char Reset;                             /**< If 1 GRU State is reset */
	float *__restrict__ WScales;         	/**< Pointer to Scales in case of dynamic quantization */
} KerGRU_fp16_T;

typedef struct {
	F16 *__restrict__ InOut;		/**< Pointer to In/Out tensor   */
	F16 * __restrict__ RowBuf;		/**< Pointer to buffer for row sums   */
	F16 * __restrict__ ColBuf;		/**< Pointer to buffers (* ncore) for column partially normed elements   */
	unsigned short int W;			/**< Width */
	unsigned short int H;			/**< Height */
} KerAttnNorm_fp16_T;

/******************************************************************************************************************************/
/******************* SSD PostProc *********************************************************************************************/
/******************************************************************************************************************************/

typedef struct{
	F16 x;
	F16 y;
	F16 w;
	F16 h;
	F16 score;
	signed char  class;
	signed char  alive;
} bbox_fp16_t;

typedef struct {
    short int *bbox_idx;
    bbox_fp16_t * bbox_buf;
    short int n_max_bb;
} KerSSDInit_fp16_T;

typedef struct {
	F16 * __restrict__ boxes_in;
    F16 * __restrict__ classes_in;
    F16 * __restrict__ anchors_in;
    bbox_fp16_t * bbox_buf;
    short int N_Classes;
    short int N_Anchors;
    short int n_max_bb;
    F16 ScoreThr;
    short int *bbox_idx;
} KerSSDDecoder_fp16_T;

typedef struct {
    bbox_fp16_t * bbox_buf;
    short int n_out_box;
    F16 * bbox_out;
    F16 * class_out;
    F16 * scores_out;
    F16 NMSThr;
    short int n_max_bb;
    short int *bbox_idx;
} KerSSDNms_fp16_T;

/******************************************************************************************************************************/
/**************** BIAS SETTING ************************************************************************************************/
/******************************************************************************************************************************/

extern void KerParSetBias_fp16(KerSetBias_fp16_T *Arg);
extern void KerSetBias_fp16(KerSetBias_fp16_T *Arg);

/******************************************************************************************************************************/
/**************** CONVOLUTIONS ************************************************************************************************/
/******************************************************************************************************************************/
/*
	1x1, 3x3, 5x5, NxN convolutions with Stride 1, 2 or S.
	Input, Output and filter are half precision float (_fp16)
	Features are evaluated in parallel, one per core
*/

/* Point Wise*/
extern void KerParConv1x1Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv1x1Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerParConv1x1StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerParConv3x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv3x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv1x3Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv1x3Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerParConv3x3Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv3x3Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerParConv3x3StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerParConv5x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv5x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv1x5Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv1x5Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerParConv5x5Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerParConv5x5Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerParConv5x5StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerParConvNxNStrideS_fp16(KerConv_fp16_T *Arg);
extern void KerParConvNxMStrideSxSy_fp16(KerConv_fp16_T *Arg);

extern void KerParConvNxMDxDyStrideSxSy_fp16(KerConv_fp16_T *Arg);

/* Depth Wise*/
extern void KerParConvDW1x1Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW1x1Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW1x1StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerParConvDW3x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW3x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW1x3Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW1x3Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW3x3Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW3x3Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW3x3StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerParConvDW5x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW5x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW1x5Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW1x5Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW5x5Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW5x5Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDW5x5StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerParConvDWNxNStrideS_fp16(KerConv_fp16_T *Arg);
extern void KerParConvDWNxMStrideSxSy_fp16(KerConv_fp16_T *Arg);

extern void KerParConvDWNxMDxDyStrideSxSy_fp16(KerConv_fp16_T *Arg);

/*
	1x1, 3x3, 5x5, NxN convolutions with Stride 1, 2 or S.
	Input, Output and filter are half precision (_fp16)
	A single convolution is evaluated in parallel on all the cores
*/

/* Point Wise */
extern void KerConv1x1Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerConv1x1Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerConv1x1StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerConv3x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConv3x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerConv1x3Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConv1x3Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerConv3x3Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerConv3x3Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerConv3x3StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerConv5x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConv5x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerConv1x5Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConv1x5Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerConv5x5Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerConv5x5Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerConv5x5StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerConvNxNStrideS_fp16(KerConv_fp16_T *Arg);
extern void KerConvNxMStrideSxSy_fp16(KerConv_fp16_T *Arg);

extern void KerConvNxMDxDyStrideSxSy_fp16(KerConv_fp16_T *Arg);

/* Depth Wise */
extern void KerConvDW1x1Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW1x1Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW1x1StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerConvDW3x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW3x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW1x3Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW1x3Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW3x3Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW3x3Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW3x3StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerConvDW5x1Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW5x1Stride2x1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW1x5Stride1x1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW1x5Stride1x2_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW5x5Stride1_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW5x5Stride2_fp16(KerConv_fp16_T *Arg);
extern void KerConvDW5x5StrideS_fp16(KerConv_fp16_T *Arg);

extern void KerConvDWNxNStrideS_fp16(KerConv_fp16_T *Arg);
extern void KerConvDWNxMStrideSxSy_fp16(KerConv_fp16_T *Arg);

extern void KerConvDWNxMDxDyStrideSxSy_fp16(KerConv_fp16_T *Arg);

/* Im2Col based implementation for 2D and 1D conv */

/* CHW, out chan parallel */
extern void KerPar_MM_Conv1D_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv1D_ReLU_fp16(Ker_MM_Conv_fp16_T *Arg);

extern void KerPar_MM_Conv1D_DxDy_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv1D_DxDy_ReLU_fp16(Ker_MM_Conv_fp16_T *Arg);

extern void KerPar_MM_Conv2D_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv2D_ReLU_fp16(Ker_MM_Conv_fp16_T *Arg);

extern void KerPar_MM_Conv2D_DxDy_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv2D_DxDy_ReLU_fp16(Ker_MM_Conv_fp16_T *Arg);

/* CHW, out W parallel */
extern void Ker_MM_Conv1D_fp16(Ker_MM_Conv_fp16_T *Arg);

/* HWC, out chan parallel */
extern void KerPar_MM_Conv1D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv1D_DxDy_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv1x1_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv2D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_Conv2D_DxDy_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);

extern void KerPar_MM_TransposedConv2D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void KerPar_MM_TransposedConv1D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);

/* HWC, parallel along W axis, to be used when in feat is < 8 */
extern void Ker_MM_Conv1D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void Ker_MM_Conv2D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);

extern void Ker_MM_TransposedConv2D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);
extern void Ker_MM_TransposedConv1D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);

/* HWC, parallel along H axis, to be used when in feat is < 8 */
extern void KerParH_MM_Conv2D_HWC_fp16(Ker_MM_Conv_fp16_T *Arg);


/******************************************************************************************************************************/
/**************** ACTIVATIONS *************************************************************************************************/
/******************************************************************************************************************************/

/* Feature maps are evaluated in parallel, one per core.
   Feature maps of half precision floats (_fp16)
*/
extern void KerParReLU_fp16(KerActivation_fp16_T *Arg);
extern void KerParReLUNM_fp16(KerActivation_fp16_T *Arg);
extern void KerParSwish_fp16(KerActivation_fp16_T *Arg);
extern void KerParHSwish_fp16(KerActivation_fp16_T *Arg);
extern void KerParTanh_fp16(KerActivation_fp16_T *Arg);
extern void KerParHTanh_fp16(KerActivation_fp16_T *Arg);
extern void KerParSigmoid_fp16(KerActivation_fp16_T *Arg);
extern void KerParHSigmoid_fp16(KerActivation_fp16_T *Arg);
extern void KerParLeakyReLU_fp16(KerActivation_fp16_T *Arg);

/******************************************************************************************************************************/
/**************** MAX/AVG POOLING WITH OPTIONAL ReLU **************************************************************************/
/******************************************************************************************************************************/
/*
	Performs Max or Average pooling followed by an optional linear rectification (ReLU).

	Zero padding is optional (Arg->Pad)

	Arg->Oper == 0	Max Pooling, No ReLU
	Arg->Oper == 1	Max Pooling then ReLU
	Arg->Oper == 2	Average Pooling, No ReLU
	Arg->Oper == 3	Average Pooling then ReLU
*/

/* Several output feature maps are evaluated in parallel, one output map per core
   Feature maps of half precision floats (_fp16)
   Pool 2x2 Stride 2 as a special case
*/
extern void KerParPool2x2Stride2_fp16(KerPool_fp16_T *Arg);
extern void KerParPoolNxNStrideS_fp16(KerPool_fp16_T *Arg);
extern void KerParPoolNxMStrideSxSy_fp16(KerPool_fp16_T *Arg);

extern void KerParGlobalMaxPool_fp16(KerGlobalPool_fp16_T *Arg);
extern void KerParGlobalMaxPoolFullFeat_fp16(KerGlobalPool_fp16_T *Arg);
extern void KerParHWGlobalMaxPool_fp16(KerGlobalPool_fp16_T *Arg);

extern void KerParGlobalAvgPool_fp16(KerGlobalPool_fp16_T *Arg);
extern void KerParGlobalAvgPoolFullFeat_fp16(KerGlobalPool_fp16_T *Arg);
extern void KerParHWGlobalAvgPool_fp16(KerGlobalPool_fp16_T *Arg);

extern void KerParGlobalAvgPool_fp32_fp16(KerGlobalPool_fp32_fp16_T *Arg);
extern void KerParHWGlobalAvgPool_fp32_fp16(KerGlobalPool_fp32_fp16_T *Arg);

extern void KerParGlobalSum_fp16(KerGlobalPool_fp16_T *Arg);
extern void KerParHWGlobalSum_fp16(KerGlobalPool_fp16_T *Arg);

extern void KerSubPowInplace_fp16(KerLayerNorm_fp16_T *Arg);
extern void KerAddAndRSqrt_fp16(KerLayerNorm_fp16_T *Arg);

/* One output feature map is evaluated in parallel on all cores.
   Feature maps of half precision floats (_fp16)
   Pool 2x2 Stride 2 as a special case
*/
extern void KerPool2x2Stride2_fp16(KerPool_fp16_T *Arg);
extern void KerPoolNxNStrideS_fp16(KerPool_fp16_T *Arg);
extern void KerPoolNxMStrideSxSy_fp16(KerPool_fp16_T *Arg);

extern void KerParMaxPoolNxMStrideSxSy_HWC_fp16(Ker_MM_Pool_fp16_T *Arg);
extern void KerParAvgPoolNxMStrideSxSy_HWC_fp16(Ker_MM_Pool_fp16_T *Arg);

extern void KerGlobalGainNorm1D_fp16(KerGlobalGainNorm1D_fp16_T *Arg);
extern void KerGlobalAverage1D_fp16(KerGlobalAverage1D_fp16_T *Arg);
extern void KerGlobalMeanNormRStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg);
extern void KerGlobalMulStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg);
extern void KerGlobalCplxAverage1D_fp16(KerGlobalAverage1D_fp16_T *Arg);
extern void KerGlobalCplxMeanNormRStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg);
extern void KerGlobalCplxMulStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg);

/******************************************************************************************************************************/
/**************** FULLY CONNECTED *********************************************************************************************/
/******************************************************************************************************************************/

/*
	_fp16		: Input, Bias, Filter and Output are half precision floats
*/

/* Several output are evaluated in parallel, one per core */
extern void KerParLinearLayer_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerReLU_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerReLUNM_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerSwish_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerHSwish_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerSigmoid_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerHSigmoid_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerTanh_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerHTanh_fp16(KerLinear_fp16_T *Arg);
extern void KerParLinearLayerLeakyReLU_fp16(KerLinear_fp16_T *Arg);

/******************************************************************************************************************************/
/******************* MAT ALGEBRA  *********************************************************************************************/
/******************************************************************************************************************************/

extern void KerParMatAdd_fp16(KerMat3_fp16_T *Arg);
extern void KerParMatAddReLU_fp16(KerMat3_fp16_T *Arg);

/* MatMul kernels parallelized on H_In1 (the non-transposed ones have 4 buffers for the transposition of In2 filled by the cores in parallel) */
extern void KerParMatMul_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBias_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposed_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBias_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSxSyReLU_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSxSyReLUNM_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSwishSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulHSwishSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSigmoidSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulHSigmoidSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTanhSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulHTanhSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulTransposedNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulLeakyreluSxSy_fp16(KerMatMul_fp16_T *Arg);

/* MatMul kernels parallelized on W_In2 (the non-transposed ones have 4 buffers for the transposition of In2 for each core) */
extern void KerMatMul_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBias_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposed_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBias_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulSxSyReLU_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulSxSyReLUNM_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulSwishSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulHSwishSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulSigmoidSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulHSigmoidSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTanhSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulHTanhSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerMatMulLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulTransposedNoBiasLeakyrelu_fp16(KerMatMul_fp16_T *Arg);
extern void KerMatMulLeakyreluSxSy_fp16(KerMatMul_fp16_T *Arg);

extern void KerParMatMulSmallFeat_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatReLU_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatReLUNM_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatHSwish_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatHSigmoid_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatHTanh_fp16(KerMatMul_fp16_T *Arg);
extern void KerParMatMulSmallFeatLeakyrelu_fp16(KerMatMul_fp16_T *Arg);

/******************************************************************************************************************************/
/******************* SOFT MAX *************************************************************************************************/
/******************************************************************************************************************************/

extern void KerParSoftMax_fp16(KerSoftMax_fp16_T *Arg);

/******************************************************************************************************************************/
/******************* Recursive NN (RNN, LSTM, GRU) ****************************************************************************/
/******************************************************************************************************************************/

extern void KerParRNN_fp16(KerRNN_fp16_T *Arg);
extern void KerParLSTM_fp16(KerLSTM_fp16_T *Arg);
extern void KerParLSTM_Actf32_fp16(KerLSTM_fp16_T *Arg);
extern void KerParGRU_fp16(KerGRU_fp16_T *Arg);
extern void KerParGRU_Actf32_fp16(KerGRU_fp16_T *Arg);

extern void KerAttnNormRowSum_fp16(KerAttnNorm_fp16_T *Arg);
extern void KerAttnNormColSum_fp16(KerAttnNorm_fp16_T *Arg);

/******************************************************************************************************************************/
/******************* SSD PostProc *********************************************************************************************/
/******************************************************************************************************************************/

extern void KerSSDInit_fp16(KerSSDInit_fp16_T *Arg);
extern void KerSSDDecoder_fp16(KerSSDDecoder_fp16_T *Arg);
extern void KerSSDNMS_fp16(KerSSDNms_fp16_T *Arg);

#endif
