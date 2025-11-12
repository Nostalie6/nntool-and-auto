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



#ifndef __CNN_BASIC_KERNELS_FP32_H__
#define __CNN_BASIC_KERNELS_FP32_H__
#include "at_api.h"
#include "CNN_Defines_fp16.h"

#define ACT_SWITCH_FP32(__acc, __act_type, __lb, __ub) \
({ \
	float __retval; \
	switch (__act_type) { \
		case ACT_NONE: \
                        __retval = __acc; \
			break; \
		case ACT_RELU: \
		case ACT_RELUN: \
			__retval = Maxf32(__acc, __lb); \
			break; \
		case ACT_RELUM: \
		case ACT_RELUMN: \
			__retval = Minf32(Maxf32(__acc, __lb), __ub); \
			break; \
		case ACT_HSIGMOID: \
			__retval = Minf32(Maxf32(__acc + __ub, (float)0.0), (float)6.0) / (float)6.0; \
			break; \
		case ACT_HSWISH: \
			__retval = Minf32(Maxf32(__acc + (float) 3.0, (float) 0.0), (float) 6.0) / ((float) 6.0); \
			break; \
		case ACT_LEAKYRELU: \
			__retval = (__acc < 0) ? (__acc * __lb) : __acc; \
			break; \
		case ACT_SIGMOID: \
			__retval = FastSigmoidF32(__acc); \
			break; \
		case ACT_TANH: \
			__retval = FastTanhF32(__acc); \
			break; \
                case ACT_SWISH: \
			__retval = FastSwishF32(__acc); \
			break; \
		case ACT_HTANH: \
			__retval = Minf32(Maxf32(__acc, (float)-1.0), (float)1.0); \
                        break; \
                default: \
                        break; \
	} \
	__retval; \
})


/********************************************************************************************************************************************************************/
/****************** Set Bias ****************************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	float * __restrict__ Out;		/**< Output */
	unsigned short int W;			/**< Output width */
	unsigned short int H;			/**< Output height */
	unsigned short int OutFeatures;		/**< Number of features, used for channel parallel kernels */
	float * __restrict__ Bias;		/**< Bias */
} KerSetBias_fp32_T;

void KerParSetBias_fp32(KerSetBias_fp32_T *Arg);
void KerSetBias_fp32(KerSetBias_fp32_T *Arg);

/********************************************************************************************************************************************************************/
/****************** Linear layer/Linear rectification. For both one output in parallel and several outputs evaluated in parallel ************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	float * __restrict__ In;		/**< Pointer to input tile */
	void * __restrict__ Filter;		/**< Pointer to filter tile, width is TotalInSize */
	float * __restrict__ Bias;		/**< Pointer to bias tile, size is OutSize */
	float * __restrict__ Out;		/**< Pointer to output tile, size if OutDim */
	unsigned short int InDim;		/**< Size of the the tile */
	unsigned short int TotalInDim;		/**< Total input size in case parallelization is performed on outputs */
	unsigned short int OutDim;		/**< Size of the output tile */
	float UB;				/**< For ReLUNM variant, upper bound */
	float LB;				/**< For ReLUNM variant, lower bound */
	unsigned short int TileIndex;		/**< Tile Number */
	float * WScales;		        /**< Weights Scales for dynamic quantization */
} KerLinear_fp32_T;

void KerParLinearLayer_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerReLU_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerReLUNM_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerSwish_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerHSwish_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerSigmoid_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerHSigmoid_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerTanh_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerHTanh_fp32(KerLinear_fp32_T *Arg);
void KerParLinearLayerLeakyReLU_fp32(KerLinear_fp32_T *Arg);

void KerParLinearLayer_DynQ_fp32(KerLinear_fp32_T *Arg);

/******************************************************************************************************************************/
/******************* ACTIVATIONS  *********************************************************************************************/
/******************************************************************************************************************************/

typedef struct {
	float *__restrict__ In;			/**< Input tile */
	float *__restrict__ Out;		/**< Output tile */
	unsigned short int Feat;		/**< Number of features */
	unsigned short int W;			/**< Feature width */
	unsigned short int H;			/**< Feature height */
	float UB;				/**< For ReLUNM variant, upper bound */
	float LB;				/**< For ReLUNM variant, lower bound */
} KerActivation_fp32_T;

void KerParReLU_fp32(KerActivation_fp32_T *Arg);
void KerParReLUNM_fp32(KerActivation_fp32_T *Arg);
void KerParSwish_fp32(KerActivation_fp32_T *Arg);
void KerParHSwish_fp32(KerActivation_fp32_T *Arg);
void KerParSigmoid_fp32(KerActivation_fp32_T *Arg);
void KerParHSigmoid_fp32(KerActivation_fp32_T *Arg);
void KerParTanh_fp32(KerActivation_fp32_T *Arg);
void KerParHTanh_fp32(KerActivation_fp32_T *Arg);
void KerParLeakyReLU_fp32(KerActivation_fp32_T *Arg);

/********************************************************************************************************************************************************************/
/****************** Pooling/Linear rectification. *******************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	float * __restrict__ In;    	/**< Pointer to input tile  */
	unsigned short int W;	   	/**< Width of the input tile */
	unsigned short int UsedW;   	/**< Part of the input width to be used */
	unsigned short int H;	   	/**< Height of the input tile */
	unsigned short int UsedH;   	/**< Part of the input height to be used */
	unsigned short int OutFeatures;	/**< Number of features, used only for channel parallel kernels */
	float * __restrict__ Out;   	/**< Pointer to output tile */
	v4s Pad;			/**< Padding Left, Right, Top, Bottom */
	unsigned short int M;		/**< Pooling x dimension */
	unsigned short int S;	       	/**< Stride x */
	unsigned char Orientation;      /**< Tile orientation: 1 => Horizontal, 0 => Vertical */
	unsigned char Oper;		/**< Bit0: ReLU, Bit: MayPool/AvgPool. 0x0: MaxPool and NoReLU, 0x1: MaxPool and ReLU, 0x2: AvgPool, No ReLU, 0x3: AvgPool and ReLU */
	unsigned short int D;		/**< Dilation, Dx */
	unsigned short int My;		/**< Filter My, used only if Mx!=My */
	unsigned short int Sy;		/**< Stride Sy, used only if Sx!=Sy */
	unsigned short int Dy;		/**< Dilation Dy, used only if Dx!=Dy */
} KerPool_fp32_T;

/* For HWC forms */
typedef struct {
	float * __restrict__ In;		/**< input tensor tile */
	unsigned short int W;		/**< Feature Width */
	unsigned short int H;  		/**< Feature Height */
	unsigned short int Fx;      		/**< Filter width */
	unsigned short int Fy;       	/**< Filter height */
	unsigned short int Sx;              	/**< Filter horizontal stride */
	unsigned short int Sy;             	/**< Filter vertical stride */
	unsigned char FirstTile;      	/**< 1 if we are on the first tile */
	v4s Pad;                      	/**< Filter Pad */
	float * __restrict__ Out;		/**< Output tensor */
	unsigned short int Feat;       	/**< Input Features */
	unsigned short int Wo;         	/**< Output tile width */
	unsigned short int Ho;         	/**< Output tile height */
} Ker_MM_Pool_fp32_T;

typedef struct {
	float * __restrict__ In;   	/**< Pointer to input tile  */
	unsigned short int W;	   	/**< Width of the input tile */
	unsigned short int H;	   	/**< Height of the input tile */
	unsigned int FullHW;		/**< Is This the last tile */
	unsigned short int OutFeatures;	/**< Number of features, used only for channel parallel kernels */
	float * __restrict__ Out;  	/**< Pointer to output tile */
	unsigned int LastTile;		/**< Is This the last tile */
	unsigned int TileIndex;		/**< Tile Index */
} KerGlobalPool_fp32_T;

void KerParHWGlobalAvgPool_fp32(KerGlobalPool_fp32_T *Arg);
void KerParHWGlobalSum_fp32(KerGlobalPool_fp32_T *Arg);
void KerParPoolNxNStrideS_fp32(KerPool_fp32_T *Arg);
void KerParPoolNxMStrideSxSy_fp32(KerPool_fp32_T *Arg);
void KerParGlobalMaxPool_fp32(KerGlobalPool_fp32_T *Arg);
void KerParHWGlobalMaxPool_fp32(KerGlobalPool_fp32_T *Arg);
void KerParGlobalAvgPool_fp32(KerGlobalPool_fp32_T *Arg);
void KerParGlobalSum_fp32(KerGlobalPool_fp32_T *Arg);
void KerPoolNxNStrideS_fp32(KerPool_fp32_T *Arg);
void KerPoolNxMStrideSxSy_fp32(KerPool_fp32_T *Arg);
void KerParMaxPoolNxMStrideSxSy_HWC_fp32(Ker_MM_Pool_fp32_T *Arg);
void KerParAvgPoolNxMStrideSxSy_HWC_fp32(Ker_MM_Pool_fp32_T *Arg);

/******************************************************************************************************************************/
/******************* MAT ALGEBRA  *********************************************************************************************/
/******************************************************************************************************************************/

typedef struct {
	float * __restrict__ In1;		/**< First input matrix tile */
	unsigned short int W_In1;		/**< First input matrix tile width */
	unsigned short int H_In1;		/**< First input matrix tile height */
	float * __restrict__ In2;		/**< Second input matrix tile */
	unsigned short int W_In2;		/**< Second input matrix tile width, height is by construction H_In1 */
	float * __restrict__ Bias;		/**< Bias input tile, will be added to the product */
	float * __restrict__ Out;		/**< Output matrix tile, W=W_In2, H=H_In1 by construction */
	unsigned short int W_Out;		/**< Output matrix full width */
	unsigned short int OutFirstCol;       	/**< Equal M2FirstCol */
	float * __restrict__ BufferColIn2;	/**< In case vectorization is used will be used to copy a column of In2 into a line */
	unsigned char ColFirst;			/**< 1 if product is formed with a vertical tile from In1 and a horizontal from In2, 0 if Hor tile In1 Ver tile In2 */
	unsigned short int Sx;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], Sx applies to W and Sy to H */
	unsigned short int Sy;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], Sy applies to W and Sy to H */
	unsigned short int W;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], W */
	unsigned short int H;			/**< When used for 1x1 convolution In2 is a feature maps [H_In2=W_In1=InFeat, W_In2=W*H], H */
	float UB;				/**< In case RELUNM */
	float LB;				/**< In case RELUNM */
} KerMatMul_fp32_T;

extern void KerParMatMul_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBias_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulLeakyrelu_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg);

extern void KerMatMul_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBias_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulLeakyrelu_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg);

extern void KerParMatMulTransposed_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBias_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedLeakyrelu_fp32(KerMatMul_fp32_T *Arg);
extern void KerParMatMulTransposedNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg);

extern void KerMatMulTransposed_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBias_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasReLU_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasReLUNM_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasHSwish_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasHSigmoid_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasHTanh_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedLeakyrelu_fp32(KerMatMul_fp32_T *Arg);
extern void KerMatMulTransposedNoBiasLeakyrelu_fp32(KerMatMul_fp32_T *Arg);

/******************************************************************************************************************************/
/******************* Recursive NN (LSTM, GRU) ****************************************************************************/
/******************************************************************************************************************************/

typedef struct {
	float *__restrict__ StateInOut;   	/**< Pointer to In/Out state, Dim=DimState   */
	float *__restrict__ CInOut;       	/**< Pointer to In/Out State C (LSTM), DimIn = DimOut = DimState */
	float *__restrict__ State;        	/**< Pointer to to a copy of state with extra space for in (2*DimState+DimIn)   */
	float *__restrict__ Xin;          	/**< Pointer to In state, Dim=DimIn */
	unsigned short int DimBatch;            /**< Batch dimension */
	unsigned short int NBatch;            	/**< Batch number */
	unsigned short int DimState;            /**< State dimension */
	unsigned short int DimIn;               /**< Input dimension */
	void *__restrict__ Wf;           	/**< Pointer to Forget gate (whether to erase cell) weights, Dim=[DimState+DimIn,DimState] */
	float * __restrict__ Bf;                  /**< Pointer to Forget gate bias */
	void *__restrict__ Wi;           	/**< Pointer to Input gate (whether to write cell) weights, Dim=[DimState+DimIn,DimState] */
	float * __restrict__ Bi;                  /**< Pointer to Input gate bias */
	void *__restrict__ Wg;           	/**< Pointer to Gate gate (how much to write to cell) weights, Dim=[DimState+DimIn,DimState] */
	float * __restrict__ Bg;                  /**< Pointer to Gate gate bias */
	void *__restrict__ Wo;           	/**< Pointer to Output gate (how much to reveal cell) weights, Dim=[DimState+DimIn,DimState] */
	float * __restrict__ Bo;                  /**< Pointer to Output gate bias */
	float *__restrict__ Hout;         	/**< Pointer to Hout in case sequence must be exposed, null otherwise */
	unsigned short int Nout;                /**< Number of output produced in StateInOut and CInOut */
	unsigned short int OutBase;             /**< Index of first output produced in StateInOut and CInOut*/
	char FirstOut;                          /**< 1 if first out of one cell to eval */
	char FirstCell;                         /**< 1 if first cell of a group of cell */
	char Reset;                             /**< If 1 LSTM State is reset */
	float *__restrict__ WScales;         	/**< Pointer to Scales in case of dynamic quantization */
} KerLSTM_fp32_T;

typedef struct {
	float *__restrict__ StateInOut;   	/**< Pointer to In/Out state, Dim=DimState   */
	float *__restrict__ Xin;         	/**< Pointer to In state, Dim=DimIn */
	float *__restrict__ State;        	/**< Pointer to to a copy of state with extra space for in (DimState+DimIn)   */
	unsigned short int DimState;            /**< State dimension */
	unsigned short int DimIn;               /**< Input dimension */
	void *__restrict__ Wr;           	/**< Pointer to R gate weights, Dim=[DimState+DimIn,DimState] */
	float * __restrict__ Br;                /**< Pointer to R gate bias */
	void *__restrict__ Wz;           	/**< Pointer to Z gate weights, Dim=[DimState+DimIn,DimState] */
	float * __restrict__ Bz;                /**< Pointer to Z gate bias */
	void *__restrict__ Wh;           	/**< Pointer to H gate weights, Dim=[DimState+DimIn,DimState] */
	float * __restrict__ Bwh;               /**< Pointer to H gate bias */
	float * __restrict__ Brh;               /**< Pointer to H gate bias */
	float *__restrict__ Sbuff;        	/**< Pointer to Ht buffer, Dim=[DimState] */
	float *__restrict__ Hout;         	/**< Pointer to Hout in case sequence must be exposed, null otherwise */
	unsigned short int Nout;                /**< Number of output produced in StateInOut */
	unsigned short int OutBase;             /**< Index of first output produced in StateInOut */
	char FirstOut;                          /**< 1 if first out of one cell to eval */
	char FirstCell;                         /**< 1 if first cell of a group of cell */
	char Reset;                             /**< If 1 GRU State is reset */
	float *__restrict__ WScales;         	/**< Pointer to Scales in case of dynamic quantization */
} KerGRU_fp32_T;

extern void KerParLSTM_fp32(KerLSTM_fp32_T *Arg);
extern void KerParGRU_fp32(KerGRU_fp32_T *Arg);
void KerParLSTMDynQ_fp32(KerLSTM_fp32_T *Arg);
void KerParGRUDynQ_fp32(KerGRU_fp32_T *Arg);

typedef struct {
	float * __restrict__ In;   	/**< Pointer to input tile  */
	unsigned short int H;		/**< Channels size of the input tile */
	unsigned short int W;		/**< Spatial size of the input tile */
	float * __restrict__ Reduct;	/**< Reduction buffer */
	float * __restrict__ Out;  	/**< Pointer to output tile */
	float * __restrict__ MeanIn;  	/**< Pointer to mean input */
	float * __restrict__ MeanOut;  	/**< Pointer to mean output */
} KerGlobalAverage1D_fp32_T;

extern void KerGlobalAverage1D_fp32(KerGlobalAverage1D_fp32_T *Arg);
extern void KerGlobalMeanNormRStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg);
extern void KerGlobalMulStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg);
extern void KerGlobalCplxAverage1D_fp32(KerGlobalAverage1D_fp32_T *Arg);
extern void KerGlobalCplxMeanNormRStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg);
extern void KerGlobalCplxMulStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg);
#endif
