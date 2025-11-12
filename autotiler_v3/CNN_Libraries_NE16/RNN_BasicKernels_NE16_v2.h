/*
 * Copyright (C) 2021 GreenWaves Technologies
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

#ifndef __RNN_BASICKERNELS_NE16V2__
#define __RNN_BASICKERNELS_NE16V2__

#include "at_api.h"
#include "hal_ne16.h"
#include "../CNN_Libraries/CNN_Defines.h"
#include "CNN_BasicKernels_SQ8.h"
#include "CNN_BasicKernels_NE16.h"

/* LSTM V2 Basic Kernels */
#define LSTM_NE16V2_C_F_2_Q12        0
#define LSTM_NE16V2_C_F_2_Q12N       1
#define LSTM_NE16V2_OUT_C_SCALE      2
#define LSTM_NE16V2_OUT_C_SCALEN     3
#define LSTM_NE16V2_OUT_H_SCALE      4
#define LSTM_NE16V2_OUT_H_SCALEN     5
#define LSTM_NE16V2_WOFFS_F          6
#define LSTM_NE16V2_WOFFS_I          7
#define LSTM_NE16V2_WOFFS_G          8
#define LSTM_NE16V2_WOFFS_O          9
#define LSTM_NE16V2_PRENORM_I_F     10
#define LSTM_NE16V2_PRENORM_I_I     11
#define LSTM_NE16V2_PRENORM_I_G     12
#define LSTM_NE16V2_PRENORM_I_O     13
#define LSTM_NE16V2_PRENORM_R_F     14
#define LSTM_NE16V2_PRENORM_R_I     15
#define LSTM_NE16V2_PRENORM_R_G     16
#define LSTM_NE16V2_PRENORM_R_O     17

#define LSTM_NE16V2_CELL_INFOS      18

typedef struct {
        void * StateInOut;  	/**< Pointer to In/Out state, Dim=DimState   */
        void * State;       	/**< Pointer to to a copy of state with extra space for in (DimState+DimStateInt+DimInInt)   */
        void * Xin;	                /**< Pointer to In state, Dim=DimIn */
        unsigned char *__restrict__ Scale;      /**< Pointer to Scale */
        unsigned char *__restrict__ ScaleN;     /**< Pointer to Norm */
        int * OutBuffer;
        unsigned short int DimState;		/**< State dimension */
        unsigned short int DimIn;		/**< Input dimension */
        unsigned short int DimStateInt;		/**< State dimension - padded % 16 */
        unsigned short int DimInInt;		/**< Input dimension - padded % 16 */
        unsigned char *__restrict__ Wfr;	/**< Pointer to Forget gate (whether to erase cell) weights, Dim=[DimState+DimIn,DimState] */
        unsigned char *__restrict__ Wfi;	/**< Pointer to Forget gate (whether to erase cell) weights, Dim=[DimState+DimIn,DimState] */
        int * __restrict__ Bfi;			/**< Pointer to Forget gate bias */
        int * __restrict__ Bfr;			/**< Pointer to Forget gate bias */
        unsigned char *__restrict__ Wir;	/**< Pointer to Input gate (whether to write cell) weights, Dim=[DimState+DimIn,DimState] */
        unsigned char *__restrict__ Wii;	/**< Pointer to Input gate (whether to write cell) weights, Dim=[DimState+DimIn,DimState] */
        int * __restrict__ Bii;			/**< Pointer to Input gate bias */
        int * __restrict__ Bir;			/**< Pointer to Input gate bias */
        unsigned char *__restrict__ Wgr;	/**< Pointer to Gate gate (how much to write to cell) weights, Dim=[DimState+DimIn,DimState] */
        unsigned char *__restrict__ Wgi;	/**< Pointer to Gate gate (how much to write to cell) weights, Dim=[DimState+DimIn,DimState] */
        int * __restrict__ Bgi;			/**< Pointer to Gate gate bias */
        int * __restrict__ Bgr;			/**< Pointer to Gate gate bias */
        unsigned char *__restrict__ Wor;	/**< Pointer to Output gate (how much to reveal cell) weights, Dim=[DimState+DimIn,DimState] */
        unsigned char *__restrict__ Woi;	/**< Pointer to Output gate (how much to reveal cell) weights, Dim=[DimState+DimIn,DimState] */
        int * __restrict__ Boi;			/**< Pointer to Output gate bias */
        int * __restrict__ Bor;			/**< Pointer to Output gate bias */
        unsigned short *__restrict__ Hout;	/**< Pointer to Hout in case sequence must be exposed, null otherwise */
        unsigned short int Nout;		/**< Number of output produced in StateInOut and CInOut */
        signed char *__restrict__ Infos;	/**< Infos vector for scaling */
        char FirstOut;				/**< 1 if first out of one cell to eval */
        char FirstCell;				/**< 1 if first cell of a group of cell */
        char LastOut;				/**< 1 if last out of one cell to eval */
        char LastCell;				/**< 1 if last cell of a group of cell */
        char FilterDataSizeBits;		/**< Qw */
        unsigned int Default_NE16_Job_Cfg;      /**< General NE16 Config */
        char Reset;				/**< If 1 LSTM State is reset */
        int TileOffset;				/**< Buffer Offset related to the current Tile index */
	unsigned short *__restrict__ SigmoidLUT;/**< Address of SigmoidLUT in L1 */
} KerLSTM_NE16v2_T;

/* GRU V2 Basic Kernels */
#define GRU_NE16V2_STATE_OUT_SCALE    0
#define GRU_NE16V2_STATE_OUT_SCALEN   1
#define GRU_NE16V2_WOFFS_Z            2
#define GRU_NE16V2_WOFFS_R            3
#define GRU_NE16V2_WOFFS_H            4
#define GRU_NE16V2_PRENORM_W_Z        5
#define GRU_NE16V2_PRENORM_W_R        6
#define GRU_NE16V2_PRENORM_W_H        7
#define GRU_NE16V2_PRENORM_R_Z        8
#define GRU_NE16V2_PRENORM_R_R        9
#define GRU_NE16V2_PRENORM_R_H       10

#define GRU_NE16V2_CELL_INFOS        11

typedef struct {
        void * StateInOut;  	/**< Pointer to In/Out state, Dim=DimState   */
        void * State;       	/**< Pointer to to a copy of state with extra space for in (DimState+DimStateInt+DimInInt)   */
        void * XinBuff;	                /**< Pointer to copy of input buffer to run the padding */
        void * Xin;	                /**< Pointer to In state, Dim=DimIn */
        unsigned char *__restrict__ Scale;      /**< Pointer to Scale */
        unsigned char *__restrict__ ScaleN;     /**< Pointer to Norm */
        int * OutBuffer;
        unsigned short int DimState;		/**< State dimension */
        unsigned short int DimIn;		/**< Input dimension */
        unsigned short int DimStateInt;		/**< State dimension - padded % 16 */
        unsigned short int DimInInt;		/**< Input dimension - padded % 16 */
        unsigned char *__restrict__ Wzr;	/**< Pointer to Z gate (whether to erase cell) weights, Dim=[DimState+DimIn,DimState] */
        unsigned char *__restrict__ Wzi;	/**< Pointer to Z gate (whether to erase cell) weights, Dim=[DimState+DimIn,DimState] */
        int * __restrict__ Bzi;			/**< Pointer to Z gate bias */
        int * __restrict__ Bzr;			/**< Pointer to Z gate bias */
        unsigned char *__restrict__ Wrr;	/**< Pointer to R gate (whether to write cell) weights, Dim=[DimState+DimIn,DimState] */
        unsigned char *__restrict__ Wri;	/**< Pointer to R gate (whether to write cell) weights, Dim=[DimState+DimIn,DimState] */
        int * __restrict__ Bri;			/**< Pointer to R gate bias */
        int * __restrict__ Brr;			/**< Pointer to R gate bias */
        unsigned char *__restrict__ Whr;	/**< Pointer to H gate (how much to write to cell) weights, Dim=[DimState+DimIn,DimState] */
        unsigned char *__restrict__ Whi;	/**< Pointer to H gate (how much to write to cell) weights, Dim=[DimState+DimIn,DimState] */
        int * __restrict__ Bhi;			/**< Pointer to H gate bias */
        int * __restrict__ Bhr;			/**< Pointer to H gate bias */
        unsigned short *__restrict__ Hout;	/**< Pointer to Hout in case sequence must be exposed, null otherwise */
        unsigned short int Nout;		/**< Number of output produced in StateInOut and CInOut */
        signed char *__restrict__ Infos;	/**< Infos vector for scaling */
        char FirstOut;				/**< 1 if first out of one cell to eval */
        char FirstCell;				/**< 1 if first cell of a group of cell */
        char LastOut;				/**< 1 if last out of one cell to eval */
        char LastCell;				/**< 1 if last cell of a group of cell */
        char FilterDataSizeBits;		/**< Qw */
        unsigned int Default_NE16_Job_Cfg;      /**< General NE16 Config */
        char Reset;				/**< If 1 LSTM State is reset */
        int TileOffset;				/**< Buffer Offset related to the current Tile index */
	unsigned short *__restrict__ SigmoidLUT;/**< Address of SigmoidLUT in L1 */
} KerGRU_NE16v2_T;

extern void LSTM_ParKerB32_8a_NE16v2(KerLSTM_NE16v2_T *Arg);
extern void LSTM_ParKerB32_16a_NE16v2(KerLSTM_NE16v2_T *Arg);
extern void LSTM_ParKerB32_8a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg);
extern void LSTM_ParKerB32_16a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg);

extern void LSTM_ParKerB32PL_8a_NE16v2(KerLSTM_NE16v2_T *Arg);
extern void LSTM_ParKerB32PL_16a_NE16v2(KerLSTM_NE16v2_T *Arg);
extern void LSTM_ParKerB32PL_8a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg);
extern void LSTM_ParKerB32PL_16a_SameInStateScale_NE16v2(KerLSTM_NE16v2_T *Arg);

extern void GRU_ParKerB32_8a_NE16v2(KerGRU_NE16v2_T *Arg);
extern void GRU_ParKerB32_16a_NE16v2(KerGRU_NE16v2_T *Arg);
extern void GRU_ParKerB32_8a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg);
extern void GRU_ParKerB32_16a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg);

extern void GRU_ParKerB32PL_8a_NE16v2(KerGRU_NE16v2_T *Arg);
extern void GRU_ParKerB32PL_16a_NE16v2(KerGRU_NE16v2_T *Arg);
extern void GRU_ParKerB32PL_8a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg);
extern void GRU_ParKerB32PL_16a_SameInStateScale_NE16v2(KerGRU_NE16v2_T *Arg);

#endif // __RNN_BASICKERNELS_NE16V2__
