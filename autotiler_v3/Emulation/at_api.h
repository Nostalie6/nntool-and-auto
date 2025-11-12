/*
 * Copyright (C) 2019 GreenWaves Technologies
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

#ifndef __AT__AT_API_H__
#define __AT__AT_API_H__

#ifndef __GAP_H__
#include "Gap.h"
#endif

#if !defined(__GAP__) || defined(__EMUL__)
#include "at_api_emul.h"
#else
#include "at_api_pmsis.h"
#endif

typedef struct {
        void *Ram;                              /* Pointer to external ram device */
        void *Flash;                            /* Pointer to external flash device */
        void *L2_Memory;                        /* Pointer to constant remanent L2 memory */
        AT_DEFAULTRAM_POINTER L3_Memory;        /* Pointer to constant remanent L3 memory */
        void *PrivilegedFlash;                  /* Pointer to privileged flash device */        
} CNN_Graph_Descr_T;

typedef enum {
        ACT_NONE = 0,
        ACT_RELU,
        ACT_RELUN,
        ACT_HSIGMOID,
        ACT_HTANH,
        ACT_HSWISH,
        ACT_LEAKYRELU,
        ACT_SIGMOID,
        ACT_SIGMOID_F32,
        ACT_SIGMOID_FAST,
        ACT_TANH,
        ACT_TANH_F32,
        ACT_TANH_FAST,
        ACT_SWISH,
        ACT_SWISH_F32,
	ACT_RELUM,
	ACT_RELUMN
} CNN_ActivationOper_T;

typedef enum {
        AT_L1_MEM       = 0,
        AT_L2_MEM       = 1,
        AT_L2_DYN_MEM   = 2,
        AT_L3_MEM       = 3,
        AT_L3_DYN_MEM   = 4,
        AT_CTXT_MEM     = 5
} AT_MEM_TYPE;

typedef enum {
        AT_NO_ERROR         = 0,
        AT_FLASH_OPEN_ERROR = 1,
        AT_RAM_OPEN_ERROR   = 2,
        AT_L2_OPEN_ERROR    = 3,
        AT_L1_OPEN_ERROR    = 4,
} AT_ERROR_MEM_OPEN_T;

static inline char* GetAtErrorName(AT_ERROR_MEM_OPEN_T err) 
{
        switch (err) 
        {
                case AT_NO_ERROR:          return "No Error";
                case AT_FLASH_OPEN_ERROR:  return "Failed to open Flash";
                case AT_RAM_OPEN_ERROR:    return "Failed to open Ram";
                case AT_L2_OPEN_ERROR:     return "Failed to open L2";
                case AT_L1_OPEN_ERROR:     return "Failed to open L1";
        }
        return "No Error";
}

typedef void *AT_CTXT_TYPE;

#define AT_CTXT_RESET	0
#define AT_CTXT_ABORT	1

#define FIX2FP(Val, Precision)		((float) (Val) / (float) (1<<(Precision)))
#define FP2FIXR(Val, Precision)		((int)((Val)*((1 << (Precision))-1) + 0.5))
#define FP2FIX(Val, Precision)		((int)((Val)*((1 << (Precision))-1)))

/* Select Normalization with floor or Normalization with rounding */
#define NORM_ROUND
#ifdef NORM_ROUND
#define AT_NORM(x, n)   gap_roundnorm_reg((x), (n))
#else
#define AT_NORM(x, n)   gap_norm_reg((x), (n))
#endif

#define AT_SCALE(X, Scale, ScaleN)      AT_NORM((X)*(Scale), (ScaleN))

#define AT_LSHIFT(x, n) ((x)<<(n))
#define AT_RSHIFT(x, n) ((x)>>(n))

#endif
