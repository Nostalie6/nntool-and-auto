/*
 * Copyright 2021 GreenWaves Technologies, SAS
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


#ifndef __MATH_FUNCS_H
#define __MATH_FUNCS_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "at_api.h"

typedef unsigned long long uint64;
typedef unsigned int uint32;
typedef unsigned short uint16;
typedef unsigned char uint8;

typedef signed long long int64;
typedef signed int int32;
typedef signed short int16;
typedef signed char int8;

uint32 sqrt_17_15(uint32 x);
uint32 sqrt_17_15_lut(
	uint32 x,
	const int32 * sqrt_coeff_table, const int32 * sqrt_2_powers_table);
uint32 logn_17_15(uint32 x);
uint32 logn_17_15_lut(
	uint32 x,
	const int32 * logn_coeff_table);
uint32 usqrt_17_15(uint32 x);
uint32 usqrt_17_15_lut(
	uint32 x,
	const int32 * sqrt_coeff_table, const int32 * sqrt_2_powers_table);
uint32 ulogn_17_15(uint32 x);
uint32 ulogn_17_15_lut(uint32 x, const int32 * logn_coeff_table);
uint32 exp_17_15(uint32 x);
uint32 exp_17_15_lut(
	uint32 x,
	const uint16 * integer_exp_lut, const uint16 * fraction_exp_lut,
	const uint16 * exp_coeff_lut);
uint32 pow_17_15(uint32 x, uint32 y);
uint32 pow_17_15_lut(
	uint32 x, uint32 y,
	const int32 * logn_coeff_table, const uint16 * integer_exp_lut,
	const uint16 * fraction_exp_lut, const uint16 * exp_coeff_lut);

static inline int32 square_17_15(int32 x)
{
	return gap_roundnorm_reg(x * x, 15);
}

int16 fpsin(int16 i);
// Cos(x) = sin(x + pi/2)
#define fpcos(i) fpsin((int16)(((uint16)(i)) + 8192U))
uint32 rsqrt_16_16 (uint32 a);
uint32 rsqrt_16_16_lut(uint32 a, const uint32 * rsqrt_tab);

#endif
