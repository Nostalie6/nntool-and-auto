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


#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpointer-sign"
#pragma GCC diagnostic ignored "-Wsign-compare"

#include "DspLib.h"
#include "FastFixedApprox.h"

unsigned int sqrt_17_15(unsigned int x)
{
    return Sqrt_Q17_15(x, SQRT_COEFF_TABLE, SQRT_2_POWERS_TABLE);
}
unsigned int sqrt_17_15_lut(unsigned int x, int *sqrt_coeff_table, int *sqrt_2_powers_table)
{
    return Sqrt_Q17_15(x, sqrt_coeff_table, sqrt_2_powers_table);
}

unsigned int usqrt_17_15(unsigned int x)
{
	return Sqrt_Q17_15_Uns(x, SQRT_COEFF_TABLE, SQRT_2_POWERS_TABLE);
}
unsigned int usqrt_17_15_lut(unsigned int x, int *sqrt_coeff_table, int *sqrt_2_powers_table)
{
	return Sqrt_Q17_15_Uns(x, sqrt_coeff_table, sqrt_2_powers_table);
}


unsigned int logn_17_15(unsigned int x)
{
	return Logn_Q17_15(x, LOGN_COEFF_TABLE);
}
unsigned int logn_17_15_lut(unsigned int x, int *logn_coeff_table)
{
	return Logn_Q17_15(x, logn_coeff_table);
}

unsigned int ulogn_17_15(unsigned int x)
{
	return Logn_Q17_15_Uns(x, LOGN_COEFF_TABLE);
}
unsigned int ulogn_17_15_lut(unsigned int x, int *logn_coeff_table)
{
	return Logn_Q17_15_Uns(x, logn_coeff_table);
}

/* X : fixed point, format Q17.15, returns in Q17.15 */
unsigned int exp_17_15(unsigned int x)
{
    return Exp_Q17_15(x, INTEGER_EXP_LUT, FRACTION_EXP_LUT, EXP_COEFF_LUT);
}
unsigned int exp_17_15_lut(unsigned int x, unsigned short int *integer_exp_lut, unsigned short int *fraction_exp_lut, unsigned short int *exp_coeff_lut)
{
    return Exp_Q17_15(x, integer_exp_lut, fraction_exp_lut, exp_coeff_lut);
}

unsigned int pow_17_15(unsigned int x, unsigned int y)
{
    return Pow_Q17_15(x, y, LOGN_COEFF_TABLE, INTEGER_EXP_LUT, FRACTION_EXP_LUT, EXP_COEFF_LUT);
}
unsigned int pow_17_15_lut(unsigned int x, unsigned int y, int *logn_coeff_table, unsigned short int *integer_exp_lut, unsigned short int *fraction_exp_lut, unsigned short int *exp_coeff_lut)
{
    return Pow_Q17_15(x, y, logn_coeff_table, integer_exp_lut, fraction_exp_lut, exp_coeff_lut);
}

int arctan_17_15(int x)
{
    return ArcTan_Q17_15(x);
}

signed short int fpsin(signed short int x)
{
    return Sin_Fix16(x);
}

signed short int fpcos(signed short int x)
{
    return Cos_Fix16(x);
}

unsigned int rsqrt_16_16(unsigned int x)
{
    return Rsqrt_Q16_16(x, RSQRT_TAB);
}
unsigned int rsqrt_16_16_lut(unsigned int x, unsigned int *rsqrt_lut)
{
    return Rsqrt_Q16_16(x, rsqrt_lut);
}

int square_17_15(int x)
{
	return gap_roundnorm_reg(x * x, 15);
}

#pragma GCC diagnostic pop
