/*
 * Copyright (C) 2017 GreenWaves Technologies
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD license.  See the LICENSE file for details.
 *
 */

#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "AutoTilerLib.h"
#include "AutoTilerLibTypes.h"
#include "DSP_Generators.h"
#ifdef __FLOAT_EMUL__
#define F16_SIZE 4
#else
#define F16_SIZE 2
#endif

#define D0 KER_ITER_D0
#define D1 KER_ITER_D1
#define D2 KER_ITER_D2
#define D3 KER_ITER_D3
#define T0 KER_ITER_TILE0
#define T1 KER_ITER_TILE1
#define T2 KER_ITER_TILE2

#ifndef Abs
#define Abs(a) (a > 0 ? a : -a)
#endif

void LoadDSPLibrary()

{
        LibKernelTemplate("MatMul_DSP_T",
                          CArgs(11,
                                TCArg("void * __restrict__", "In1"),
                                TCArg("void * __restrict__", "In2"),
                                TCArg("void * __restrict__", "Out"),
                                TCArg("void *", "BufferColIn2"),
                                TCArg("unsigned int", "W_In1"),
                                TCArg("unsigned int", "H_In1"),
                                TCArg("unsigned int", "W_In2"),
                                TCArg("unsigned int", "W_Out"),
                                TCArg("unsigned int", "OutFirstCol"),
                                TCArg("int", "ColFirst"),
                                TCArg("int", "Norm")));

        LibKernel("KerParMatMulDSP_Fix16",      CALL_PARALLEL,                  0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_DSP),        0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatMulDSPT_Fix16",     CALL_PARALLEL,                  0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_T_DSP),      0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatMulDSP_f16",        CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_DSP),        0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatMulDSPT_f16",       CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_T_DSP),      0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatMulDSP_f16a",       CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_DSP),        0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatMulDSPT_f16a",      CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_T_DSP),      0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatMulDSP_f32",        CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_DSP),        0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatMulDSPT_f32",       CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATMUL_T_DSP),      0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        LibKernel("KerParCplxMatMulDSP_f16",    CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_CPLX_MATMUL_DSP),   0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParCplxMatMulDSPT_f16",   CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_CPLX_MATMUL_T_DSP), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParCplxMatMulDSP_f16a",   CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_CPLX_MATMUL_DSP),   0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParCplxMatMulDSPT_f16a",  CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_CPLX_MATMUL_T_DSP), 0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParCplxMatMulDSP_f32",    CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_CPLX_MATMUL_DSP),   0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParCplxMatMulDSPT_f32",   CALL_PARALLEL|CALL_FLOAT_KER,   0, "MatMul_DSP_T", CNN_Match(CNN_OperList(1, KOP_CPLX_MATMUL_T_DSP), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        LibKernelTemplate("KerMatAdd_DSP_T",
                          CArgs(6,
                                TCArg("void * __restrict__", "In1"),
                                TCArg("void * __restrict__", "In2"),
                                TCArg("void * __restrict__", "Out"),
                                TCArg("unsigned int", "W"),
                                TCArg("unsigned int", "H"),
                                TCArg("int", "Norm")));

        LibKernel("KerParMatAdd_DSP_Fix16",     CALL_PARALLEL,                  0, "KerMatAdd_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATADD_DSP), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatAdd_DSP_Fix32",     CALL_PARALLEL,                  0, "KerMatAdd_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATADD_DSP), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatAdd_DSP_f16",       CALL_PARALLEL|CALL_FLOAT_KER,   0, "KerMatAdd_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATADD_DSP), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatAdd_DSP_f16a",      CALL_PARALLEL|CALL_FLOAT_KER,   0, "KerMatAdd_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATADD_DSP), 0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("KerParMatAdd_DSP_f32",       CALL_PARALLEL|CALL_FLOAT_KER,   0, "KerMatAdd_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATADD_DSP), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        LibKernelTemplate("MatVect_DSP_T",
                        CArgs(5,
                        TCArg("void *__restrict__", "In1"),
                        TCArg("void *__restrict__", "In2"),
                        TCArg("void *__restrict__", "Out"),
                        TCArg("unsigned short int", "InDim"),
                        TCArg("unsigned short int", "OutDim")
                )
        );

        LibKernel("KerParMatVectDSP_f16",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "MatVect_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATVECTMUL), 0, 1, CNN_Type( 2, 0, 0, 0, 2),-1,-1,-1,-1,-1,-1));
        LibKernel("KerParMatVectDSP_f16a",      CALL_PARALLEL|CALL_FLOAT_KER, 0, "MatVect_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATVECTMUL), 0, 1, CNN_Type(-2, 0, 0, 0,-2),-1,-1,-1,-1,-1,-1));
        LibKernel("KerParMatVectDSP_f32",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "MatVect_DSP_T", CNN_Match(CNN_OperList(1, KOP_MATVECTMUL), 0, 1, CNN_Type( 4, 0, 0, 0, 4),-1,-1,-1,-1,-1,-1));

        /* FFT Basic Kernels */
        LibKernelTemplate("FFT_Arg_T",
                          CArgs(4,
                                TCArg("void * __restrict__", "Data"),
                                TCArg("void * __restrict__", "Twiddles"),
                                TCArg("short int", "N_fft"),
                                TCArg("unsigned char", "Inverse")));

        LibKernel("Radix2FFT_DIF_Par_f16",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "FFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_FFT), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("Radix2FFT_DIF_Par_f16a",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "FFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_FFT), 0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("Radix2FFT_DIF_Par_f32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "FFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_FFT), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        LibKernel("Radix4FFT_DIF_Par_f16",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "FFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_FFT), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 1, -1, -1, -1, -1, -1));
        LibKernel("Radix4FFT_DIF_Par_f16a",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "FFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_FFT), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 1, -1, -1, -1, -1, -1));
        LibKernel("Radix4FFT_DIF_Par_f32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "FFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_FFT), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 1, -1, -1, -1, -1, -1));

        /* FFT Swap samples functions */
        LibKernelTemplate("SwapSamples_Arg_T",
                          CArgs(3,
                                TCArg("void * __restrict__", "Data"),
                                TCArg("short int * __restrict__", "SwapTable"),
                                TCArg("int", "Ni")));

        LibKernel("SwapSamples_Par_f16",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "SwapSamples_Arg_T", CNN_Match(CNN_OperList(1, KOP_SWAP_FFT), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("SwapSamples_Par_f16a",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "SwapSamples_Arg_T", CNN_Match(CNN_OperList(1, KOP_SWAP_FFT), 0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("SwapSamples_Par_f32",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "SwapSamples_Arg_T", CNN_Match(CNN_OperList(1, KOP_SWAP_FFT), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        /* RFFT Basic Kernels */
        LibKernelTemplate("RFFT_Arg_T",
                        CArgs(8,
                        TCArg("void * __restrict__", "Data"),
                        TCArg("void * __restrict__", "RFFT_Out"),
                        TCArg("void * __restrict__", "Twiddles"),
                        TCArg("void * __restrict__", "RTwiddles"),
                        TCArg("void * __restrict__", "SwapTable"),
                        TCArg("short int", "N_fft"),
                        TCArg("short int", "FrameStride"),
                        TCArg("short int", "NFrames")
                )
        );

        LibKernel("RFFT_DIF_Par_f16",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_RFFT), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("RFFT_DIF_Par_f16a",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_RFFT), 0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("RFFT_DIF_Par_f32",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_RFFT), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        LibKernel("RFFT_DIF_ParSeq_f16",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_RFFT), 0, 0, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("RFFT_DIF_ParSeq_f16a",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_RFFT), 0, 0, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("RFFT_DIF_ParSeq_f32",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_RFFT), 0, 0, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));


        LibKernel("IRFFT_DIF_Par_f16",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_IRFFT), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("IRFFT_DIF_Par_f16a",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_IRFFT), 0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("IRFFT_DIF_Par_f32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "RFFT_Arg_T", CNN_Match(CNN_OperList(1, KOP_IRFFT), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        /* Windowing functions */
        LibKernelTemplate("Windowing_T",
                        CArgs(7,
                        TCArg("void *__restrict__", "Frame"),
                        TCArg("void *__restrict__", "OutFrame"),
                        TCArg("void *__restrict__", "Window"),
                        TCArg("int", "WinSize"),
                        TCArg("int", "FrameSize"),
                        TCArg("int", "NFrames"),
                        TCArg("int", "FrameHop")
                )
        );

        LibKernel("WindowingReal2Real_f16",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 1, 1, -1, -1, -1, -1));
        LibKernel("WindowingReal2Real_f16a",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 1, 1, -1, -1, -1, -1));
        LibKernel("WindowingReal2Real_f32",             CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 1, 1, -1, -1, -1, -1));

        LibKernel("WindowingReal2RealParSeq_f16",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 2, 0, 0, 0, 2), 1, 1, -1, -1, -1, -1));
        LibKernel("WindowingReal2RealParSeq_f16a",      CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type(-2, 0, 0, 0,-2), 1, 1, -1, -1, -1, -1));
        LibKernel("WindowingReal2RealParSeq_f32",       CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 4, 0, 0, 0, 4), 1, 1, -1, -1, -1, -1));


        LibKernel("WindowingReal2Real_PadCenter_f16",   CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 1, 2, -1, -1, -1, -1));
        LibKernel("WindowingReal2Real_PadCenter_f16a",  CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 1, 2, -1, -1, -1, -1));
        LibKernel("WindowingReal2Real_PadCenter_f32",   CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 1, 2, -1, -1, -1, -1));

        LibKernel("WindowingReal2RealParSeq_PadCenter_f16",CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 2, 0, 0, 0, 2), 1, 2, -1, -1, -1, -1));
        LibKernel("WindowingReal2RealParSeq_PadCenter_f16a",CALL_PARALLEL|CALL_FLOAT_KER,0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type(-2, 0, 0, 0,-2), 1, 2, -1, -1, -1, -1));
        LibKernel("WindowingReal2RealParSeq_PadCenter_f32",CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 4, 0, 0, 0, 4), 1, 2, -1, -1, -1, -1));


        LibKernel("ZeroPad_f16",                        CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 0, 1, -1, -1, -1, -1));
        LibKernel("ZeroPad_f16a",                       CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 0, 1, -1, -1, -1, -1));
        LibKernel("ZeroPad_f32",                        CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 0, 1, -1, -1, -1, -1));

        LibKernel("ZeroPadParSeq_f16",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 2, 0, 0, 0, 2), 0, 1, -1, -1, -1, -1));
        LibKernel("ZeroPadParSeq_f16a",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type(-2, 0, 0, 0,-2), 0, 1, -1, -1, -1, -1));
        LibKernel("ZeroPadParSeq_f32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 4, 0, 0, 0, 4), 0, 1, -1, -1, -1, -1));


        LibKernel("ZeroPadCenter_f16",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 0, 2, -1, -1, -1, -1));
        LibKernel("ZeroPadCenter_f16a",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 0, 2, -1, -1, -1, -1));
        LibKernel("ZeroPadCenter_f32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 0, 2, -1, -1, -1, -1));

        LibKernel("ZeroPadCenterParSeq_f16",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 2, 0, 0, 0, 2), 0, 2, -1, -1, -1, -1));
        LibKernel("ZeroPadCenterParSeq_f16a",           CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type(-2, 0, 0, 0,-2), 0, 2, -1, -1, -1, -1));
        LibKernel("ZeroPadCenterParSeq_f32",            CALL_PARALLEL|CALL_FLOAT_KER, 0, "Windowing_T", CNN_Match(CNN_OperList(1, KOP_WINDOWING), 0, 0, CNN_Type( 4, 0, 0, 0, 4), 0, 2, -1, -1, -1, -1));

        /* Preemp Basic Kernels */
        LibKernelTemplate("PreEmphasisF_T",
                        CArgs(5,
                        TCArg("void * __restrict__", "Frame"),
                        TCArg("void * __restrict__", "Out"),
                        TCArg("float", "Prev"),
                        TCArg("float", "PreempFactor"),
                        TCArg("int", "FrameSize")
                )
        );
        LibKernel("PreEmphasis_f16",                    CALL_PARALLEL|CALL_FLOAT_KER, 0, "PreEmphasisF_T", CNN_Match(CNN_OperList(1, KOP_PREEMP), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 0, 2, -1, -1, -1, -1));
        LibKernel("PreEmphasis_f16a",                   CALL_PARALLEL|CALL_FLOAT_KER, 0, "PreEmphasisF_T", CNN_Match(CNN_OperList(1, KOP_PREEMP), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 0, 2, -1, -1, -1, -1));
        LibKernel("PreEmphasis_f32",                    CALL_PARALLEL|CALL_FLOAT_KER, 0, "PreEmphasisF_T", CNN_Match(CNN_OperList(1, KOP_PREEMP), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 0, 2, -1, -1, -1, -1));

        /* Cplx Functions */
        LibKernelTemplate("CmplxMag_T",
                        CArgs(7,
                        TCArg("void *__restrict__", "FrameIn"),
                        TCArg("void *__restrict__", "FrameOut"),
                        TCArg("int", "N"),
                        TCArg("int", "NFrames"),
                        TCArg("short int", "ExtraQ"),
                        TCArg("short int", "Input_QFormat"),
                        TCArg("signed char * __restrict__", "shift_fft")
                )
        );

        LibKernel("CmplxMag_f16",                       CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 1, -1, -1, -1, -1, -1));
        LibKernel("CmplxMag_f16a",                      CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 1, -1, -1, -1, -1, -1));
        LibKernel("CmplxMag_f32",                       CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 1, -1, -1, -1, -1, -1));

        LibKernel("CmplxMagParSeq_f16",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 0, CNN_Type( 2, 0, 0, 0, 2), 1, -1, -1, -1, -1, -1));
        LibKernel("CmplxMagParSeq_f16a",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 0, CNN_Type(-2, 0, 0, 0,-2), 1, -1, -1, -1, -1, -1));
        LibKernel("CmplxMagParSeq_f32",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 0, CNN_Type( 4, 0, 0, 0, 4), 1, -1, -1, -1, -1, -1));


        LibKernel("CmplxMagSquared_f16",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 2, -1, -1, -1, -1, -1));
        LibKernel("CmplxMagSquared_f16a",               CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 2, -1, -1, -1, -1, -1));
        LibKernel("CmplxMagSquared_f32",                CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 2, -1, -1, -1, -1, -1));

        LibKernel("CmplxMagSquaredParSeq_f16",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 0, CNN_Type( 2, 0, 0, 0, 2), 2, -1, -1, -1, -1, -1));
        LibKernel("CmplxMagSquaredParSeq_f16a",         CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 0, CNN_Type(-2, 0, 0, 0,-2), 2, -1, -1, -1, -1, -1));
        LibKernel("CmplxMagSquaredParSeq_f32",          CALL_PARALLEL|CALL_FLOAT_KER, 0, "CmplxMag_T", CNN_Match(CNN_OperList(1, KOP_SPECTROGRAM), 0, 0, CNN_Type( 4, 0, 0, 0, 4), 2, -1, -1, -1, -1, -1));

        /* MelSpect Functions */
        LibKernelTemplate("MelFilterBank_T",
                        CArgs(5,
                        TCArg("void *__restrict__", "FramePower"),
                        TCArg("void *__restrict__", "MelSpectr"),
                        TCArg("void *__restrict__", "Mel_Coeffs"),
                        TCArg("short int *__restrict__", "Mel_FilterBank"),
                        TCArg("short int", "Mel_NBanks")
                )
        );

        LibKernel("MelFilterBank_f16",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "MelFilterBank_T", CNN_Match(CNN_OperList(1, KOP_MELFILTER), 0, 1, CNN_Type( 2, 0, 0, 0, 2), -1, -1, -1, -1, -1, -1));
        LibKernel("MelFilterBank_f16a",                 CALL_PARALLEL|CALL_FLOAT_KER, 0, "MelFilterBank_T", CNN_Match(CNN_OperList(1, KOP_MELFILTER), 0, 1, CNN_Type(-2, 0, 0, 0,-2), -1, -1, -1, -1, -1, -1));
        LibKernel("MelFilterBank_f32",                  CALL_PARALLEL|CALL_FLOAT_KER, 0, "MelFilterBank_T", CNN_Match(CNN_OperList(1, KOP_MELFILTER), 0, 1, CNN_Type( 4, 0, 0, 0, 4), -1, -1, -1, -1, -1, -1));

        /* DCT Functions */
        LibKernelTemplate("DCT_Arg_T",
                        CArgs(5,
                        TCArg("void *__restrict__", "Data"),
                        TCArg("void *__restrict__", "DCTCoeff"),
                        TCArg("void *__restrict__", "FeatList"),
                        TCArg("unsigned short int", "NInputs"),
                        TCArg("unsigned short int", "NDct")
                )
        );

        LibKernel("DctTypeII_f16",                      CALL_PARALLEL|CALL_FLOAT_KER, 0, "DCT_Arg_T", CNN_Match(CNN_OperList(1, KOP_DCT), 0, 1, CNN_Type( 2, 0, 0, 0, 2),-1,-1,-1,-1,-1,-1));
        LibKernel("DctTypeII_f16a",                     CALL_PARALLEL|CALL_FLOAT_KER, 0, "DCT_Arg_T", CNN_Match(CNN_OperList(1, KOP_DCT), 0, 1, CNN_Type( 2, 0, 0, 0, 2),-1,-1,-1,-1,-1,-1));
        LibKernel("DctTypeII_f32",                      CALL_PARALLEL|CALL_FLOAT_KER, 0, "DCT_Arg_T", CNN_Match(CNN_OperList(1, KOP_DCT), 0, 1, CNN_Type(-2, 0, 0, 0,-2),-1,-1,-1,-1,-1,-1));

        /* Piecewise Functions */
        LibKernelTemplate("KerPieceWise_DSP_T",
                        CArgs(6,
                        TCArg("void *__restrict__", "In"),
                        TCArg("void *__restrict__", "Out"),
                        TCArg("unsigned short int", "N"),
                        TCArg("float", "ExtraArg0"),
                        TCArg("float", "ExtraArg1"),
                        TCArg("void *", "Extra")
                )
        );

        LibKernel("Log_f16",                            CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 1, -1, -1, -1, -1, -1));
        LibKernel("Log_f16_f32",                        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 1,  1, -1, -1, -1, -1));
        LibKernel("Db_f16",                             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 2, -1, -1, -1, -1, -1));
        LibKernel("Db_f16_f32",                         CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type( 2, 0, 0, 0, 2), 2,  1, -1, -1, -1, -1));
        LibKernel("Log_f16a",                           CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 1, -1, -1, -1, -1, -1));
        LibKernel("Log_f16a_f32",                       CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 1,  1, -1, -1, -1, -1));
        LibKernel("Db_f16a",                            CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 2, -1, -1, -1, -1, -1));
        LibKernel("Db_f16a_f32",                        CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type(-2, 0, 0, 0,-2), 2,  1, -1, -1, -1, -1));
        LibKernel("Log_f32",                            CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 1, -1, -1, -1, -1, -1));
        LibKernel("Db_f32",                             CALL_PARALLEL|CALL_FLOAT_KER, 0, "KerPieceWise_DSP_T", CNN_Match(CNN_OperList(1, KOP_LOG), 0, 1, CNN_Type( 4, 0, 0, 0, 4), 2, -1, -1, -1, -1, -1));

}

int DSP_RFFT_Generator(
        char *Name,
        CNN_GenControl_T *Ctrl,
        int NFrames,
        int FrameSize,
        int FrameStride,
        int Nfft,
        float PreempFactor,
        int ApplyWindow,
        int Power,
        int DataType)
{
        DSP_RFFT_GeneratorEx(
                Name,
                Ctrl,
                NFrames,
                FrameSize,
                FrameStride,
                Nfft,
                PreempFactor,
                ApplyWindow,
                Power,
                0,
                0.0f,
                0.0f,
                0,
                DataType
        );
}

int DSP_RFFT_GeneratorEx(
        char *Name,
        CNN_GenControl_T *Ctrl,
        int NFrames,
        int FrameSize,
        int FrameStride,
        int Nfft,
        float PreempFactor,
        int ApplyWindow,
        int Power,
	int LogType, 		/* 0: Output spectrogram without applying log, 1: Natural log, 2: 10log10 */
        float LogOffset,
        float LogClipVal,
	int OutSTFT,		/* 1: Second output with complex FFT output */
        int DataType)
{
        if (FrameStride == 0) FrameStride = FrameSize;
        if (!DSP_FLOAT_TYPE(DataType))
                GenTilingError("DSP Generators v2 only supports float datatype: use DSP_Generators.c for fixed point datatype");
        if (__builtin_popcount(Nfft) != 1 || Nfft < FrameSize)
                GenTilingError("%s, Incorrect FFTDim: %d, it has to be a a power of 2 and > %d (FrameSize)", Name, Nfft, FrameSize);
        int DynamicNFrames = NFrames < 0;
        int SingleFrame = NFrames == 1;
        int OutFFT = Power == 0;

        if (OutFFT&&OutSTFT) {
                GenTilingError("%s, OutSTFT set when spectogram is not calulated", Name);
        }

        if (OutFFT&&LogType) {
                GenTilingError("%s, LogType set when spectogram is not calulated", Name);
        }

        AT_PadType PadType = PAD_RIGHT;
        int ParFeat = 1;

        if (Ctrl)
        {
                if (Ctrl->PadType != -1 && Nfft > FrameSize) PadType = Ctrl->PadType;
                if (Ctrl->ParallelFeatures != -1) ParFeat = Ctrl->ParallelFeatures;
        }

        if (Nfft < FrameSize)
                GenTilingError("%s, Incorrect FFTDim: %d, it has to be a greater than FrameSize %d", Name, Nfft, FrameSize);
        int UseRadix4 = ((__builtin_ctz(Nfft >> 1) % 2) == 0) && ((Nfft >> 1) > 64);

        int Log2Nfft = 31 - __builtin_clz(Nfft);
        int Log4Nfft = Log2Nfft >> 1;

        int OnlyZeroPad = (Nfft > FrameSize) && (!ApplyWindow);

        int Is = DSP_ARG_DTYPE_SIZE(DataType);
        int Ds = (DataType == BFLOAT16) ? (-Is) : Is;
        char *PreEmpKernel = 0, *WinKernel = 0, *RFFTKernel = 0, *SpectKernel = 0, *LogKernel=0;
        if (PreempFactor)
        {
                PreEmpKernel = CNN_FindMatchingKernelAttr(KOP_PREEMP, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                          0, 0, 0, 0, 0, 0, 0);
                if (!PreEmpKernel)
                        GenTilingError("Cannot finding matching kernel for Preemp: %s", Name);
        }
        if (ApplyWindow || (Nfft > FrameSize))
        {
                int WinType = (PadType == PAD_RIGHT) ? 1 : 2;
                WinKernel = CNN_FindMatchingKernelAttr(KOP_WINDOWING, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, ApplyWindow, WinType, 0, 0, 0, 0,
                                                       0, 0, 0, 0, 0, 0, 0);
                if (!WinKernel)
                        GenTilingError("Cannot finding matching kernel for Window: %s (ApplyWindow: %d, WinType: %d)", Name, ApplyWindow, WinType);
        }
        if (Power)
        {
                SpectKernel = CNN_FindMatchingKernelAttr(KOP_SPECTROGRAM, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, Power, 0, 0, 0, 0, 0,
                                                         0, 0, 0, 0, 0, 0, 0);
                if (!SpectKernel)
                        GenTilingError("Cannot finding matching kernel for Spectrogram: %s", Name);
        }
        if (LogType)
        {
                /* Logarithm is particularly sensible to datatype, better to cast (not big oh in performance wrt Mfcc/MelSpect) */
                int Usef32Internally = 1;
                LogKernel = CNN_FindMatchingKernelAttr(KOP_LOG, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, LogType, Usef32Internally, 0, 0, 0, 0,
                                                        0, 0, 0, 0, 0, 0, 0);
                if (!LogKernel)
                        GenTilingError("Cannot finding matching kernel for Log: %s", Name);
        }
        RFFTKernel = CNN_FindMatchingKernelAttr(KOP_RFFT, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                0, 0, 0, 0, 0, 0, 0);

        unsigned int LayerOp = Abs(NFrames) * ((PreEmpKernel ? (2 * FrameSize) : 0) + (WinKernel ? Nfft : 0) + Nfft * Log2Nfft * 4 + Nfft);
        unsigned int LayerBandwidth = Abs(NFrames) * (FrameSize * Is + Is * (OutFFT ? 2 : 1) * (Nfft / 2 + 1)) +                /* In - out */
                                      Is * ((WinKernel ? FrameSize : 0) + (UseRadix4 ? (3 * (Nfft) / 4) : (Nfft / 2)) + Nfft) + /* LUTs: Twiddles_fft_int and Twiddles_rfft */
                                      Nfft / 2 * 2;                                                                             /* Swap Table */
        GenTilingDebug("RFFT:\n");
        GenTilingDebug("PreEmpKernel:	%25s\n", PreEmpKernel ? PreEmpKernel : "NONE");
        GenTilingDebug("WinKernel:	%25s\n", WinKernel ? WinKernel : "NONE");
        GenTilingDebug("RFFTKernel:	%25s\n", RFFTKernel ? RFFTKernel : "NONE");
        GenTilingDebug("SpectKernel:	%25s\n", SpectKernel ? SpectKernel : "NONE");
        GenTilingDebug("LogKernel:	%25s\n", LogKernel ? LogKernel : "NONE");
        GenTilingDebug("\tNb Oper: %d\n", LayerOp);
        GenTilingDebug("\tBandwidth: %d\n", LayerBandwidth);

        if (NFrames < 0) {
                UserSymbols(4,
                        US_Float("LogOffset", LogOffset),
                        US_Float("LogClipVal", LogClipVal),
                        US_Float("PreempFactor", PreempFactor),
                        US_Int("Nfft", Nfft)
                );
        } else {
                UserSymbols(5,
                        US_Float("LogOffset", LogOffset),
                        US_Float("LogClipVal", LogClipVal),
                        US_Float("PreempFactor", PreempFactor),
                        US_Int("Nfft", Nfft),
                        US_Int("NFrames", (NFrames && (ParFeat == 0))?NFrames:1)
                );
        }
        int InBuffSize = (PadType != PAD_RIGHT) ? Nfft : FrameSize;

        ArgType_T ArgDType = DSP_ARG_DTYPE(DataType);
        Kernel_T *Kernel = UserKernel(
                Name,
                (NFrames < 0) ?
                KernelIterSpace(2, IterFixedSpaceDynBound(D0, 10000, "NFrames"), IterTiledSpace(T0)):
                ((ParFeat) ?
                KernelIterSpace(2, IterFixedSpace(D0, NFrames), IterTiledSpace(T0)):
                KernelIterSpace(2, IterParSpace(D0, NFrames, 8), IterTiledSpace(T0))
                ),
                TILE_HOR,
                CArgs(8,
                        TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "In"),
                        TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Out"),
			OutSTFT?TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "OutSTFT"):AT_NO_C_ARG,
                        TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Twiddles_fft_int"),
                        TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Twiddles_rfft"),
                        TCArg("short int *", "SwapTable_fft"),
                        WinKernel ? TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "WinTable") : AT_NO_C_ARG,
                        (NFrames < 0) ? TCArg("short int", "NFrames") : AT_NO_C_ARG
                ),
                Calls(5,
                        PreEmpKernel ? Call(PreEmpKernel, LOC_LOOP,
                                Bindings(5,
                                        K_Arg("In", KER_ARG_TILE),
                                        K_Arg(SingleFrame ? "In" : "OutFFT", KER_ARG_TILE),
                                        Imm(0),
                                        BindKExpr("PreempFactor"),
                                        Imm(FrameSize)
                                )
                        ) : AT_NO_CALL,
                        WinKernel ? Call(WinKernel, LOC_LOOP,
                                Bindings(7,
                                        PreEmpKernel ?
                                        K_Arg(SingleFrame ? "In" : "OutFFT", KER_ARG_TILE):
                                        K_Arg("In", KER_ARG_TILE),

                                        K_Arg(SingleFrame ? "In" : "In_rfft", KER_ARG_TILE),

                                        ApplyWindow ?
                                        K_Arg("WinTable", KER_ARG_TILE) : AT_IGNORE_ARG_BINDING,

                                        (PadType == PAD_RIGHT) ? Imm(FrameSize) : Imm(Nfft),

                                        Imm(Nfft),
                                        (NFrames && (ParFeat == 0))?Imm(NFrames):AT_IGNORE_ARG_BINDING,
                                        (NFrames && (ParFeat == 0))?Imm(FrameStride):AT_IGNORE_ARG_BINDING

                                )
                        ) : AT_NO_CALL,
                        Call(RFFTKernel, LOC_LOOP,
                                Bindings(8,
                                        K_Arg(SingleFrame || (!WinKernel) ? "In" : "In_rfft", KER_ARG_TILE),
                                        K_Arg(OutFFT ? "Out" : (OutSTFT?"OutSTFT":"OutFFT"), KER_ARG_TILE),
                                        K_Arg("Twiddles_fft_int", KER_ARG_TILE),
                                        K_Arg("Twiddles_rfft", KER_ARG_TILE),
                                        K_Arg("SwapTable_fft", KER_ARG_TILE),
                                        Imm(Nfft),
                                        (NFrames && (ParFeat == 0))?(WinKernel?Imm(Nfft):Imm(FrameStride)):AT_IGNORE_ARG_BINDING,
                                        (NFrames && (ParFeat == 0))?Imm(NFrames):AT_IGNORE_ARG_BINDING
                                )
                        ),
                        OutFFT == 0 ? Call(SpectKernel, LOC_LOOP,
                                Bindings(7,
                                        K_Arg((OutSTFT?"OutSTFT":"OutFFT"), KER_ARG_TILE),
                                        K_Arg("Out", KER_ARG_TILE),
                                        BindKExpr("(Nfft / 2) + 1"),
                                        (NFrames && (ParFeat == 0))?Imm(NFrames):AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING))
                                : AT_NO_CALL,
			LogType ? Call(LogKernel, LOC_LOOP,
			        Bindings(6,
                                        K_Arg("Out", KER_ARG_TILE),
                                        K_Arg("Out", KER_ARG_TILE),
                                        BindKExpr("((Nfft / 2) + 1)*NFrames"),
                                        BindKExpr("LogOffset"),
                                        BindKExpr("LogClipVal"),
                                        AT_IGNORE_ARG_BINDING))
                                : AT_NO_CALL
                ),
                KerArgs(9,
                        SingleFrame ?
                        KerArg("In",            KerArgSpace(1,T0), OBJ_IN_DB,                   Nfft,                              1, Is,                        0, 0, 0, "In"):
                        ParFeat?
                        KerArg("In",            KerArgSpace(1,D0), OBJ_IN_DB,                   InBuffSize,                        1, Is, InBuffSize - FrameStride, 0, 0, "In"):
                        KerArg("In",            KerArgSpace(1,D0), OBJ_IN_DB,                   FrameSize,                         1, Is,                        0, 0, 0, "In"),

                        ParFeat?
                        KerArg("Out",           KerArgSpace(1,D0), OBJ_OUT_DB,                  (OutFFT?2:1)*(Nfft/2+1),           1, Is,           0, 0, 0, "Out"):
                        KerArg("Out",           KerArgSpace(2,D0,T0), OBJ_OUT_DB,               (OutFFT?2:1)*(Nfft/2+1),           1, Is,           0, 0, 0, "Out"),

                        OutSTFT?(ParFeat?
                        KerArg("OutSTFT",       KerArgSpace(1,D0), OBJ_OUT_DB,                  2*(Nfft/2+1),                      1, Is,           0, 0, 0, "OutSTFT"):
                        KerArg("OutSTFT",       KerArgSpace(2,D0,T0), OBJ_OUT_DB,               2*(Nfft/2+1),                      1, Is,           0, 0, 0, "OutSTFT")):AT_NO_KER_ARG,

                        ((!OutFFT&&!OutSTFT) || PreEmpKernel)?
                        KerArg("OutFFT",        KerArgSpace(1,T0), O_BUFF|O_NTILED,             2 * (Nfft / 2 + 1),                1, Is,                0, 0, 0, ""):AT_NO_KER_ARG,

                        !SingleFrame?
                        (ParFeat?
                        KerArg("In_rfft",       KerArgSpace(1,T0), O_BUFF|O_TILED|O_ONETILE,             Nfft,                     1, Is,                              0, 0, 0, ""):
                        KerArg("In_rfft",       KerArgSpace(2,D0,T0), O_BUFF|O_TILED|O_ONETILE,          Nfft,                     1, Is,                              0, 0, 0, "")):AT_NO_KER_ARG,

                        ApplyWindow ?
                        KerArg("WinTable",      KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST,         FrameSize, 1, Is,                         0, 0, 0, "WinTable") : AT_NO_KER_ARG,

                        UseRadix4 ?
                        KerArg("Twiddles_fft_int",KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST,       3 * (Nfft) / 4, 1, Is,                    0, 0, 0, "Twiddles_fft_int"):
                        KerArg("Twiddles_fft_int",KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST,       Nfft / 2, 1, Is,                          0, 0, 0, "Twiddles_fft_int"),
                
                        KerArg("SwapTable_fft", KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST,         Nfft / 2, 1, sizeof(short int),           0, 0, 0, "SwapTable_fft"),

                        KerArg("Twiddles_rfft", KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST,         Nfft, 1, Is,                              0, 0, 0, "Twiddles_rfft")
                )
        );

        if (Kernel)
        {
                AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
                AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDimExplicit(Name, "In", ArgDType, 2, FrameStride * (Abs(NFrames) - 1) + FrameSize, Is);
                AddKernelArgDimExplicit(Name, "Out", ArgDType, 3, Abs(NFrames), (OutFFT ? 2 : 1) * (Nfft / 2 + 1), Is);
                if (OutSTFT)
                        AddKernelArgDimExplicit(Name, "OutSTFT", ArgDType, 3, Abs(NFrames), 2 * (Nfft / 2 + 1), Is);
                if (ApplyWindow)
                        AddKernelArgDimExplicit(Name, "WinTable", ArgDType, 2, FrameSize, Is);
                AddKernelArgDimExplicit(Name, "Twiddles_fft_int", ArgDType, 2, UseRadix4 ? (3 * (Nfft) / 4) : (Nfft / 2), Is);
                AddKernelArgDimExplicit(Name, "Twiddles_rfft", ArgDType, 2, Nfft / 2, Is);
                AddKernelArgDim(Name, "SwapTable_fft", 2, Nfft / 2, 2);
        }
        return (Kernel != 0);
}

int DSP_IRFFT_Generator(
	char *Name,
	CNN_GenControl_T *Ctrl,
	int NFrames,
	int Nfft,
	int InvertWindow,
	int DataType
	)
{
        int ParFeat = 1;
	AT_PadType PadType = PAD_RIGHT;
	if (Ctrl) {
		if (Ctrl->PadType != -1) PadType = Ctrl->PadType;
	}
	if (__builtin_popcount(Nfft) != 1) GenTilingError("%s, Incorrect FFTDim: %d, it has to be a a power of 2", Name, Nfft);
	int Log2Nfft = 31 - __builtin_clz(Nfft);
	int Log4Nfft = Log2Nfft>>1;
	int UseRadix4 = (DataType!=FIX32) && (((__builtin_ctz(Nfft>>1)%2)==0) && ((Nfft>>1)>64));

	char *IRFFT_Kernel=0, *WinKernel=0;
        ArgType_T ArgDType = DSP_ARG_DTYPE(DataType);

        int Is = DSP_ARG_DTYPE_SIZE(DataType);
        int Ds = (DataType == BFLOAT16) ? (-Is) : Is;

        if (InvertWindow)
        {
                WinKernel = CNN_FindMatchingKernelAttr(KOP_WINDOWING, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 1, 1, 0, 0, 0, 0,
                                                       0, 0, 0, 0, 0, 0, 0);
                if (!WinKernel)
                        GenTilingError("Cannot finding matching kernel for Window: %s (ApplyWindow: %d)", Name, 1);
        }
        IRFFT_Kernel = CNN_FindMatchingKernelAttr(KOP_IRFFT, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                  0, 0, 0, 0, 0, 0, 0);

	unsigned int LayerOp = Abs(NFrames) * ((InvertWindow?Nfft:0) + Nfft*Log2Nfft*4 + Nfft);
	unsigned int LayerBandwidth = Abs(NFrames) * Is * (2*(Nfft/2+1) + Nfft) + Is * (InvertWindow?Nfft:0 + (UseRadix4?(3*(Nfft)/4):(Nfft/2)) + Nfft) + 2*Nfft/2;

        // printf("<<<<<< %s \n", IRFFT_Kernel);
	Kernel_T *Kernel = UserKernel(Name,
                NFrames<0?
                KernelIterSpace(2, IterFixedSpaceDynBound(D0, 10000, "NFrames"), IterTiledSpace(T0)):
                KernelIterSpace(2, IterFixedSpace(D0, NFrames), IterTiledSpace(T0)),
                TILE_HOR,
                CArgs(7,
                	TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "In"),
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Out"),
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Twiddles_fft_int"),
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Twiddles_rfft"),
			TCArg("short int *", "SwapTable_fft"),
			WinKernel?
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "InvWinTable"):AT_NO_C_ARG,
			NFrames<0?
			TCArg("short int", "NFrames"):AT_NO_C_ARG
                ),
                Calls(2,
			Call(IRFFT_Kernel,LOC_LOOP,
				Bindings(8,
					K_Arg("In", KER_ARG_TILE),
					K_Arg("Out",    	KER_ARG_TILE),
					K_Arg("Twiddles_fft_int",  KER_ARG_TILE),
					K_Arg("Twiddles_rfft", KER_ARG_TILE),
					K_Arg("SwapTable_fft", KER_ARG_TILE),
					Imm(Nfft),
					AT_IGNORE_ARG_BINDING,
					AT_IGNORE_ARG_BINDING
				)
			),
			WinKernel?Call(WinKernel, LOC_LOOP,
				Bindings(7,
					K_Arg("Out", KER_ARG_TILE),
					K_Arg("Out", KER_ARG_TILE),
					K_Arg("InvWinTable", KER_ARG_TILE),
					Imm(Nfft),
					Imm(Nfft),
                                        (NFrames && (ParFeat == 0))?Imm(NFrames):AT_IGNORE_ARG_BINDING,
                                        (NFrames && (ParFeat == 0))?Imm(Nfft):AT_IGNORE_ARG_BINDING
				)
			):AT_NO_CALL
		),
		KerArgs(6,
			KerArg("In",		KerArgSpace(1,D0), OBJ_IN_DB,		1, 2*(Nfft/2+1),         Is, 	   0, 0, 0, "In"),
			KerArg("Out",		KerArgSpace(1,D0), OBJ_OUT_DB,		1, Nfft,	         Is,	   0, 0, 0, "Out"),
			InvertWindow?
			KerArg("InvWinTable",	KerArgSpace(1,T0),O_IN|O_BUFF|O_CONST,	1, Nfft,	         Is,	   0, 0, 0, "InvWinTable"):AT_NO_KER_ARG,
			UseRadix4?
			KerArg("Twiddles_fft_int",KerArgSpace(1,T0),O_IN|O_BUFF|O_CONST,1, 3*(Nfft)/4,	         Is,	   0, 0, 0, "Twiddles_fft_int"):
			KerArg("Twiddles_fft_int",KerArgSpace(1,T0),O_IN|O_BUFF|O_CONST,1, Nfft/2,     	         Is, 	   0, 0, 0, "Twiddles_fft_int"),
			KerArg("SwapTable_fft",   KerArgSpace(1,T0),O_IN|O_BUFF|O_CONST,1, Nfft/2, sizeof(short int),      0, 0, 0, "SwapTable_fft"),
			KerArg("Twiddles_rfft",	KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, Nfft,	         Is,	   0, 0, 0, "Twiddles_rfft")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDimExplicit(Name, "In", ArgDType,   3, Abs(NFrames), 2*(Nfft/2+1), Is);
                AddKernelArgDimExplicit(Name, "Out", ArgDType,  3, Abs(NFrames), Nfft, Is);
                if (InvertWindow)
                AddKernelArgDimExplicit(Name, "InvWinTable", ArgDType,   2, Nfft, Is);
                AddKernelArgDimExplicit(Name, "Twiddles_fft_int", ArgDType,  2, UseRadix4?(3*(Nfft)/4):(Nfft/2), Is);
                AddKernelArgDimExplicit(Name, "Twiddles_rfft", ArgDType,  2, Nfft/2, Is);			
		AddKernelArgDim(Name, "SwapTable_fft",  2, Nfft/2, 2);
	}
	return (Kernel!=0);
}

int DSP_MFCC_Generator(
	char *Name,
	CNN_GenControl_T *Ctrl,
	int NFrames,
	int FrameSize,
	int FrameStride,
	int Nfft,
	int NMelBanks,
	int SizeMelCoeff,
	int Ndct,
	float PreempFactor,
	int ApplyWindow,
	int Power,
	int LogType, 		/* 0: Output melspect without applying log and dct, 1: Natural log, 2: 10log10 */
        float LogOffset,
        float LogClipVal,
	int OutFFT, 		/* If output FFT beside mel spect */
	int DataType 		/* 0: Fixed point 16 bits, 1: Fixed point 32 (old version), 2: float16 (only for gap9), 3: float32 */
	)
{
	if (__builtin_popcount(Nfft) != 1 || Nfft < FrameSize) GenTilingError("%s, Incorrect FFTDim: %d, it has to be a a power of 2 and > %d (FrameSize)", Name, Nfft, FrameSize);
	AT_PadType PadType = PAD_RIGHT;
        int ParFeat = 1;
	if (Ctrl) {
		if (Ctrl->PadType != -1 && Nfft>FrameSize) PadType = Ctrl->PadType;
	}
        if (FrameStride == 0) FrameStride = FrameSize;

	int MFCC_Coeff_Dyn = 15;
	int UseRadix4 = (DataType!=FIX32) && (((__builtin_ctz(Nfft>>1)%2)==0) && ((Nfft>>1)>64));
	int OutMelspectrogram = LogType == 0;
	int UseDB = LogType == 2;

	int Log2Nfft = 31 - __builtin_clz(Nfft);
	int Log4Nfft = Log2Nfft>>1;
	int Log2Nfft_int = 31 - __builtin_clz(Nfft/2);
	int Log4Nfft_int = Log2Nfft_int>>1;
	int QIn_FFT = UseRadix4?12:13;
	int Q_Out_FFT = 15 - (Log2Nfft_int-1);

        ArgType_T ArgDType = DSP_ARG_DTYPE(DataType);

        int Is = DSP_ARG_DTYPE_SIZE(DataType);
        int Ds = (DataType == BFLOAT16) ? (-Is) : Is;

        char *PreEmpKernel = 0, *WinKernel = 0, *RFFTKernel = 0, *SpectKernel = 0, *MelSpectKernel=0, *LogKernel=0, *DCTKernel=0;
        if (PreempFactor)
        {
                PreEmpKernel = CNN_FindMatchingKernelAttr(KOP_PREEMP, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                          0, 0, 0, 0, 0, 0, 0);
                if (!PreEmpKernel)
                        GenTilingError("Cannot finding matching kernel for Preemp: %s", Name);
        }
        if (ApplyWindow || (Nfft > FrameSize))
        {
                int WinType = (PadType == PAD_RIGHT) ? 1 : 2;
                WinKernel = CNN_FindMatchingKernelAttr(KOP_WINDOWING, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, ApplyWindow, WinType, 0, 0, 0, 0,
                                                       0, 0, 0, 0, 0, 0, 0);
                if (!WinKernel)
                        GenTilingError("Cannot finding matching kernel for Window: %s (ApplyWindow: %d, WinType: %d)", Name, ApplyWindow, WinType);
        }
        if (Power)
        {
                SpectKernel = CNN_FindMatchingKernelAttr(KOP_SPECTROGRAM, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, Power, 0, 0, 0, 0, 0,
                                                         0, 0, 0, 0, 0, 0, 0);
                if (!SpectKernel)
                        GenTilingError("Cannot finding matching kernel for Spectrogram: %s", Name);
        } else {
                GenTilingError("Only Power = 1 and 2 are supported in MFCC\n");
        }
        RFFTKernel = CNN_FindMatchingKernelAttr(KOP_RFFT, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                0, 0, 0, 0, 0, 0, 0);
        if (!RFFTKernel)
                GenTilingError("Cannot finding matching kernel for RFFT: %s", Name);

        MelSpectKernel = CNN_FindMatchingKernelAttr(KOP_MELFILTER, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                    0, 0, 0, 0, 0, 0, 0);
        if (!MelSpectKernel)
                GenTilingError("Cannot finding matching kernel for MelFilterBank: %s", Name);
        if (LogType) {
                /* Logarithm is particularly sensible to datatype, better to cast (not big oh in performance wrt Mfcc/MelSpect) */
                int Usef32Internally = 1;
                LogKernel = CNN_FindMatchingKernelAttr(KOP_LOG, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, LogType, Usef32Internally, 0, 0, 0, 0,
                                                        0, 0, 0, 0, 0, 0, 0);
                if (!LogKernel)
                        GenTilingError("Cannot finding matching kernel for Log: %s", Name);
        }
        if (Ndct) {
                DCTKernel = CNN_FindMatchingKernelAttr(KOP_MATVECTMUL, 0, ParFeat, CALL_PARALLEL | CALL_FLOAT_KER, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                        0, 0, 0, 0, 0, 0, 0);
                if (!DCTKernel)
                        GenTilingError("Cannot finding matching kernel for DCT: %s", Name);
        }

	unsigned int LayerOp = \
                Abs(NFrames) * ( \
                        (PreEmpKernel?(2*FrameSize):0) + \
                        (WinKernel?Nfft:0) + \
                        Nfft*Log2Nfft*4 + Nfft + \
                        Nfft*NMelBanks + \
                        (LogKernel?NMelBanks:0) + \
                        (DCTKernel?(NMelBanks*Ndct):0) \
                );
	unsigned int LayerBandwidth = Abs(NFrames) * (FrameSize*Is + Is*(DCTKernel?Ndct:NMelBanks)) + Is*(FrameSize + (UseRadix4?(3*(Nfft)/4):(Nfft/2)) + Nfft + SizeMelCoeff + Ndct*Ndct) + 2*Nfft/2 + 6*NMelBanks;
	GenTilingDebug("Mfcc:\n");
	GenTilingDebug("PreEmpKernel:	%25s\n", PreEmpKernel?PreEmpKernel:"NULL");
	GenTilingDebug("WinKernel:	%25s\n", WinKernel?WinKernel:"NULL");
	GenTilingDebug("RFFTKernel:	%25s\n", RFFTKernel?RFFTKernel:"NULL");
	GenTilingDebug("SpectKernel:	%25s\n", SpectKernel?SpectKernel:"NULL");
	GenTilingDebug("MelSpectKernel:	%25s\n", MelSpectKernel?MelSpectKernel:"NULL");
	GenTilingDebug("LogKernel:	%25s\n", LogKernel?LogKernel:"NULL");
	GenTilingDebug("DCTKernel:	%25s\n", DCTKernel?DCTKernel:"NULL");
	GenTilingDebug("\tOutMelSpect: %d\n", OutMelspectrogram);
	GenTilingDebug("\tN Frames: %d\n", NFrames);
	GenTilingDebug("\tFrame Size: %d\n", FrameSize);
	GenTilingDebug("\tFrame Stride: %d\n", FrameStride);
	GenTilingDebug("\tIn Data Size: %d\n", Is);
	GenTilingDebug("\tTot Input Size: %d\n", FrameStride * (NFrames-1) + FrameSize);
	GenTilingDebug("\tNb Oper: %d\n", LayerOp);
	GenTilingDebug("\tBandwidth: %d\n", LayerBandwidth);
	// GenTilingDebug("MFCC_COEF_DYN = %d\nFFT_BITS = %d\nUSE_DB = %d\nDATA_TYPE = %dLOG OFFSET %f\n", MFCC_Coeff_Dyn, Log2Nfft, UseDB, DataType, MfccLogOffset);

	int InBuffSize = (PadType!=PAD_RIGHT)?Nfft:FrameSize;
	UserSymbols(4,
                US_Float("LogOffset", LogOffset),
                US_Float("LogClipVal", LogClipVal),
                US_Float("PreempFactor", PreempFactor),
                US_Int("Nfft", Nfft)
        );

	Kernel_T *Kernel = UserKernel(Name,
                NFrames<0?
                KernelIterSpace(2, IterFixedSpaceDynBound(D0, 10000, "NFrames"), IterTiledSpace(T0)):
                KernelIterSpace(2, IterFixedSpace(D0, NFrames), IterTiledSpace(T0)),
                TILE_HOR,
                CArgs(11,
                	TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "In"),
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Out"),
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Twiddles_fft_int"),
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Twiddles_rfft"),
			TCArg("short int *", "SwapTable_fft"),
			ApplyWindow?
                        TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "WinTable"):AT_NO_C_ARG,
			TCArg("short int *", "Mel_FilterBank"),
			TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Mel_Coeffs"),
			(Ndct)?
                        TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "DCT_Coeff"):AT_NO_C_ARG,
			(OutFFT)?
                        TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "FFT_Out"):AT_NO_C_ARG,
			(NFrames<0)?
                        TCArg("short int", "NFrames"):AT_NO_C_ARG
                ),
                Calls(7,
                	PreEmpKernel?
                	Call(PreEmpKernel,LOC_LOOP,
                                Bindings(5,
                                        K_Arg("In", 	KER_ARG_TILE),
                                        K_Arg("In_rfft", KER_ARG_TILE),
                                        Imm(0),
                                        BindKExpr("PreempFactor"),
                                        (PadType==PAD_RIGHT)?Imm(FrameSize):Imm(Nfft)
                                )
			):AT_NO_CALL,
                        WinKernel?
			Call(WinKernel,LOC_LOOP,
			        Bindings(7,
                                        K_Arg(PreEmpKernel?"In_rfft":"In", KER_ARG_TILE),
			                K_Arg("In_rfft", KER_ARG_TILE),
			                ApplyWindow?
                                        K_Arg("WinTable" , KER_ARG_TILE ) : AT_IGNORE_ARG_BINDING,

                                        (PadType == PAD_RIGHT) ? Imm(FrameSize) : Imm(Nfft),

                                        Imm(Nfft),
                                        (NFrames && (ParFeat == 0))?Imm(NFrames):AT_IGNORE_ARG_BINDING,
                                        (NFrames && (ParFeat == 0))?Imm(FrameStride):AT_IGNORE_ARG_BINDING

                                )
			):AT_NO_CALL,
			Call(RFFTKernel,LOC_LOOP,
			        Bindings(8,
                                        K_Arg("In_rfft", KER_ARG_TILE),
                                        K_Arg("FFT_Out", KER_ARG_TILE),
                                        K_Arg("Twiddles_fft_int", KER_ARG_TILE),
                                        K_Arg("Twiddles_rfft", KER_ARG_TILE),
                                        K_Arg("SwapTable_fft", KER_ARG_TILE),
                                        Imm(Nfft),
                                        (NFrames && (ParFeat == 0))?(WinKernel?Imm(Nfft):Imm(FrameStride)):AT_IGNORE_ARG_BINDING,
                                        (NFrames && (ParFeat == 0))?Imm(NFrames):AT_IGNORE_ARG_BINDING
                                )
			),
                        SpectKernel?
			Call(SpectKernel,LOC_LOOP,
			        Bindings(7,
                                        K_Arg("FFT_Out", KER_ARG_TILE),
                                        K_Arg("Buff2", KER_ARG_TILE),
                                        BindKExpr("(Nfft / 2) + 1"),
                                        (NFrames && (ParFeat == 0))?Imm(NFrames):AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING,
                                        AT_IGNORE_ARG_BINDING
                                )
                        ):AT_NO_CALL,
			Call(MelSpectKernel, LOC_LOOP,
			        Bindings(5,
                                        K_Arg("Buff2", KER_ARG_TILE),
                                        (OutMelspectrogram)?K_Arg("Out" , KER_ARG_TILE):K_Arg("In_rfft" , KER_ARG_TILE),
                                        K_Arg("Mel_Coeffs"    , KER_ARG_TILE),
                                        K_Arg("Mel_FilterBank", KER_ARG_TILE),
                                        Imm(NMelBanks)
                                )
			),
			(OutMelspectrogram==0)?
			Call(LogKernel, LOC_LOOP,
			        Bindings(6,
                                        K_Arg("In_rfft", KER_ARG_TILE),
                                        (Ndct==0)?K_Arg("Out", KER_ARG_TILE):K_Arg("Buff2", KER_ARG_TILE),
                                        Imm(NMelBanks),
                                        BindKExpr("LogOffset"),
                                        BindKExpr("LogClipVal"),
                                        AT_IGNORE_ARG_BINDING // Here you need to put extra args
                                )
                        ):AT_NO_CALL,
			((Ndct>0) && (OutMelspectrogram==0))?
			Call(DCTKernel, LOC_LOOP,
                                Bindings(5,
                                        K_Arg("Buff2",    KER_ARG_TILE),
                                        K_Arg("DCT_Coeff", KER_ARG_TILE),
                                        K_Arg("Out",       KER_ARG_TILE),
                                        Imm(NMelBanks),
                                        Imm(Ndct))
                                ):AT_NO_CALL
		),
		KerArgs(12,
			KerArg("In",		  KerArgSpace(1,D0), OBJ_IN_DB,		  1, InBuffSize,                Is,   InBuffSize-FrameStride, 0, 0, "In"),
			KerArg("Out",		  KerArgSpace(1,D0), OBJ_OUT_DB,	  1, Ndct?Ndct:NMelBanks,       Is, 			   0, 0, 0, "Out"),
			KerArg("In_rfft",	  KerArgSpace(1,T0), O_BUFF|O_NTILED,	  1, Nfft, 		        Is,    		   	   0, 0, 0, ""),
			OutFFT?
			KerArg("FFT_Out",         KerArgSpace(1,D0), OBJ_OUT_DB, 	  1, 2*(Nfft/2+1),	        Is,			   0, 0, 0, "FFT_Out"):
			KerArg("FFT_Out",         KerArgSpace(1,T0), O_BUFF|O_NTILED,     1, 2*(Nfft/2+1),	        Is,			   0, 0, 0, ""),
			KerArg("Buff2",           KerArgSpace(1,T0), O_BUFF|O_NTILED,     1, 2*(Nfft/2+1),	        Is,			   0, 0, 0, ""),
			ApplyWindow?
			KerArg("WinTable",        KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, FrameSize,		        Is,			   0, 0, 0, "WinTable"):AT_NO_KER_ARG,
			UseRadix4?
			KerArg("Twiddles_fft_int",KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, 3*(Nfft)/4,	        Is,			   0, 0, 0, "Twiddles_fft_int"):
			KerArg("Twiddles_fft_int",KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, Nfft/2,     	        Is, 			   0, 0, 0, "Twiddles_fft_int"),
			KerArg("SwapTable_fft",   KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, Nfft/2,     sizeof(short int),           	           0, 0, 0, "SwapTable_fft"),
			KerArg("Twiddles_rfft",	  KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, Nfft,		        Is,			   0, 0, 0, "Twiddles_rfft"),
			KerArg("Mel_FilterBank",  KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, NMelBanks,		6, /* size of filterbank type */   0, 0, 0, "Mel_FilterBank"),
			KerArg("Mel_Coeffs",      KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, SizeMelCoeff,	        Is,		   	   0, 0, 0, "Mel_Coeffs"),
			Ndct?
		  	KerArg("DCT_Coeff",  	  KerArgSpace(1,T0), O_IN|O_BUFF|O_CONST, 1, Ndct*NMelBanks,            Is, 		           0, 0, 0, "DCT_Coeff"):0
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDimExplicit(Name, "In", ArgDType,   2, FrameStride*(Abs(NFrames)-1)+FrameSize, Is);
                AddKernelArgDimExplicit(Name, "Out", ArgDType,  3, Abs(NFrames), Ndct?Ndct:NMelBanks, Is);
                if (ApplyWindow)
                AddKernelArgDimExplicit(Name, "WinTable", ArgDType,   2, FrameSize, Is);
                AddKernelArgDimExplicit(Name, "Twiddles_fft_int", ArgDType,  2, UseRadix4?(3*(Nfft)/4):(Nfft/2), Is);
                AddKernelArgDimExplicit(Name, "Twiddles_rfft", ArgDType,  2, Nfft/2, Is);
                AddKernelArgDimExplicit(Name, "Mel_Coeffs", ArgDType,  2, SizeMelCoeff, Is);
                if (Ndct)
                AddKernelArgDimExplicit(Name, "DCT_Coeff", ArgDType,  2, Ndct*Ndct, Is);
		AddKernelArgDim(Name, "SwapTable_fft",  2, Nfft/2, 2);
		AddKernelArgDim(Name, "Mel_FilterBank",  3, NMelBanks, 3, 2);
	}
	return (Kernel!=0);
}

static int DSP_MatMul_Generator_Internal(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int ColM1,
	int LineM1,
	int ColM2,
	int LineM2,

	int TransposedIn2,
	int DataType,
        int ComplexMatMul
)

{
        int ParFeat = 1;
	int Log = 1;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int F = 0;
	unsigned long long int LayerOp = 0;
	unsigned long long int LayerBandwidth = 0;
        int LineO = LineM1, ColO = ColM2;
	int Nbuff, ItemSize;

	if (ColM1 != LineM2) GenTilingError("DSP_MatMul_Generator: %s, Incorrect input matrices dimensions for a matrix multiplication: [%d x %d]*[%d x %d]", Name, LineM1, ColM1, LineM2, ColM2);

        int Attr = CALL_PARALLEL | (DSP_FLOAT_TYPE(DataType)?CALL_FLOAT_KER:0);
        int Is = DSP_ARG_DTYPE_SIZE(DataType);
        int Ds = (DataType == BFLOAT16) ? (-Is) : Is;
        ArgType_T ArgDType = DSP_ARG_DTYPE(DataType);
        char *MatMulKerName = 0;

        KernelOper_T MatMulOperType = ComplexMatMul ? 
                (TransposedIn2 ? KOP_CPLX_MATMUL_T_DSP : KOP_CPLX_MATMUL_DSP) :
                (TransposedIn2 ? KOP_MATMUL_T_DSP      : KOP_MATMUL_DSP);

        MatMulKerName = CNN_FindMatchingKernelAttr(
                MatMulOperType, 0, ParFeat, Attr, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0
        );
        if (MatMulKerName == 0) {
                GenTilingError("Cannot find a matching kernel for %s: Ds=%d%s", Name, Ds, DSP_FLOAT_TYPE(DataType)?", CALL_FLOAT_KER":"");
        }

	int ColFirst = ((LineM1*ColM1)<(LineM2*ColM2));
	Nbuff = 4;
	LayerOp += ColM1*ColM2*LineM1;
	LayerBandwidth += LineM1*(ColM1*ColM2*(2+2));
	LayerBandwidth += LineM1*ColM2*2;
	LayerBandwidth += LineM1*2;
	
	if (Log) {
		GenTilingDebug("CNN_MatMulAct_fp16: %s\n", Name);
		GenTilingDebug("In1  => W: %4d, H: %4d\n", ColM1, LineM1);
		GenTilingDebug("In2  => W: %4d, H: %4d\n", ColM2, LineM2);
		GenTilingDebug("Out  => W: %4d, H: %4d => %s\n", ColO, LineO, ColFirst?"Column first":"Line First");
		GenTilingDebug("Total Op: %lld\n", LayerOp);
		if (MatMulKerName) GenTilingDebug("%20s: %s\n", "MatMulKerName", MatMulKerName);
	}

	int ObjCons = (!TransposedIn2)?OBJ_CONSTRAINTS_TILE_VER:0;
	if (TransposedIn2) {
		LineM2 = ColM2; ColM2 = ColM1;
	}
        int ItemS = ComplexMatMul ? (2*Is) : Is;
	Kernel_T *Kernel = UserKernel(Name,
		KernelIterSpace(2, IterTiledSpace(T1), IterTiledSpace(T0)),
                TILE_HOR,
                CArgs(4,
                      TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "In1"),
                      TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "In2"),
                      TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Out"),
                      (DataType==FIX16)?TCArg("short int", "Norm"):AT_NO_C_ARG
                ),
		Calls(1,
			Call(MatMulKerName, LOC_LOOP,
				Bindings(11,
					K_Arg("In1",  KER_ARG_TILE),
					K_Arg("In2",  KER_ARG_TILE),
					K_Arg("Out",  KER_ARG_TILE),
					(!TransposedIn2)?K_Arg("KerBuff", KER_ARG_TILE):AT_IGNORE_ARG_BINDING,
					K_Arg("In1",  KER_ARG_TILE_W),
					K_Arg("In1",  KER_ARG_TILE_H),
					TransposedIn2?K_Arg("In2",  KER_ARG_TILE_H):K_Arg("In2",  KER_ARG_TILE_W),
					K_Arg("Out", KER_ARG_TILE_W),
					K_Arg(ColFirst?"In1":"In2",  KER_ARG_TILE_BASE),
					Imm(ColFirst),
					DataType==FIX16?C_Arg("Norm"):AT_IGNORE_ARG_BINDING
				)
			)
		),
		ColFirst?
		KerArgs(4,
	    		(!TransposedIn2)?
	    		KerArg("KerBuff",KerArgSpace(1,T1), F|O_BUFF|O_NTILED, Nbuff*ColM1,      1, ItemS, 0, 0,                                                0, 0):AT_NO_KER_ARG,
			KerArg("In1",    KerArgSpace(1,T0), F|O_IN|O_DB|O_CONST,     ColM1, LineM1, ItemS, 0, OBJ_CONSTRAINTS_PAD_REM,                          8, "In1"),
			KerArg("In2",    KerArgSpace(1,T1), F|O_IN|O_DB,             ColM2, LineM2, ItemS, 0, ObjCons|OBJ_CONSTRAINTS_PAD_REM,		     4, "In2"),
			KerArg("Out",    KerArgSpace(1,T1), F|O_OUT|O_DB,             ColO,  LineO, ItemS, 0, OBJ_CONSTRAINTS_TILE_VER|OBJ_CONSTRAINTS_PAD_REM, 0, "Out")
		):
		KerArgs(4,
	 		(!TransposedIn2)?
	 		KerArg("KerBuff",KerArgSpace(1,T0), F|O_BUFF|O_NTILED, Nbuff*ColM1,      1, ItemS, 0, 0,                                                0, 0):AT_NO_KER_ARG,
			KerArg("In1",    KerArgSpace(1,T1), F|O_IN|O_DB|O_CONST,     ColM1, LineM1, ItemS, 0, OBJ_CONSTRAINTS_PAD_REM,                          8, "In1"),
			KerArg("In2",    KerArgSpace(1,T0), F|O_IN|O_DB,             ColM2, LineM2, ItemS, 0, ObjCons|OBJ_CONSTRAINTS_PAD_REM, 	             4, "In2"),
			KerArg("Out",    KerArgSpace(1,T1), F|O_OUT|O_DB,             ColO,  LineO, ItemS, 0, OBJ_CONSTRAINTS_PAD_REM,                          0, "Out")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

		AddKernelArgDimExplicit(Name, "In1", ArgDType, 3, LineM1, ColM1, ItemS);
		AddKernelArgDimExplicit(Name, "In2", ArgDType, 3, LineM2, ColM2, ItemS);
		AddKernelArgDimExplicit(Name, "Out", ArgDType, 3, LineO, ColO, ItemS);
	}
	return (Kernel!=0);
}

int DSP_MatMul_Generator(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int ColM1,
	int LineM1,
	int ColM2,
	int LineM2,

	int TransposedIn2,
	int DataType
) {
        return DSP_MatMul_Generator_Internal(Name, Ctrl, ColM1, LineM1, ColM2, LineM2, TransposedIn2, DataType, 0);
}

int DSP_CplxMatMul_Generator(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int ColM1,
	int LineM1,
	int ColM2,
	int LineM2,

	int TransposedIn2,
	int DataType
) {
        return DSP_MatMul_Generator_Internal(Name, Ctrl, ColM1, LineM1, ColM2, LineM2, TransposedIn2, DataType, 1);
}
int DSP_MatAdd_Generator(
	char *Name,

	CNN_GenControl_T *Ctrl,

	int W,
	int H,
	int DataType
)
{
        int ParFeat = 1;
	int Log = 1;
	Tile_Orientation_T TileOrientation = TILE_HOR;
	int F = 0;
	unsigned long long int LayerOp = (int64_t) W*H;
	unsigned long long int LayerBandwidth = (int64_t) W*H*3;

        int Attr = CALL_PARALLEL | (DSP_FLOAT_TYPE(DataType)?CALL_FLOAT_KER:0);
        int Is = DSP_ARG_DTYPE_SIZE(DataType);
        int Ds = (DataType == BFLOAT16) ? (-Is) : Is;
        ArgType_T ArgDType = DSP_ARG_DTYPE(DataType);
        char *MatAddKerName = 0;
        MatAddKerName = CNN_FindMatchingKernelAttr(KOP_MATADD_DSP, 0, ParFeat, Attr, Ds, 0, 0, 0, Ds, 0, 0, 0, 0, 0, 0,
                                                   0, 0, 0, 0, 0, 0, 0);
        if (MatAddKerName == 0) {
                GenTilingError("Cannot find a matching kernel for %s: Ds=%d%s", Name, Ds, DSP_FLOAT_TYPE(DataType)?", CALL_FLOAT_KER":"");
        }


	Kernel_T *Kernel = UserKernel(
		Name,
		// 2D kernel
		KernelIterSpace(1, IterTiledSpace(T0)),
		// Tile horizontally
		TILE_HOR,
		// C template for this user kernel
		CArgs(4,
                      TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "In1"),
                      TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "In2"),
                      TCArg(CNN_ArgDataTypeExplicit(Is, 1, 1, ArgDType), "Out"),
                      (DataType==FIX16 || DataType==FIX32)?TCArg("short int", "Norm"):AT_NO_C_ARG
		),
		// Basic kernel we want to call on tiles, in this case MatSumPar
		Calls(1,
			Call(MatAddKerName, LOC_LOOP,
				Bindings(6,
					K_Arg("In1", KER_ARG_TILE),   // A tile from In1
					K_Arg("In2", KER_ARG_TILE),   // A tile from In2
					K_Arg("Out", KER_ARG_TILE),   // A tile from Out

					K_Arg("In1", KER_ARG_TILE_W), // Tile width
					K_Arg("In1", KER_ARG_TILE_H), // Tile height

					(DataType==FIX16 || DataType==FIX32)?
					C_Arg("Norm"):AT_IGNORE_ARG_BINDING
				)
			)
		),
		// All 3 user kernel arguments are of dimension WxH with
		// basic type = plain int
		KerArgs(3,
			// First kernel argument, bound to In1. In1 in L2, double buffered access
			KerArg("In1", KerArgSpace(1,T0), O_IN|O_DB, W, H,  Is, 0, 0, 0, "In1"),
			// Second kernel argument, bound to In2. In2 in L2, double buffered access
			KerArg("In2", KerArgSpace(1,T0), O_IN|O_DB, W, H,  Is, 0, 0, 0, "In2"),
			// Third kernel argument, bound to Out. Out in L2, double buffered access
			KerArg("Out", KerArgSpace(1,T0), O_OUT|O_DB, W, H, Is, 0, 0, 0, "Out")
		)
	);
	if (Kernel) {
		AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
		AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);

                AddKernelArgDimExplicit(Name, "In1", ArgDType, 3, H, W, Is);
                AddKernelArgDimExplicit(Name, "In2", ArgDType, 3, H, W, Is);
                AddKernelArgDimExplicit(Name, "Out", ArgDType, 3, H, W, Is);
	}
	return (Kernel!=0);
}
