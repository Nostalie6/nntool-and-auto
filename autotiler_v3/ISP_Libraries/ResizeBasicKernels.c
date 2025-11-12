/*
 * Copyright (C) 2017, 2022 GreenWaves Technologies
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD license.  See the LICENSE file for details.
 *
 */

#include <stdio.h>
#include <math.h>
#include "ResizeBasicKernels.h"

#define __NCORE__ gap_ncore()

static inline unsigned int __attribute__((always_inline)) ChunkSize(unsigned int X)

{
	unsigned int NCore;
	unsigned int Log2Core;
	unsigned int Chunk;

	NCore = __NCORE__;
	Log2Core = gap_fl1(NCore);
	Chunk = (X>>Log2Core) + ((X&(NCore-1))!=0);
	return Chunk;
}

#define RESIZE_NEAREST_NEIGHBOUR(__TYPE, __N_CHANNELS)                                \
        __TYPE * __restrict__ In    = (__TYPE * __restrict__)  Arg->In;               \
        unsigned int Win            = Arg->Win;                                       \
        unsigned int Hin            = Arg->Hin;                                       \
        __TYPE * __restrict__ Out   = (__TYPE * __restrict__) Arg->Out;               \
        unsigned int Wout           = Arg->Wout;                                      \
        unsigned int HTileOut       = Arg->HTileOut;                                  \
        unsigned int HTileInIndex   = Arg->HTileInIndex;                              \
        unsigned int HTileOutIndex  = Arg->HTileOutIndex;                             \
        unsigned int Channels       = __N_CHANNELS;                                   \
                                                                                      \
        unsigned int CoreId = gap_coreid();                                           \
        unsigned int ChunkCell = ChunkSize(Wout);                                     \
        unsigned int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);    \
                                                                                      \
        unsigned int WStep = Arg->WStep;                                              \
        unsigned int HStep = Arg->HStep;                                              \
                                                                                      \
        unsigned int x, y, c;                                                         \
        unsigned int hCoeff = HStep*HTileOutIndex;                                    \
        for (y = 0 ; y < HTileOut ; y++) {                                            \
                unsigned int h_rounded = gap_roundnormu(hCoeff, 16) - HTileInIndex;   \
                unsigned int wCoeff = First*WStep;                                    \
                for (x = First ; x < Last ; x++) {                                    \
                        unsigned int w_rounded = gap_roundnormu(wCoeff, 16);          \
                        for (c = 0 ; c < Channels ; c++) {                            \
                                Out[(y*Wout + x) * Channels + c] =                    \
                                      In[(h_rounded*Win + w_rounded) * Channels + c]; \
                        }                                                             \
                        wCoeff += WStep;                                              \
                }                                                                     \
                hCoeff += HStep;                                                      \
        }                                                                             \
        gap_waitbarrier(0);

#define RESIZE_NEAREST_NEIGHBOUR_1D(__TYPE, __N_CHANNELS)                             \
        __TYPE * __restrict__ In    = (__TYPE * __restrict__) Arg->In;                \
        unsigned int Hin            = Arg->Hin;                                       \
        __TYPE * __restrict__ Out   = (__TYPE * __restrict__) Arg->Out;               \
        unsigned int HTileOut       = Arg->HTileOut;                                  \
        unsigned int HTileInIndex   = Arg->HTileInIndex;                              \
        unsigned int HTileOutIndex  = Arg->HTileOutIndex;                             \
        unsigned int Channels          = __N_CHANNELS;                                \
                                                                                      \
        unsigned int CoreId = gap_coreid();                                           \
        unsigned int ChunkCell = ChunkSize(HTileOut);                                 \
        unsigned int First = CoreId*ChunkCell, Last  = Min(HTileOut, First+ChunkCell);\
                                                                                      \
        unsigned int HStep = Arg->HStep;                                              \
                                                                                      \
        unsigned int y, c;                                                            \
        unsigned int hCoeff = HStep*(HTileOutIndex + First);                          \
        for (y = First ; y < Last ; y++) {                                            \
                unsigned int h_rounded = gap_roundnormu(hCoeff, 16) - HTileInIndex;   \
                for (c = 0 ; c < Channels ; c++) {                                    \
                        Out[y*Channels + c] = In[h_rounded*Channels + c];             \
                }                                                                     \
                hCoeff += HStep;                                                      \
        }                                                                             \
        gap_waitbarrier(0);

#define RESIZE_BILINEAR(__TYPE, _SUM_TYPE, __N_CHANNELS)                                                     \
        __TYPE * __restrict__ In  = (__TYPE * __restrict__) Arg->In;                                         \
        unsigned int Win               = Arg->Win;                                                           \
        unsigned int Hin               = Arg->Hin;                                                           \
        __TYPE * __restrict__ Out = (__TYPE * __restrict__) Arg->Out;                                        \
        unsigned int Wout              = Arg->Wout;                                                          \
        unsigned int HTileIn           = Arg->HTileIn;                                                       \
        unsigned int HTileOut          = Arg->HTileOut;                                                      \
        unsigned int HTileInIndex      = Arg->HTileInIndex;                                                  \
        unsigned int HTileOutIndex     = Arg->HTileOutIndex;                                                 \
        unsigned int Channels          = __N_CHANNELS;                                                       \
                                                                                                             \
        unsigned int CoreId = gap_coreid();                                                                  \
        unsigned int ChunkCell = ChunkSize(Wout);                                                            \
        unsigned int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);                           \
                                                                                                             \
        unsigned int WStep = Arg->WStep;                                                                     \
        unsigned int HStep = Arg->HStep;                                                                     \
                                                                                                             \
        unsigned int x, y, c;                                                                                \
        unsigned int hCoeff = HStep*HTileOutIndex;                                                           \
        for (y = 0 ; y < HTileOut && First < Last ; y++) {                                                   \
                unsigned int offsetYfloor = (hCoeff >> 16) - HTileInIndex;                                   \
                unsigned int offsetYceil  =                                                                  \
                        gap_min(((hCoeff & 0xffff)?(offsetYfloor+1):offsetYfloor), HTileIn-1);               \
                unsigned int hc2 = (hCoeff >> 9) & 127;                                                      \
                unsigned int hc1 = 128 - hc2;                                                                \
                unsigned int wCoeff = First*WStep;                                                           \
                                                                                                             \
                for (x = First ; x < Last ; x++) {                                                           \
                        unsigned int offsetXfloor = (wCoeff >> 16);                                          \
                        unsigned int offsetXceil  =                                                          \
                                gap_min(((wCoeff & 0xffff)?(offsetXfloor+1):offsetXfloor), Win-1);           \
                        unsigned int wc2 = (wCoeff >> 9) & 127;                                              \
                        unsigned int wc1 = 128 - wc2;                                                        \
                        for (c = 0 ; c < Channels ; c++) {                                                   \
                                _SUM_TYPE P1 = In[(offsetYfloor * Win + offsetXfloor) * Channels + c];       \
                                _SUM_TYPE P2 = In[(offsetYceil  * Win + offsetXfloor) * Channels + c];       \
                                _SUM_TYPE P3 = In[(offsetYfloor * Win + offsetXceil)  * Channels + c];       \
                                _SUM_TYPE P4 = In[(offsetYceil  * Win + offsetXceil)  * Channels + c];       \
                                                                                                             \
                                Out[(y*Wout + x) * Channels + c] =                                           \
                                        ((P1*hc1 + P2*hc2)*wc1 + (P3*hc1 + P4*hc2)*wc2) >> 14;               \
                        }                                                                                    \
                        wCoeff += WStep;                                                                     \
                }                                                                                            \
                hCoeff += HStep;                                                                             \
        }                                                                                                    \
        gap_waitbarrier(0);

#define RESIZE_LINEAR(__TYPE, _SUM_TYPE, __N_CHANNELS)                                                       \
        __TYPE * __restrict__ In  = (__TYPE * __restrict__) Arg->In;                                         \
        unsigned int Hin               = Arg->Hin;                                                           \
        __TYPE * __restrict__ Out = (__TYPE * __restrict__) Arg->Out;                                        \
        unsigned int HTileIn           = Arg->HTileIn;                                                       \
        unsigned int HTileOut          = Arg->HTileOut;                                                      \
        unsigned int HTileInIndex      = Arg->HTileInIndex;                                                  \
        unsigned int HTileOutIndex     = Arg->HTileOutIndex;                                                 \
        unsigned int Channels          = __N_CHANNELS;                                                       \
                                                                                                             \
        unsigned int CoreId = gap_coreid();                                                                  \
        unsigned int ChunkCell = ChunkSize(HTileOut);                                                        \
        unsigned int First = CoreId*ChunkCell, Last  = Min(HTileOut, First+ChunkCell);                       \
                                                                                                             \
        unsigned int HStep = Arg->HStep;                                                                     \
                                                                                                             \
        unsigned int y, c;                                                                                   \
        unsigned int hCoeff = HStep*(HTileOutIndex + First);                                                 \
        for (y = First ; y < Last ; y++) {                                                                   \
                unsigned int offsetYfloor = (hCoeff >> 16) - HTileInIndex;                                   \
                unsigned int offsetYceil  =                                                                  \
                        gap_min(((hCoeff & 0xffff)?(offsetYfloor+1):offsetYfloor), HTileIn-1);               \
                unsigned int hc2 = (hCoeff >> 9) & 127;                                                      \
                unsigned int hc1 = 128 - hc2;                                                                \
                                                                                                             \
                for (c = 0 ; c < Channels ; c++) {                                                           \
                        _SUM_TYPE P1 = In[offsetYfloor*Channels + c];                                        \
                        _SUM_TYPE P2 = In[offsetYceil*Channels + c];                                         \
                                                                                                             \
                        Out[y*Channels + c] = (P1*hc1 + P2*hc2) >> 7;                                        \
                }                                                                                            \
                                                                                                             \
                hCoeff += HStep;                                                                             \
        }                                                                                                    \
        gap_waitbarrier(0);

#define RESIZE_BILINEAR_HALF_PIXEL(__TYPE, _SUM_TYPE, __N_CHANNELS)                                          \
        __TYPE * __restrict__ In  = (__TYPE * __restrict__) Arg->In;                                         \
        int Win               = Arg->Win;                                                                    \
        int Hin               = Arg->Hin;                                                                    \
        __TYPE * __restrict__ Out = (__TYPE * __restrict__) Arg->Out;                                        \
        int Wout              = Arg->Wout;                                                                   \
        int HTileIn           = Arg->HTileIn;                                                                \
        int HTileOut          = Arg->HTileOut;                                                               \
        int HTileInIndex      = Arg->HTileInIndex;                                                           \
        int HTileOutIndex     = Arg->HTileOutIndex;                                                          \
        int Channels          = __N_CHANNELS;                                                                \
                                                                                                             \
        int CoreId = gap_coreid();                                                                           \
        int ChunkCell = ChunkSize(Wout);                                                                     \
        int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);                                    \
                                                                                                             \
        int ZERO_FIVE = 1 << 15;                                                                             \
        int WInvScale = Arg->WStep;                                                                          \
        int WInvScaleHalf = WInvScale >> 1;                                                                  \
        int WOff = WInvScaleHalf - ZERO_FIVE;                                                                \
        int HInvScale = Arg->HStep;                                                                          \
        int HInvScaleHalf = HInvScale >> 1;                                                                  \
        int HOff = HInvScaleHalf - ZERO_FIVE;                                                                \
                                                                                                             \
        int x, y, c;                                                                                         \
        for (y = 0 ; y < HTileOut && First < Last ; y++) {                                                   \
                unsigned int hCoeff = Max(0, (HTileOutIndex+y)*HInvScale + HOff);                            \
                unsigned int offsetYfloor = (hCoeff >> 16) - HTileInIndex;                                   \
                unsigned int offsetYceil  =                                                                  \
                        gap_min(((hCoeff & 0xffff)?(offsetYfloor+1):offsetYfloor), HTileIn-1);               \
                unsigned int hc2 = (hCoeff >> 9) & 127;                                                      \
                unsigned int hc1 = 128 - hc2;                                                                \
                                                                                                             \
                for (x = First ; x < Last ; x++) {                                                           \
                        unsigned int wCoeff = Max(0, (x)*WInvScale + WOff);                                  \
                        unsigned int offsetXfloor = (wCoeff >> 16);                                          \
                        unsigned int offsetXceil  =                                                          \
                                gap_min(((wCoeff & 0xffff)?(offsetXfloor+1):offsetXfloor), Win-1);           \
                        unsigned int wc2 = (wCoeff >> 9) & 127;                                              \
                        unsigned int wc1 = 128 - wc2;                                                        \
                        for (c = 0 ; c < Channels ; c++) {                                                   \
                                _SUM_TYPE P1 = In[(offsetYfloor * Win + offsetXfloor) * Channels + c];       \
                                _SUM_TYPE P2 = In[(offsetYceil  * Win + offsetXfloor) * Channels + c];       \
                                _SUM_TYPE P3 = In[(offsetYfloor * Win + offsetXceil)  * Channels + c];       \
                                _SUM_TYPE P4 = In[(offsetYceil  * Win + offsetXceil)  * Channels + c];       \
                                                                                                             \
                                Out[(y*Wout + x) * Channels + c] =                                           \
                                        ((P1*hc1 + P2*hc2)*wc1 + (P3*hc1 + P4*hc2)*wc2) >> 14;               \
                        }                                                                                    \
                }                                                                                            \
        }                                                                                                    \
        gap_waitbarrier(0);

#define RESIZE_LINEAR_HALF_PIXEL(__TYPE, _SUM_TYPE, __N_CHANNELS)                                            \
        __TYPE * __restrict__ In  = (__TYPE * __restrict__) Arg->In;                                         \
        int Hin               = Arg->Hin;                                                                    \
        __TYPE * __restrict__ Out = (__TYPE * __restrict__) Arg->Out;                                        \
        int HTileIn           = Arg->HTileIn;                                                                \
        int HTileOut          = Arg->HTileOut;                                                               \
        int HTileInIndex      = Arg->HTileInIndex;                                                           \
        int HTileOutIndex     = Arg->HTileOutIndex;                                                          \
        int Channels          = __N_CHANNELS;                                                                \
                                                                                                             \
        int CoreId = gap_coreid();                                                                           \
        int ChunkCell = ChunkSize(HTileOut);                                                                 \
        int First = CoreId*ChunkCell, Last  = Min(HTileOut, First+ChunkCell);                                \
                                                                                                             \
        int ZERO_FIVE = 1 << 15;                                                                             \
        int HInvScale = Arg->HStep;                                                                          \
        int HInvScaleHalf = HInvScale >> 1;                                                                  \
        int HOff = HInvScaleHalf - ZERO_FIVE;                                                                \
                                                                                                             \
        int y, c;                                                                                            \
        for (y = First ; y < Last ; y++) {                                                                   \
                unsigned int hCoeff = Max(0, (HTileOutIndex+y)*HInvScale + HOff);                            \
                unsigned int offsetYfloor = (hCoeff >> 16) - HTileInIndex;                                   \
                unsigned int offsetYceil  =                                                                  \
                        gap_min(((hCoeff & 0xffff)?(offsetYfloor+1):offsetYfloor), HTileIn-1);               \
                unsigned int hc2 = (hCoeff >> 9) & 127;                                                      \
                unsigned int hc1 = 128 - hc2;                                                                \
                                                                                                             \
                for (c = 0 ; c < Channels ; c++) {                                                           \
                        _SUM_TYPE P1 = In[offsetYfloor*Channels + c];                                        \
                        _SUM_TYPE P2 = In[offsetYceil*Channels + c];                                         \
                                                                                                             \
                        Out[y*Channels + c] = (P1*hc1 + P2*hc2) >> 7;                                        \
                }                                                                                            \
        }                                                                                                    \
        gap_waitbarrier(0);

void KerResizeBilinear(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(unsigned char, unsigned int, 1)
}

void KerResizeLinear(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(unsigned char, unsigned int, 1)
}

void KerResizeBilinearHalfPixel(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(unsigned char, unsigned int, 1)
}

void KerResizeLinearHalfPixel(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(unsigned char, unsigned int, 1)
}

void KerResizeNearestNeighbor(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(unsigned char, 1)
}

void KerResizeNearestNeighbor1D(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(unsigned char, 1)
}

void KerResizeBilinearSigned(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(signed char, signed int, 1)
}

void KerResizeLinearSigned(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(signed char, signed int, 1)
}

void KerResizeBilinearHalfPixelSigned(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(signed char, signed int, 1)
}

void KerResizeLinearHalfPixelSigned(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(signed char, signed int, 1)
}

void KerResizeNearestNeighborSigned(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(signed char, 1)
}

void KerResizeNearestNeighbor1DSigned(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(signed char, 1)
}

void KerResizeBilinearSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(signed short, signed int, 1)
}

void KerResizeLinearSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(signed short, signed int, 1)
}

void KerResizeBilinearHalfPixelSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(signed short, signed int, 1)
}

void KerResizeLinearHalfPixelSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(signed short, signed int, 1)
}

void KerResizeNearestNeighborSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(signed short, 1)
}

void KerResizeNearestNeighbor1DSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(signed short, 1)
}

void KerResizeBilinearUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(unsigned short, unsigned int, 1)
}

void KerResizeLinearUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(unsigned short, unsigned int, 1)
}

void KerResizeBilinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(unsigned short, unsigned int, 1)
}

void KerResizeLinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(unsigned short, unsigned int, 1)
}

void KerResizeNearestNeighborUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(unsigned short, 1)
}

void KerResizeNearestNeighbor1DUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(unsigned short, 1)
}

/* HWC */
void KerResizeHWCBilinear(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(unsigned char, unsigned int, Arg->Channels)
}

void KerResizeHWCLinear(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(unsigned char, unsigned int, Arg->Channels)
}

void KerResizeHWCBilinearHalfPixel(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(unsigned char, unsigned int, Arg->Channels)
}

void KerResizeHWCLinearHalfPixel(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(unsigned char, unsigned int, Arg->Channels)
}

void KerResizeHWCNearestNeighbor(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(unsigned char, Arg->Channels)
}

void KerResizeHWCNearestNeighbor1D(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(unsigned char, Arg->Channels)
}

void KerResizeHWCBilinearSigned(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(signed char, signed int, Arg->Channels)
}

void KerResizeHWCLinearSigned(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(signed char, signed int, Arg->Channels)
}

void KerResizeHWCBilinearHalfPixelSigned(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(signed char, signed int, Arg->Channels)
}

void KerResizeHWCLinearHalfPixelSigned(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(signed char, signed int, Arg->Channels)
}

void KerResizeHWCNearestNeighborSigned(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(signed char, Arg->Channels)
}

void KerResizeHWCNearestNeighbor1DSigned(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(signed char, Arg->Channels)
}

void KerResizeHWCBilinearSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(signed short, signed int, Arg->Channels)
}

void KerResizeHWCLinearSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(signed short, signed int, Arg->Channels)
}

void KerResizeHWCBilinearHalfPixelSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(signed short, signed int, Arg->Channels)
}

void KerResizeHWCLinearHalfPixelSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(signed short, signed int, Arg->Channels)
}

void KerResizeHWCNearestNeighborSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(signed short, Arg->Channels)
}

void KerResizeHWCNearestNeighbor1DSigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(signed short, Arg->Channels)
}

void KerResizeHWCBilinearUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR(unsigned short, unsigned int, Arg->Channels)
}

void KerResizeHWCLinearUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR(unsigned short, unsigned int, Arg->Channels)
}

void KerResizeHWCBilinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_HALF_PIXEL(unsigned short, unsigned int, Arg->Channels)
}

void KerResizeHWCLinearHalfPixelUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_HALF_PIXEL(unsigned short, unsigned int, Arg->Channels)
}

void KerResizeHWCNearestNeighborUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(unsigned short, Arg->Channels)
}

void KerResizeHWCNearestNeighbor1DUnsigned_Q16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(unsigned short, Arg->Channels)
}

/* Float16 */
#define RESIZE_BILINEAR_F16(__N_CHANNELS, __f_type)                                             \
        __f_type * __restrict__ In       = (__f_type * __restrict__) Arg->In;                   \
        unsigned int Win            = Arg->Win;                                                 \
        unsigned int Hin            = Arg->Hin;                                                 \
        __f_type * __restrict__ Out      = (__f_type * __restrict__) Arg->Out;                  \
        unsigned int Wout           = Arg->Wout;                                                \
        unsigned int HTileIn        = Arg->HTileIn;                                             \
        unsigned int HTileOut       = Arg->HTileOut;                                            \
        unsigned int HTileInIndex   = Arg->HTileInIndex;                                        \
        unsigned int HTileOutIndex  = Arg->HTileOutIndex;                                       \
        unsigned int Channels       = __N_CHANNELS;                                             \
                                                                                                \
        unsigned int CoreId = gap_coreid();                                                     \
        unsigned int ChunkCell = ChunkSize(Wout);                                               \
        unsigned int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);              \
                                                                                                \
        unsigned int WStep = Arg->WStep;                                                        \
        unsigned int HStep = Arg->HStep;                                                        \
                                                                                                \
        unsigned int x, y, c;                                                                   \
        unsigned int hCoeff = HStep*HTileOutIndex;                                              \
        for (y = 0 ; y < HTileOut && First < Last ; y++) {                                      \
                unsigned int offsetYfloor = (hCoeff >> 16) - HTileInIndex;                      \
                unsigned int hCoeffFrac = hCoeff & 0xffff;                                      \
                unsigned int offsetYceil = gap_min(offsetYfloor+1, HTileIn - 1);                \
                unsigned int wCoeff = First*WStep;                                              \
                __f_type hFacFloor = hCoeffFrac * (__f_type) (1.0f / (1 << 16));                \
                __f_type hFacCeil = (__f_type)1.0f - hFacFloor;                                 \
                for (x = First ; x < Last ; x++) {                                              \
                        unsigned int offsetXfloor = wCoeff >> 16;                               \
                        unsigned int wCoeffFrac = wCoeff & 0xffff;                              \
                        unsigned int offsetXceil = gap_min(offsetXfloor+1, Win - 1);            \
                        __f_type wFacFloor = wCoeffFrac * (__f_type) (1.0f / (1 << 16));        \
                        __f_type wFacCeil  = (__f_type)1.0f - wFacFloor;                        \
                                                                                                \
                        for (c = 0 ; c < Channels ; c++) {                                      \
                                __f_type P1 = In[(offsetYfloor * Win  + offsetXfloor) * Channels + c]; \
                                __f_type P2 = In[(offsetYfloor * Win  + offsetXceil)  * Channels + c]; \
                                __f_type P3 = In[(offsetYceil  * Win  + offsetXfloor) * Channels + c]; \
                                __f_type P4 = In[(offsetYceil  * Win  + offsetXceil)  * Channels + c]; \
                                                                                                \
                                Out[(y*Wout + x) * Channels + c] = P1 * wFacCeil * hFacCeil +   \
                                        P2 * wFacFloor * hFacCeil +                             \
                                        P3 * wFacCeil  * hFacFloor +                            \
                                        P4 * wFacFloor * hFacFloor;                             \
                        }                                                                       \
                        wCoeff += WStep;                                                        \
                }                                                                               \
                hCoeff += HStep;                                                                \
        }                                                                                       \
        gap_waitbarrier(0);                                                                     \

#define RESIZE_LINEAR_F16(__N_CHANNELS, __f_type)                                                         \
        __f_type * __restrict__ In       = (__f_type * __restrict__) Arg->In;                   \
        unsigned int Hin            = Arg->Hin;                                                 \
        __f_type * __restrict__ Out      = (__f_type * __restrict__) Arg->Out;                  \
        unsigned int HTileIn        = Arg->HTileIn;                                             \
        unsigned int HTileOut       = Arg->HTileOut;                                            \
        unsigned int HTileInIndex   = Arg->HTileInIndex;                                        \
        unsigned int HTileOutIndex  = Arg->HTileOutIndex;                                       \
        unsigned int Channels       = __N_CHANNELS;                                             \
                                                                                                \
        unsigned int CoreId = gap_coreid();                                                     \
        unsigned int ChunkCell = ChunkSize(HTileOut);                                           \
        unsigned int First = CoreId*ChunkCell, Last  = Min(HTileOut, First+ChunkCell);          \
                                                                                                \
        unsigned int HStep = Arg->HStep;                                                        \
                                                                                                \
        unsigned int y, c;                                                                      \
        unsigned int hCoeff = HStep*(HTileOutIndex + First);                                    \
        for (y = First ; y < Last ; y++) {                                                      \
                unsigned int h_rounded = gap_roundnormu(hCoeff, 16) - HTileInIndex;             \
                unsigned int offsetYfloor = hCoeff >> 16;                                       \
                unsigned int hCoeffFrac = hCoeff & 0xffff;                                      \
                unsigned int offsetYceil = gap_min(offsetYfloor+1, HTileIn - 1);                \
                __f_type hFacFloor = hCoeffFrac * (__f_type) (1.0f / (1 << 16));                          \
                __f_type hFacCeil = (__f_type)1.0f - hFacFloor;                                           \
                for (c = 0 ; c < Channels ; c++) {                                              \
                        __f_type P1 = In[offsetYfloor * Channels + c];                               \
                        __f_type P2 = In[offsetYceil  * Channels + c];                               \
                        Out[y * Channels + c] = P1 * hFacCeil + P2 * hFacFloor;                 \
                }                                                                               \
                hCoeff += HStep;                                                                \
        }                                                                                       \
        gap_waitbarrier(0);                                                                     \

#define RESIZE_BILINEAR_F16_HALFPIXEL(__N_CHANNELS, __f_type)                                             \
        __f_type * __restrict__ In       = (__f_type * __restrict__) Arg->In;                             \
        int Win            = Arg->Win;                                                          \
        int Hin            = Arg->Hin;                                                          \
        __f_type * __restrict__ Out      = (__f_type * __restrict__) Arg->Out;                            \
        int Wout           = Arg->Wout;                                                         \
        int HTileIn        = Arg->HTileIn;                                                      \
        int HTileOut       = Arg->HTileOut;                                                     \
        int HTileInIndex   = Arg->HTileInIndex;                                                 \
        int HTileOutIndex  = Arg->HTileOutIndex;                                                \
        int Channels       = __N_CHANNELS;                                                      \
                                                                                                \
        int CoreId = gap_coreid();                                                              \
        int ChunkCell = ChunkSize(Wout);                                                        \
        int First = CoreId*ChunkCell, Last  = Min(Wout, First+ChunkCell);                       \
                                                                                                \
        unsigned int WStep = Arg->WStep;                                                        \
        unsigned int HStep = Arg->HStep;                                                        \
                                                                                                \
        int ZERO_FIVE = 1 << 15;                                                                \
        int WInvScale = Arg->WStep;                                                             \
        int WInvScaleHalf = WInvScale >> 1;                                                     \
        int WOff = WInvScaleHalf - ZERO_FIVE;                                                   \
        int HInvScale = Arg->HStep;                                                             \
        int HInvScaleHalf = HInvScale >> 1;                                                     \
        int HOff = HInvScaleHalf - ZERO_FIVE;                                                   \
                                                                                                \
        int x, y, c;                                                                            \
        for (y = 0 ; y < HTileOut && First < Last ; y++) {                                      \
                unsigned int hCoeff = Max(0, (HTileOutIndex+y)*HInvScale + HOff);               \
                unsigned int hCoeffFrac = hCoeff & 0xffff;                                      \
                unsigned int offsetYfloor = (hCoeff >> 16) - HTileInIndex;                      \
                unsigned int offsetYceil =                                                      \
                        gap_min(((hCoeff & 0xffff)?(offsetYfloor+1):offsetYfloor), HTileIn-1);  \
                __f_type hFacFloor = hCoeffFrac * (__f_type) (1.0f / (1 << 16));                          \
                __f_type hFacCeil = (__f_type)1.0f - hFacFloor;                                           \
                for (x = First ; x < Last ; x++) {                                              \
                        unsigned int wCoeff = Max(0, (x)*WInvScale + WOff);                     \
                        unsigned int wCoeffFrac = wCoeff & 0xffff;                              \
                        unsigned int offsetXfloor = wCoeff >> 16;                               \
                        unsigned int offsetXceil =                                              \
                                gap_min(((wCoeff & 0xffff)?(offsetXfloor+1):offsetXfloor), Win-1); \
                        __f_type wFacFloor = wCoeffFrac * (__f_type) (1.0f / (1 << 16));                  \
                        __f_type wFacCeil  = (__f_type)1.0f - wFacFloor;                                  \
                                                                                                \
                        for (c = 0 ; c < Channels ; c++) {                                      \
                                __f_type P1 = In[(offsetYfloor * Win  + offsetXfloor) * Channels + c]; \
                                __f_type P2 = In[(offsetYfloor * Win  + offsetXceil)  * Channels + c]; \
                                __f_type P3 = In[(offsetYceil  * Win  + offsetXfloor) * Channels + c]; \
                                __f_type P4 = In[(offsetYceil  * Win  + offsetXceil)  * Channels + c]; \
                                                                                                \
                                Out[(y*Wout + x) * Channels + c] = P1 * wFacCeil * hFacCeil +   \
                                        P2 * wFacFloor * hFacCeil +                             \
                                        P3 * wFacCeil  * hFacFloor +                            \
                                        P4 * wFacFloor * hFacFloor;                             \
                        }                                                                       \
                }                                                                               \
        }                                                                                       \
        gap_waitbarrier(0);                                                                     \

#define RESIZE_LINEAR_F16_HALFPIXEL(__N_CHANNELS, __f_type)                                               \
        __f_type * __restrict__ In       = (__f_type * __restrict__) Arg->In;                             \
        int Hin            = Arg->Hin;                                                          \
        __f_type * __restrict__ Out      = (__f_type * __restrict__) Arg->Out;                            \
        int HTileIn        = Arg->HTileIn;                                                      \
        int HTileOut       = Arg->HTileOut;                                                     \
        int HTileInIndex   = Arg->HTileInIndex;                                                 \
        int HTileOutIndex  = Arg->HTileOutIndex;                                                \
        int Channels       = __N_CHANNELS;                                                      \
                                                                                                \
        int CoreId = gap_coreid();                                                              \
        int ChunkCell = ChunkSize(HTileOut);                                                    \
        int First = CoreId*ChunkCell, Last  = Min(HTileOut, First+ChunkCell);                   \
                                                                                                \
        int ZERO_FIVE = 1 << 15;                                                                \
        int HInvScale = Arg->HStep;                                                             \
        int HInvScaleHalf = HInvScale >> 1;                                                     \
        int HOff = HInvScaleHalf - ZERO_FIVE;                                                   \
                                                                                                \
        int y, c;                                                                               \
        for (y = First ; y < Last ; y++) {                                                      \
                unsigned int hCoeff = Max(0, (HTileOutIndex+y)*HInvScale + HOff);               \
                unsigned int hCoeffFrac = hCoeff & 0xffff;                                      \
                unsigned int offsetYfloor = (hCoeff >> 16) - HTileInIndex;                      \
                unsigned int offsetYceil =                                                      \
                        gap_min(((hCoeff & 0xffff)?(offsetYfloor+1):offsetYfloor), HTileIn-1);  \
                __f_type hFacFloor = hCoeffFrac * (__f_type) (1.0f / (1 << 16));                          \
                __f_type hFacCeil = (__f_type)1.0f - hFacFloor;                                           \
                for (c = 0 ; c < Channels ; c++) {                                              \
                        __f_type P1 = In[offsetYfloor * Channels + c];                               \
                        __f_type P2 = In[offsetYceil  * Channels + c];                               \
                        Out[y * Channels + c] = P1 * hFacCeil + P2 * hFacFloor;                 \
                }                                                                               \
        }                                                                                       \
        gap_waitbarrier(0);                                                                     \

void KerResizeBilinear_fp16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16(1, F16)
}
void KerResizeBilinear_f16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16(1, f16)
}
void KerResizeBilinear_f16a(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16(1, f16a)
}

void KerResizeLinear_fp16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16(1, F16)
}
void KerResizeLinear_f16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16(1, f16)
}
void KerResizeLinear_f16a(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16(1, f16a)
}

void KerResizeBilinearHalfPixel_fp16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16_HALFPIXEL(1, F16)
}
void KerResizeBilinearHalfPixel_f16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16_HALFPIXEL(1, f16)
}
void KerResizeBilinearHalfPixel_f16a(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16_HALFPIXEL(1, f16a)
}

void KerResizeLinearHalfPixel_fp16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16_HALFPIXEL(1, F16)
}
void KerResizeLinearHalfPixel_f16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16_HALFPIXEL(1, f16)
}
void KerResizeLinearHalfPixel_f16a(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16_HALFPIXEL(1, f16a)
}

void KerResizeNearestNeighbor_fp16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(signed short, 1);
}

void KerResizeNearestNeighbor1D_fp16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(signed short, 1)
}

void KerResizeHWCBilinear_fp16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16(Arg->Channels, F16)
}
void KerResizeHWCBilinear_f16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16(Arg->Channels, f16)
}
void KerResizeHWCBilinear_f16a(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16(Arg->Channels, f16a)
}

void KerResizeHWCLinear_fp16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16(Arg->Channels, F16)
}
void KerResizeHWCLinear_f16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16(Arg->Channels, f16)
}
void KerResizeHWCLinear_f16a(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16(Arg->Channels, f16a)
}

void KerResizeHWCBilinearHalfPixel_fp16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16_HALFPIXEL(Arg->Channels, F16)
}
void KerResizeHWCBilinearHalfPixel_f16(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16_HALFPIXEL(Arg->Channels, f16)
}
void KerResizeHWCBilinearHalfPixel_f16a(KerResize_ArgT *Arg) {
        RESIZE_BILINEAR_F16_HALFPIXEL(Arg->Channels, f16a)
}

void KerResizeHWCLinearHalfPixel_fp16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16_HALFPIXEL(Arg->Channels, F16)
}
void KerResizeHWCLinearHalfPixel_f16(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16_HALFPIXEL(Arg->Channels, f16)
}
void KerResizeHWCLinearHalfPixel_f16a(KerResize_ArgT *Arg) {
        RESIZE_LINEAR_F16_HALFPIXEL(Arg->Channels, f16a)
}

void KerResizeHWCNearestNeighbor_fp16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR(signed short, Arg->Channels);
}

void KerResizeHWCNearestNeighbor1D_fp16(KerResize_ArgT *Arg) {
        RESIZE_NEAREST_NEIGHBOUR_1D(signed short, Arg->Channels)
}


void KerResizeDilatePar1Dfps(KerResizeDilate1Dfps_ArgT *Arg)

{
        unsigned int Hin                    = Arg->Hin;
        signed   char * __restrict__ In     = Arg->In;
        unsigned int Win                    = Arg->Win;
        signed   char * __restrict__ Out    = Arg->Out;
        unsigned int Pad                    = Arg->Pad;

        unsigned int CoreId = gap_coreid();
        unsigned int ChunkCell = ChunkSize(Hin);
        unsigned int First = CoreId*ChunkCell, Last  = Min(Hin, First+ChunkCell);

        unsigned int chan, i, w;

        In = &In[First * Win];
        Out = &Out[First * (Win * (Pad+1) - (Pad+1) + 1)];
        for (chan = First ; chan < Last  && First<Last; chan++) {
                for (w = 0; w < (Win-1); w++) {
                        *(Out++) = *(In++);
                        for (i = 0; i<Pad/4; i++) {
                                *((int *)Out) = 0;
                                Out += 4;
                        }
                        unsigned int Left = Pad&0x3;
                        for (i = 0; i<Left; i++) *(Out++) = 0;
                }
                // Last spatial has no pad
                *(Out++) = *(In++);
        }
        gap_waitbarrier(0);
}

void KerResizeDilate1Dfps(KerResizeDilate1Dfps_ArgT *Arg)

{
        unsigned int Hin                  = Arg->Hin;
        signed   char * __restrict__ In    = Arg->In;
        unsigned int Win                    = Arg->Win;
        signed   char * __restrict__ Out   = Arg->Out;
        unsigned int Pad                    = Arg->Pad;

        unsigned int CoreId = gap_coreid();
        unsigned int ChunkCell = ChunkSize(Win);
        unsigned int First = CoreId*ChunkCell, Last  = Min(Win - 1, First+ChunkCell);

        unsigned int chan, i, w;

        In += First;
        Out += First * (Pad+1);
        unsigned int InInc = (Win - Last + First);
        unsigned int OutInc = First * (Pad+1) + (Win - Last) * (Pad+1) - (Pad+1) + 1;
        for (chan = 0; chan<Hin && First<Last; chan++) {
                for (w = First; w < Last; w++) {
                        *(Out++) = *(In++);
                        for (i = 0; i<Pad/4; i++) {
                                *((int *)Out) = 0;
                                Out += 4;
                        }
                        unsigned int Left = Pad&0x3;
                        for (i = 0; i<Left; i++) *(Out++) = 0;
                }
                // Last spatial has no pad
                if (Last == (Win - 1)) *Out = *In;
                In += InInc;
                Out += OutInc;
        }
        gap_waitbarrier(0);
}

void KerResizeDilatePar1Dfp(KerResizeDilate1Dfp_ArgT *Arg)

{
        unsigned int Hin                  = Arg->Hin;
        signed   short * __restrict__ In    = Arg->In;
        unsigned int Win                    = Arg->Win;
        signed   short * __restrict__ Out   = Arg->Out;
        unsigned int Pad                    = Arg->Pad;

        unsigned int CoreId = gap_coreid();
        unsigned int ChunkCell = ChunkSize(Hin);
        unsigned int First = CoreId*ChunkCell, Last  = Min(Hin, First+ChunkCell);

        unsigned int chan, i, w;

        In = &In[First * Win];
        Out = &Out[First * (Win * (Pad+1) - (Pad+1) + 1)];
        signed short * SaveIn = In;
        for (chan = First ; chan < Last && First<Last ; chan++) {
                for (w = 0; w < (Win-1); w++) {
                        *(Out++) = *(In++);
                        for (i = 0; i<Pad/2; i++) {
                                *((int *)Out) = 0;
                                Out += 2;
                        }
                        if (Pad&0x1) *(Out++) = 0;
                }
                // Last spatial has no pad
                *(Out++) = *(In++);
        }
        gap_waitbarrier(0);
}

void KerResizeDilate1Dfp(KerResizeDilate1Dfp_ArgT *Arg)

{
        unsigned int Hin                  = Arg->Hin;
        signed   short * __restrict__ In    = Arg->In;
        unsigned int Win                    = Arg->Win;
        signed   short * __restrict__ Out   = Arg->Out;
        unsigned int Pad                    = Arg->Pad;

        unsigned int CoreId = gap_coreid();
        unsigned int ChunkCell = ChunkSize(Win);
        unsigned int First = CoreId*ChunkCell, Last  = Min(Win - 1, First+ChunkCell);

        unsigned int chan, i, w;

        In += First;
        Out += First * (Pad+1);
        unsigned int InInc = (Win - Last + First);
        unsigned int OutInc = First * (Pad+1) + (Win - Last) * (Pad+1) - (Pad+1) + 1;
        for (chan = 0; chan<Hin && First<Last; chan++) {
                for (w = First; w < Last; w++) {
                        *(Out++) = *(In++);
                        for (i = 0; i<Pad/2; i++) {
                                *((int *)Out) = 0;
                                Out += 2;
                        }
                        if (Pad&0x1) *(Out++) = 0;
                }
                // Last spatial has no pad
                if (Last == (Win - 1)) *Out = *In;
                In += InInc;
                Out += OutInc;
        }
        gap_waitbarrier(0);
}


#define DIL_RESIZE_HEADER(__dtype)                                              \
        __dtype * __restrict__ In       = (__dtype * __restrict__) Arg->In;     \
        __dtype * __restrict__ Out      = (__dtype * __restrict__) Arg->Out;    \
                                                                                \
        unsigned int Hin                 = Arg->Hin;                            \
        unsigned int Win                 = Arg->Win;                            \
        unsigned int HStep               = Arg->HStep;                          \
        unsigned int WStep               = Arg->WStep;                          \
                                                                                \
        unsigned int Hout               = Arg->HTileOut;                        \
        unsigned int Wout               = Arg->Wout;                            \


#define DIL_RESIZE_HEADER_HWC(__dtype)                                          \
        __dtype * __restrict__ In       = (__dtype * __restrict__) Arg->In;     \
        __dtype * __restrict__ Out      = (__dtype * __restrict__) Arg->Out;    \
                                                                                \
        unsigned int Hin                 = Arg->HTileIn;                        \
        unsigned int Win                 = Arg->Win;                            \
        unsigned int HStep               = Arg->HStep;                          \
        unsigned int WStep               = Arg->WStep;                          \
                                                                                \
        unsigned int Hout               = Arg->HTileOut;                        \
        unsigned int Wout               = Arg->Wout;                            \

#define DUMP_DIL() \
printf ("%d %d->%d Hin %d HStep %d Win %d WStep %d Ch %d\n", CoreId, First, Last, Hin, HStep, Win, WStep, Channels);  \
printf ("Hout  %d Wout %d HTileIn %d\n", Hout, Wout, HTileIn); 


#define ZERO_BUFFER_CHAR(__buff, __size)                                                        \
{                                                                                               \
        unsigned int CoreId = gap_coreid();                                                     \
        unsigned int ChunkCell = ChunkSize(__size);                                             \
        unsigned int First = CoreId*ChunkCell, Last  = Min(__size, First+ChunkCell);            \
        unsigned int Iter = Max(0, Last-First);                                                 \
        unsigned int i;                                                                         \
        for (i=0; i<Iter/4; i++) ((int *) (__buff+First))[i] = 0;                               \
        for (i=(Iter/4)*4; i<Iter; i++) (__buff+First)[i] = 0;                                  \
        gap_waitbarrier(0);                                                                     \
}

#define ZERO_BUFFER_SHORT(__buff, __size)                                                       \
{                                                                                               \
        unsigned int CoreId = gap_coreid();                                                     \
        unsigned int ChunkCell = ChunkSize(__size);                                             \
        unsigned int First = CoreId*ChunkCell, Last  = Min(__size, First+ChunkCell);            \
        unsigned int Iter = Max(0, Last-First);                                                 \
        unsigned int i;                                                                         \
        for (i=0; i<Iter/2; i++) ((int *) (__buff+First))[i] = 0;                               \
        if (Iter&0x1) __buff[Last-1] = 0;                                                       \
        gap_waitbarrier(0);                                                                     \
}

#define DIL_RESIZE_KER_PARH()                                                                   \
{                                                                                               \
        unsigned int CoreId = gap_coreid();                                                     \
        unsigned int ChunkCell = ChunkSize(Hin);                                                \
        unsigned int First = CoreId*ChunkCell, Last  = Min(Hin, First+ChunkCell);               \
        unsigned int h, w, c;                                                                   \
        for (h=First; h<Last; h++) {                                                            \
                for (w=0; w<Win; w++) {                                                         \
                        for (c=0; c<Channels; c++) {                                            \
                                Out[h * HStep * Wout * Channels + w * WStep * Channels + c] =   \
                                        In[h * Win * Channels + w * Channels + c];              \
                        }                                                                       \
                }                                                                               \
        }                                                                                       \
        gap_waitbarrier(0);                                                                     \
}

#define DIL_RESIZE_KER_PARW()                                                                   \
{                                                                                               \
        unsigned int CoreId = gap_coreid();                                                     \
        unsigned int ChunkCell = ChunkSize(Win);                                                \
        unsigned int First = CoreId*ChunkCell, Last  = Min(Win, First+ChunkCell);               \
        unsigned int h, w, c;                                                                   \
        for (h=0; h<Hin; h++) {                                                                 \
                for (w=First; w<Last; w++) {                                                    \
                        for (c=0; c<Channels; c++) {                                            \
                                Out[h * HStep * Wout * Channels + w * WStep * Channels + c] =   \
                                        In[h * Win * Channels + w * Channels + c];              \
                        }                                                                       \
                }                                                                               \
        }                                                                                       \
        gap_waitbarrier(0);                                                                     \
}

void KerDilateResize2Dfps(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER(signed char);
        unsigned int Channels = 1;
        ZERO_BUFFER_CHAR(Out, Wout*Hout);
        DIL_RESIZE_KER_PARH();
}

void KerDilateResize2Dfp(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER(signed short);
        unsigned int Channels = 1;
        ZERO_BUFFER_SHORT(Out, Wout*Hout);
        DIL_RESIZE_KER_PARH();
}

void KerDilateResize1Dfps(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER(signed char);
        unsigned int Channels = 1;
        ZERO_BUFFER_CHAR(Out, Wout*Hout);
        DIL_RESIZE_KER_PARW();
}

void KerDilateResize1Dfp(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER(signed short);
        unsigned int Channels = 1;
        ZERO_BUFFER_SHORT(Out, Wout*Hout);
        DIL_RESIZE_KER_PARW();
}

void KerDilateResize2DHWCfps(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER_HWC(signed char);
        unsigned int Channels = Arg->Channels;
        ZERO_BUFFER_CHAR(Out, Wout*Hout*Channels);
        DIL_RESIZE_KER_PARW();
}

void KerDilateResize2DHWCfp(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER_HWC(signed short);
        unsigned int Channels = Arg->Channels;
        ZERO_BUFFER_SHORT(Out, Wout*Hout*Channels);
        DIL_RESIZE_KER_PARW();
}

void KerDilateResize1DHWCfps(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER(signed char);
        unsigned int Channels = Arg->Channels;
        ZERO_BUFFER_CHAR(Out, Wout*Hout*Channels);
        DIL_RESIZE_KER_PARW();
}

void KerDilateResize1DHWCfp(KerResize_ArgT *Arg)

{
        DIL_RESIZE_HEADER(signed short);
        unsigned int Channels = Arg->Channels;
        ZERO_BUFFER_SHORT(Out, Wout*Hout*Channels);
        DIL_RESIZE_KER_PARW();
}
