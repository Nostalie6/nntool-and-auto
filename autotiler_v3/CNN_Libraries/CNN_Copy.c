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

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpointer-sign"
#pragma GCC diagnostic ignored "-Wsign-compare"

#include "at_api.h"
#include <stdio.h>
#include <math.h>
#include "CNN_Copy.h"

static int CoreCountDynamic = 1;

#ifdef __EMUL__
float to_float(unsigned short v)
{
	float res = 0;
	unsigned short *q = ((unsigned short *)&res);
	q[1] = v;
	return res;
}
#ifndef TO_FLOAT
#define TO_FLOAT(x) to_float(*((unsigned short *)&x))
#endif
#else
#ifndef TO_FLOAT
#define TO_FLOAT(x) *((F16 *)(&x))
#endif
#endif

typedef union
{
	float F;
	int I;
} f32_cast_t;

static inline unsigned int __attribute__((always_inline)) ChunkSize(unsigned int X)

{
	unsigned int NCore;
	unsigned int Log2Core;
	unsigned int Chunk;
	unsigned int CoreId = gap_coreid();
	if (CoreId == 9)
		return X;
	NCore = gap_ncore();
	Log2Core = gap_fl1(NCore);
	Chunk = (X >> Log2Core) + ((X & (NCore - 1)) != 0);
	return Chunk;
}

#define B_CLR(x, bits) ((x) & (~((1 << (bits)) - 1)))

static inline void __attribute__((always_inline)) ParCopySeq(char *__restrict__ To, char *__restrict__ From, unsigned int Size)

{
	int *pFrom = (int *)(From), *pTo = (int *)(To);
	for (int i = 0; i < Size / 8; i++)
	{
		int V0 = pFrom[2 * i], V1 = pFrom[2 * i + 1];
		pTo[2 * i] = V0;
		pTo[2 * i + 1] = V1;
	}
	if (Size & 0x4)
		*((int *)(To + B_CLR(Size, 3))) = *((int *)(From + B_CLR(Size, 3)));
	if (Size & 0x2)
		*((short int *)(To + B_CLR(Size, 2))) = *((short int *)(From + B_CLR(Size, 2)));
	if (Size & 0x1)
		*((signed char *)(To + Size - 1)) = *((signed char *)(From + Size - 1));
}

static inline void __attribute__((always_inline)) ParCopy(char *__restrict__ To, char *__restrict__ From, unsigned int Size, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	int *pFrom = (int *)(From + First), *pTo = (int *)(To + First);
	for (int i = 0; i < Iter / 8; i++)
	{
		int V0 = pFrom[2 * i], V1 = pFrom[2 * i + 1];
		pTo[2 * i] = V0;
		pTo[2 * i + 1] = V1;
	}
	if (Iter & 0x4)
		*((int *)(To + First + B_CLR(Iter, 3))) = *((int *)(From + First + B_CLR(Iter, 3)));
	if (Iter & 0x2)
		*((short int *)(To + First + B_CLR(Iter, 2))) = *((short int *)(From + First + B_CLR(Iter, 2)));
	if (Iter & 0x1)
		*((signed char *)(To + First + Iter - 1)) = *((signed char *)(From + First + Iter - 1));
}

static inline void __attribute__((always_inline)) Copy(char *__restrict__ To, char *__restrict__ From, unsigned int Size)

{
	int *pFrom = (int *)(From), *pTo = (int *)(To);
	for (int i = 0; i < Size / 8; i++)
	{
		int V0 = pFrom[2 * i], V1 = pFrom[2 * i + 1];
		pTo[2 * i] = V0;
		pTo[2 * i + 1] = V1;
	}
	if (Size & 0x4)
		*((int *)(To + B_CLR(Size, 3))) = *((int *)(From + B_CLR(Size, 3)));
	if (Size & 0x2)
		*((short int *)(To + B_CLR(Size, 2))) = *((short int *)(From + B_CLR(Size, 2)));
	if (Size & 0x1)
		*((signed char *)(To + Size - 1)) = *((signed char *)(From + Size - 1));
}

static inline void __attribute__((always_inline)) Copy3(char *__restrict__ To, char *__restrict__ From)

{
	int *pFrom = (int *)(From), *pTo = (int *)(To);
	*((short int *)(To)) = *((short int *)(From));
	*((signed char *)(To + 2)) = *((signed char *)(From + 2));
}


/* Copy 2D: input is copied line by line in output, skipping stride every line in input */
static inline void __attribute__((always_inline)) ParCopy2D(char *__restrict__ To, char *__restrict__ From, unsigned int Size, unsigned int Length, unsigned int Stride, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Length), First = Min(Chunk * CoreId, Length), Last = Min(First + Chunk, Length);
	unsigned int Iter = Last - First;
	for (unsigned int C=0; C<Size; C+=Length)  {
		int *pFrom = (int *)(From + First), *pTo = (int *)(To + First);
		for (int i = 0; i < Iter / 4; i++) pTo[i] = pFrom[i];

		if (Iter & 0x2)
			*((short int *)(To + First + B_CLR(Iter, 2))) = *((short int *)(From + First + B_CLR(Iter, 2)));
		if (Iter & 0x1)
			*((signed char *)(To + First + Iter - 1)) = *((signed char *)(From + First + Iter - 1));

		From += Stride;
		To += Length;
	}
}

/* Copy 2D Out: input dense is copied line by line in output, skipping stride every line in output */
static inline void __attribute__((always_inline)) Copy2DOut(char *__restrict__ To, char *__restrict__ From, unsigned int Size, unsigned int Length, unsigned int Stride)

{
	for (unsigned int C=0; C<Size; C+=Length)  {
		int *pFrom = (int *)(From), *pTo = (int *)(To);
		for (int i = 0; i < Length / 4; i++) pTo[i] = pFrom[i];

		if (Length & 0x2)
			*((short int *)(To + B_CLR(Length, 2))) = *((short int *)(From + B_CLR(Length, 2)));
		if (Length & 0x1)
			*((signed char *)(To + Length - 1)) = *((signed char *)(From + Length - 1));

		From += Length;
		To += Stride;
	}
}

static inline void __attribute__((always_inline)) ParCopy2DOut(char *__restrict__ To, char *__restrict__ From, unsigned int Size, unsigned int Length, unsigned int Stride, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Length), First = Min(Chunk * CoreId, Length), Last = Min(First + Chunk, Length);
	unsigned int Iter = Last - First;
	for (unsigned int C=0; C<Size; C+=Length)  {
		int *pFrom = (int *)(From + First), *pTo = (int *)(To + First);
		for (int i = 0; i < Iter / 4; i++) pTo[i] = pFrom[i];

		if (Iter & 0x2)
			*((short int *)(To + First + B_CLR(Iter, 2))) = *((short int *)(From + First + B_CLR(Iter, 2)));
		if (Iter & 0x1)
			*((signed char *)(To + First + Iter - 1)) = *((signed char *)(From + First + Iter - 1));

		From += Length;
		To += Stride;
	}
}

void CNN_Copy_void(KerCopy_void_T *Arg)

{
	ParCopy(Arg->Out, Arg->In, Arg->N, gap_coreid());
	gap_waitbarrier(0);
}

void CNN_Copy2D_void(KerCopy2D_void_T *Arg)

{
	ParCopy2D(Arg->Out, Arg->In, Arg->Size, Arg->Length, Arg->Stride, gap_coreid());
	gap_waitbarrier(0);
}

static inline void __attribute__((always_inline)) ZeroBuffer(unsigned char * __restrict__ buff, int ColBuffSize, unsigned char PadValChar, short int PadValV2, int PadValV4) {
	for (int i=0; i<(ColBuffSize/4); i++) ((int *)     (buff)) [i]			= PadValV4;
	if (ColBuffSize&0x2) 		 ((short int *)    (buff)) [ColBuffSize/2-1]	= PadValV2;
	if (ColBuffSize&0x1) 		 ((unsigned char *)(buff)) [ColBuffSize-1]	= PadValChar;
}

static inline void __attribute__((always_inline)) ParZeroBuffer(unsigned char * __restrict__ buff, unsigned int F, int Iter1, unsigned char PadValChar, short int PadValV2, int PadValV4) {
	for (int i=0; i<(Iter1/4); i++) ((int *)(buff+F))[i]=PadValV4;
	if (Iter1&0x2) ((short int *)(buff+F))[Iter1/2-1]=PadValV2;
	if (Iter1&0x1) ((unsigned char *)(buff+F))[Iter1-1]=PadValChar;
}

static inline void __attribute__((always_inline)) ZeroBufferShort(unsigned short * __restrict__ buff, int ColBuffSize, unsigned short PadValShort, int PadValV2) {
	for (int i=0; i<(ColBuffSize/2); i++) ((int *)      (buff)) [i]			= PadValV2;
	if (ColBuffSize&0x1) 		 ((unsigned short *)(buff)) [ColBuffSize-1]	= PadValShort;
}

static inline void __attribute__((always_inline)) ParZeroBufferShort(unsigned short * __restrict__ buff, unsigned int F, int Iter1, unsigned short PadValShort, int PadValV2) {
	for (int i=0; i<(Iter1/2); i++) ((int *)(buff+F))[i]=PadValV2;
	if (Iter1&0x1) ((unsigned short *)(buff+F))[Iter1-1]=PadValShort;
}

static inline void __attribute__((always_inline)) ZeroBufferF16(F16 * __restrict__ buff, int ColBuffSize, F16 PadValF16, F16V PadValV2) {
	for (int i=0; i<(ColBuffSize/2); i++) ((F16V *) (buff)) [i]             = PadValV2;
	if (ColBuffSize&0x1) 		      ((F16 *)  (buff)) [ColBuffSize-1]	= PadValF16;
}

static inline void __attribute__((always_inline)) ParZeroBufferF16(F16 * __restrict__ buff, unsigned int F, int Iter1, F16 PadValF16, F16V PadValV2) {
	for (int i=0; i<(Iter1/2); i++) ((F16V *)(buff+F))[i]           = PadValV2;
	if (Iter1&0x1)                  ((F16 *)(buff+F))[Iter1-1]      = PadValF16;
}

static inline void __attribute__((always_inline)) ZeroBufferf16(f16 * __restrict__ buff, int ColBuffSize, f16 PadValf16, v2h PadValV2) {
	for (int i=0; i<(ColBuffSize/2); i++) ((v2h *) (buff)) [i]             = PadValV2;
	if (ColBuffSize&0x1) 		      ((f16 *) (buff)) [ColBuffSize-1]	= PadValf16;
}

static inline void __attribute__((always_inline)) ParZeroBufferf16(f16 * __restrict__ buff, unsigned int F, int Iter1, f16 PadValf16, v2h PadValV2) {
	for (int i=0; i<(Iter1/2); i++) ((v2h *)(buff+F))[i]           = PadValV2;
	if (Iter1&0x1)                  ((f16 *)(buff+F))[Iter1-1]     = PadValf16;
}

static inline void __attribute__((always_inline)) ZeroBufferf16a(f16a * __restrict__ buff, int ColBuffSize, f16a PadValf16a, v2ah PadValV2) {
	for (int i=0; i<(ColBuffSize/2); i++) ((v2ah *) (buff)) [i]              = PadValV2;
	if (ColBuffSize&0x1) 		      ((f16a *)  (buff)) [ColBuffSize-1] = PadValf16a;
}

static inline void __attribute__((always_inline)) ParZeroBufferf16a(f16a * __restrict__ buff, unsigned int F, int Iter1, f16a PadValf16a, v2ah PadValV2) {
	for (int i=0; i<(Iter1/2); i++) ((v2ah *)(buff+F))[i]       = PadValV2;
	if (Iter1&0x1)                  ((f16a *)(buff+F))[Iter1-1] = PadValf16a;
}

static inline void __attribute__((always_inline)) ZeroBuffer2D(char *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, unsigned char PadValChar, short int PadValV2, int PadValV4)

{
	for (unsigned int C=0; C<Size; C+=Length)  {
		int *pTo = (int *)(To);
		for (int i = 0; i < Length / 4; i++) pTo[i] = PadValV4;

		if (Length & 0x2)
			*((short int *)(To + B_CLR(Length, 2))) = PadValV2;
		if (Length & 0x1)
			*((signed char *)(To + Length - 1)) = PadValChar;

		To += Stride;
	}
}
static inline void __attribute__((always_inline)) ParZeroBuffer2D(char *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, unsigned char PadValChar, short int PadValV2, int PadValV4, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Length), First = Min(Chunk * CoreId, Length), Last = Min(First + Chunk, Length);
	unsigned int Iter = Last - First;
	for (unsigned int C=0; C<Size; C+=Length)  {
		int *pTo = (int *)(To + First);
		for (int i = 0; i < Iter / 4; i++) pTo[i] = PadValV4;

		if (Iter & 0x2)
			*((short int *)(To + First + B_CLR(Iter, 2))) = PadValV2;
		if (Iter & 0x1)
			*((signed char *)(To + First + Iter - 1)) = PadValChar;

		To += Stride;
	}
}

static inline void __attribute__((always_inline)) ZeroBufferShort2D(short *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, short int PadValShort, int PadValV2)

{
	for (unsigned int C=0; C<Size; C+=Length)  {
		int *pTo = (int *)(To);
		for (int i = 0; i < Length / 2; i++) pTo[i] = PadValV2;
		if (Length & 0x1)
			*((short *)(To + Length - 1)) = PadValShort;

		To += Stride;
	}
}
static inline void __attribute__((always_inline)) ParZeroBufferShort2D(short *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, short int PadValShort, int PadValV2, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Length), First = Min(Chunk * CoreId, Length), Last = Min(First + Chunk, Length);
	unsigned int Iter = Last - First;
	for (unsigned int C=0; C<Size; C+=Length)  {
		int *pTo = (int *)(To + First);
		for (int i = 0; i < Iter / 2; i++) pTo[i] = PadValV2;
		if (Iter & 0x1)
			*((short *)(To + First + Iter - 1)) = PadValShort;

		To += Stride;
	}
}

static inline void __attribute__((always_inline)) ZeroBufferF162D(F16 *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, F16 PadValF16, F16V PadValV2)

{
	for (unsigned int C=0; C<Size; C+=Length)  {
		F16V *pTo = (F16V *)(To);
		for (int i = 0; i < Length / 2; i++) pTo[i] = PadValV2;
		if (Length & 0x1)
			*((F16 *)(To + Length - 1)) = PadValF16;

		To += Stride;
	}
}
static inline void __attribute__((always_inline)) ParZeroBufferF162D(F16 *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, F16 PadValF16, F16V PadValV2, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Length), First = Min(Chunk * CoreId, Length), Last = Min(First + Chunk, Length);
	unsigned int Iter = Last - First;
	for (unsigned int C=0; C<Size; C+=Length)  {
		F16V *pTo = (F16V *)(To + First);
		for (int i = 0; i < Iter / 2; i++) pTo[i] = PadValV2;
		if (Iter & 0x1)
			*((F16 *)(To + First + Iter - 1)) = PadValF16;

		To += Stride;
	}
}

static inline void __attribute__((always_inline)) ZeroBufferf162D(f16 *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, f16 PadValf16, v2h PadValV2)

{
	for (unsigned int C=0; C<Size; C+=Length)  {
		v2h *pTo = (v2h *)(To);
		for (int i = 0; i < Length / 2; i++) pTo[i] = PadValV2;
		if (Length & 0x1)
			*((f16 *)(To + Length - 1)) = PadValf16;

		To += Stride;
	}
}

static inline void __attribute__((always_inline)) ParZeroBufferf162D(f16 *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, f16 PadValf16, v2h PadValV2, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Length), First = Min(Chunk * CoreId, Length), Last = Min(First + Chunk, Length);
	unsigned int Iter = Last - First;
	for (unsigned int C=0; C<Size; C+=Length)  {
		v2h *pTo = (v2h *)(To + First);
		for (int i = 0; i < Iter / 2; i++) pTo[i] = PadValV2;
		if (Iter & 0x1)
			*((f16 *)(To + First + Iter - 1)) = PadValf16;

		To += Stride;
	}
}

static inline void __attribute__((always_inline)) ZeroBufferf16a2D(f16a *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, f16a PadValf16a, v2ah PadValV2)

{
	for (unsigned int C=0; C<Size; C+=Length)  {
		v2ah *pTo = (v2ah *)(To);
		for (int i = 0; i < Length / 2; i++) pTo[i] = PadValV2;
		if (Length & 0x1)
			*((f16a *)(To + Length - 1)) = PadValf16a;

		To += Stride;
	}
}

static inline void __attribute__((always_inline)) ParZeroBufferf16a2D(f16a *__restrict__ To, unsigned int Size, unsigned int Length, unsigned int Stride, f16a PadValf16a, v2ah PadValV2, unsigned int CoreId)

{
	unsigned int Chunk = ChunkSize(Length), First = Min(Chunk * CoreId, Length), Last = Min(First + Chunk, Length);
	unsigned int Iter = Last - First;
	for (unsigned int C=0; C<Size; C+=Length)  {
		v2ah *pTo = (v2ah *)(To + First);
		for (int i = 0; i < Iter / 2; i++) pTo[i] = PadValV2;
		if (Iter & 0x1)
			*((f16a *)(To + First + Iter - 1)) = PadValf16a;

		To += Stride;
	}
}

void CNN_PadHWC_int8(CNN_Padding_Arg_T *Arg)

{
        signed char * In  = (signed char *) Arg->In;
        signed char * Out = (signed char *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	signed char PadValChar = (signed char) Arg->PadValueI;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        if (PadT) {
                /* Pad Top */
                PadSize = Features*PadT*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBuffer(Out, F, Iter, PadValChar, PadValV2, PadValV4);
        }

        if (PadL) {
                /* Pad Left */
                ParZeroBuffer2D(Out + Features*PadT*OutW, PadL*Features*InH, PadL*Features, Features*OutW, PadValChar, PadValV2, PadValV4, CoreId);
        }

        /* Central part */
        ParCopy2DOut(Out + Features*(PadT*OutW+PadL), In, InH*InW*Features, InW*Features, OutW*Features, CoreId);

        if (PadR) {
                /* Pad Right */
                ParZeroBuffer2D(Out + Features*(PadT*OutW+PadL+InW), PadR*Features*InH, PadR*Features, Features*OutW, PadValChar, PadValV2, PadValV4, CoreId);
        }

        if (PadB) {
                /* Pad Bottom */
                PadSize = Features*PadB*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBuffer(Out + Features*((PadT+InH)*OutW), F, Iter, PadValChar, PadValV2, PadValV4);
        }

	gap_waitbarrier(0);
}

void CNN_PadHWC_uint8(CNN_Padding_Arg_T *Arg)

{
        unsigned char * In  = (unsigned char *) Arg->In;
        unsigned char * Out = (unsigned char *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	unsigned char PadValChar = (unsigned char) Arg->PadValueI;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        if (PadT) {
                /* Pad Top */
                PadSize = Features*PadT*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBuffer(Out, F, Iter, PadValChar, PadValV2, PadValV4);
        }

        if (PadL) {
                /* Pad Left */
                ParZeroBuffer2D(Out + Features*PadT*OutW, PadL*Features*InH, PadL*Features, Features*OutW, PadValChar, PadValV2, PadValV4, CoreId);
        }

        /* Central part */
        ParCopy2DOut(Out + Features*(PadT*OutW+PadL), In, InH*InW*Features, InW*Features, OutW*Features, CoreId);

        if (PadR) {
                /* Pad Right */
                ParZeroBuffer2D(Out + Features*(PadT*OutW+PadL+InW), PadR*Features*InH, PadR*Features, Features*OutW, PadValChar, PadValV2, PadValV4, CoreId);
        }

        if (PadB) {
                /* Pad Bottom */
                PadSize = Features*PadB*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBuffer(Out + Features*((PadT+InH)*OutW), F, Iter, PadValChar, PadValV2, PadValV4);
        }

	gap_waitbarrier(0);
}

void CNN_PadCHW_int8(CNN_Padding_Arg_T *Arg)

{
        signed char * In  = (signed char *) Arg->In;
        signed char * Out = (signed char *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	signed char PadValChar = (signed char) Arg->PadValueI;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        C = ChunkSize(Features), F = Min(CoreId*C, Features), L = Min(Features, F+C);
        for (unsigned int c=F; c<L; c++) {
                signed char *pIn  = In  + InH*InW*c;
                signed char *pOut = Out + OutH*OutW*c;
                if (PadT) ZeroBuffer  (pOut,                      OutW*PadT,             PadValChar, PadValV2, PadValV4);
                if (PadL) ZeroBuffer2D(pOut + PadT*OutW,          PadL*InH,  PadL, OutW, PadValChar, PadValV2, PadValV4);
                Copy2DOut(pOut + PadT*OutW + PadL, pIn, InH*InW, InW, OutW);
                if (PadR) ZeroBuffer2D(pOut + PadT*OutW+PadL+InW, PadR*InH,  PadR, OutW, PadValChar, PadValV2, PadValV4);
                if (PadB) ZeroBuffer  (pOut + (PadT+InH)*OutW,    OutW*PadB,             PadValChar, PadValV2, PadValV4);
        }
	gap_waitbarrier(0);
}

void CNN_PadCHW_uint8(CNN_Padding_Arg_T *Arg)

{
        unsigned char * In  = (unsigned char *) Arg->In;
        unsigned char * Out = (unsigned char *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	unsigned char PadValChar = (unsigned char) Arg->PadValueI;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        C = ChunkSize(Features), F = Min(CoreId*C, Features), L = Min(Features, F+C);
        for (unsigned int c=F; c<L; c++) {
                unsigned char *pIn  = In  + InH*InW*c;
                unsigned char *pOut = Out + OutH*OutW*c;
                if (PadT) ZeroBuffer  (pOut,                      OutW*PadT,             PadValChar, PadValV2, PadValV4);
                if (PadL) ZeroBuffer2D(pOut + PadT*OutW,          PadL*InH,  PadL, OutW, PadValChar, PadValV2, PadValV4);
                Copy2DOut(pOut + PadT*OutW + PadL, pIn, InH*InW, InW, OutW);
                if (PadR) ZeroBuffer2D(pOut + PadT*OutW+PadL+InW, PadR*InH,  PadR, OutW, PadValChar, PadValV2, PadValV4);
                if (PadB) ZeroBuffer  (pOut + (PadT+InH)*OutW,    OutW*PadB,             PadValChar, PadValV2, PadValV4);
        }
	gap_waitbarrier(0);
}

void CNN_PadHWC_int16(CNN_Padding_Arg_T *Arg)

{
        signed short * In  = (signed short *) Arg->In;
        signed short * Out = (signed short *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	signed short PadValShort = (signed short) Arg->PadValueI;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        if (PadT) {
                /* Pad Top */
                PadSize = Features*PadT*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferShort(Out, F, Iter, PadValShort, PadValV2);
        }

        if (PadL) {
                /* Pad Left */
                ParZeroBufferShort2D(Out + Features*PadT*OutW, PadL*Features*InH, PadL*Features, Features*OutW, PadValShort, PadValV2, CoreId);
        }

        /* Central part */
        ParCopy2DOut((char *) (Out + Features*(PadT*OutW+PadL)), (char *) In, 2*InH*InW*Features, 2*InW*Features, 2*OutW*Features, CoreId);

        if (PadR) {
                /* Pad Right */
                ParZeroBufferShort2D(Out + Features*(PadT*OutW+PadL+InW), PadR*Features*InH, PadR*Features, Features*OutW, PadValShort, PadValV2, CoreId);
        }

        if (PadB) {
                /* Pad Bottom */
                PadSize = Features*PadB*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferShort(Out + Features*((PadT+InH)*OutW), F, Iter, PadValShort, PadValV2);
        }

	gap_waitbarrier(0);
}


void CNN_PadHWC_uint16(CNN_Padding_Arg_T *Arg)

{
        unsigned short * In  = (unsigned short *) Arg->In;
        unsigned short * Out = (unsigned short *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	unsigned short PadValShort = (unsigned short) Arg->PadValueI;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        if (PadT) {
                /* Pad Top */
                PadSize = Features*PadT*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferShort(Out, F, Iter, PadValShort, PadValV2);
        }

        if (PadL) {
                /* Pad Left */
                ParZeroBufferShort2D(Out + Features*PadT*OutW, PadL*Features*InH, PadL*Features, Features*OutW, PadValShort, PadValV2, CoreId);
        }

        /* Central part */
        ParCopy2DOut((char *) (Out + Features*(PadT*OutW+PadL)), (char *) In, 2*InH*InW*Features, 2*InW*Features, 2*OutW*Features, CoreId);

        if (PadR) {
                /* Pad Right */
                ParZeroBufferShort2D(Out + Features*(PadT*OutW+PadL+InW), PadR*Features*InH, PadR*Features, Features*OutW, PadValShort, PadValV2, CoreId);
        }

        if (PadB) {
                /* Pad Bottom */
                PadSize = Features*PadB*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferShort(Out + Features*((PadT+InH)*OutW), F, Iter, PadValShort, PadValV2);
        }

	gap_waitbarrier(0);
}


void CNN_PadCHW_int16(CNN_Padding_Arg_T *Arg)

{
        signed short * In  = (signed short *) Arg->In;
        signed short * Out = (signed short *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	signed short PadValShort = (signed short) Arg->PadValueI;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        C = ChunkSize(Features), F = Min(CoreId*C, Features), L = Min(Features, F+C);
        for (unsigned int c=F; c<L; c++) {
                signed short *pIn  = In  + InH*InW*c;
                signed short *pOut = Out + OutH*OutW*c;
                if (PadT) ZeroBufferShort  (pOut,                      OutW*PadT,             PadValShort, PadValV2);
                if (PadL) ZeroBufferShort2D(pOut + PadT*OutW,          PadL*InH,  PadL, OutW, PadValShort, PadValV2);
                Copy2DOut((char *) (pOut + PadT*OutW + PadL), (char *) pIn, 2*InH*InW, 2*InW, 2*OutW);
                if (PadR) ZeroBufferShort2D(pOut + PadT*OutW+PadL+InW, PadR*InH,  PadR, OutW, PadValShort, PadValV2);
                if (PadB) ZeroBufferShort  (pOut + (PadT+InH)*OutW,    OutW*PadB,             PadValShort, PadValV2);
        }
	gap_waitbarrier(0);
}

void CNN_PadCHW_uint16(CNN_Padding_Arg_T *Arg)

{
        unsigned short * In  = (unsigned short *) Arg->In;
        unsigned short * Out = (unsigned short *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	unsigned short PadValShort = (unsigned short) Arg->PadValueI;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        C = ChunkSize(Features), F = Min(CoreId*C, Features), L = Min(Features, F+C);
        for (unsigned int c=F; c<L; c++) {
                unsigned short *pIn  = In  + InH*InW*c;
                unsigned short *pOut = Out + OutH*OutW*c;
                if (PadT) ZeroBufferShort  (pOut,                      OutW*PadT,             PadValShort, PadValV2);
                if (PadL) ZeroBufferShort2D(pOut + PadT*OutW,          PadL*InH,  PadL, OutW, PadValShort, PadValV2);
                Copy2DOut((char *) (pOut + PadT*OutW + PadL), (char *) pIn, 2*InH*InW, 2*InW, 2*OutW);
                if (PadR) ZeroBufferShort2D(pOut + PadT*OutW+PadL+InW, PadR*InH,  PadR, OutW, PadValShort, PadValV2);
                if (PadB) ZeroBufferShort  (pOut + (PadT+InH)*OutW,    OutW*PadB,             PadValShort, PadValV2);
        }
	gap_waitbarrier(0);
}

void CNN_PadHWC_fp16(CNN_Padding_Arg_T *Arg)

{
        F16 * In  = (F16 *) Arg->In;
        F16 * Out = (F16 *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	F16 PadValF16 = (F16) Arg->PadValueF;
	F16V PadValV2 = (F16V) { PadValF16, PadValF16 };
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        if (PadT) {
                /* Pad Top */
                PadSize = Features*PadT*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferF16(Out, F, Iter, PadValF16, PadValV2);
        }

        if (PadL) {
                /* Pad Left */
                ParZeroBufferF162D(Out + Features*PadT*OutW, PadL*Features*InH, PadL*Features, Features*OutW, PadValF16, PadValV2, CoreId);
        }

        /* Central part */
        ParCopy2DOut((char *) (Out + Features*(PadT*OutW+PadL)), (char *) In, 2*InH*InW*Features, 2*InW*Features, 2*OutW*Features, CoreId);

        if (PadR) {
                /* Pad Right */
                ParZeroBufferF162D(Out + Features*(PadT*OutW+PadL+InW), PadR*Features*InH, PadR*Features, Features*OutW, PadValF16, PadValV2, CoreId);
        }

        if (PadB) {
                /* Pad Bottom */
                PadSize = Features*PadB*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferF16(Out + Features*((PadT+InH)*OutW), F, Iter, PadValF16, PadValV2);
        }

	gap_waitbarrier(0);
}

void CNN_PadHWC_f16(CNN_Padding_Arg_T *Arg)

{
        f16 * In  = (f16 *) Arg->In;
        f16 * Out = (f16 *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	f16 PadValf16 = (f16) Arg->PadValueF;
	v2h PadValV2 = (v2h) { PadValf16, PadValf16 };
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        if (PadT) {
                /* Pad Top */
                PadSize = Features*PadT*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferf16(Out, F, Iter, PadValf16, PadValV2);
        }

        if (PadL) {
                /* Pad Left */
                ParZeroBufferf162D(Out + Features*PadT*OutW, PadL*Features*InH, PadL*Features, Features*OutW, PadValf16, PadValV2, CoreId);
        }

        /* Central part */
        ParCopy2DOut((char *) (Out + Features*(PadT*OutW+PadL)), (char *) In, 2*InH*InW*Features, 2*InW*Features, 2*OutW*Features, CoreId);

        if (PadR) {
                /* Pad Right */
                ParZeroBufferf162D(Out + Features*(PadT*OutW+PadL+InW), PadR*Features*InH, PadR*Features, Features*OutW, PadValf16, PadValV2, CoreId);
        }

        if (PadB) {
                /* Pad Bottom */
                PadSize = Features*PadB*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferf16(Out + Features*((PadT+InH)*OutW), F, Iter, PadValf16, PadValV2);
        }

	gap_waitbarrier(0);
}

void CNN_PadHWC_f16a(CNN_Padding_Arg_T *Arg)

{
        f16a * In  = (f16a *) Arg->In;
        f16a * Out = (f16a *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	f16a PadValf16a = (f16a) Arg->PadValueF;
	v2ah PadValV2 = (v2ah) { PadValf16a, PadValf16a };
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        if (PadT) {
                /* Pad Top */
                PadSize = Features*PadT*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferf16a(Out, F, Iter, PadValf16a, PadValV2);
        }

        if (PadL) {
                /* Pad Left */
                ParZeroBufferf16a2D(Out + Features*PadT*OutW, PadL*Features*InH, PadL*Features, Features*OutW, PadValf16a, PadValV2, CoreId);
        }

        /* Central part */
        ParCopy2DOut((char *) (Out + Features*(PadT*OutW+PadL)), (char *) In, 2*InH*InW*Features, 2*InW*Features, 2*OutW*Features, CoreId);

        if (PadR) {
                /* Pad Right */
                ParZeroBufferf16a2D(Out + Features*(PadT*OutW+PadL+InW), PadR*Features*InH, PadR*Features, Features*OutW, PadValf16a, PadValV2, CoreId);
        }

        if (PadB) {
                /* Pad Bottom */
                PadSize = Features*PadB*OutW;
                C = ChunkSize(PadSize), F = Min(CoreId*C, PadSize), L = Min(PadSize, F+C);
                Iter = L-F;
                ParZeroBufferf16a(Out + Features*((PadT+InH)*OutW), F, Iter, PadValf16a, PadValV2);
        }

	gap_waitbarrier(0);
}

void CNN_PadCHW_fp16(CNN_Padding_Arg_T *Arg)

{
        F16 * In  = (F16 *) Arg->In;
        F16 * Out = (F16 *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	F16 PadValF16 = (F16) Arg->PadValueF;
	F16V PadValV2 = (F16V) { PadValF16, PadValF16 };
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        C = ChunkSize(Features), F = Min(CoreId*C, Features), L = Min(Features, F+C);
        for (unsigned int c=F; c<L; c++) {
                F16 *pIn  = In  + InH*InW*c;
                F16 *pOut = Out + OutH*OutW*c;
                if (PadT) ZeroBufferF16  (pOut,                      OutW*PadT,             PadValF16, PadValV2);
                if (PadL) ZeroBufferF162D(pOut + PadT*OutW,          PadL*InH,  PadL, OutW, PadValF16, PadValV2);
                Copy2DOut((char *) (pOut + PadT*OutW + PadL), (char *) pIn, 2*InH*InW, 2*InW, 2*OutW);
                if (PadR) ZeroBufferF162D(pOut + PadT*OutW+PadL+InW, PadR*InH,  PadR, OutW, PadValF16, PadValV2);
                if (PadB) ZeroBufferF16  (pOut + (PadT+InH)*OutW,    OutW*PadB,             PadValF16, PadValV2);
        }
	gap_waitbarrier(0);
}

void CNN_PadCHW_f16(CNN_Padding_Arg_T *Arg)

{
        f16 * In  = (f16 *) Arg->In;
        f16 * Out = (f16 *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	f16 PadValf16 = (f16) Arg->PadValueF;
	v2h PadValV2  = (v2h) { PadValf16, PadValf16 };
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        C = ChunkSize(Features), F = Min(CoreId*C, Features), L = Min(Features, F+C);
        for (unsigned int c=F; c<L; c++) {
                f16 *pIn  = In  + InH*InW*c;
                f16 *pOut = Out + OutH*OutW*c;
                if (PadT) ZeroBufferf16  (pOut,                      OutW*PadT,             PadValf16, PadValV2);
                if (PadL) ZeroBufferf162D(pOut + PadT*OutW,          PadL*InH,  PadL, OutW, PadValf16, PadValV2);
                Copy2DOut((char *) (pOut + PadT*OutW + PadL), (char *) pIn, 2*InH*InW, 2*InW, 2*OutW);
                if (PadR) ZeroBufferf162D(pOut + PadT*OutW+PadL+InW, PadR*InH,  PadR, OutW, PadValf16, PadValV2);
                if (PadB) ZeroBufferf16  (pOut + (PadT+InH)*OutW,    OutW*PadB,             PadValf16, PadValV2);
        }
	gap_waitbarrier(0);
}


void CNN_PadCHW_f16a(CNN_Padding_Arg_T *Arg)

{
        f16a * In  = (f16a *) Arg->In;
        f16a * Out = (f16a *) Arg->Out;
        int Features = Arg->Features;
        v4s Pad = Arg->Pad;
        int PadL = Pad[0], PadR = Pad[1], PadT = Pad[2], PadB = Pad[3];
        int InH = Arg->H, OutH = InH + PadT + PadB;
        int InW = Arg->W, OutW = InW + PadL + PadR;

	f16a PadValf16a = (f16a) Arg->PadValueF;
	v2ah PadValV2  = (v2ah) { PadValf16a, PadValf16a };
	unsigned int CoreId = gap_coreid();
        unsigned int PadSize, C, F, L, Iter;

        C = ChunkSize(Features), F = Min(CoreId*C, Features), L = Min(Features, F+C);
        for (unsigned int c=F; c<L; c++) {
                f16a *pIn  = In  + InH*InW*c;
                f16a *pOut = Out + OutH*OutW*c;
                if (PadT) ZeroBufferf16a  (pOut,                      OutW*PadT,             PadValf16a, PadValV2);
                if (PadL) ZeroBufferf16a2D(pOut + PadT*OutW,          PadL*InH,  PadL, OutW, PadValf16a, PadValV2);
                Copy2DOut((char *) (pOut + PadT*OutW + PadL), (char *) pIn, 2*InH*InW, 2*InW, 2*OutW);
                if (PadR) ZeroBufferf16a2D(pOut + PadT*OutW+PadL+InW, PadR*InH,  PadR, OutW, PadValf16a, PadValV2);
                if (PadB) ZeroBufferf16a  (pOut + (PadT+InH)*OutW,    OutW*PadB,             PadValf16a, PadValV2);
        }
	gap_waitbarrier(0);
}

void CNN_CopyDMA(void *__restrict__ In, void *__restrict__ Out, void *__restrict__ BufferL1, unsigned int Size)

{
	AT_L2_EVENT _DmaEvt1, *DmaEvt1 = &_DmaEvt1;
	AT_L2_EVENT _DmaEvt2, *DmaEvt2 = &_DmaEvt2;

	AT_L2_COPY(0, ((AT_L2_EXT_ADDR_TYPE) In),  ((AT_L2_INT_ADDR_TYPE) BufferL1), Size/2, 0, DmaEvt1);
	AT_L2_WAIT(0, DmaEvt1);
	AT_L2_COPY(0, ((AT_L2_EXT_ADDR_TYPE) In+Size/2),  ((AT_L2_INT_ADDR_TYPE) BufferL1+Size/2), Size/2, 0, DmaEvt1);
	AT_L2_COPY(0, ((AT_L2_EXT_ADDR_TYPE) Out), ((AT_L2_INT_ADDR_TYPE) BufferL1), Size/2, 1, DmaEvt2);
	AT_L2_WAIT(0, DmaEvt1);
	AT_L2_WAIT(0, DmaEvt2);
	AT_L2_COPY(0, ((AT_L2_EXT_ADDR_TYPE) Out+Size/2), ((AT_L2_INT_ADDR_TYPE) BufferL1+Size/2), Size/2, 1, DmaEvt1);
	AT_L2_WAIT(0, DmaEvt1);
}

void CNN_Copy_UDMA(KerCopy_void_T *Arg)

{
	AT_UDMA_MEMCPY_L2_L2(Arg->In, Arg->Out, Arg->N);
}

void CNN_Repeat_void(KerRepeat_void_T *Arg)

{
	char *__restrict__ In = (char *__restrict__)Arg->In;
	char *__restrict__ Out = (char *__restrict__)Arg->Out;
	int NRepeat = (int)Arg->NRepeat;
	int NTile = (int)Arg->NTile;
	for (int i = 0; i < NRepeat; i++)
	{
		ParCopy(Out + i * NTile, In, NTile, gap_coreid());
	}
	gap_waitbarrier(0);
}

void CNN_Concat_Width(CNN_Concat_Width_Arg_T *Arg)
{
	char *__restrict__ In1 = (char *__restrict__)Arg->In1;
	char *__restrict__ In2 = (char *__restrict__)Arg->In2;
	char *__restrict__ In3 = (char *__restrict__)Arg->In3;
	char *__restrict__ In4 = (char *__restrict__)Arg->In4;
	char *__restrict__ Out = (char *__restrict__)Arg->Out;
	int DataSize = (int)Arg->DataSize;
	int H = (int)Arg->H;
	int W1 = (int)Arg->W1 * DataSize;
	int W2 = (int)Arg->W2 * DataSize;
	int W3 = (int)Arg->W3 * DataSize;
	int W4 = (int)Arg->W4 * DataSize;
	int Wo = W1 + W2 + W3 + W4;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(H), First = Min(Chunk * CoreId, H), Last = Min(First + Chunk, H);

	for (int h = First; h < Last; h++)
	{
		Copy(Out + h * Wo, In1 + h * W1, W1);
		Copy(Out + h * Wo + W1, In2 + h * W2, W2);
		if (W3)
			Copy(Out + h * Wo + W1 + W2, In3 + h * W3, W3);
		if (W4)
			Copy(Out + h * Wo + W1 + W2 + W3, In4 + h * W4, W4);
	}
	gap_waitbarrier(0);
}

void CNN_Concat_Width3(CNN_Concat_Width_Arg_T *Arg)
{
	char *__restrict__ In1 = (char *__restrict__)Arg->In1;
	char *__restrict__ In2 = (char *__restrict__)Arg->In2;
	char *__restrict__ In3 = (char *__restrict__)Arg->In3;
	char *__restrict__ In4 = (char *__restrict__)Arg->In4;
	char *__restrict__ Out = (char *__restrict__)Arg->Out;
	int DataSize = (int)Arg->DataSize;
	int H = (int)Arg->H;
	int W1 = (int) 3;
	int W2 = (int) 3;
	int W3 = (int) 3;
	int W4 = (int) 3;
	int Wo = W1 + W2 + W3 + W4;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(H), First = Min(Chunk * CoreId, H), Last = Min(First + Chunk, H);

	for (int h = First; h < Last; h++)
	{
		Copy3(Out + h * Wo, In1 + h * W1);
		Copy3(Out + h * Wo + W1, In2 + h * W2);
		if (W3)
			Copy3(Out + h * Wo + W1 + W2, In3 + h * W3);
		if (W4)
			Copy3(Out + h * Wo + W1 + W2 + W3, In4 + h * W4);
	}
	gap_waitbarrier(0);
}

void CNN_Split_Width(CNN_Split_Width_Arg_T *Arg)
{
	char *__restrict__ In = (char *__restrict__)Arg->In;
	char *__restrict__ Out1 = (char *__restrict__)Arg->Out1;
	char *__restrict__ Out2 = (char *__restrict__)Arg->Out2;
	char *__restrict__ Out3 = (char *__restrict__)Arg->Out3;
	char *__restrict__ Out4 = (char *__restrict__)Arg->Out4;
	int DataSize = (int)Arg->DataSize;
	int H = (int)Arg->H;
	int W1 = (int)Arg->W1 * DataSize;
	int W2 = (int)Arg->W2 * DataSize;
	int W3 = (int)Arg->W3 * DataSize;
	int W4 = (int)Arg->W4 * DataSize;
	int Wi = W1 + W2 + W3 + W4;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(H), First = Min(Chunk * CoreId, H), Last = Min(First + Chunk, H);

	for (int h = First; h < Last; h++)
	{
		Copy(Out1 + h * W1, In + h * Wi, W1);
		Copy(Out2 + h * W2, In + h * Wi + W1, W2);
		if (W3)
			Copy(Out3 + h * W3, In + h * Wi + W1 + W2, W3);
		if (W4)
			Copy(Out4 + h * W4, In + h * Wi + W1 + W2 + W3, W4);
	}
	gap_waitbarrier(0);
}

void CNN_Split_Width3(CNN_Split_Width_Arg_T *Arg)
{
	char *__restrict__ In = (char *__restrict__)Arg->In;
	char *__restrict__ Out1 = (char *__restrict__)Arg->Out1;
	char *__restrict__ Out2 = (char *__restrict__)Arg->Out2;
	char *__restrict__ Out3 = (char *__restrict__)Arg->Out3;
	char *__restrict__ Out4 = (char *__restrict__)Arg->Out4;
	int DataSize = (int)Arg->DataSize;
	int H = (int)Arg->H;
	int W1 = (int) 3;
	int W2 = (int) 3;
	int W3 = (int) 3;
	int W4 = (int) 3;
	int Wi = W1 + W2 + W3 + W4;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(H), First = Min(Chunk * CoreId, H), Last = Min(First + Chunk, H);

	for (int h = First; h < Last; h++)
	{
		Copy3(Out1 + h * W1, In + h * Wi);
		Copy3(Out2 + h * W2, In + h * Wi + W1);
		if (W3)
			Copy3(Out3 + h * W3, In + h * Wi + W1 + W2);
		if (W4)
			Copy3(Out4 + h * W4, In + h * Wi + W1 + W2 + W3);
	}
	gap_waitbarrier(0);
}

void CNN_ParConcat_Width(CNN_Concat_Width_Arg_T *Arg)
{
	char *__restrict__ In1 = (char *__restrict__)Arg->In1;
	char *__restrict__ In2 = (char *__restrict__)Arg->In2;
	char *__restrict__ In3 = (char *__restrict__)Arg->In3;
	char *__restrict__ In4 = (char *__restrict__)Arg->In4;
	char *__restrict__ Out = (char *__restrict__)Arg->Out;
	int DataSize = (int)Arg->DataSize;
	int H = (int)Arg->H;
	int W1 = (int)Arg->W1 * DataSize;
	int W2 = (int)Arg->W2 * DataSize;
	int W3 = (int)Arg->W3 * DataSize;
	int W4 = (int)Arg->W4 * DataSize;
	int Wo = W1 + W2 + W3 + W4;
	unsigned int CoreId = gap_coreid();

	for (int h = 0; h < H; h++)
	{
		ParCopy(Out + h * Wo, In1 + h * W1, W1, CoreId);
		ParCopy(Out + h * Wo + W1, In2 + h * W2, W2, CoreId);
		if (W3)
			ParCopy(Out + h * Wo + W1 + W2, In3 + h * W3, W3, CoreId);
		if (W4)
			ParCopy(Out + h * Wo + W1 + W2 + W3, In4 + h * W4, W4, CoreId);
	}
	gap_waitbarrier(0);
}

void CNN_ParSplit_Width(CNN_Split_Width_Arg_T *Arg)
{
	char *__restrict__ In = (char *__restrict__)Arg->In;
	char *__restrict__ Out1 = (char *__restrict__)Arg->Out1;
	char *__restrict__ Out2 = (char *__restrict__)Arg->Out2;
	char *__restrict__ Out3 = (char *__restrict__)Arg->Out3;
	char *__restrict__ Out4 = (char *__restrict__)Arg->Out4;
	int DataSize = (int)Arg->DataSize;
	int H = (int)Arg->H;
	int W1 = (int)Arg->W1 * DataSize;
	int W2 = (int)Arg->W2 * DataSize;
	int W3 = (int)Arg->W3 * DataSize;
	int W4 = (int)Arg->W4 * DataSize;
	int Wi = W1 + W2 + W3 + W4;
	unsigned int CoreId = gap_coreid();

	for (int h = 0; h < H; h++)
	{
		ParCopy(Out1 + h * W1, In + h * Wi, W1, CoreId);
		ParCopy(Out2 + h * W2, In + h * Wi + W1, W2, CoreId);
		if (W3)
			ParCopy(Out3 + h * W3, In + h * Wi + W1 + W2, W3, CoreId);
		if (W4)
			ParCopy(Out4 + h * W4, In + h * Wi + W1 + W2 + W3, W4, CoreId);
	}
	gap_waitbarrier(0);
}

/* Matrix transposition */

static void CNN_Transpose_Body_fps(
    signed char *__restrict__ In,
    signed char *__restrict__ Out,
    unsigned int W,
    unsigned int Wo_F,
    unsigned int Wo_L,
    unsigned int H,
    unsigned int Ho_F,
    unsigned int Ho_L)

{
	int IterL = Ho_L - Ho_F;
	int IterW = Wo_L - Wo_F;
	for (int l = 0; l < IterL / 4; l++)
	{
		v4s *pV0 = (v4s *)(In + (Ho_F + 4 * l + 0) * W + Wo_F);
		v4s *pV1 = (v4s *)(In + (Ho_F + 4 * l + 1) * W + Wo_F);
		v4s *pV2 = (v4s *)(In + (Ho_F + 4 * l + 2) * W + Wo_F);
		v4s *pV3 = (v4s *)(In + (Ho_F + 4 * l + 3) * W + Wo_F);
		signed char *pO = (Out + Ho_F + 4 * l + Wo_F * H);
		for (int c = 0; c < IterW / 4; c++)
		{
			v4s X, Y;
			v4s A = pV0[c], B = pV1[c], C = pV2[c], D = pV3[c];
			v4s rA, rB, rC, rD;

			X = __builtin_shuffle(A, B, (v4s){0, 4, 1, 5});
			Y = __builtin_shuffle(C, D, (v4s){0, 4, 1, 5});
			rA = __builtin_shuffle(X, Y, (v4s){0, 1, 4, 5});
			rB = __builtin_shuffle(X, Y, (v4s){2, 3, 6, 7});

			X = __builtin_shuffle(A, B, (v4s){2, 6, 3, 7});
			Y = __builtin_shuffle(C, D, (v4s){2, 6, 3, 7});
			rC = __builtin_shuffle(X, Y, (v4s){0, 1, 4, 5});
			rD = __builtin_shuffle(X, Y, (v4s){2, 3, 6, 7});

			*((v4s *)(pO + (4 * c + 0) * H)) = rA;
			*((v4s *)(pO + (4 * c + 1) * H)) = rB;
			*((v4s *)(pO + (4 * c + 2) * H)) = rC;
			*((v4s *)(pO + (4 * c + 3) * H)) = rD;
		}
		for (int c = 4 * (IterW / 4); c < IterW; c++)
		{
			int X0 = In[(Ho_F + 4 * l + 0) * W + (Wo_F + c)], X1 = In[(Ho_F + 4 * l + 1) * W + (Wo_F + c)], X2 = In[(Ho_F + 4 * l + 2) * W + (Wo_F + c)], X3 = In[(Ho_F + 4 * l + 3) * W + (Wo_F + c)];
			Out[Ho_F + 4 * l + 0 + (Wo_F + c) * H] = X0;
			Out[Ho_F + 4 * l + 1 + (Wo_F + c) * H] = X1;
			Out[Ho_F + 4 * l + 2 + (Wo_F + c) * H] = X2;
			Out[Ho_F + 4 * l + 3 + (Wo_F + c) * H] = X3;
		}
	}
	for (int l = 4 * (IterL / 4); l < IterL; l++)
	{
		for (int c = 0; c < IterW / 2; c++)
		{
			signed char X0 = In[(Ho_F + l) * W + Wo_F + 2 * c + 0], X1 = In[(Ho_F + l) * W + Wo_F + 2 * c + 1];
			Out[Ho_F + l + (Wo_F + 2 * c + 0) * H] = X0;
			Out[Ho_F + l + (Wo_F + 2 * c + 1) * H] = X1;
		}
		if (IterW & 0x1)
			Out[Ho_F + l + (Wo_L - 1) * H] = In[(Ho_F + l) * W + Wo_L - 1];
	}
}

static void CNN_Transpose_Body_fp(
    short int *__restrict__ In,
    short int *__restrict__ Out,
    unsigned int W,
    unsigned int Wo_F,
    unsigned int Wo_L,
    unsigned int H,
    unsigned int Ho_F,
    unsigned int Ho_L)

{
	int IterL = Ho_L - Ho_F;
	int IterW = Wo_L - Wo_F;
	for (int l = 0; l < IterL / 2; l++)
	{
		v2s *pV0 = (v2s *)(In + (Ho_F + 2 * l + 0) * W + Wo_F);
		v2s *pV1 = (v2s *)(In + (Ho_F + 2 * l + 1) * W + Wo_F);
		short int *pO = (Out + Ho_F + 2 * l + Wo_F * H);
		for (int c = 0; c < IterW / 2; c++)
		{
			v2s A = pV0[c], B = pV1[c];
			v2s rA, rB;
			rA = __builtin_shuffle(A, B, (v2s){0, 2});
			rB = __builtin_shuffle(A, B, (v2s){1, 3});
			*((v2s *)(pO + (2 * c + 0) * H)) = rA;
			*((v2s *)(pO + (2 * c + 1) * H)) = rB;
		}
		if (IterW & 0x1)
		{
			int c = IterW - 1;
			int X0 = In[(Ho_F + 2 * l + 0) * W + (Wo_F + c)], X1 = In[(Ho_F + 2 * l + 1) * W + (Wo_F + c)];
			Out[Ho_F + 2 * l + 0 + (Wo_F + c) * H] = X0;
			Out[Ho_F + 2 * l + 1 + (Wo_F + c) * H] = X1;
		}
	}
	if (IterL & 0x1)
	{
		int l = IterL - 1;
		for (int c = 0; c < IterW / 2; c++)
		{
			int X0 = In[(Ho_F + l) * W + Wo_F + 2 * c + 0], X1 = In[(Ho_F + l) * W + Wo_F + 2 * c + 1];
			Out[Ho_F + l + (Wo_F + 2 * c + 0) * H] = X0;
			Out[Ho_F + l + (Wo_F + 2 * c + 1) * H] = X1;
		}
		if (IterW & 0x1)
			Out[Ho_F + l + (Wo_L - 1) * H] = In[(Ho_F + l) * W + Wo_L - 1];
	}
}

static void CNN_TransposeSxSy_Body_fp(
    short int *__restrict__ In,
    short int *__restrict__ Out,
    unsigned int W,
    unsigned int Wo_F,
    unsigned int Wo_L,
    unsigned int Ho,
    unsigned int Ho_F,
    unsigned int Ho_L,
    unsigned int Sx,
    unsigned int Sy)
{
	for (int l = Ho_F; l < Ho_L; l++)
	{
		int IterW = Wo_L - Wo_F;
		for (int c = 0; c < IterW / 2; c++)
		{
			short int X0 = In[Sy * l * W + Sx * (Wo_F + 2 * c + 0)], X1 = In[Sy * l * W + Sx * (Wo_F + 2 * c + 1)];
			Out[l + (Wo_F + 2 * c + 0) * Ho] = X0;
			Out[l + (Wo_F + 2 * c + 1) * Ho] = X1;
		}
		if (IterW & 0x1)
			Out[l + (Wo_L - 1) * Ho] = In[Sy * l * W + Sx * (Wo_L - 1)];
	}
}

static void CNN_Transpose2_Body_fps(
    signed char *__restrict__ In,
    signed char *__restrict__ Out,
    unsigned int W,
    unsigned int Wo_F,
    unsigned int Wo_L,
    unsigned int H,
    unsigned int Ho_F,
    unsigned int Ho_L)
{
	for (int l = Ho_F; l < Ho_L; l++)
	{
		int IterW = Wo_L - Wo_F;
		for (int c = 0; c < IterW / 2; c++)
		{
			signed char X0 = In[l * W + Wo_F + 2 * c + 0], X1 = In[l * W + Wo_F + 2 * c + 1];
			Out[l + (Wo_F + 2 * c + 0) * H] = X0;
			Out[l + (Wo_F + 2 * c + 1) * H] = X1;
		}
		if (IterW & 0x1)
			Out[l + (Wo_L - 1) * H] = In[l * W + Wo_L - 1];
	}
}

static void CNN_TransposeSxSy_Body_fps(
    signed char *__restrict__ In,
    signed char *__restrict__ Out,
    unsigned int W,
    unsigned int Wo_F,
    unsigned int Wo_L,
    unsigned int Ho,
    unsigned int Ho_F,
    unsigned int Ho_L,
    unsigned int Sx,
    unsigned int Sy)
{
	for (int l = Ho_F; l < Ho_L; l++)
	{
		int IterW = Wo_L - Wo_F;
		for (int c = 0; c < IterW / 2; c++)
		{
			signed char X0 = In[Sy * l * W + Sx * (Wo_F + 2 * c + 0)], X1 = In[Sy * l * W + Sx * (Wo_F + 2 * c + 1)];
			Out[l + (Wo_F + 2 * c + 0) * Ho] = X0;
			Out[l + (Wo_F + 2 * c + 1) * Ho] = X1;
		}
		if (IterW & 0x1)
			Out[l + (Wo_L - 1) * Ho] = In[Sy * l * W + Sx * (Wo_L - 1)];
	}
}

void CNN_ParTranspose_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Feat);
	unsigned int First = Chunk * CoreId;
	unsigned int Last = Min(First + Chunk, Feat);

	for (int f = First; f < Last; f++)
		CNN_Transpose_Body_fp(In + W * H * f, Out + W * H * f, W, 0, W, H, 0, H);
	gap_waitbarrier(0);
}

void CNN_ParTransposeSxSy_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat;
	unsigned int Sx = Arg->Sx;
	unsigned int Sy = Arg->Sy;
	unsigned int Wo = (W + Sx - 1) / Sx;
	unsigned int Ho = (H + Sy - 1) / Sy;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Feat);
	unsigned int First = Chunk * CoreId;
	unsigned int Last = Min(First + Chunk, Feat);

	for (int f = First; f < Last; f++)
		CNN_TransposeSxSy_Body_fp(In + W * H * f, Out + Wo * Ho * f, W, 0, Wo, Ho, 0, Ho, Sx, Sy);
	gap_waitbarrier(0);
}

void CNN_ParTranspose_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Feat);
	unsigned int First = Chunk * CoreId;
	unsigned int Last = Min(First + Chunk, Feat);

	for (int f = First; f < Last; f++)
		CNN_Transpose_Body_fps(In + W * H * f, Out + W * H * f, W, 0, W, H, 0, H);
	gap_waitbarrier(0);
}

void CNN_ParTransposeSxSy_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat;
	unsigned int Sx = Arg->Sx;
	unsigned int Sy = Arg->Sy;
	unsigned int Wo = (W + Sx - 1) / Sx;
	unsigned int Ho = (H + Sy - 1) / Sy;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Feat);
	unsigned int First = Chunk * CoreId;
	unsigned int Last = Min(First + Chunk, Feat);

	for (int f = First; f < Last; f++)
		CNN_TransposeSxSy_Body_fps(In + W * H * f, Out + Wo * Ho * f, W, 0, Wo, Ho, 0, Ho, Sx, Sy);
	gap_waitbarrier(0);
}

void CNN_Transpose_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Wo_F, Wo_L, Ho_F, Ho_L;
	unsigned int Feat = Arg->Feat;
	unsigned int Chunk, CoreId = gap_coreid();

	if (H > W)
	{
		/* Tile horizontally */
		Chunk = ChunkSize(H);
		Ho_F = Chunk * CoreId;
		Ho_L = Min(Ho_F + Chunk, H);
		Wo_F = 0;
		Wo_L = W;
	}
	else
	{
		/* Tile vertically */
		Chunk = ChunkSize(W);
		Wo_F = Chunk * CoreId;
		Wo_L = Min(Wo_F + Chunk, W);
		Ho_F = 0;
		Ho_L = H;
	}
	if (Wo_F < Wo_L && Ho_F < Ho_L)
	{
		for (int f = 0; f < Feat; f++)
			CNN_Transpose_Body_fp(In + W * H * f, Out + W * H * f, W, Wo_F, Wo_L, H, Ho_F, Ho_L);
	}
	gap_waitbarrier(0);
}

void CNN_TransposeSxSy_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Wo_F, Wo_L, Ho_F, Ho_L;
	unsigned int Sx = Arg->Sx;
	unsigned int Sy = Arg->Sy;
	unsigned int Wo = (W + Sx - 1) / Sx;
	unsigned int Ho = (H + Sy - 1) / Sy;
	unsigned int Feat = Arg->Feat;
	unsigned int Chunk, CoreId = gap_coreid();

	if (Ho > Wo)
	{
		/* Tile horizontally */
		Chunk = ChunkSize(Ho);
		Ho_F = Chunk * CoreId;
		Ho_L = Min(Ho_F + Chunk, Ho);
		Wo_F = 0;
		Wo_L = Wo;
	}
	else
	{
		/* Tile vertically */
		Chunk = ChunkSize(Wo);
		Wo_F = Chunk * CoreId;
		Wo_L = Min(Wo_F + Chunk, Wo);
		Ho_F = 0;
		Ho_L = Ho;
	}
	if (Wo_F < Wo_L && Ho_F < Ho_L)
	{
		for (int f = 0; f < Feat; f++)
			CNN_TransposeSxSy_Body_fp(In + W * H * f, Out + Wo * Ho * f, W, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy);
	}
	gap_waitbarrier(0);
}

void CNN_Transpose_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Wo_F, Wo_L, Ho_F, Ho_L;
	unsigned int Feat = Arg->Feat;
	unsigned int Chunk, CoreId = gap_coreid();

	if (H > W)
	{
		/* Tile horizontally */
		Chunk = ChunkSize(H);
		Ho_F = Chunk * CoreId;
		Ho_L = Min(Ho_F + Chunk, H);
		Wo_F = 0;
		Wo_L = W;
	}
	else
	{
		/* Tile vertically */
		Chunk = ChunkSize(W);
		Wo_F = Chunk * CoreId;
		Wo_L = Min(Wo_F + Chunk, W);
		Ho_F = 0;
		Ho_L = H;
	}
	if (Wo_F < Wo_L && Ho_F < Ho_L)
	{
		for (int f = 0; f < Feat; f++)
			CNN_Transpose_Body_fps(In + W * H * f, Out + W * H * f, W, Wo_F, Wo_L, H, Ho_F, Ho_L);
	}
	gap_waitbarrier(0);
}

void CNN_TransposeSxSy_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Wo_F, Wo_L, Ho_F, Ho_L;
	unsigned int Sx = Arg->Sx;
	unsigned int Sy = Arg->Sy;
	unsigned int Wo = (W + Sx - 1) / Sx;
	unsigned int Ho = (H + Sy - 1) / Sy;
	unsigned int Feat = Arg->Feat;
	unsigned int Chunk, CoreId = gap_coreid();

	if (Ho > Wo)
	{
		/* Tile horizontally */
		Chunk = ChunkSize(Ho);
		Ho_F = Chunk * CoreId;
		Ho_L = Min(Ho_F + Chunk, Ho);
		Wo_F = 0;
		Wo_L = Wo;
	}
	else
	{
		/* Tile vertically */
		Chunk = ChunkSize(Wo);
		Wo_F = Chunk * CoreId;
		Wo_L = Min(Wo_F + Chunk, Wo);
		Ho_F = 0;
		Ho_L = Ho;
	}
	if (Wo_F < Wo_L && Ho_F < Ho_L)
	{
		for (int f = 0; f < Feat; f++)
			CNN_TransposeSxSy_Body_fps(In + W * H * f, Out + Wo * Ho * f, W, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy);
	}
	gap_waitbarrier(0);
}

/* 3D Tensor permutations */

void CNN_MatPermCHW2CWH_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[c * H * W + (w + 0) * H + h] = V0;
				Out[c * H * W + (w + 1) * H + h] = V1;
			}
			if (W & 0x1)
				Out[c * H * W + (W - 1) * H + h] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2CWH_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[c * H * W + (w + 0) * H + h] = V0;
				Out[c * H * W + (w + 1) * H + h] = V1;
			}
			if (W & 0x1)
				Out[c * H * W + (W - 1) * H + h] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2HWC_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[h * W * C + (w + 0) * C + c] = V0;
				Out[h * W * C + (w + 1) * C + c] = V1;
			}
			if (W & 0x1)
				Out[h * W * C + (W - 1) * C + c] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2CHW_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[c * W * H + h * W + (w + 0)] = V0;
				Out[c * W * H + h * W + (w + 1)] = V1;
			}
			if (W & 0x1)
				Out[c * W * H + h * W + W - 1] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2WHC_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[(w + 0) * H * C + h * C + c] = V0;
				Out[(w + 1) * H * C + h * C + c] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * H * C + h * C + c] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2WHC_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[(w + 0) * H * C + h * C + c] = V0;
				Out[(w + 1) * H * C + h * C + c] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * H * C + h * C + c] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2WCH_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[(w + 0) * C * H + c * H + h] = V0;
				Out[(w + 1) * C * H + c * H + h] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * C * H + c * H + h] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2WCH_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[(w + 0) * C * H + c * H + h] = V0;
				Out[(w + 1) * C * H + c * H + h] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * C * H + c * H + h] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2HCW_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[h * C * W + c * W + (w + 0)] = V0;
				Out[h * C * W + c * W + (w + 1)] = V1;
			}
			if (W & 0x1)
				Out[h * C * W + c * W + (W - 1)] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2HCW_fp(KerMatTranspose_fp_T *Arg)

{
	short int *__restrict__ In = (short int *)Arg->In;
	short int *__restrict__ Out = (short int *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[h * C * W + c * W + (w + 0)] = V0;
				Out[h * C * W + c * W + (w + 1)] = V1;
			}
			if (W & 0x1)
				Out[h * C * W + c * W + (W - 1)] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2CWH_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[c * H * W + (w + 0) * H + h] = V0;
				Out[c * H * W + (w + 1) * H + h] = V1;
			}
			if (W & 0x1)
				Out[c * H * W + (W - 1) * H + h] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2CWH_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[c * H * W + (w + 0) * H + h] = V0;
				Out[c * H * W + (w + 1) * H + h] = V1;
			}
			if (W & 0x1)
				Out[c * H * W + (W - 1) * H + h] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2HWC_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[h * W * C + (w + 0) * C + c] = V0;
				Out[h * W * C + (w + 1) * C + c] = V1;
			}
			if (W & 0x1)
				Out[h * W * C + (W - 1) * C + c] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2CHW_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[c * W * H + h * W + (w + 0)] = V0;
				Out[c * W * H + h * W + (w + 1)] = V1;
			}
			if (W & 0x1)
				Out[c * W * H + h * W + W - 1] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2WHC_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[(w + 0) * H * C + h * C + c] = V0;
				Out[(w + 1) * H * C + h * C + c] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * H * C + h * C + c] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2WHC_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[(w + 0) * H * C + h * C + c] = V0;
				Out[(w + 1) * H * C + h * C + c] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * H * C + h * C + c] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2WCH_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[(w + 0) * C * H + c * H + h] = V0;
				Out[(w + 1) * C * H + c * H + h] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * C * H + c * H + h] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2WCH_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[(w + 0) * C * H + c * H + h] = V0;
				Out[(w + 1) * C * H + c * H + h] = V1;
			}
			if (W & 0x1)
				Out[(W - 1) * C * H + c * H + h] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermCHW2HCW_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);

	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[c * H * W + h * W + (w + 0)], V1 = In[c * H * W + h * W + (w + 1)];
				Out[h * C * W + c * W + (w + 0)] = V0;
				Out[h * C * W + c * W + (w + 1)] = V1;
			}
			if (W & 0x1)
				Out[h * C * W + c * W + (W - 1)] = In[c * H * W + h * W + W - 1];
		}
	}
	gap_waitbarrier(0);
}

void CNN_MatPermHWC2HCW_fps(KerMatTranspose_fp_T *Arg)

{
	signed char *__restrict__ In = (signed char *)Arg->In;
	signed char *__restrict__ Out = (signed char *)Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Feat = Arg->Feat, C = Feat;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Feat), First = Chunk * CoreId, Last = Min(First + Chunk, Feat);
	for (int c = First; c < Last; c++)
	{
		for (int h = 0; h < H; h++)
		{
			for (int w = 0; w < ((W / 2) * 2); w += 2)
			{
				int V0 = In[h * W * C + w * Feat + c], V1 = In[h * W * C + (w + 1) * Feat + c];
				Out[h * C * W + c * W + (w + 0)] = V0;
				Out[h * C * W + c * W + (w + 1)] = V1;
			}
			if (W & 0x1)
				Out[h * C * W + c * W + (W - 1)] = In[h * W * C + (W - 1) * Feat + c];
		}
	}
	gap_waitbarrier(0);
}

void CNN_NormRGB565_offset_fps(KerNormRGB565_fps_T *Arg)

{
	unsigned short *__restrict__ In = Arg->In;
	signed char *__restrict__ Out0 = Arg->Out0;
	signed char *__restrict__ Out1 = Arg->Out1;
	signed char *__restrict__ Out2 = Arg->Out2;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(H), First = Chunk * CoreId, Last = Min(First + Chunk, H);
	for (int h = First; h < Last; h++)
	{
		for (int w = 0; w < ((W / 4) * 4); w += 4)
		{
			int idx = h * W + w;
			int A0 = In[idx], A1 = In[idx + 1], A2 = In[idx + 2], A3 = In[idx + 3];
			v4s *V0 = (v4s *)&Out0[idx], *V1 = (v4s *)&Out1[idx], *V2 = (v4s *)&Out2[idx];
			*V0 = (v4s)gap_pack4(gap_bitextractu(A0, 5, 11), gap_bitextractu(A1, 5, 11), gap_bitextractu(A2, 5, 11), gap_bitextractu(A3, 5, 11));
			*V1 = (v4s)gap_pack4(gap_bitextractu(A0, 6, 5), gap_bitextractu(A1, 6, 5), gap_bitextractu(A2, 6, 5), gap_bitextractu(A3, 6, 5));
			*V2 = (v4s)gap_pack4(gap_bitextractu(A0, 5, 0), gap_bitextractu(A1, 5, 0), gap_bitextractu(A2, 5, 0), gap_bitextractu(A3, 5, 0));
			*V0 -= 16;
			*V1 -= 32;
			*V2 -= 16;
			*V0 = *V0 << 3;
			*V1 = *V1 << 2;
			*V2 = *V2 << 3;
		}
		int Left = W & 0x3;
		for (int i = W - Left; i < W; i++)
		{
			int V = In[h * W + i];
			Out0[h * W + i] = (((int)gap_bitextractu(V, 5, 11)) - 16) << 3;
			Out1[h * W + i] = (((int)gap_bitextractu(V, 6, 5)) - 32) << 2;
			Out2[h * W + i] = (((int)gap_bitextractu(V, 5, 0)) - 16) << 3;
		}
	}
	gap_waitbarrier(0);
}

void CNN_NormRGB565_shift_fps(KerNormRGB565_fps_T *Arg)

{
	unsigned short *__restrict__ In = Arg->In;
	signed char *__restrict__ Out0 = Arg->Out0;
	signed char *__restrict__ Out1 = Arg->Out1;
	signed char *__restrict__ Out2 = Arg->Out2;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(H), First = Chunk * CoreId, Last = Min(First + Chunk, H);

	for (int h = First; h < Last; h++)
	{
		for (int w = 0; w < ((W / 4) * 4); w += 4)
		{
			int idx = h * W + w;
			int A0 = In[idx], A1 = In[idx + 1], A2 = In[idx + 2], A3 = In[idx + 3];
			v4s *V0 = (v4s *)&Out0[idx], *V1 = (v4s *)&Out1[idx], *V2 = (v4s *)&Out2[idx];
			*V0 = (v4s)gap_pack4(gap_bitextractu(A0, 5, 11), gap_bitextractu(A1, 5, 11), gap_bitextractu(A2, 5, 11), gap_bitextractu(A3, 5, 11));
			*V1 = (v4s)gap_pack4(gap_bitextractu(A0, 6, 5), gap_bitextractu(A1, 6, 5), gap_bitextractu(A2, 6, 5), gap_bitextractu(A3, 6, 5));
			*V2 = (v4s)gap_pack4(gap_bitextractu(A0, 5, 0), gap_bitextractu(A1, 5, 0), gap_bitextractu(A2, 5, 0), gap_bitextractu(A3, 5, 0));
			*V0 = *V0 << 2;
			*V1 = *V1 << 1;
			*V2 = *V2 << 2;
		}
		int Left = W & 0x3;
		for (int i = W - Left; i < W; i++)
		{
			int V = In[h * W + i];
			Out0[h * W + i] = gap_bitextractu(V, 5, 11) << 2;
			Out1[h * W + i] = gap_bitextractu(V, 6, 5) << 1;
			Out2[h * W + i] = gap_bitextractu(V, 5, 0) << 2;
		}
	}
	gap_waitbarrier(0);
}

void CNN_NormRGB888_shift_fps(KerNormRGB888_fps_T *Arg)
{
	unsigned char *__restrict__ In = Arg->In;
	signed char *__restrict__ Out0 = Arg->Out0;
	signed char *__restrict__ Out1 = Arg->Out1;
	signed char *__restrict__ Out2 = Arg->Out2;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Sz = W * H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Sz), First = Min(Chunk * CoreId, Sz), Last = Min(First + Chunk, Sz);

	unsigned int Diff = Last - First;
	for (int OutIdx = First; OutIdx < (First + ((Diff * 4) / 4)); OutIdx += 4)
	{
		int InIdx0 = OutIdx * 3, InIdx1 = InIdx0 + 6;
		*((v4u *)&Out0[OutIdx]) = __builtin_shuffle(*((v4u *)&In[InIdx0++]), *((v4u *)&In[InIdx1++]), (v4u){0, 3, 4, 7}) >> 1;
		*((v4u *)&Out1[OutIdx]) = __builtin_shuffle(*((v4u *)&In[InIdx0++]), *((v4u *)&In[InIdx1++]), (v4u){0, 3, 4, 7}) >> 1;
		*((v4u *)&Out2[OutIdx]) = __builtin_shuffle(*((v4u *)&In[InIdx0++]), *((v4u *)&In[InIdx1++]), (v4u){0, 3, 4, 7}) >> 1;
	}
	int Left = Diff & 0x3;
	for (int i = Last - Left, InIdx = i * 3; i < Last; i++)
	{
		Out0[i] = In[InIdx++] >> 1;
		Out1[i] = In[InIdx++] >> 1;
		Out2[i] = In[InIdx++] >> 1;
	}
	gap_waitbarrier(0);
}

void CNN_NormRGB888_offset_fps(KerNormRGB888_fps_T *Arg)
{
	unsigned char *__restrict__ In = Arg->In;
	signed char *__restrict__ Out0 = Arg->Out0;
	signed char *__restrict__ Out1 = Arg->Out1;
	signed char *__restrict__ Out2 = Arg->Out2;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Sz = W * H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Sz), First = Chunk * CoreId, Last = Min(First + Chunk, Sz);

	unsigned int InIdx = First * 3;
	for (int OutIdx = First; OutIdx < Last; OutIdx++)
	{
		Out0[OutIdx] = In[InIdx++] - 128;
		Out1[OutIdx] = In[InIdx++] - 128;
		Out2[OutIdx] = In[InIdx++] - 128;
	}
	gap_waitbarrier(0);
}

void CNN_NormRGB16_fp(KerNormRGB16_fp_T *Arg)
{
	unsigned char *__restrict__ In = Arg->In;
	signed short int *__restrict__ Out0 = Arg->Out0;
	signed short int *__restrict__ Out1 = Arg->Out1;
	signed short int *__restrict__ Out2 = Arg->Out2;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Sz = W * H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Sz), First = Chunk * CoreId, Last = Min(First + Chunk, Sz);

	unsigned int InIdx = First * 3;
	for (int OutIdx = First; OutIdx < Last; OutIdx++)
	{
		Out0[OutIdx] = In[InIdx++] << 7;
		Out1[OutIdx] = In[InIdx++] << 7;
		Out2[OutIdx] = In[InIdx++] << 7;
	}
	gap_waitbarrier(0);
}

void CNN_NormBW_shift_fps(KerNormBW_fps_T *Arg)
{
	unsigned char *__restrict__ In = Arg->In;
	signed char *__restrict__ Out = Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Sz = W * H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Sz), First = Min(Chunk * CoreId, Sz), Last = Min(First + Chunk, Sz);

	unsigned int Diff = Last - First;
	for (int Idx = First; Idx < First + (Diff * 4) / 4; Idx += 4)
	{
		*((v4u *)&Out[Idx]) = *((v4u *)&In[Idx]) >> 1;
	}
	int Left = Diff & 0x3;
	for (int i = Last - Left; i < Last; i++)
	{
		Out[i] = In[i] >> 1;
	}
	gap_waitbarrier(0);
}

void CNN_NormBW_offset_fps(KerNormBW_fps_T *Arg)
{
	unsigned char *__restrict__ In = Arg->In;
	signed char *__restrict__ Out = Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Sz = W * H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Sz), First = Chunk * CoreId, Last = Min(First + Chunk, Sz);

	for (int Idx = First; Idx < Last; Idx++)
	{
		Out[Idx] = In[Idx] - 128;
	}
	gap_waitbarrier(0);
}

void CNN_NormBW_fp(KerNormBW_fp_T *Arg)
{
	unsigned char *__restrict__ In = Arg->In;
	signed short int *__restrict__ Out = Arg->Out;
	unsigned int W = Arg->W;
	unsigned int H = Arg->H;
	unsigned int Sz = W * H;
	unsigned int CoreId = gap_coreid(), Chunk = ChunkSize(Sz), First = Min(Chunk * CoreId, Sz), Last = Min(First + Chunk, Sz);

	unsigned int Diff = Last - First;
	for (int Idx = First; Idx < First + Diff; Idx++)
	{
		Out[Idx] = In[Idx] << 7;
	}
	gap_waitbarrier(0);
}

static void Int8toUint8(signed char *__restrict__ In, signed char *__restrict__ Out, unsigned char Offset, unsigned int N)
{
	v4u *pIn = (v4u *)In, *pOut = (v4u *)Out;
	v4u Off = (v4u){Offset, Offset, Offset, Offset};

	for (int i = 0; i < N / 8; i++)
	{
		v4u V0 = pIn[2 * i], V1 = pIn[2 * i + 1];
		V0 = V0 + Off;
		V1 = V1 + Off;
		pOut[2 * i] = V0;
		pOut[2 * i + 1] = V1;
	}
	for (int i = (N - N % 8); i < N; i++)
	{
		((unsigned char *)Out)[i] = ((unsigned char *)In)[i] + Offset;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsFpsScaled(CNN_UFpsFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v2 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v3 + zero_diff) * scale, norm), 7));
	}
	signed char *pcOut = ((signed char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*(pcOut++) = (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7);
	}
	gap_waitbarrier(0);
}

void CNN_FpsUFpsScaled(CNN_FpsUFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4u)gap_pack4(
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v2 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v3 + zero_diff) * scale, norm), 8));
	}
	unsigned char *pcOut = ((unsigned char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*(pcOut++) = (unsigned char)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 8);
	}
	gap_waitbarrier(0);
}

void CNN_UFpsUFpsScaled(CNN_UFpsUFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4u)gap_pack4(
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v2 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v3 + zero_diff) * scale, norm), 8));
	}
	unsigned char *pcOut = ((unsigned char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*(pcOut++) = (unsigned char)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 8);
	}
	gap_waitbarrier(0);
}

void CNN_FpsFpsScaled(CNN_FpsFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v2 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v3 + zero_diff) * scale, norm), 7));
	}
	signed char *pcOut = ((signed char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*(pcOut++) = (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7);
	}
	gap_waitbarrier(0);
}

void CNN_FpsUFps(CNN_FpsUFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	Int8toUint8((Arg->In + First), (signed char *)(Arg->Out + First), (unsigned char)Arg->Infos[0], Iter);
}

void CNN_UFpsFps(CNN_UFpsFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	Int8toUint8((signed char *)(Arg->In + First), (Arg->Out + First), (unsigned char)Arg->Infos[0], Iter);
}

static void Int16toUint16(signed short *__restrict__ In, signed short *__restrict__ Out, unsigned short Offset, unsigned int N)
{
	v2u *pIn = (v2u *)In, *pOut = (v2u *)Out;
	v2u Off = (v2u){Offset, Offset};

	for (int i = 0; i < N / 4; i++)
	{
		v2u V0 = pIn[2 * i], V1 = pIn[2 * i + 1];
		V0 = V0 + Off;
		V1 = V1 + Off;
		pOut[2 * i] = V0;
		pOut[2 * i + 1] = V1;
	}
	for (int i = (N - N % 4); i < N; i++)
	{
		((unsigned short *)Out)[i] = ((unsigned short *)In)[i] + Offset;
	}
	gap_waitbarrier(0);
}

void CNN_FpUFp(CNN_FpUFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	Int16toUint16((Arg->In + First), (signed short *)(Arg->Out + First), *((unsigned short *)&Arg->Infos[0]), Iter);
}

void CNN_UFpFp(CNN_UFpFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	Int16toUint16((signed short *)(Arg->In + First), (Arg->Out + First), *((unsigned short *)&Arg->Infos[0]), Iter);
}

void CNN_UFpFpsScaled(CNN_UFpFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short int *pIn = ((unsigned short int *) Arg->In) + First;
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v2 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v3 + zero_diff) * scale, norm), 7));
	}
	signed char *pcOut = ((signed char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*(pcOut++) = (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7);
	}
	gap_waitbarrier(0);
}

void CNN_UFpUFpsScaled(CNN_UFpUFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short int *pIn = ((unsigned short int *) Arg->In) + First;
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4u)gap_pack4(
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v2 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnorm_reg((v3 + zero_diff) * scale, norm), 8));
	}
	unsigned char *pcOut = ((unsigned char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*(pcOut++) = (unsigned char)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 8);
	}
	gap_waitbarrier(0);
}

void CNN_FpFpsScaled(CNN_FpFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short int *pIn = ((signed short int *) Arg->In) + First;
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v2 + zero_diff) * scale, norm), 7),
		    (signed char)gap_clip(gap_roundnorm_reg((v3 + zero_diff) * scale, norm), 7));
	}
	signed char *pcOut = ((signed char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*(pcOut++) = (signed char)gap_clip(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 7);
	}
	gap_waitbarrier(0);
}

void CNN_FpUFpsScaled(CNN_FpUFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short int *pIn = ((signed short int *) Arg->In) + First;
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = (unsigned char)Arg->Infos[AT_INF_QUANT_SCALE];
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4u)gap_pack4(
		    (unsigned char)gap_clipu(gap_roundnormu_reg((v0 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnormu_reg((v1 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnormu_reg((v2 + zero_diff) * scale, norm), 8),
		    (unsigned char)gap_clipu(gap_roundnormu_reg((v3 + zero_diff) * scale, norm), 8));
	}
	unsigned char *pcOut = ((unsigned char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*pcOut++ = (unsigned char)gap_clipu(gap_roundnormu_reg((v0 + zero_diff) * scale, norm), 8);
	}
	gap_waitbarrier(0);
}

void CNN_FpFps(CNN_FpFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short int *pIn = ((signed short int *) Arg->In) + First;
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);

	for (int i = 0; i < Iter / 4; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		int v2 = (int)(*pIn++);
		int v3 = (int)(*pIn++);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)gap_clip(gap_roundnorm(v0, 8), 7),
		    (signed char)gap_clip(gap_roundnorm(v1, 8), 7),
		    (signed char)gap_clip(gap_roundnorm(v2, 8), 7),
		    (signed char)gap_clip(gap_roundnorm(v3, 8), 7));
	}
	signed char *pcOut = ((signed char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		int v0 = (int)(*pIn++);
		*pcOut++ = (signed char)gap_clip(gap_roundnorm(v0, 8), 7);
	}
	gap_waitbarrier(0);
}

void CNN_UFpUFps(CNN_UFpUFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short int *pIn = ((unsigned short int *) Arg->In) + First;
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);

	for (int i = 0; i < Iter / 4; i++)
	{
		unsigned int v0 = (int)(*pIn++);
		unsigned int v1 = (int)(*pIn++);
		unsigned int v2 = (int)(*pIn++);
		unsigned int v3 = (int)(*pIn++);
		*(pOut++) = (v4u)gap_pack4(
		    (unsigned char)gap_clipu(gap_roundnormu(v0, 8), 8),
		    (unsigned char)gap_clipu(gap_roundnormu(v1, 8), 8),
		    (unsigned char)gap_clipu(gap_roundnormu(v2, 8), 8),
		    (unsigned char)gap_clipu(gap_roundnormu(v3, 8), 8));
	}
	unsigned char *pcOut = ((unsigned char *)pOut);
	for (int i = 0; i < Iter % 4; i++)
	{
		unsigned int v0 = (unsigned int)(*pIn++);
		*pcOut++ = (unsigned char)gap_clipu(gap_roundnormu(v0, 8), 8);
	}
	gap_waitbarrier(0);
}

void CNN_FpFpScaled(CNN_FpFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short *pIn = ((signed short *) Arg->In) + First;
	v2s *pOut = (v2s *)(((signed short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_NORM]);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2s)gap_pack2(
		    (signed short int)gap_clip(gap_roundnorm_reg(((v0 + zero_diff) * scale), norm), 15),
		    (signed short int)gap_clip(gap_roundnorm_reg(((v1 + zero_diff) * scale), norm), 15));
	}

	if (Iter & 0x1)
	{
		*((signed short int *)pOut) = (signed short int)gap_clip(gap_roundnorm_reg(((((int)*pIn) + zero_diff) * scale), norm), 15);
	}
	gap_waitbarrier(0);
}

void CNN_UFpFpScaled(CNN_UFpFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short *pIn = ((unsigned short *) Arg->In) + First;
	v2s *pOut = (v2s *)(((signed short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_NORM]);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2s)gap_pack2(
		    (signed short int)gap_clip(gap_roundnorm_reg(((v0 + zero_diff) * scale), norm), 15),
		    (signed short int)gap_clip(gap_roundnorm_reg(((v1 + zero_diff) * scale), norm), 15));
	}

	if (Iter & 0x1)
	{
		*((signed short int *)pOut) = (signed short int)gap_clip(gap_roundnorm_reg(((((int)*pIn) + zero_diff) * scale), norm), 15);
	}
	gap_waitbarrier(0);
}

void CNN_FpUFpScaled(CNN_FpUFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short *pIn = ((signed short *) Arg->In) + First;
	v2u *pOut = (v2u *)(((unsigned short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_NORM]);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2u)gap_pack2(
		    ((unsigned short int)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 16)),
		    ((unsigned short int)gap_clipu(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 16)));
	}

	if (Iter & 0x1)
	{
		*((unsigned short int *)pOut) = ((unsigned short int)gap_clipu(gap_roundnorm_reg((((int)*pIn) + zero_diff) * scale, norm), 16));
	}
	gap_waitbarrier(0);
}

void CNN_UFpUFpScaled(CNN_UFpUFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short *pIn = ((unsigned short *) Arg->In) + First;
	v2u *pOut = (v2u *)(((unsigned short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned char scale = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_NORM]);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2u)gap_pack2(
		    ((unsigned short int)gap_clipu(gap_roundnorm_reg((v0 + zero_diff) * scale, norm), 16)),
		    ((unsigned short int)gap_clipu(gap_roundnorm_reg((v1 + zero_diff) * scale, norm), 16)));
	}

	if (Iter & 0x1)
	{
		*((unsigned short int *)pOut) = ((unsigned short int)gap_clipu(gap_roundnorm_reg((((int)*pIn) + zero_diff) * scale, norm), 16));
	}
	gap_waitbarrier(0);
}

void CNN_FpsFpScaled(CNN_FpsFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v2s *pOut = (v2s *)(((signed short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned short scale = *((unsigned short *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_NORM]);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2s)gap_pack2(
		    (signed short int)gap_clip(gap_roundnorm_reg((v0 * scale), norm) + zero_diff, 15),
		    (signed short int)gap_clip(gap_roundnorm_reg((v1 * scale), norm) + zero_diff, 15));
	}

	if (Iter & 0x1)
	{
		*((signed short int *)pOut) = (signed short int)gap_clip(gap_roundnorm_reg((((int)*pIn) * scale), norm) + zero_diff, 15);
	}
	gap_waitbarrier(0);
}

void CNN_FpsUFpScaled(CNN_FpsUFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v2u *pOut = (v2u *)(((unsigned short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned short scale = *((unsigned short *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = *((unsigned char *)&Arg->Infos[AT_INF_QUANT_NORM]);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2u)gap_pack2(
		    (unsigned short int)gap_clipu(gap_roundnorm_reg(v0 * scale, norm) + zero_diff, 16),
		    (unsigned short int)gap_clipu(gap_roundnorm_reg(v1 * scale, norm) + zero_diff, 16));
	}

	if (Iter & 0x1)
	{
		*((unsigned short int *)pOut) = (unsigned short int)gap_clipu(gap_roundnorm_reg(((int)*pIn) * scale, norm) + zero_diff, 16);
	}
	gap_waitbarrier(0);
}

void CNN_UFpsFpScaled(CNN_UFpsFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v2s *pOut = (v2s *)(((signed short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned short scale = *((unsigned short *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2s)gap_pack2(
		    (signed short int)gap_clip(gap_roundnorm_reg(v0 * scale, norm) + zero_diff, 15),
		    (signed short int)gap_clip(gap_roundnorm_reg(v1 * scale, norm) + zero_diff, 15));
	}

	if (Iter & 0x1)
	{
		int v0 = (int)(*pIn++);
		*((signed short int *)pOut) = (signed short int)gap_clip(gap_roundnorm_reg(v0 * scale, norm) + zero_diff, 15);
	}
	gap_waitbarrier(0);
}

void CNN_UFpsUFp(CNN_UFpsUFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v2u *pOut = (v2u *)(((unsigned short int *) Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2u)gap_pack2(
		    (unsigned short int)v0 << 8,
		    (unsigned short int)v1 << 8);
	}

	if (Iter & 0x1)
	{
		*((unsigned short int *)pOut) = (unsigned short int)((int)(*pIn)) << 8;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsUFpScaled(CNN_UFpsUFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v2u *pOut = (v2u *)(((unsigned short int *) Arg->Out) + First);
	signed int zero_diff = *((signed int *)&Arg->Infos[AT_INF_QUANT_ZERO_DIFF]);
	unsigned short scale = *((unsigned short *)&Arg->Infos[AT_INF_QUANT_SCALE]);
	unsigned char norm = (unsigned char)Arg->Infos[AT_INF_QUANT_NORM];

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*(pOut++) = (v2u)gap_pack2(
		    (unsigned short int)gap_clipu(gap_roundnormu_reg(v0 * scale, norm) + zero_diff, 16),
		    (unsigned short int)gap_clipu(gap_roundnormu_reg(v1 * scale, norm) + zero_diff, 16));
	}

	if (Iter & 0x1)
	{
		*((unsigned short int *)pOut) = (signed short int)gap_clipu(gap_roundnormu_reg(((int)*pIn) * scale, norm) + zero_diff, 16);
	}
	gap_waitbarrier(0);
}

void CNN_FpsFp(CNN_FpsFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v2s *pOut = (v2s *)(((signed short int *) Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
		int v0 = (int)(*pIn++);
		int v1 = (int)(*pIn++);
		*pOut = (v2s)gap_pack2(
		    (signed short int)v0,
		    (signed short int)v1);
		*(pOut++) <<= 8;
	}

	if (Iter & 0x1)
	{
		*((signed short int *)pOut) = (signed short int)*pIn << 8;
	}
	gap_waitbarrier(0);
}

// Unsigned short to float

void CNN_UFpIEEE16Sym(CNN_UFpFloat16_T *Arg)
{

	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2u *pIn = (v2u *)((unsigned short *)Arg->In + First);
	v2h *pOut = (v2h *)((float16 *)Arg->Out + First);

	float16 scale = *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));
	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);
	for (int i = 0; i < Iter / 2; i++)
	{
		v2u vu_in = *(pIn++);
		v2s vs_in = (v2s)(vu_in + ((unsigned short) (1<<15)));
		v2h v_in;
		vfcvt_h_x(v_in, vs_in);
		v2h v_in1 = v_in * scale;
		*(pOut++) = v_in1;
	}

	if (Iter & 0x1)
	{
		signed short s_in = (signed short) (*((unsigned short *)pIn) + ((unsigned short) (1<<15)));
		*((float16 *)pOut) = (float16) s_in * scale;
	}
	gap_setfrm(SaveRounding);
	gap_waitbarrier(0);
}

void CNN_UFpIEEE16ASym(CNN_UFpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short *pIn = ((unsigned short *)Arg->In + First);
	v2h *pOut = (v2h *)((float16 *)Arg->Out + First);

	float16 scale = *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));
	unsigned short zp = *((unsigned short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		int in1 = (int) *(pIn++) - zp;
		int in2 = (int) *(pIn++) - zp;
		v2h v_in = (v2h) {(float16) in1, (float16) in2};
		*pOut++ = v_in * scale;
	}

	if (Iter & 0x1)
	{
		int in1 = (int) *pIn - zp;
		*((float16 *)pOut) = (float16) in1 * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpBFloat16Sym(CNN_UFpFloat16_T *Arg)
{
	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);

	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2u *pIn = (v2u *)((unsigned short *)Arg->In + First);
	v2ah *pOut = (v2ah *)((float16alt *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));

	for (int i = 0; i < Iter / 2; i++)
	{
		v2s vs_in = (v2s)((*(pIn++)) + ((unsigned short) (1<<15)));
		v2ah v_in;
		vfcvt_ah_x(v_in, vs_in);
		*pOut++ = v_in * scale;
	}

	if (Iter & 0x1)
	{
		signed short s_in = (signed short) (*((unsigned short *)pIn) + ((unsigned short) (1<<15)));
		*((float16alt *)pOut) = (float16alt) s_in * scale;
	}
	gap_waitbarrier(0);
	gap_setfrm(SaveRounding);
}

void CNN_UFpBFloat16ASym(CNN_UFpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short *pIn = ((unsigned short *)Arg->In + First);
	v2ah *pOut = (v2ah *)((float16alt *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));
	unsigned short zp = *((unsigned short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		int in1 = (int) *(pIn++) - zp;
		int in2 = (int) *(pIn++) - zp;
		v2ah v_in = (v2ah) {(float16alt) in1, (float16alt) in2};
		*pOut++ = v_in * scale;
	}

	if (Iter & 0x1)
	{
		int in1 = (int) *pIn - zp;
		*((float16alt *)pOut) = (float16alt) in1 * scale;
	}
	gap_waitbarrier(0);
}

// Signed short to float

void CNN_FpIEEE16Sym(CNN_FpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2s *pIn = (v2s *)((short *)Arg->In + First);
	v2h *pOut = (v2h *)((float16 *)Arg->Out + First);

	float16 scale = *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));

	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);

	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in;
		vfcvt_h_x(v_in, *(pIn++));
		*pOut++ = v_in * scale;
	}

	if (Iter & 0x1)
	{
		*((float16 *)pOut) = ((float16) *((short *)pIn)) * scale;
	}
	gap_setfrm(SaveRounding);
	gap_waitbarrier(0);
}

void CNN_FpIEEE16ASym(CNN_FpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short *pIn = ((signed short *)Arg->In + First);
	v2h *pOut = (v2h *)((float16 *)Arg->Out + First);

	float scale = (float) *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));
	signed short zp = *((signed short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		float in1 = (float)((int) *(pIn++) - zp) * scale;
		float in2 = (float)((int) *(pIn++) - zp) * scale;
		*pOut++ = (v2h) {(float16) in1, (float16) in2};
	}

	if (Iter & 0x1)
	{
		float in1 = (float)((int) *pIn - zp);
		*((float16 *)pOut) = (float16) (in1 * scale);
	}
	gap_waitbarrier(0);
}

void CNN_FpBFloat16Sym(CNN_FpFloat16_T *Arg)
{
	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);

	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2s *pIn = (v2s *)((short *)Arg->In + First);
	v2ah *pOut = (v2ah *)((float16alt *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));

	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in;
		vfcvt_ah_x(v_in, *(pIn++));
		*pOut++ = v_in * scale;
	}

	if (Iter & 0x1)
	{
		*((float16alt *)pOut) = ((float16alt) *((signed short *)pIn)) * scale;
	}
	gap_waitbarrier(0);
	gap_setfrm(SaveRounding);
}

void CNN_FpBFloat16ASym(CNN_FpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short *pIn = ((short *)Arg->In + First);
	v2ah *pOut = (v2ah *)((float16alt *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));
	signed short zp = *((signed short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		int in1 = (int) *(pIn++) - zp;
		int in2 = (int) *(pIn++) - zp;
		v2ah v_in = (v2ah) {(float16alt) in1, (float16alt) in2};
		*pOut++ = v_in * scale;
	}

	if (Iter & 0x1)
	{
		int in1 = (int) *pIn - zp;
		*((float16alt *)pOut) = (float16alt) in1 * scale;
	}
	gap_waitbarrier(0);
}

/* Signed char to float */

void CNN_FpsFloat16(CNN_FpsFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	F16V *pOut = (F16V *)(((F16*) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	F16 zero_diff = (F16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	F16 scale = (F16)caster.F;

	F16V scale_v = gap_pack2fp16(scale, scale);
	F16V zero_v = gap_pack2fp16(zero_diff, zero_diff);

	for (int i = 0; i < Iter / 2; i++)
	{
		F16V v_in = gap_pack2fp16((F16) * (pIn++), (F16) * (pIn++));
		*pOut++ = (v_in + zero_v) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((F16 *)pOut) = ((F16)*pIn + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_FpsIEEE16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v2h *pOut = (v2h *)(((f16 *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16 zero_diff = (f16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);
	v2h zero_v = gap_pack2f16(zero_diff, zero_diff);
	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = gap_pack2f16((f16) * (pIn++), (f16) * (pIn++));
		*pOut++ = (v_in + zero_v) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16 *)pOut) = ((f16)*pIn + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_FpsIEEE16Sym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v2h *pOut = (v2h *)(((f16 *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);
	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = gap_pack2f16((f16) * (pIn++), (f16) * (pIn++));
		*pOut++ = (v_in) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16 *)pOut) = ((f16)*pIn) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_FpsBFloat16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v2ah *pOut = (v2ah *)(((f16a *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16a zero_diff = (f16a)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);
	v2ah zero_v = gap_pack2f16a(zero_diff, zero_diff);

	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = gap_pack2f16a((f16a) * (pIn++), (f16a) * (pIn++));
		*pOut++ = (v_in + zero_v) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16a *)pOut) = ((f16a)*pIn + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_FpsBFloat16Sym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = ((signed char *) Arg->In) + First;
	v2ah *pOut = (v2ah *)(((f16a *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);

	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = gap_pack2f16a((f16a) * (pIn++), (f16a) * (pIn++));
		*pOut++ = (v_in) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16a *)pOut) = ((f16a)*pIn) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsFloat16(CNN_UFpsFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	F16V *pOut = (F16V *)(((F16 *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	F16 zero_diff = (F16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	F16 scale = (F16)caster.F;

	F16V scale_v = gap_pack2fp16(scale, scale);
	F16V zero_v = gap_pack2fp16(zero_diff, zero_diff);

	for (int i = 0; i < Iter / 2; i++)
	{
		F16V v_in = gap_pack2fp16((F16) * (pIn++), (F16) * (pIn++));
		*pOut++ = (v_in + zero_v) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((F16 *)pOut) = ((F16)*pIn + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsIEEE16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v2h *pOut = (v2h *)(((f16 *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16 zero_diff = (f16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);
	v2h zero_v = gap_pack2f16(zero_diff, zero_diff);

	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = gap_pack2f16((f16) * (pIn++), (f16) * (pIn++));
		*pOut++ = (v_in + zero_v) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16 *)pOut) = ((f16)*pIn + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsIEEE16Sym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v2h *pOut = (v2h *)(((f16 *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);

	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = gap_pack2f16((f16) * (pIn++), (f16) * (pIn++));
		*pOut++ = (v_in) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16 *)pOut) = ((f16)*pIn) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsBFloat16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v2ah *pOut = (v2ah *)(((f16a *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16a zero_diff = (f16a)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);
	v2ah zero_v = gap_pack2f16a(zero_diff, zero_diff);

	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = gap_pack2f16a((f16a) * (pIn++), (f16a) * (pIn++));
		*pOut++ = (v_in + zero_v) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16a *)pOut) = ((f16a)*pIn + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsBFloat16Sym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = ((unsigned char *) Arg->In) + First;
	v2ah *pOut = (v2ah *)(((f16a *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);

	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = gap_pack2f16a((f16a) * (pIn++), (f16a) * (pIn++));
		*pOut++ = (v_in) * scale_v;
	}

	if (Iter & 0x1)
	{
		*((f16a *)pOut) = ((f16a)*pIn) * scale;
	}
	gap_waitbarrier(0);
}


//  Float to Unsigned short

void CNN_IEEE16UFpSym(CNN_UFpFloat16_T *Arg)
{

	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)((float16 *)Arg->In + First);
	v2u *pOut = (v2u *)((unsigned short *)Arg->Out + First);

	float16 scale = *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));
	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);
	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = *(pIn++) * scale;
		v2s v_outs;
		vfcvt_x_h(v_outs, v_in);
		*(pOut++) = ((v2u) v_outs + ((unsigned short) (1<<15)));
	}

	if (Iter & 0x1)
	{
		float16 s_in = *((float16 *)pIn) * scale;
		*((unsigned short *)pOut) = (unsigned short)((short) s_in) + ((unsigned short) (1<<15));
	}
	gap_setfrm(SaveRounding);
	gap_waitbarrier(0);
}

void CNN_IEEE16UFpASym(CNN_UFpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)((float16 *)Arg->In + First);
	unsigned short *pOut = ((unsigned short *)Arg->Out + First);

	float16 scale = *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));
	unsigned short zp = *((unsigned short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = *(pIn++) * scale;
		*pOut++ = (unsigned short) gap_clipu((int) v_in[0] + zp, 16);
		*pOut++ = (unsigned short) gap_clipu((int) v_in[1] + zp, 16);
	}

	if (Iter & 0x1)
	{
		float16 in_s = *((float16 *)pIn) * scale;
		*pOut = (unsigned short) gap_clipu((int) in_s + zp, 16);
	}
	gap_waitbarrier(0);
}

void CNN_IEEE16Float32(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float16 *pIn   = ((float16 *)(Arg->In) + First);
	float *pOut = ((float *)(Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
                *(pOut++) = (float) *(pIn++);
                *(pOut++) = (float) *(pIn++);
	}
	if (Iter & 0x1)
	{
                *(pOut++) = (float) *(pIn++);
	}
}

void CNN_BFloat16Float32(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float16alt *pIn   = ((float16alt *)(Arg->In) + First);
	float *pOut = ((float *)(Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
                *(pOut++) = (float) *(pIn++);
                *(pOut++) = (float) *(pIn++);
	}
	if (Iter & 0x1)
	{
                *(pOut++) = (float) *(pIn++);
	}
}

void CNN_BFloat16UFpSym(CNN_UFpFloat16_T *Arg)
{

	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)((float16alt *)Arg->In + First);
	v2u *pOut = (v2u *)((unsigned short *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));
	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);
	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = *(pIn++) * scale;
		v2s v_outs;
		vfcvt_x_ah(v_outs, v_in);
		*(pOut++) = ((v2u) v_outs + ((unsigned short) (1<<15)));
	}

	if (Iter & 0x1)
	{
		float16alt s_in = *((float16alt *)pIn) * scale;
		*((unsigned short *)pOut) = (unsigned short)((short) s_in) + ((unsigned short) (1<<15));
	}
	gap_setfrm(SaveRounding);
	gap_waitbarrier(0);
}


void CNN_BFloat16UFpASym(CNN_UFpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)((float16alt *)Arg->In + First);
	unsigned short *pOut = ((unsigned short *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));
	unsigned short zp = *((unsigned short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = *(pIn++) * scale;
		*pOut++ = (unsigned short) gap_clipu((int) v_in[0] + zp, 16);
		*pOut++ = (unsigned short) gap_clipu((int) v_in[1] + zp, 16);
	}

	if (Iter & 0x1)
	{
		float16alt in_s = *((float16alt *)pIn) * scale;
		*pOut = (unsigned short) gap_clipu((int) in_s + zp, 16);
	}
	gap_waitbarrier(0);
}

//  Float to Signed short

void CNN_IEEE16FpSym(CNN_UFpFloat16_T *Arg)
{

	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)((float16 *)Arg->In + First);
	v2s *pOut = (v2s *)((short *)Arg->Out + First);

	float16 scale = *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));
	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);
	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = *(pIn++) * scale;
		vfcvt_x_h(*(pOut++), v_in);
	}

	if (Iter & 0x1)
	{
		*((short *)pOut) = (short)(*((float16 *)pIn) * scale);
	}
	gap_setfrm(SaveRounding);
	gap_waitbarrier(0);
}

void CNN_IEEE16FpASym(CNN_UFpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)((float16 *)Arg->In + First);
	short *pOut = ((short *)Arg->Out + First);

	float16 scale = *((float16 *)(Arg->Infos + AT_INF_QUANT_SCALE));
	short zp = *((short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		v2h v_in = *(pIn++) * scale;
		*pOut++ = (short) gap_clip((int) v_in[0] + zp, 15);
		*pOut++ = (short) gap_clip((int) v_in[1] + zp, 15);
	}

	if (Iter & 0x1)
	{
		float16 in_s = *((float16 *)pIn) * scale;
		*pOut = (short) gap_clip((int) in_s + zp, 15);
	}
	gap_waitbarrier(0);
}

void CNN_BFloat16FpSym(CNN_UFpFloat16_T *Arg)
{

	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)((float16alt *)Arg->In + First);
	v2s *pOut = (v2s *)((short *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));
	int SaveRounding;
	gap_readfrm(SaveRounding);
	gap_setfrm(GAP_FLOAT_ROUND_TOWARDS_ZERO);
	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = *(pIn++) * scale;
		vfcvt_x_ah(*(pOut++), v_in);
	}

	if (Iter & 0x1)
	{
		*((short *)pOut) = (short) (*((float16alt *)pIn) * scale);
	}
	gap_setfrm(SaveRounding);
	gap_waitbarrier(0);
}


void CNN_BFloat16FpASym(CNN_UFpFloat16_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)((float16alt *)Arg->In + First);
	short *pOut = ((short *)Arg->Out + First);

	float16alt scale = *((float16alt *)(Arg->Infos + AT_INF_QUANT_SCALE));
	short zp = *((short *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));

	for (int i = 0; i < Iter / 2; i++)
	{
		v2ah v_in = *(pIn++) * scale;
		*pOut++ = (short) gap_clip((int) v_in[0] + zp, 15);
		*pOut++ = (short) gap_clip((int) v_in[1] + zp, 15);
	}

	if (Iter & 0x1)
	{
		float16alt in_s = *((float16alt *)pIn) * scale;
		*pOut = (short) gap_clip((int) in_s + zp, 15);
	}
	gap_waitbarrier(0);
}

void CNN_Float16Fps(CNN_Float16Fps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	F16V *pIn = (F16V *)(((F16 *) Arg->In) + First);
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	F16 zero_diff = (F16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	F16 scale = (F16)caster.F;

	F16V scale_v = gap_pack2fp16(scale, scale);
	F16V zero_v = gap_pack2fp16(zero_diff, zero_diff);
	F16V max_v = gap_pack2fp16(127.0F, 127.0F);
	F16V min_v = gap_pack2fp16(-128.0F, -128.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		F16V v_in0 = (*(pIn++) + zero_v) * scale_v;
		v_in0 = ClipF2(v_in0, max_v, min_v);
		F16V v_in1 = (*(pIn++) + zero_v) * scale_v;
		v_in1 = ClipF2(v_in1, max_v, min_v);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)v_in0[0],
		    (signed char)v_in0[1],
		    (signed char)v_in1[0],
		    (signed char)v_in1[1]);
	}

	signed char *pcOut = ((signed char *)pOut);
	F16 *pcIn = (F16 *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (signed char)ClipF((*pcIn + zero_diff) * scale, 127.0F, -128.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_IEEE16Fps(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)(((f16 *) Arg->In) + First);
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16 zero_diff = (f16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);
	v2h zero_v = gap_pack2f16(zero_diff, zero_diff);
	v2h max_v = gap_pack2f16(127.0F, 127.0F);
	v2h min_v = gap_pack2f16(-128.0F, -128.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2h v_in0 = (*(pIn++) + zero_v) * scale_v;
		v_in0 = Clipv2h(v_in0, max_v, min_v);
		v2h v_in1 = (*(pIn++) + zero_v) * scale_v;
		v_in1 = Clipv2h(v_in1, max_v, min_v);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)v_in0[0],
		    (signed char)v_in0[1],
		    (signed char)v_in1[0],
		    (signed char)v_in1[1]);
	}

	signed char *pcOut = ((signed char *)pOut);
	f16 *pcIn = (f16 *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (signed char)Clipf16((*pcIn + zero_diff) * scale, 127.0F, -128.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_IEEE16FpsSym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)(((f16 *) Arg->In) + First);
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);
	v2h max_v = gap_pack2f16(127.0F, 127.0F);
	v2h min_v = gap_pack2f16(-128.0F, -128.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2h v_in0 = (*(pIn++)) * scale_v;
		v_in0 = Clipv2h(v_in0, max_v, min_v);
		v2h v_in1 = (*(pIn++)) * scale_v;
		v_in1 = Clipv2h(v_in1, max_v, min_v);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)v_in0[0],
		    (signed char)v_in0[1],
		    (signed char)v_in1[0],
		    (signed char)v_in1[1]);
	}

	signed char *pcOut = ((signed char *)pOut);
	f16 *pcIn = (f16 *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (signed char)Clipf16((*pcIn) * scale, 127.0F, -128.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_BFloat16Fps(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)(((f16a *) Arg->In) + First);
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16a zero_diff = (f16a)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);
	v2ah zero_v = gap_pack2f16a(zero_diff, zero_diff);
	v2ah max_v = gap_pack2f16a(127.0F, 127.0F);
	v2ah min_v = gap_pack2f16a(-128.0F, -128.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2ah v_in0 = (*(pIn++) + zero_v) * scale_v;
		v_in0 = Clipv2ah(v_in0, max_v, min_v);
		v2ah v_in1 = (*(pIn++) + zero_v) * scale_v;
		v_in1 = Clipv2ah(v_in1, max_v, min_v);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)v_in0[0],
		    (signed char)v_in0[1],
		    (signed char)v_in1[0],
		    (signed char)v_in1[1]);
	}

	signed char *pcOut = ((signed char *)pOut);
	f16a *pcIn = (f16a *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (signed char)Clipf16a((*pcIn + zero_diff) * scale, 127.0F, -128.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_BFloat16FpsSym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)(((f16a *) Arg->In) + First);
	v4s *pOut = (v4s *)(((signed char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);
	v2ah max_v = gap_pack2f16a(127.0F, 127.0F);
	v2ah min_v = gap_pack2f16a(-128.0F, -128.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2ah v_in0 = (*(pIn++)) * scale_v;
		v_in0 = Clipv2ah(v_in0, max_v, min_v);
		v2ah v_in1 = (*(pIn++)) * scale_v;
		v_in1 = Clipv2ah(v_in1, max_v, min_v);
		*(pOut++) = (v4s)gap_pack4(
		    (signed char)v_in0[0],
		    (signed char)v_in0[1],
		    (signed char)v_in1[0],
		    (signed char)v_in1[1]);
	}

	signed char *pcOut = ((signed char *)pOut);
	f16a *pcIn = (f16a *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (signed char)Clipf16a((*pcIn) * scale, 127.0F, -128.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_Float16UFps(CNN_Float16UFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	F16V *pIn = (F16V *)(((F16 *) Arg->In) + First);
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	F16 zero_diff = (F16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	F16 scale = (F16)caster.F;

	F16V scale_v = gap_pack2fp16(scale, scale);
	F16V zero_v = gap_pack2fp16(zero_diff, zero_diff);
	F16V max_v = gap_pack2fp16(255.0F, 255.0F);
	F16V min_v = gap_pack2fp16(0.0F, 0.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		F16V v_in0 = (*(pIn++) + zero_v) * scale_v;
		v_in0 = ClipF2(v_in0, max_v, min_v);
		F16V v_in1 = (*(pIn++) + zero_v) * scale_v;
		v_in1 = ClipF2(v_in1, max_v, min_v);
		*(pOut++) = (v4u)gap_packu4(
		    (unsigned char)v_in0[0],
		    (unsigned char)v_in0[1],
		    (unsigned char)v_in1[0],
		    (unsigned char)v_in1[1]);
	}

	unsigned char *pcOut = ((unsigned char *)pOut);
	F16 *pcIn = (F16 *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (unsigned char)ClipF((*pcIn + zero_diff) * scale, 255.0F, 0.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_IEEE16UFps(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)(((f16 *) Arg->In) + First);
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16 zero_diff = (f16)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);
	v2h zero_v = gap_pack2f16(zero_diff, zero_diff);
	v2h max_v = gap_pack2f16(255.0F, 255.0F);
	v2h min_v = gap_pack2f16(0.0F, 0.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2h v_in0 = (*(pIn++) + zero_v) * scale_v;
		v_in0 = Clipv2h(v_in0, max_v, min_v);
		v2h v_in1 = (*(pIn++) + zero_v) * scale_v;
		v_in1 = Clipv2h(v_in1, max_v, min_v);
		*(pOut++) = (v4u)gap_packu4(
		    (unsigned char)v_in0[0],
		    (unsigned char)v_in0[1],
		    (unsigned char)v_in1[0],
		    (unsigned char)v_in1[1]);
	}

	unsigned char *pcOut = ((unsigned char *)pOut);
	f16 *pcIn = (f16 *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (unsigned char)Clipf16((*pcIn + zero_diff) * scale, 255.0F, 0.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_IEEE16UFpsSym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn = (v2h *)(((f16 *) Arg->In) + First);
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16 scale = (f16)caster.F;

	v2h scale_v = gap_pack2f16(scale, scale);
	v2h max_v = gap_pack2f16(255.0F, 255.0F);
	v2h min_v = gap_pack2f16(0.0F, 0.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2h v_in0 = (*(pIn++)) * scale_v;
		v_in0 = Clipv2h(v_in0, max_v, min_v);
		v2h v_in1 = (*(pIn++)) * scale_v;
		v_in1 = Clipv2h(v_in1, max_v, min_v);
		*(pOut++) = (v4u)gap_packu4(
		    (unsigned char)v_in0[0],
		    (unsigned char)v_in0[1],
		    (unsigned char)v_in1[0],
		    (unsigned char)v_in1[1]);
	}

	unsigned char *pcOut = ((unsigned char *)pOut);
	f16 *pcIn = (f16 *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (unsigned char)Clipf16((*pcIn) * scale, 255.0F, 0.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_BFloat16UFps(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)(((f16a *) Arg->In) + First);
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	f16a zero_diff = (f16a)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);
	v2ah zero_v = gap_pack2f16a(zero_diff, zero_diff);
	v2ah max_v = gap_pack2f16a(255.0F, 255.0F);
	v2ah min_v = gap_pack2f16a(0.0F, 0.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2ah v_in0 = (*(pIn++) + zero_v) * scale_v;
		v_in0 = Clipv2ah(v_in0, max_v, min_v);
		v2ah v_in1 = (*(pIn++) + zero_v) * scale_v;
		v_in1 = Clipv2ah(v_in1, max_v, min_v);
		*(pOut++) = (v4u)gap_packu4(
		    (unsigned char)v_in0[0],
		    (unsigned char)v_in0[1],
		    (unsigned char)v_in1[0],
		    (unsigned char)v_in1[1]);
	}

	unsigned char *pcOut = ((unsigned char *)pOut);
	f16a *pcIn = (f16a *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (unsigned char)Clipf16a((*pcIn + zero_diff) * scale, 255.0F, 0.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_BFloat16UFpsSym(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *)(((f16a *) Arg->In) + First);
	v4u *pOut = (v4u *)(((unsigned char *) Arg->Out) + First);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	f16a scale = (f16a)caster.F;

	v2ah scale_v = gap_pack2f16a(scale, scale);
	v2ah max_v = gap_pack2f16a(255.0F, 255.0F);
	v2ah min_v = gap_pack2f16a(0.0F, 0.0F);

	for (int i = 0; i < Iter / 4; i++)
	{
		v2ah v_in0 = (*(pIn++)) * scale_v;
		v_in0 = Clipv2ah(v_in0, max_v, min_v);
		v2ah v_in1 = (*(pIn++)) * scale_v;
		v_in1 = Clipv2ah(v_in1, max_v, min_v);
		*(pOut++) = (v4u)gap_packu4(
		    (unsigned char)v_in0[0],
		    (unsigned char)v_in0[1],
		    (unsigned char)v_in1[0],
		    (unsigned char)v_in1[1]);
	}

	unsigned char *pcOut = ((unsigned char *)pOut);
	f16a *pcIn = (f16a *)(pIn);
	for (int i = 0; i < Iter % 4; i++)
	{
		*pcOut++ = (unsigned char)Clipf16a((*pcIn) * scale, 255.0F, 0.0F);
		pcIn++;
	}
	gap_waitbarrier(0);
}

void CNN_FpFloat32(CNN_FpFloat32_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed short *pIn = (signed short *)(Arg->In);
	float *pOut = (float *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (pIn[i] + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpFloat32(CNN_UFpFloat32_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned short *pIn = (unsigned short *)(Arg->In);
	float *pOut = (float *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (pIn[i] + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_FpsFloat32(CNN_FpsFloat32_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	signed char *pIn = (signed char *)(Arg->In);
	float *pOut = (float *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (pIn[i] + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_UFpsFloat32(CNN_UFpsFloat32_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	unsigned char *pIn = (signed char *)(Arg->In);
	float *pOut = (float *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (pIn[i] + zero_diff) * scale;
	}
	gap_waitbarrier(0);
}

void CNN_Float32Fp(CNN_Float32Fp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float *pIn = (float *)(Arg->In);
	signed short int *pOut = (short int *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (signed short int)Clipf32((pIn[i] + zero_diff) * scale, 32767.0F, -32768.0F);
	}
	gap_waitbarrier(0);
}

void CNN_Float32UFp(CNN_Float32UFp_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float *pIn = (float *)(Arg->In);
	unsigned short int *pOut = (unsigned short int *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (unsigned short int)Clipf32((pIn[i] + zero_diff) * scale, 65535.0F, 0.0F);
	}
	gap_waitbarrier(0);
}

void CNN_Float32Fps(CNN_Float32Fps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float *pIn = (float *)(Arg->In);
	signed char *pOut = (signed char *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (signed char)Clipf32((pIn[i] + zero_diff) * scale, 127.0F, -128.0F);
	}
	gap_waitbarrier(0);
}

void CNN_Float32UFps(CNN_Float32UFps_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float *pIn = (float *)(Arg->In);
	unsigned char *pOut = (unsigned char *)(Arg->Out);

	f32_cast_t caster;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_ZERO_DIFF));
	float zero_diff = (float)caster.F;
	caster.I = *((int *)(Arg->Infos + AT_INF_QUANT_SCALE));
	float scale = (float)caster.F;

	for (int i = First; i < Last; i++)
	{
		pOut[i] = (unsigned char)Clipf32((pIn[i] + zero_diff) * scale, 255.0F, 0.0F);
	}
}

void CNN_Float32IEEE16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float *pIn   = ((float *)(Arg->In) + First);
	float16 *pOut = ((float16 *)(Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
                *(pOut++) = (float16) *(pIn++);
                *(pOut++) = (float16) *(pIn++);
	}
	if (Iter & 0x1)
	{
                *(pOut++) = (float16) *(pIn++);
	}
}

void CNN_Float32BFloat16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	float *pIn   = ((float *)(Arg->In) + First);
	float16alt *pOut = ((float16alt *)(Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
                *(pOut++) = (float16alt) *(pIn++);
                *(pOut++) = (float16alt) *(pIn++);
	}
	if (Iter & 0x1)
	{
                *(pOut++) = (float16alt) *(pIn++);
	}
}

void CNN_IEEE16BFloat16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2h *pIn   = (v2h *) ((float16 *)(Arg->In) + First);
	v2ah *pOut = (v2ah *) ((float16alt *)(Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
                *(pOut++) = Cvt_v2h_v2ah(*(pIn++));
	}
	if (Iter & 0x1)
	{
                *((float16alt *)pOut) = *((float16 *)pIn);
	}
}

void CNN_BFloat16IEEE16(CNN_Quantize_T *Arg)
{
	unsigned int Size = Arg->W * Arg->H;
	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
	unsigned int Iter = Last - First;
	v2ah *pIn = (v2ah *) ((float16alt *)(Arg->In) + First);
	v2h *pOut = (v2h *)  ((float16 *)(Arg->Out) + First);

	for (int i = 0; i < Iter / 2; i++)
	{
                *(pOut++) = Cvt_v2ah_v2h(*(pIn++));
	}
	if (Iter & 0x1)
	{
                *((float16 *)pOut) = *((float16alt *)pIn);
	}
}

#define CNN_GATHER_1D_OUTER(__name, __in_out_type, __index_type)               \
	void CNN_Gather_##__name##_1D_Outer(CNN_Gather_T *Arg)                 \
	{                                                                      \
		__in_out_type *__restrict__ In = (__in_out_type *)Arg->In;     \
		__in_out_type *__restrict__ Out = (__in_out_type *)Arg->Out;   \
                                                                               \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();    \
		unsigned int Chunk = ChunkSize(Arg->IndexLength),              \
			     First = Chunk * CoreId,                           \
			     Last = Min(First + Chunk, Arg->IndexLength);      \
		__index_type *pIndex = &((__index_type *)Arg->Indexes)[First]; \
		for (int i = First; i < Last; i++)                             \
		{                                                              \
			__index_type Index = *(pIndex++);                      \
			for (int j = 0; j < Arg->OuterDim; j++)                \
			{                                                      \
				Out[j * Arg->IndexLength + i] =                \
				    In[j * Arg->InnerDim + Index];             \
			}                                                      \
		}                                                              \
	}

#define CNN_GATHER_1D_OUTER_BATCHED(__name, __in_out_type, __index_type)       \
	void CNN_Gather_##__name##_1D_Outer(CNN_Gather_T *Arg)                 \
	{                                                                      \
		__in_out_type *__restrict__ In = (__in_out_type *)Arg->In;     \
		__in_out_type *__restrict__ Out = (__in_out_type *)Arg->Out;   \
                                                                               \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();    \
		unsigned int Chunk = ChunkSize(Arg->IndexLength),              \
			     First = Chunk * CoreId,                           \
			     Last = Min(First + Chunk, Arg->IndexLength);      \
		__index_type *pIndex = &((__index_type *)Arg->Indexes)[First]; \
		for (int i = First; i < Last; i++)                             \
		{                                                              \
			__index_type *pBatchIndex = pIndex++;                  \
			for (int j = 0; j < Arg->OuterDim; j++)                \
			{                                                      \
				Out[j * Arg->IndexLength + i] =                \
				    In[j * Arg->InnerDim + *pBatchIndex];      \
				pBatchIndex += Arg->IndexLength;               \
			}                                                      \
		}                                                              \
	}

#define CNN_GATHER_1D(__name, __in_out_type, __index_type)                     \
	void CNN_Gather_##__name##_1D(CNN_Gather_T *Arg)                       \
	{                                                                      \
		__in_out_type *__restrict__ In = (__in_out_type *)Arg->In;     \
		__in_out_type *__restrict__ Out = (__in_out_type *)Arg->Out;   \
                                                                               \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();    \
		unsigned int Chunk = ChunkSize(Arg->IndexLength),              \
			     First = Chunk * CoreId,                           \
			     Last = Min(First + Chunk, Arg->IndexLength);      \
		__index_type *pIndex = &((__index_type *)Arg->Indexes)[First]; \
		for (int i = First; i < Last; i++)                             \
			Out[i] = In[*(pIndex++)];                              \
	}

#define CNN_GATHER_2D_OUTER(__name, __in_out_type, __index_type)                                                                                                \
	void CNN_Gather_##__name##_2D_Outer(CNN_Gather_T *Arg)                                                                                                  \
	{                                                                                                                                                       \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();                                                                                     \
		unsigned int Chunk = ChunkSize(Arg->IndexLength),                                                                                               \
			     First = Chunk * CoreId,                                                                                                            \
			     Last = Min(First + Chunk, Arg->IndexLength);                                                                                       \
		__index_type *pIndex = &((__index_type *)Arg->Indexes)[First];                                                                                  \
		for (int i = First; i < Last; i++)                                                                                                              \
		{                                                                                                                                               \
			__index_type Index = *(pIndex++);                                                                                                       \
			for (int j = 0; j < Arg->OuterDim; j++)                                                                                                 \
			{                                                                                                                                       \
				__in_out_type *__restrict__ In = &((__in_out_type *)Arg->In)[j * Arg->InnerDim * Arg->InnerStride + Index * Arg->InnerStride];  \
				__in_out_type *__restrict__ Out = &((__in_out_type *)Arg->Out)[j * Arg->IndexLength * Arg->InnerStride + i * Arg->InnerStride]; \
				ParCopySeq(Out, In, Arg->InnerStride);                                                                                          \
			}                                                                                                                                       \
		}                                                                                                                                               \
	}

#define CNN_GATHER_2D_OUTER_BATCHED(__name, __in_out_type, __index_type)                                                                                                \
	void CNN_Gather_##__name##_2D_Outer(CNN_Gather_T *Arg)                                                                                                          \
	{                                                                                                                                                               \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();                                                                                             \
		unsigned int Chunk = ChunkSize(Arg->IndexLength),                                                                                                       \
			     First = Chunk * CoreId,                                                                                                                    \
			     Last = Min(First + Chunk, Arg->IndexLength);                                                                                               \
		__index_type *pIndex = &((__index_type *)Arg->Indexes)[First];                                                                                          \
		for (int i = First; i < Last; i++)                                                                                                                      \
		{                                                                                                                                                       \
			__index_type *pBatchIndex = pIndex++;                                                                                                           \
			for (int j = 0; j < Arg->OuterDim; j++)                                                                                                         \
			{                                                                                                                                               \
				__in_out_type *__restrict__ In = &((__in_out_type *)Arg->In)[j * Arg->InnerDim * Arg->InnerStride + (*pBatchIndex) * Arg->InnerStride]; \
				__in_out_type *__restrict__ Out = &((__in_out_type *)Arg->Out)[j * Arg->IndexLength * Arg->InnerStride + i * Arg->InnerStride];         \
				ParCopySeq(Out, In, Arg->InnerStride);                                                                                                  \
				pBatchIndex += Arg->IndexLength;                                                                                                        \
			}                                                                                                                                               \
		}                                                                                                                                                       \
	}

#define CNN_GATHER_2D(__name, __in_out_type, __index_type)                                                      \
	void CNN_Gather_##__name##_2D(CNN_Gather_T *Arg)                                                        \
	{                                                                                                       \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();                                     \
		unsigned int Chunk = ChunkSize(Arg->IndexLength),                                               \
			     First = Chunk * CoreId,                                                            \
			     Last = Min(First + Chunk, Arg->IndexLength);                                       \
		unsigned int Iter = Arg->InnerStride;                                                           \
		__index_type *pIndex = &((__index_type *)Arg->Indexes)[First];                                  \
		for (int i = First; i < Last; i++)                                                              \
		{                                                                                               \
			__index_type Index = *(pIndex++);                                                       \
			__in_out_type *__restrict__ In = &((__in_out_type *)Arg->In)[Index * Arg->InnerStride]; \
			__in_out_type *__restrict__ Out = &((__in_out_type *)Arg->Out)[i * Arg->InnerStride];   \
			ParCopySeq(Out, In, Arg->InnerStride);                                                  \
		}                                                                                               \
	}

#define CNN_GATHER_ELEMENTS_OUTER(__name, __in_out_type, __index_type)                      \
	void CNN_GatherElements_##__name##_Outer(CNN_Gather_T *Arg)                         \
	{                                                                                   \
		__in_out_type *__restrict__ In = (__in_out_type *)Arg->In;                  \
		__in_out_type *__restrict__ Out = (__in_out_type *)Arg->Out;                \
                                                                                            \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();                 \
		unsigned int Size = Arg->IndexLength;                                       \
		unsigned int Chunk = ChunkSize(Size),                                       \
			     First = Chunk * CoreId,                                        \
			     Last = Min(First + Chunk, Size);                               \
		__index_type *Indices = (__index_type *)Arg->Indexes;                       \
		for (int i = First; i < Last; i++)                                          \
		{                                                                           \
			for (int j = 0; j < Arg->InnerDim; j++)                             \
			{                                                                   \
				Out[i * Arg->InnerDim + j] =                                \
				    In[Indices[i * Arg->InnerDim + j] * Arg->InnerDim + j]; \
			}                                                                   \
		}                                                                           \
	}

#define CNN_GATHER_ELEMENTS_MIDDLE(__name, __in_out_type, __index_type)                         \
	void CNN_GatherElements_##__name##_Middle(CNN_Gather_T *Arg)                            \
	{                                                                                       \
		__in_out_type *__restrict__ In = (__in_out_type *)Arg->In;                      \
		__in_out_type *__restrict__ Out = (__in_out_type *)Arg->Out;                    \
                                                                                                \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();                     \
		unsigned int Size = Arg->IndexLength;                                           \
		unsigned int Chunk = ChunkSize(Size),                                           \
			     First = Chunk * CoreId,                                            \
			     Last = Min(First + Chunk, Size);                                   \
		__index_type *Indices = (__index_type *)Arg->Indexes;                           \
		unsigned int Index = 0, PartialIndex = 0;                                       \
		for (int i = 0; i < Arg->OuterDim; i++)                                         \
		{                                                                               \
			Index = PartialIndex + Arg->InnerDim * First;                           \
			__index_type *pIndex = &Indices[Index];                                 \
			__in_out_type *pOut = &Out[Index];                                      \
			for (int j = First; j < Last; j++)                                      \
			{                                                                       \
				for (int k = 0; k < Arg->InnerDim; k++)                         \
				{                                                               \
					*(pOut++) =                                             \
					    In[PartialIndex + *(pIndex++) * Arg->InnerDim + k]; \
				}                                                               \
			}                                                                       \
			PartialIndex += Arg->InnerDim * Arg->IndexLength;                       \
		}                                                                               \
	}

#define CNN_GATHER_ELEMENTS_MIDDLE_PAR(__name, __in_out_type, __index_type)                     \
	void CNN_GatherElements_##__name##_MiddlePar(CNN_Gather_T *Arg)                         \
	{                                                                                       \
		__in_out_type *__restrict__ In = (__in_out_type *)Arg->In;                      \
		__in_out_type *__restrict__ Out = (__in_out_type *)Arg->Out;                    \
                                                                                                \
		unsigned int CoreId = gap_coreid() == 9 ? 0 : gap_coreid();                     \
		unsigned int Size = Arg->OuterDim;                                              \
		unsigned int Chunk = ChunkSize(Size),                                           \
			     First = Chunk * CoreId,                                            \
			     Last = Min(First + Chunk, Size);                                   \
		__index_type *Indices = (__index_type *)Arg->Indexes;                           \
		unsigned int Index = 0,                                                         \
			     PartialIndex = Arg->InnerDim * Arg->IndexLength * First;           \
		for (int i = First; i < Last; i++)                                              \
		{                                                                               \
			__index_type *pIndex = &Indices[PartialIndex];                          \
			__in_out_type *pOut = &Out[PartialIndex];                               \
			for (int j = 0; j < Arg->IndexLength; j++)                              \
			{                                                                       \
				for (int k = 0; k < Arg->InnerDim; k++)                         \
				{                                                               \
					*(pOut++) =                                             \
					    In[PartialIndex + *(pIndex++) * Arg->InnerDim + k]; \
				}                                                               \
			}                                                                       \
			PartialIndex += Arg->InnerDim * Arg->IndexLength;                       \
		}                                                                               \
	}

CNN_GATHER_1D(8_8, signed char, unsigned char)
CNN_GATHER_1D(16_8, signed short, unsigned char)
CNN_GATHER_1D(8_16, signed char, unsigned short)
CNN_GATHER_1D(16_16, signed short, unsigned short)
CNN_GATHER_1D(8_32, signed char, unsigned int)
CNN_GATHER_1D(16_32, signed short, unsigned int)

CNN_GATHER_1D_OUTER(8_8, signed char, unsigned char)
CNN_GATHER_1D_OUTER(16_8, signed short, unsigned char)
CNN_GATHER_1D_OUTER(8_16, signed char, unsigned short)
CNN_GATHER_1D_OUTER(16_16, signed short, unsigned short)
CNN_GATHER_1D_OUTER(8_32, signed char, unsigned int)
CNN_GATHER_1D_OUTER(16_32, signed short, unsigned int)

CNN_GATHER_1D_OUTER_BATCHED(8_8_Batched, signed char, unsigned char)
CNN_GATHER_1D_OUTER_BATCHED(16_8_Batched, signed short, unsigned char)
CNN_GATHER_1D_OUTER_BATCHED(8_16_Batched, signed char, unsigned short)
CNN_GATHER_1D_OUTER_BATCHED(16_16_Batched, signed short, unsigned short)
CNN_GATHER_1D_OUTER_BATCHED(8_32_Batched, signed char, unsigned int)
CNN_GATHER_1D_OUTER_BATCHED(16_32_Batched, signed short, unsigned int)

CNN_GATHER_ELEMENTS_OUTER(8_8, signed char, unsigned char)
CNN_GATHER_ELEMENTS_OUTER(8_16, signed char, unsigned short)
CNN_GATHER_ELEMENTS_OUTER(8_32, signed char, unsigned int)
CNN_GATHER_ELEMENTS_OUTER(16_8, signed short, unsigned char)
CNN_GATHER_ELEMENTS_OUTER(16_16, signed short, unsigned short)
CNN_GATHER_ELEMENTS_OUTER(16_32, signed short, unsigned int)

CNN_GATHER_ELEMENTS_MIDDLE(8_8, signed char, unsigned char)
CNN_GATHER_ELEMENTS_MIDDLE(8_16, signed char, unsigned short)
CNN_GATHER_ELEMENTS_MIDDLE(8_32, signed char, unsigned int)
CNN_GATHER_ELEMENTS_MIDDLE(16_8, signed short, unsigned char)
CNN_GATHER_ELEMENTS_MIDDLE(16_16, signed short, unsigned short)
CNN_GATHER_ELEMENTS_MIDDLE(16_32, signed short, unsigned int)

CNN_GATHER_ELEMENTS_MIDDLE_PAR(8_8, signed char, unsigned char)
CNN_GATHER_ELEMENTS_MIDDLE_PAR(8_16, signed char, unsigned short)
CNN_GATHER_ELEMENTS_MIDDLE_PAR(8_32, signed char, unsigned int)
CNN_GATHER_ELEMENTS_MIDDLE_PAR(16_8, signed short, unsigned char)
CNN_GATHER_ELEMENTS_MIDDLE_PAR(16_16, signed short, unsigned short)
CNN_GATHER_ELEMENTS_MIDDLE_PAR(16_32, signed short, unsigned int)

CNN_GATHER_2D_OUTER(8_8, signed char, unsigned char)
CNN_GATHER_2D_OUTER(8_16, signed char, unsigned short)
CNN_GATHER_2D_OUTER(8_32, signed char, unsigned int)

CNN_GATHER_2D_OUTER_BATCHED(8_8_Batched, signed char, unsigned char)
CNN_GATHER_2D_OUTER_BATCHED(8_16_Batched, signed char, unsigned short)
CNN_GATHER_2D_OUTER_BATCHED(8_32_Batched, signed char, unsigned int)

CNN_GATHER_2D(8_8, signed char, unsigned char)
CNN_GATHER_2D(8_16, signed char, unsigned short)
CNN_GATHER_2D(8_32, signed char, unsigned int)

#pragma GCC diagnostic pop
