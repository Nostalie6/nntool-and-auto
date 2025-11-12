#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"

#include <stdio.h>
#include "FastFloatApprox16.h"
#include "DspLib.h"

static int CoreCountDynamic = 1;
static int ActiveCore = gap_ncore();
static inline unsigned int __attribute__((always_inline)) ChunkSize(unsigned int X)

{
	unsigned int NCore;
	unsigned int Log2Core;
	unsigned int Chunk;

	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	Log2Core = gap_fl1(NCore);
	Chunk = (X>>Log2Core) + ((X&(NCore-1))!=0);
	return Chunk;
}


void KerParMatVectDSP_f16(MatVect_DSP_T *Arg)

{
	f16 * __restrict__ In1 = Arg->In1;
	f16 * __restrict__ In2 = Arg->In2;
	f16 * __restrict__ Out = Arg->Out;
	int InDim = Arg->InDim;
	int OutDim = Arg->OutDim;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(OutDim);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Min(First+ChunkCell, OutDim);
	int i,j;
	v2h * __restrict__ VectIn = (v2h *) In1;

	for (i=First; i<Last; i++) {
		v2h * __restrict__ Filt = (v2h *) (&In2[i*InDim]);
		v2h Acc = (v2h) {0.0, 0.0};
		for (j = 0; j<(InDim/(2*2)); j++) {
			Acc += VectIn[2*j] * Filt[2*j];
			Acc += VectIn[2*j+1] * Filt[2*j+1];
		}
		if (InDim&0x2) Acc += VectIn[InDim/2-1] * Filt[InDim/2-1];
		f16 A = Acc[0]+Acc[1];
		if (InDim&0x1) A += In1[InDim-1]*In2[i*InDim+InDim-1];
		Out[i] = A;
	}
	gap_waitbarrier(0);
}

void KerParMatVectDSP_f16a(MatVect_DSP_T *Arg)

{
	f16a * __restrict__ In1 = Arg->In1;
	f16a * __restrict__ In2 = Arg->In2;
	f16a * __restrict__ Out = Arg->Out;
	int InDim = Arg->InDim;
	int OutDim = Arg->OutDim;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(OutDim);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Min(First+ChunkCell, OutDim);
	int i,j;
	v2ah * __restrict__ VectIn = (v2ah *) In1;

	for (i=First; i<Last; i++) {
		v2ah * __restrict__ Filt = (v2ah *) (&In2[i*InDim]);
		v2ah Acc = (v2ah) {0.0, 0.0};
		for (j = 0; j<(InDim/(2*2)); j++) {
			Acc += VectIn[2*j] * Filt[2*j];
			Acc += VectIn[2*j+1] * Filt[2*j+1];
		}
		if (InDim&0x2) Acc += VectIn[InDim/2-1] * Filt[InDim/2-1];
		f16a A = Acc[0]+Acc[1];
		if (InDim&0x1) A += In1[InDim-1]*In2[i*InDim+InDim-1];
		Out[i] = A;
	}
	gap_waitbarrier(0);
}


void KerParMatVectDSP_f32(MatVect_DSP_T *Arg)

{
	float * __restrict__ In1 = Arg->In1;
	float * __restrict__ In2 = Arg->In2;
	float * __restrict__ Out = Arg->Out;
	int InDim = Arg->InDim;
	int OutDim = Arg->OutDim;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(OutDim);
	unsigned int First = CoreId*ChunkCell;
	unsigned int Last  = Min(First+ChunkCell, OutDim);
	int i,j;

	for (i=First; i<Last; i++) {
		float Acc = 0;
		for (j = 0; j<(InDim/2); j++) {
			Acc += In1[2*j  ] * In2[i*InDim + 2*j  ];
			Acc += In1[2*j+1] * In2[i*InDim + 2*j+1];
		}
		if (InDim&0x1) Acc += In1[InDim-1]*In2[i*InDim+InDim-1];
		Out[i] = Acc;
	}
	gap_waitbarrier(0);
}

#pragma GCC diagnostic pop
