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

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpointer-sign"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"

#include "at_api.h"
#include "CNN_BasicKernels_fp32.h"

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

#define B_CLR(x, bits)	((x)&(~((1<<(bits))-1)))

static inline void Copy(char *__restrict__ To, char *__restrict__ From, unsigned int Size, unsigned int CoreId)

{
        unsigned int Chunk = ChunkSize(Size), First = Min(Chunk*CoreId, Size), Last = Min(First+Chunk, Size);
        unsigned int Iter = Max(0, Last-First);

	int *pFrom = (int *) (From+First), *pTo = (int *) (To+First);
        for (int i=0; i<Iter/8; i++) {
                int V0 = pFrom[2*i], V1 = pFrom[2*i+1];
		pTo[2*i] = V0; pTo[2*i+1] = V1;
	}
	if (Iter & 0x4) *((int *) (To + First + B_CLR(Iter, 3))) = *((int *) (From + First + B_CLR(Iter, 3)));
	if (Iter & 0x2) *((short int *) (To + First + B_CLR(Iter, 2))) = *((short int *) (From + First + B_CLR(Iter, 2)));
	if (Iter & 0x1) *((signed char *) (To + First + Iter - 1)) = *((signed char *) (From + First + Iter - 1));
}

static inline void Zero(char *__restrict__ To, unsigned int Size, unsigned int CoreId)

{
        unsigned int Chunk = ChunkSize(Size), First = Min(Chunk*CoreId, Size), Last = Min(First+Chunk, Size);
        int Iter = Max(0, Last-First);

	int *pTo = (int *) (To+First);
        for (int i=0; i<Iter/8; i++) {
		pTo[2*i] = 0; pTo[2*i+1] = 0;
	}
	if (Iter & 0x4) *((int *) (To + First + B_CLR(Iter, 3))) = 0;
	if (Iter & 0x2) *((short int *) (To + First + B_CLR(Iter, 2))) = 0;
	if (Iter & 0x1) *((signed char *) (To + First + Iter - 1)) = 0;
}


void KerParLSTM_fp32(KerLSTM_fp32_T *Arg)

{
	/*	Sequences
	 	In:	DimIn!=0, Hout==0
		InOut:	DimIn!=0, Hout!=0
		None:	DimIn==0, Hout==0
		Out:	DimIn==0, Hout!=0

	*/
	int PerChannelQuant = 0;
        unsigned short int DimBatch = Arg->DimBatch;
        unsigned short int NBatch = Arg->NBatch;
        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        float *__restrict__ StateInOut = Arg->StateInOut;
        float *__restrict__ State = Arg->State;
        float *__restrict__ Xin= Arg->Xin;
        float *__restrict__ Wf = (float *__restrict__) Arg->Wf;
        float *__restrict__ Bf = Arg->Bf;
        float *__restrict__ Wi = (float *__restrict__) Arg->Wi;
        float *__restrict__ Bi = Arg->Bi;
        float *__restrict__ Wg = (float *__restrict__) Arg->Wg;
        float *__restrict__ Bg = Arg->Bg;
        float *__restrict__ Wo = (float *__restrict__) Arg->Wo;
        float *__restrict__ Bo = Arg->Bo;
        float *__restrict__ Hout = Arg->Hout;
        unsigned short int Nout = Arg->Nout;

	unsigned int Nin = DimState+DimIn;
	unsigned int NS = Nin;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(Nout);
	unsigned int First = Min(CoreId*ChunkCell, Nout);
	unsigned int Last  = Min(First+ChunkCell, Nout);
	unsigned int OutBase = Arg->OutBase;
	// First += Arg->OutBase; Last += Arg->OutBase;

	if (Arg->FirstOut) {
		if (Arg->FirstCell && Arg->Reset) Zero((char *__restrict__) State, 2*4*DimState*NBatch, CoreId);
		else if (DimBatch == 1) Copy((char *__restrict__) State, (char *__restrict__) StateInOut, 2*4*DimState, CoreId);
		else {
			Copy((char *__restrict__) State, (char *__restrict__) &StateInOut[NBatch*DimState], 4*DimState, CoreId);
			Copy((char *__restrict__) &State[DimState], (char *__restrict__) &StateInOut[DimState*(DimBatch+NBatch)], 4*DimState, CoreId);
		}
		gap_waitbarrier(0);
	}
        if (Xin) {
                Copy((char *__restrict__) (State+2*DimState), (char *__restrict__) Xin, 4*DimIn, CoreId);
                gap_waitbarrier(0);
	} else Nin -= DimIn;
	int Off = Nin/2;

	float *pIn = (float *) (State+DimState);
	float *pf  = (float *) (Wf+Nin*First);
	float *pi  = (float *) (Wi+Nin*First);
	float *pg  = (float *) (Wg+Nin*First);
	float *po  = (float *) (Wo+Nin*First);
	for (int o=First; o<Last; o++) {
		float Of = Bf[o];
                float Oi = Bi[o];
                float Og = Bg[o];
                float Oo = Bo[o];
		for (int i=0; i<Nin/2; i++) {
			Of += pIn[2*i  ] * pf[2*i  ];
                        Of += pIn[2*i+1] * pf[2*i+1];
			Oi += pIn[2*i  ] * pi[2*i  ];
                        Oi += pIn[2*i+1] * pi[2*i+1];
			Og += pIn[2*i  ] * pg[2*i  ];
                        Og += pIn[2*i+1] * pg[2*i+1];
			Oo += pIn[2*i  ] * po[2*i  ];
                        Oo += pIn[2*i+1] * po[2*i+1];
		}
		if (Nin&0x1) {
			Of += pIn[Nin-1] * pf[Nin-1];
			Oi += pIn[Nin-1] * pi[Nin-1];
			Og += pIn[Nin-1] * pg[Nin-1];
			Oo += pIn[Nin-1] * po[Nin-1];
		}

		/* Of = HSigmoid(Scaled(Of)) */
		float __Of = FastSigmoidF32((float) Of);

		/* Oi = HSigmoid(Scaled(Oi)) */
		float __Oi = FastSigmoidF32((float) Oi);

		/* Og = HTanh(Scaled(Og)) */
		float __Og = FastTanhF32((float) Og);

        	/* Oo = HSigmoid(Scaled(Oo)) */
		float __Oo = FastSigmoidF32((float) Oo);

        	float __X1 = __Of * ((float) State[o+OutBase]) + __Oi * __Og;
        	if (StateInOut) StateInOut[DimState*NBatch+o+OutBase] = __X1;

		/* X1 = HTanh(X1) */
		__X1 = FastTanhF32(__X1);

        	float X2 = (__Oo * __X1);
        	if (StateInOut) StateInOut[DimState*(DimBatch+NBatch)+o+OutBase] = X2;
		if (Hout) Hout[o] = X2;

		pf = pf + NS;
		pi = pi + NS;
		pg = pg + NS;
		po = po + NS;
	}
	gap_waitbarrier(0);
}

void KerParLSTMDynQ_fp32(KerLSTM_fp32_T *Arg)

{
	/*	Sequences
	 	In:	DimIn!=0, Hout==0
		InOut:	DimIn!=0, Hout!=0
		None:	DimIn==0, Hout==0
		Out:	DimIn==0, Hout!=0

	*/
	int PerChannelQuant = 0;
        unsigned short int DimBatch = Arg->DimBatch;
        unsigned short int NBatch = Arg->NBatch;
        unsigned short int DimState = Arg->DimState;
        unsigned short int DimIn = Arg->DimIn;
        float *__restrict__ StateInOut = Arg->StateInOut;
        float *__restrict__ State = Arg->State;
        float *__restrict__ Xin= Arg->Xin;
        signed char *__restrict__ Wf = (signed char *__restrict__) Arg->Wf;
        float *__restrict__ Bf = Arg->Bf;
        signed char *__restrict__ Wi = (signed char *__restrict__) Arg->Wi;
        float *__restrict__ Bi = Arg->Bi;
        signed char *__restrict__ Wg = (signed char *__restrict__) Arg->Wg;
        float *__restrict__ Bg = Arg->Bg;
        signed char *__restrict__ Wo = (signed char *__restrict__) Arg->Wo;
        float *__restrict__ Bo = Arg->Bo;
        float *__restrict__ Hout = Arg->Hout;
        unsigned short int Nout = Arg->Nout;
        float *__restrict__ WScales = Arg->WScales;

	unsigned int Nin = DimState+DimIn;
	unsigned int NS = Nin;
	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(Nout);
	unsigned int First = Min(CoreId*ChunkCell, Nout);
	unsigned int Last  = Min(First+ChunkCell, Nout);
	unsigned int OutBase = Arg->OutBase;
	// First += Arg->OutBase; Last += Arg->OutBase;

	if (Arg->FirstOut) {
		if (Arg->FirstCell && Arg->Reset) Zero((char *__restrict__) State, 2*4*DimState*NBatch, CoreId);
		else if (DimBatch == 1) Copy((char *__restrict__) State, (char *__restrict__) StateInOut, 2*4*DimState, CoreId);
		else {
			Copy((char *__restrict__) State, (char *__restrict__) &StateInOut[NBatch*DimState], 4*DimState, CoreId);
			Copy((char *__restrict__) &State[DimState], (char *__restrict__) &StateInOut[DimState*(DimBatch+NBatch)], 4*DimState, CoreId);
		}
		gap_waitbarrier(0);
	}
        if (Xin) {
                Copy((char *__restrict__) (State+2*DimState), (char *__restrict__) Xin, 4*DimIn, CoreId);
                gap_waitbarrier(0);
	} else Nin -= DimIn;
	int Off = Nin/2;

	float *pIn = (float *) (State+DimState);
	signed char *pf  = (signed char *) (Wf+Nin*First);
	signed char *pi  = (signed char *) (Wi+Nin*First);
	signed char *pg  = (signed char *) (Wg+Nin*First);
	signed char *po  = (signed char *) (Wo+Nin*First);
	for (int o=First; o<Last; o++) {
		float Of = 0.0; //Bf[o];
                float Oi = 0.0; //Bi[o];
                float Og = 0.0; //Bg[o];
                float Oo = 0.0; //Bo[o];
		for (int i=0; i<Nin/2; i++) {
			Of += pIn[2*i  ] * pf[2*i  ];
                        Of += pIn[2*i+1] * pf[2*i+1];
			Oi += pIn[2*i  ] * pi[2*i  ];
                        Oi += pIn[2*i+1] * pi[2*i+1];
			Og += pIn[2*i  ] * pg[2*i  ];
                        Og += pIn[2*i+1] * pg[2*i+1];
			Oo += pIn[2*i  ] * po[2*i  ];
                        Oo += pIn[2*i+1] * po[2*i+1];
		}
		if (Nin&0x1) {
			Of += pIn[Nin-1] * pf[Nin-1];
			Oi += pIn[Nin-1] * pi[Nin-1];
			Og += pIn[Nin-1] * pg[Nin-1];
			Oo += pIn[Nin-1] * po[Nin-1];
		}
                Of = (Of * WScales[0]) + Bf[o];
                Oi = (Oi * WScales[1]) + Bi[o];
                Og = (Og * WScales[2]) + Bg[o];
                Oo = (Oo * WScales[3]) + Bo[o];

		/* Of = HSigmoid(Scaled(Of)) */
		float __Of = FastSigmoidF32((float) Of);

		/* Oi = HSigmoid(Scaled(Oi)) */
		float __Oi = FastSigmoidF32((float) Oi);

		/* Og = HTanh(Scaled(Og)) */
		float __Og = FastTanhF32((float) Og);

        	/* Oo = HSigmoid(Scaled(Oo)) */
		float __Oo = FastSigmoidF32((float) Oo);

        	float __X1 = __Of * ((float) State[o+OutBase]) + __Oi * __Og;
        	if (StateInOut) StateInOut[DimState*NBatch+o+OutBase] = __X1;

		/* X1 = HTanh(X1) */
		__X1 = FastTanhF32(__X1);

        	float X2 = (__Oo * __X1);
        	if (StateInOut) StateInOut[DimState*(DimBatch+NBatch)+o+OutBase] = X2;
		if (Hout) Hout[o] = X2;

		pf = pf + NS;
		pi = pi + NS;
		pg = pg + NS;
		po = po + NS;
	}
	gap_waitbarrier(0);
}

void KerParGRU_fp32(KerGRU_fp32_T *Arg)

{

	/*	Sequences
	 	In:	DimIn!=0, Hout==0
		InOut:	DimIn!=0, Hout!=0
		None:	DimIn==0, Hout==0
		Out:	DimIn==0, Hout!=0

	*/
	float *__restrict__ StateInOut = Arg->StateInOut;
	float *__restrict__ State = Arg->State;
        float *__restrict__ Xin= Arg->Xin;
        unsigned int DimState = Arg->DimState;
        unsigned int DimIn = Arg->DimIn;
        float *__restrict__ Wr = (float *__restrict__) Arg->Wr;
        float *__restrict__ Br = Arg->Br;
        float *__restrict__ Wz = (float *__restrict__) Arg->Wz;
        float *__restrict__ Bz = Arg->Bz;
        float *__restrict__ Wh = (float *__restrict__) Arg->Wh;
        float *__restrict__ Bwh = Arg->Bwh;
        float *__restrict__ Brh = Arg->Brh;
        float *__restrict__ Sbuff = Arg->Sbuff;
        float *__restrict__ Hout = Arg->Hout;
        unsigned short int Nout = Arg->Nout;

	unsigned int Nin = DimState+DimIn;
	unsigned int NS = Nin;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(Nout);
	unsigned int First = Min(CoreId*ChunkCell, Nout);
	unsigned int Last  = Min(First+ChunkCell, Nout);
	unsigned int OutBase = Arg->OutBase;
	// First += Arg->OutBase; Last += Arg->OutBase;

	if (Arg->FirstOut) {
		if (Arg->FirstCell && Arg->Reset) Zero((char *__restrict__) State, 4*DimState, CoreId);
		else Copy((char *__restrict__) State, (char *__restrict__) StateInOut, 4*DimState, CoreId);
		gap_waitbarrier(0);
	}
        if (Xin) {
                Copy((char *__restrict__) (State+DimState), (char *__restrict__) Xin, 4*DimIn, CoreId);
                gap_waitbarrier(0);
	} else Nin -= DimIn;

	/* Fisrt eval Sbuff<DimState> = HSigmoid(NLP(StateInOut<DimState+DimIn>, Wr<DimState+DimIn>, Br<DimState>)) !*! StateInOut<DimState>
	   !*! is Hadammard product (elemt wise product)
	   Actual dimension of Sbuff is <DimState+DimIn>
	   Previous step has copied StateInOut into the DimIn last items of Sbuff
	*/
	float *pState = (float *) State;
	float *pIn    = (float *) Xin;
	float *pr     = (float *) (Wr+Nin*First);
	float *pz     = (float *) (Wz+Nin*First);
	float *ph     = (float *) (Wh+Nin*First);
	for (int o=First; o<Last; o++) {
		/* MatMul(State, Wr) */
		float Or = Br[o];
		float Oz = Bz[o];
		float Oh = Brh[o];
		for (int i=0; i<DimState/2; i++) {
			Or += pState[2*i  ] * pr[2*i  ];
                        Or += pState[2*i+1] * pr[2*i+1];
			Oz += pState[2*i  ] * pz[2*i  ];
                        Oz += pState[2*i+1] * pz[2*i+1];
			Oh += pState[2*i  ] * ph[2*i  ];
                        Oh += pState[2*i+1] * ph[2*i+1];
		}
		if (DimState&0x1) {
			Or += pState[DimState-1] * pr[DimState-1];
			Oz += pState[DimState-1] * pz[DimState-1];
			Oh += pState[DimState-1] * ph[DimState-1];
		}
		pr = (pr + DimState);
		pz = (pz + DimState);
		ph = (ph + DimState);
		/* MatMul(In, Wi) */
		float Or_in = (float) 0.0;
		float Oz_in = (float) 0.0;
		float Oh_in = (float) Bwh[o];
		if (Xin) {
			for (int i=0; i<DimIn/2; i++) {
				Or_in += pIn[2*i  ] * pr[2*i  ];
                                Or_in += pIn[2*i+1] * pr[2*i+1];
				Oz_in += pIn[2*i  ] * pz[2*i  ];
                                Oz_in += pIn[2*i+1] * pz[2*i+1];
				Oh_in += pIn[2*i  ] * ph[2*i  ];
                                Oh_in += pIn[2*i+1] * ph[2*i+1];
			}
			if (DimIn&0x1) {
				Or_in += pIn[DimIn-1] * pr[DimIn-1];
				Oz_in += pIn[DimIn-1] * pz[DimIn-1];
				Oh_in += pIn[DimIn-1] * ph[DimIn-1];
			}
			Or += Or_in;
			Oz += Oz_in;
			pr = pr + DimIn;
			pz = pz + DimIn;
			ph = ph + DimIn;
		}

		/* Or = HSigmoid(Scaled(Or)) !*! StateInOut[o] */
		float __Or = FastSigmoidF32((float) Or);

		/* Or = HSigmoid(Scaled(Or)) !*! StateInOut[o] */
		float __Oz = FastSigmoidF32((float) Oz);

                float __Oh_in = (float) Oh_in;
                float __Oh = (float) Oh;
		__Oh = FastTanhF32(__Oh*__Or + __Oh_in);

		/* Oht = HTanh(Oh) */
		//F16 Oht = Fast_Tanh_fp16(Oh);

		/* Oh = (1-Oz)*StateInOut[o] + Oz*Oht */
		__Oh = ((float) 1.0 - __Oz) * __Oh + __Oz*((float) State[o+OutBase]);

		if (StateInOut) StateInOut[OutBase+o] = __Oh;
		if (Hout)	Hout[o] = __Oh;
	}
	gap_waitbarrier(0);
}


void KerParGRUDynQ_fp32(KerGRU_fp32_T *Arg)

{

	/*	Sequences
	 	In:	DimIn!=0, Hout==0
		InOut:	DimIn!=0, Hout!=0
		None:	DimIn==0, Hout==0
		Out:	DimIn==0, Hout!=0

	*/
	float *__restrict__ StateInOut = Arg->StateInOut;
	float *__restrict__ State = Arg->State;
        float *__restrict__ Xin= Arg->Xin;
        unsigned int DimState = Arg->DimState;
        unsigned int DimIn = Arg->DimIn;
        signed char *__restrict__ Wr = (signed char *__restrict__) Arg->Wr;
        float *__restrict__ Br = Arg->Br;
        signed char *__restrict__ Wz = (signed char *__restrict__) Arg->Wz;
        float *__restrict__ Bz = Arg->Bz;
        signed char *__restrict__ Wh = (signed char *__restrict__) Arg->Wh;
        float *__restrict__ Bwh = Arg->Bwh;
        float *__restrict__ Brh = Arg->Brh;
        float *__restrict__ Sbuff = Arg->Sbuff;
        float *__restrict__ Hout = Arg->Hout;
        float *__restrict__ WScales = (float *__restrict__) Arg->WScales;
        unsigned short int Nout = Arg->Nout;

	unsigned int Nin = DimState+DimIn;
	unsigned int NS = Nin;

	unsigned int CoreId = gap_coreid();
	unsigned int ChunkCell = ChunkSize(Nout);
	unsigned int First = Min(CoreId*ChunkCell, Nout);
	unsigned int Last  = Min(First+ChunkCell, Nout);
	unsigned int OutBase = Arg->OutBase;
	// First += Arg->OutBase; Last += Arg->OutBase;

	if (Arg->FirstOut) {
		if (Arg->FirstCell && Arg->Reset) Zero((char *__restrict__) State, 4*DimState, CoreId);
		else Copy((char *__restrict__) State, (char *__restrict__) StateInOut, 4*DimState, CoreId);
		gap_waitbarrier(0);
	}
        if (Xin) {
                Copy((char *__restrict__) (State+DimState), (char *__restrict__) Xin, 4*DimIn, CoreId);
                gap_waitbarrier(0);
	} else Nin -= DimIn;

	/* Fisrt eval Sbuff<DimState> = HSigmoid(NLP(StateInOut<DimState+DimIn>, Wr<DimState+DimIn>, Br<DimState>)) !*! StateInOut<DimState>
	   !*! is Hadammard product (elemt wise product)
	   Actual dimension of Sbuff is <DimState+DimIn>
	   Previous step has copied StateInOut into the DimIn last items of Sbuff
	*/
	float *pState = (float *) State;
	float *pIn    = (float *) Xin;
	signed char *pr     = (signed char *) (Wr+Nin*First);
	signed char *pz     = (signed char *) (Wz+Nin*First);
	signed char *ph     = (signed char *) (Wh+Nin*First);
	for (int o=First; o<Last; o++) {
		/* MatMul(State, Wr) */
		float Or = 0.0;
		float Oz = 0.0;
		float Oh = 0.0;
		for (int i=0; i<DimState/2; i++) {
			Or += pState[2*i  ] * pr[2*i  ];
                        Or += pState[2*i+1] * pr[2*i+1];
			Oz += pState[2*i  ] * pz[2*i  ];
                        Oz += pState[2*i+1] * pz[2*i+1];
			Oh += pState[2*i  ] * ph[2*i  ];
                        Oh += pState[2*i+1] * ph[2*i+1];
		}
		if (DimState&0x1) {
			Or += pState[DimState-1] * pr[DimState-1];
			Oz += pState[DimState-1] * pz[DimState-1];
			Oh += pState[DimState-1] * ph[DimState-1];
		}
                Or = (Or * WScales[3]) + Br[o];
                Oz = (Oz * WScales[1]) + Bz[o];
                Oh = (Oh * WScales[5]) + Brh[o];

		pr = (pr + DimState);
		pz = (pz + DimState);
		ph = (ph + DimState);
		/* MatMul(In, Wi) */
		float Or_in = (float) 0.0;
		float Oz_in = (float) 0.0;
		float Oh_in = (float) 0.0; //Bwh[o];
		if (Xin) {
			for (int i=0; i<DimIn/2; i++) {
				Or_in += pIn[2*i  ] * pr[2*i  ];
                                Or_in += pIn[2*i+1] * pr[2*i+1];
				Oz_in += pIn[2*i  ] * pz[2*i  ];
                                Oz_in += pIn[2*i+1] * pz[2*i+1];
				Oh_in += pIn[2*i  ] * ph[2*i  ];
                                Oh_in += pIn[2*i+1] * ph[2*i+1];
			}
			if (DimIn&0x1) {
				Or_in += pIn[DimIn-1] * pr[DimIn-1];
				Oz_in += pIn[DimIn-1] * pz[DimIn-1];
				Oh_in += pIn[DimIn-1] * ph[DimIn-1];
			}
                        Or_in = (Or_in * WScales[2]);
                        Oz_in = (Oz_in * WScales[0]);
                        Oh_in = (Oh_in * WScales[4]) + Bwh[o];
			Or += Or_in;
			Oz += Oz_in;
			pr = pr + DimIn;
			pz = pz + DimIn;
			ph = ph + DimIn;
		}

		/* Or = HSigmoid(Scaled(Or)) !*! StateInOut[o] */
		float __Or = FastSigmoidF32((float) Or);

		/* Or = HSigmoid(Scaled(Or)) !*! StateInOut[o] */
		float __Oz = FastSigmoidF32((float) Oz);

                float __Oh_in = (float) Oh_in;
                float __Oh = (float) Oh;
		__Oh = FastTanhF32(__Oh*__Or + __Oh_in);

		/* Oht = HTanh(Oh) */
		//F16 Oht = Fast_Tanh_fp16(Oh);

		/* Oh = (1-Oz)*StateInOut[o] + Oz*Oht */
		__Oh = ((float) 1.0 - __Oz) * __Oh + __Oz*((float) State[o+OutBase]);

		if (StateInOut) StateInOut[OutBase+o] = __Oh;
		if (Hout)	Hout[o] = __Oh;
	}
	gap_waitbarrier(0);
}

#pragma GCC diagnostic pop
