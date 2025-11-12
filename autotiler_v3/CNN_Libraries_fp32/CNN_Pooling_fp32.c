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

static int FirstDefinedOutput(int F, int Pad, int Stride)

{
	// k*S - (F-1)/2 >=0 => k >= (((F-1)/2) + S-1)/S

	return ((Pad+Stride-1)/Stride);
}

static int LastDefinedOutput(int DimIn, int F, int PadL, int Stride)

{
	// k*S + ((F-1)/2 - PadL + F/2) < Dim  => k < (Dim-((F-1)/2 - PadL + (F/2)) + S-1)/S

	return ((DimIn - ((F-1)/2 - PadL + (F/2)) + Stride-1)/Stride);
}

static void __attribute__ ((noinline)) KerMaxPoolNxNStrideS_Border_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	v4s Pad,
	v4s PadOrg,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int Stride,
	float ReVal)

{
	unsigned int PadL=Pad[0], PadR=Pad[1], PadT=Pad[2], PadB=Pad[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];
	int PadROrg = PadOrg[1], PadBOrg = PadOrg[3];
	int Fw2 = (Fw-1)/2, Fh2 = (Fh-1)/2;
	int Hi_F = Fh2 - PadTOrg;
	int Hi_L = Hi_F + (Ho_L-1)*Stride;	// iff Hi_L>Hi_F
	int Wi_F = Fw2 - PadLOrg;
	int Wi_L = Wi_F + (Wo_L-1)*Stride;	// iff Wi_L>Wi_F

	if (PadT)
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			/* Top stripe: 0 .. Min(Ho_F, Ho), Along W all points are defined since we are in [Wo_F..Wo_L[  */
			for (unsigned int h=0; h<Ho_F; h++) {
				float Acc = (float) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) 
                                                Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				ht -= Stride; hb -= Stride;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				float Acc = (float) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++)
                                                Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				hb -= Stride;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++)
                                                Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				wl -= Stride; wr -= Stride;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++)
                                                Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				wr -= Stride;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++)
                                                        Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wl -= Stride; wr -= Stride;
				}
				ht -= Stride; hb -= Stride;
			}
		}
		if (PadR) { /* Upper right corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++)
                                                        Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wr -= Stride;
				}
				ht -= Stride; hb -= Stride;
			}
		}
	}
	if (PadB) {
		if (PadL) { /* Bottom Left corner */
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++)
                                                        Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wl -= Stride; wr -= Stride;
				}
				hb -= Stride;
			}
		}
		if (PadR) { /* Bottom Right corner */
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++)
                                                        Acc = Maxf32(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wr -= Stride;
				}
				hb -= Stride;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerMaxPoolNxMStrideSxSy_Border_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	v4s Pad,
	v4s PadOrg,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int StrideX,
	int StrideY,
	float ReVal)

{
	unsigned int PadL=Pad[0], PadR=Pad[1], PadT=Pad[2], PadB=Pad[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];
	int PadROrg = PadOrg[1], PadBOrg = PadOrg[3];
	int Fw2 = (Fw-1)/2, Fh2 = (Fh-1)/2;
	int Hi_F = Fh2 - PadTOrg;
	int Hi_L = Hi_F + (Ho_L-1)*StrideY;	// iff Hi_L>Hi_F
	int Wi_F = Fw2 - PadLOrg;
	int Wi_L = Wi_F + (Wo_L-1)*StrideX;	// iff Wi_L>Wi_F

	if (PadT)
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			/* Top stripe: 0 .. Min(Ho_F, Ho), Along W all points are defined since we are in [Wo_F..Wo_L[  */
			for (unsigned int h=0; h<Ho_F; h++) {
				float Acc = (float) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				ht -= StrideY; hb -= StrideY;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				float Acc = (float) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				hb -= StrideY;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				wl -= StrideX; wr -= StrideX;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = Maxf32(ReVal, Acc);
				wr -= StrideX;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wl -= StrideX; wr -= StrideX;
				}
				ht -= StrideY; hb -= StrideY;
			}
		}
		if (PadR) { /* Upper right corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wr -= StrideX;
				}
				ht -= StrideY; hb -= StrideY;
			}
		}
	}
	if (PadB) {
		if (PadL) { /* Bottom Left corner */
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wl -= StrideX; wr -= StrideX;
				}
				hb -= StrideY;
			}
		}
		if (PadR) { /* Bottom Right corner */
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = Maxf32(ReVal, Acc);
					wr -= StrideX;
				}
				hb -= StrideY;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerAvgPoolNxNStrideS_Border_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	v4s Pad,
	v4s PadOrg,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int Stride,
	float ReVal)

{
	unsigned int PadL=Pad[0], PadR=Pad[1], PadT=Pad[2], PadB=Pad[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];
	int PadROrg = PadOrg[1], PadBOrg = PadOrg[3];
	float PoolFactor = ((float)1.0)/((float)(Fw*Fh));
	int Fw2 = (Fw-1)/2, Fh2 = (Fh-1)/2;
	int Hi_F = Fh2 - PadTOrg;
	int Hi_L = Hi_F + (Ho_L-1)*Stride;	// iff Hi_L>Hi_F
	int Wi_F = Fw2 - PadLOrg;
	int Wi_L = Wi_F + (Wo_L-1)*Stride;	// iff Wi_L>Wi_F


	if (PadT)
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			/* Top stripe: 0 .. Min(Ho_F, Ho), Along W all points are defined since we are in [Wo_F..Wo_L[  */
			for (unsigned int h=0; h<Ho_F; h++) {
				float Acc = (float) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				ht -= Stride; hb -= Stride;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				float Acc = (float) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				hb -= Stride;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				wl -= Stride; wr -= Stride;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				wr -= Stride;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wl -= Stride; wr -= Stride;
				}
				ht -= Stride; hb -= Stride;
			}
		}
		if (PadR) { /* Upper right corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wr -= Stride;
				}
				ht -= Stride; hb -= Stride;
			}
		}
	}
	if (PadB) {
		if (PadL) { /* Bottom Left corner */
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wl -= Stride; wr -= Stride;
				}
				hb -= Stride;
			}
		}
		if (PadR) { /* Bottom Right corner */
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wr -= Stride;
				}
				hb -= Stride;
			}
		}
	}
}


static void __attribute__ ((noinline)) KerAvgPoolNxMStrideSxSy_Border_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	v4s Pad,
	v4s PadOrg,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int StrideX,
	int StrideY,
	float ReVal)

{
	unsigned int PadL=Pad[0], PadR=Pad[1], PadT=Pad[2], PadB=Pad[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];
	int PadROrg = PadOrg[1], PadBOrg = PadOrg[3];
	float PoolFactor = ((float)1.0)/((float)(Fw*Fh));
	int Fw2 = (Fw-1)/2, Fh2 = (Fh-1)/2;
	int Hi_F = Fh2 - PadTOrg;
	int Hi_L = Hi_F + (Ho_L-1)*StrideY;	// iff Hi_L>Hi_F
	int Wi_F = Fw2 - PadLOrg;
	int Wi_L = Wi_F + (Wo_L-1)*StrideX;	// iff Wi_L>Wi_F


	if (PadT)
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			/* Top stripe: 0 .. Min(Ho_F, Ho), Along W all points are defined since we are in [Wo_F..Wo_L[  */
			for (unsigned int h=0; h<Ho_F; h++) {
				float Acc = (float) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				ht -= StrideY; hb -= StrideY;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				float Acc = (float) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				hb -= StrideY;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				wl -= StrideX; wr -= StrideX;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				float Acc = (float) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
				wr -= StrideX;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wl -= StrideX; wr -= StrideX;
				}
				ht -= StrideY; hb -= StrideY;
			}
		}
		if (PadR) { /* Upper right corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wr -= StrideX;
				}
				ht -= StrideY; hb -= StrideY;
			}
		}
	}
	if (PadB) {
		if (PadL) { /* Bottom Left corner */
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wl -= StrideX; wr -= StrideX;
				}
				hb -= StrideY;
			}
		}
		if (PadR) { /* Bottom Right corner */
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
				for (unsigned int w=Wo_L; w<Wo; w++) {
					float Acc = (float) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = Maxf32(ReVal, Acc*PoolFactor);
					wr -= StrideX;
				}
				hb -= StrideY;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerMaxPoolNxNStrideS_Body_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	int PadL,
	int PadT,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int Stride,
	float ReVal)

{
        for (unsigned int w=Wo_F; w<Wo_L; w++) {
                for (unsigned int h=Ho_F; h<Ho_L; h++) {
                        float Acc = ReVal;
                        for (unsigned int i=0; i<Fh; i++) {
                                for (unsigned int j=0; j<Fw; j++)
                                        Acc = Maxf32(Acc, In[(h*Stride-PadT+i)*W + (w*Stride-PadL+j)]);
                        }
                        Out[Wo*h+w] = Acc;
                }
        }
}

static void __attribute__ ((noinline)) KerMaxPoolNxMStrideSxSy_Body_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	int PadL,
	int PadT,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int StrideX,
	int StrideY,
	float ReVal)

{
        for (unsigned int w=Wo_F; w<Wo_L; w++) {
                for (unsigned int h=Ho_F; h<Ho_L; h++) {
                        float Acc = ReVal;
                        for (unsigned int i=0; i<Fh; i++) {
                                for (unsigned int j=0; j<Fw; j++) Acc = Maxf32(Acc, In[(h*StrideY-PadT+i)*W + (w*StrideX-PadL+j)]);
                        }
                        Out[Wo*h+w] = Acc;
                }
        }
}

static void __attribute__ ((noinline)) KerAvgPoolNxNStrideS_Body_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	int PadL,
	int PadT,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int Stride,
	int DoReLU)

{
	float PoolFactor = ((float)1.0)/((float)(Fw*Fh));
	if (DoReLU) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				float S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					float *Line = (float *) &In[(h*Stride-PadT+i)*W + (w*Stride-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = Maxf32((float)0.0, S*PoolFactor);
			}
		}
	} else {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				float S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					float *Line = (float *) &In[(h*Stride-PadT+i)*W + (w*Stride-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = S*PoolFactor;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerAvgPoolNxMStrideSxSy_Body_fp32(
	float * __restrict__ In,
	float * __restrict__ Out,
	int Fw,
	int Fh,
	int PadL,
	int PadT,
	int W,
	int H,
	int Wo,
	int Wo_F,
	int Wo_L,
	int Ho,
	int Ho_F,
	int Ho_L,
	int StrideX,
	int StrideY,
	int DoReLU)

{
	float PoolFactor = ((float)1.0)/((float)(Fw*Fh));
	if (DoReLU) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				float S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					float *Line = (float *) &In[(h*StrideY-PadT+i)*W + (w*StrideX-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = Maxf32((float)0.0, S*PoolFactor);
			}
		}
	} else {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				float S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					float *Line = (float *) &In[(h*StrideY-PadT+i)*W + (w*StrideX-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = S*PoolFactor;
			}
		}
	}
}

static void KerGlobalMaxPool_fp32(
        float * __restrict__ In,
        float * __restrict__ Out,
        unsigned int W,
        unsigned int H,
        int Init)

{
	float M = Init?(-MAX_FLT32):*Out;

        for (int i=0; i<((W*H)/2); i++) {
		M = Maxf32(In[2*i],   M);
		M = Maxf32(In[2*i+1], M);
        }
	M = Maxf32(In[(W*H)-1], M);
	*Out = M;
}

static void KerGlobalAvgPool_fp32(
        float * __restrict__ In,
        float * __restrict__ Out,
        int W,
        int H,
	int Init)

{
	float Sum = Init ? ((float) 0.0) : *Out;

        for (int i=0; i<((W*H)/2); i++) {
                Sum += In[2*i] + In[2*i+1];
        }
        Sum += In[(W*H)-1];

        *Out = Sum; ///(W*H);
}

void KerParHWGlobalAvgPool_fp32(KerGlobalPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;
	static L1_CL_MEM float Reduct[8];

	unsigned int CoreId = gap_coreid();
	int FirstTile = Arg->TileIndex==0;
	unsigned int Chunk = ChunkSize(H*W);
	unsigned int First = Min(Chunk*CoreId, H*W);
	unsigned int Last = Min(First+Chunk, H*W);
        unsigned int Iter = Last-First;

	for (unsigned int of=0; of<OutFeatures; of++) {
                float Sum = (FirstTile || (CoreId != 0)) ? 0.0 : (*(Out+of));
                float *Vi = (float *) (In + of*W*H + First);

                for (int i=0; i<(Iter/2); i++) {
                        Sum += Vi[2*i] + Vi[2*i+1];
                }
                Reduct[CoreId] = Sum + In[of*W*H + (Last-1)];
		gap_waitbarrier(0);
		if (CoreId==0) {
                        Out[of] = Reduct[0];
			for (int i=1; i<gap_ncore(); i++) Out[of] += Reduct[i];
                        if (LastTile) Out[of] /= FullHW;
		}
		gap_waitbarrier(0);
        }
}

void KerParHWGlobalSum_fp32(KerGlobalPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;
	static L1_CL_MEM float Reduct[8];

	unsigned int CoreId = gap_coreid();
	int FirstTile = Arg->TileIndex==0;
	unsigned int Chunk = ChunkSize(H*W);
	unsigned int First = Min(Chunk*CoreId, H*W);
	unsigned int Last = Min(First+Chunk, H*W);
        unsigned int Iter = Last-First;

	for (unsigned int of=0; of<OutFeatures; of++) {
                float Sum = (FirstTile || (CoreId != 0)) ? 0.0 : (*(Out+of));
                float *Vi = (float *) (In + of*W*H + First);

                for (int i=0; i<(Iter/2); i++) {
                        Sum += Vi[2*i] + Vi[2*i+1];
                }
                Reduct[CoreId] = Sum + In[of*W*H + (Last-1)];
		gap_waitbarrier(0);
		if (CoreId==0) {
                        Out[of] = Reduct[0];
			for (int i=1; i<gap_ncore(); i++) Out[of] += Reduct[i];
		}
		gap_waitbarrier(0);
        }
}

/* Pooling group.
	Performs Max or Average pooling followed by an optional linear rectification (ReLU). Several output feature maps are evaluated in parallel, one output map per core

	Zero padding is optional (Arg->Pad)

	Arg->Oper == 0	Max Pooling, No ReLU
	Arg->Oper == 1	Max Pooling then ReLU
	Arg->Oper == 2	Average Pooling, No ReLU
	Arg->Oper == 3	Average Pooling then ReLU

	Input and output feature maps are short floats:
		KerPoolNxNStrideS_fp16		General case. Padding management: KerAvgPoolNxNStrideS_Border_fp32 or KerMaxPoolNxNStrideS_Border_fp32
			|------	KerMaxPoolNxNStrideS_Body_fp32
			|------	KerMaxPoolNxNStrideS_Border_fp32
			|------	KerAvgPoolNxNStrideS_Body_fp32
			|------	KerAvgPoolNxNStrideS_Border_fp32
		KerPoolNxMStrideSxSy_fp32		General case. Padding management: KerAvgPoolNxMStrideSxSy_Border_fp32 or KerMaxPoolNxMStrideSxSy_Border_fp32
			|------	KerMaxPoolNxMStrideSxSy_Body_fp32
			|------	KerMaxPoolNxMStrideSxSy_Border_fp32
			|------	KerAvgPoolNxMStrideSxSy_Body_fp32
			|------	KerAvgPoolNxMStrideSxSy_Border_fp32
	
*/


void KerParPoolNxNStrideS_fp32(KerPool_fp32_T *Arg)

{
	unsigned int FS=Arg->M, S=Arg->S;
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int Wref = W, Href = H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int PoolMax = (((int)Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	v4s PadIn = Arg->Pad;
	float ReVal = ((int)ReLU)?((float)0.0):-MAX_FLT32;

	int Wo = (Arg->UsedW-FS+PadIn[0]+PadIn[1])/S + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FS, PadIn[0], S)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FS, PadIn[0], S));
	int Ho = (Arg->UsedH-FS+PadIn[2]+PadIn[3])/S + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FS, PadIn[2], S)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FS, PadIn[2], S));

	if (PoolMax) {
		for (unsigned int of=First; of<Last; of++) {
			KerMaxPoolNxNStrideS_Body_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReVal);
			if ((int) PadIn) KerMaxPoolNxNStrideS_Border_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReVal);
		}
	} else {
		for (unsigned int of=First; of<Last; of++) {
			KerAvgPoolNxNStrideS_Body_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReLU);
			if ((int) PadIn) KerAvgPoolNxNStrideS_Border_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerParPoolNxMStrideSxSy_fp32(KerPool_fp32_T *Arg)

{
	unsigned int FSx=Arg->M, Sx=Arg->S;
	unsigned int FSy=Arg->My, Sy=Arg->Sy;
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int Wref = W, Href = H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int PoolMax = (((int)Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	v4s PadIn = Arg->Pad;
	float ReVal = ((int)ReLU)?(float)0.0:-MAX_FLT32;

	int Wo = (Arg->UsedW-FSx+PadIn[0]+PadIn[1])/Sx + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FSx, PadIn[0], Sx)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FSx, PadIn[0], Sx));
	int Ho = (Arg->UsedH-FSy+PadIn[2]+PadIn[3])/Sy + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FSy, PadIn[2], Sy)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FSy, PadIn[2], Sy));

	if (PoolMax) {
		for (unsigned int of=First; of<Last; of++) {
			KerMaxPoolNxMStrideSxSy_Body_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
			if ((int) PadIn) KerMaxPoolNxMStrideSxSy_Border_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		}
	} else {
		for (unsigned int of=First; of<Last; of++) {
			KerAvgPoolNxMStrideSxSy_Body_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReLU);
			if ((int) PadIn) KerAvgPoolNxMStrideSxSy_Border_fp32(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerParGlobalMaxPool_fp32(KerGlobalPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int FirstTile = Arg->TileIndex==0;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);

	for (unsigned int of=First; of<Last; of++) KerGlobalMaxPool_fp32(In+of*W*H, Out+of, W, H, FirstTile);
	gap_waitbarrier(0);
}

void KerParHWGlobalMaxPool_fp32(KerGlobalPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;
	static L1_CL_MEM float Reduct[8];

	unsigned int CoreId = gap_coreid();
	int FirstTile = Arg->TileIndex==0;
	unsigned int Chunk = ChunkSize(H*W);
	unsigned int First = Min(Chunk*CoreId, H*W);
	unsigned int Last = Min(First+Chunk, H*W);
        unsigned int Iter = Last-First;

	for (unsigned int of=0; of<OutFeatures; of++) {

                float M = (FirstTile || (CoreId != 0)) ? (-MAX_FLT32): (*(Out+of)) ;
                float *Vi = (float *) (In + of*W*H + First);

                for (int i=0; i<(Iter/2); i++) {
                        M = Maxf32(Vi[2*i  ], M);
                        M = Maxf32(Vi[2*i+1], M);
                }
                Reduct[CoreId] = Maxf32(M, In[of*W*H + Last-1]);
		gap_waitbarrier(0);
		if (CoreId==0) {
                        Out[of] = Reduct[0];
			for (int i=1; i<gap_ncore(); i++) Out[of] = Maxf32(Reduct[i], Out[of]);
		}
		gap_waitbarrier(0);
        }
}

void KerParGlobalAvgPool_fp32(KerGlobalPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int FirstTile = Arg->TileIndex==0;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	for (unsigned int of=First; of<Last; of++) {
                KerGlobalAvgPool_fp32(In+of*W*H, Out+of, W, H, FirstTile);
                if (LastTile) Out[of] /= FullHW;
        }
	gap_waitbarrier(0);
}

void KerParGlobalSum_fp32(KerGlobalPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	float * __restrict__ Out = Arg->Out;
	int FirstTile = Arg->TileIndex==0;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	for (unsigned int of=First; of<Last; of++) {
                KerGlobalAvgPool_fp32(In+of*W*H, Out+of, W, H, FirstTile);
        }
	gap_waitbarrier(0);
}

/* Pooling group.
	Performs Max or Average pooling followed by an optional linear rectification (ReLU). One output feature map is evaluated in parallel on all cores

	Zero padding is optional (Arg->Pad)

	Arg->Oper == 0	Max Pooling, No ReLU
	Arg->Oper == 1	Max Pooling then ReLU
	Arg->Oper == 2	Average Pooling, No ReLU
	Arg->Oper == 3	Average Pooling then ReLU

	Input and output feature maps are short floats:
		KerPoolNxNStrideS_fp32		General case. Padding management: KerAvgPoolNxNStrideS_Border_fp32 or KerMaxPoolNxNStrideS_Border_fp32
			|------	KerMaxPoolNxNStrideS_Body_fp32
			|------	KerMaxPoolNxNStrideS_Border_fp32
			|------	KerAvgPoolNxNStrideS_Body_fp32
			|------	KerAvgPoolNxNStrideS_Border_fp32
		KerPoolNxMStrideSxSy_fp32		General case. Padding management: KerAvgPoolNxMStrideSxSy_Border_fp32 or KerMaxPoolNxMStrideSxSy_Border_fp32
			|------	KerMaxPoolNxMStrideSxSy_Body_fp32
			|------	KerMaxPoolNxMStrideSxSy_Border_fp32
			|------	KerAvgPoolNxMStrideSxSy_Body_fp32
			|------	KerAvgPoolNxMStrideSxSy_Border_fp32
*/

void KerPoolNxNStrideS_fp32(KerPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	float * __restrict__ Out = Arg->Out;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int FS = Arg->M, S = Arg->S;
	v4s PadIn = Arg->Pad;
	int PoolMax = ((Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	int Wo = (Arg->UsedW-FS+PadIn[0]+PadIn[1])/S + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FS, PadIn[0], S)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FS, PadIn[0], S));
	int Ho = (Arg->UsedH-FS+PadIn[2]+PadIn[3])/S + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FS, PadIn[2], S)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FS, PadIn[2], S));
	float ReVal = ((int)ReLU)?(float)0.0:-MAX_FLT32;

	unsigned int CoreId = gap_coreid();

	if (Arg->Orientation) { // Horizontal
		unsigned int Chunk = ChunkSize(Wo);
		unsigned int First = Min(Chunk*CoreId, Wo);
		unsigned int Last = Min(First+Chunk, Wo);
		v4s PadOrg = PadIn;
		PadIn[0] *= (First==0); PadIn[1] *= (Last==Wo);
		if (PoolMax) {
			KerMaxPoolNxNStrideS_Body_fp32(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReVal);
			if ((int) PadIn) KerMaxPoolNxNStrideS_Border_fp32(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReVal);
		} else {
			KerAvgPoolNxNStrideS_Body_fp32(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReLU);
			if ((int) PadIn) KerAvgPoolNxNStrideS_Border_fp32(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReVal);
		}
	} else {
		unsigned int Chunk = ChunkSize(Ho);
		unsigned int First = Min(Chunk*CoreId, Ho);
		unsigned int Last = Min(First+Chunk, Ho);
		v4s PadOrg = PadIn;
		PadIn[2] *= (First==0); PadIn[3] *= (Last==Ho);
		if (PoolMax) {
			KerMaxPoolNxNStrideS_Body_fp32(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReVal);
			if ((int) PadIn) KerMaxPoolNxNStrideS_Border_fp32(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReVal);
		} else {
			KerAvgPoolNxNStrideS_Body_fp32(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReLU);
			if ((int) PadIn) KerAvgPoolNxNStrideS_Border_fp32(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerPoolNxMStrideSxSy_fp32(KerPool_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	float * __restrict__ Out = Arg->Out;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int FSx = Arg->M, Sx = Arg->S;
	unsigned int FSy = Arg->My, Sy = Arg->Sy;
	v4s PadIn = Arg->Pad;
	int PoolMax = ((Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	int Wo = (Arg->UsedW-FSx+PadIn[0]+PadIn[1])/Sx + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FSx, PadIn[0], Sx)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FSx, PadIn[0], Sx));
	int Ho = (Arg->UsedH-FSy+PadIn[2]+PadIn[3])/Sy + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FSy, PadIn[2], Sy)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FSy, PadIn[2], Sy));
	float ReVal = ((int)ReLU)?(float)0.0:-MAX_FLT32;

	unsigned int CoreId = gap_coreid();

	if (Arg->Orientation) { // Horizontal
		unsigned int Chunk = ChunkSize(Wo);
		unsigned int First = Min(Chunk*CoreId, Wo);
		unsigned int Last = Min(First+Chunk, Wo);
		v4s PadOrg = PadIn;
		PadIn[0] *= (First==0); PadIn[1] *= (Last==Wo);
		if (PoolMax) {
			KerMaxPoolNxMStrideSxSy_Body_fp32(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
			if ((int) PadIn) KerMaxPoolNxMStrideSxSy_Border_fp32(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		} else {
			KerAvgPoolNxMStrideSxSy_Body_fp32(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReLU);
			if ((int) PadIn) KerAvgPoolNxMStrideSxSy_Border_fp32(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		}
	} else {
		unsigned int Chunk = ChunkSize(Ho);
		unsigned int First = Min(Chunk*CoreId, Ho);
		unsigned int Last = Min(First+Chunk, Ho);
		v4s PadOrg = PadIn;
		PadIn[2] *= (First==0); PadIn[3] *= (Last==Ho);
		if (PoolMax) {
			KerMaxPoolNxMStrideSxSy_Body_fp32(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReVal);
			if ((int) PadIn) KerMaxPoolNxMStrideSxSy_Border_fp32(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReVal);
		} else {
			KerAvgPoolNxMStrideSxSy_Body_fp32(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReLU);
			if ((int) PadIn) KerAvgPoolNxMStrideSxSy_Border_fp32(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerParMaxPoolNxMStrideSxSy_HWC_fp32(Ker_MM_Pool_fp32_T *Arg)

{
        float *__restrict__ In = Arg->In;
        int W = Arg->W, H = Arg->H;
        int Fx = Arg->Fx, Sx = Arg->Sx;
        int Fy = Arg->Fy, Sy = Arg->Sy;
        int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
        int Feat = Arg->Feat;
        float * __restrict__ Out = Arg->Out;
        int Wo = Arg->Wo, Ho = Arg->Ho;

        unsigned int CoreId = gap_coreid(), ChunkCell = ChunkSize(Feat), First = Min(CoreId*ChunkCell, Feat), Last = Min(Feat, First+ChunkCell);
        int PosL = Arg->FirstTile?(-PadT):0;
        int Iter = Last-First;
        for (int l=0; l<Ho; l++) {
                int PosC = -PadL;
                int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
                int OffL = -Tb - Min(PosL, 0);
                for (int c=0; c<Wo; c++) {
                        int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
                        for (int f=0; f<Iter/2; f++) {
                                float M1 = ((float *)(In+Tb*W*Feat + Lb*Feat+First))[2*f];
                                float M2 = ((float *)(In+Tb*W*Feat + Lb*Feat+First))[2*f+1];
                                for (int j=Tb; j<Db; j++) {
                                        for (int i=Lb; i<Rb; i++) {
                                                M1 = Maxf32(M1, ((float *)(In+j*W*Feat + i*Feat+First))[2*f]);
                                                M2 = Maxf32(M2, ((float *)(In+j*W*Feat + i*Feat+First))[2*f+1]);
                                        }
                                }
                                ((float *)(Out+l*Wo*Feat + c*Feat+First))[2*f]   = M1;
                                ((float *)(Out+l*Wo*Feat + c*Feat+First))[2*f+1] = M2;
                        }
                        if (Iter&0x1) {
                                float M = (In+Tb*W*Feat + Lb*Feat+First)[Iter-1];
                                for (int j=Tb; j<Db; j++) {
                                        for (int i=Lb; i<Rb; i++)
                                                M = Maxf32(M, (In+j*W*Feat + i*Feat+First)[Iter-1]);
                                }
                                ((float *)(Out+l*Wo*Feat + c*Feat+First))[Iter-1] = M;
                        }
                        PosC += Sx;
                }
                PosL += Sy;
        }
        gap_waitbarrier(0);
}


void KerParAvgPoolNxMStrideSxSy_HWC_fp32(Ker_MM_Pool_fp32_T *Arg)

{
        float *__restrict__ In = Arg->In;
        int W = Arg->W, H = Arg->H;
        int Fx = Arg->Fx, Sx = Arg->Sx;
        int Fy = Arg->Fy, Sy = Arg->Sy;
        int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
        int Feat = Arg->Feat;
        float * __restrict__ Out = Arg->Out;
        int Wo = Arg->Wo, Ho = Arg->Ho;
	float PoolFactor = ((float)1.0)/((float)(Fx*Fy));

        unsigned int CoreId = gap_coreid(), ChunkCell = ChunkSize(Feat), First = Min(CoreId*ChunkCell, Feat), Last = Min(Feat, First+ChunkCell);
        int PosL = Arg->FirstTile?(-PadT):0;
        int Iter = Last-First;
        for (int l=0; l<Ho; l++) {
                int PosC = -PadL;
                int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
                int OffL = -Tb - Min(PosL, 0);
                for (int c=0; c<Wo; c++) {
                        int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
                        for (int f=0; f<Iter; f++) {
                                float S = (float) 0.0;
                                for (int j=Tb; j<Db; j++) {
                                        for (int i=Lb; i<Rb; i++) S += (In+j*W*Feat + i*Feat+First)[f];
                                }
                                ((float *)(Out+l*Wo*Feat + c*Feat+First))[f] = S*PoolFactor;
                        }
                        PosC += Sx;
                }
                PosL += Sy;
        }
        gap_waitbarrier(0);
}

void KerGlobalAverage1D_fp32(KerGlobalAverage1D_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;		// size H * W
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	float * __restrict__ MeanOut = Arg->MeanOut;	// size 1
	float * Reduct = Arg->Reduct; 		// size ncore

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		float *pIn = &In[First];
		float Sum = 0.0f;
		for (unsigned int i=0; i<Iter/2; i++) {
			Sum += *pIn++;
			Sum += *pIn++;
		}
		// Loop unroll
		if (Iter&0x1) Sum += *pIn;

		// Reduct in float 32
		Reduct[CoreId] = Sum;
		gap_waitbarrier(0);
		// Final reduction
		if (CoreId == 0) {
			for (unsigned int i=1; i<NCore; i++) Reduct[0] += Reduct[i];
			MeanOut[Channel] = (Reduct[0] / W);
		}
		In += W;
		gap_waitbarrier(0);
	}
}

void KerGlobalMeanNormRStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	float * __restrict__ MeanIn = Arg->MeanIn;
	float * __restrict__ MeanOut = Arg->MeanOut;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	float * __restrict__ Out = Arg->Out;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		float *pIn = &In[First];
		float *pOut = &Out[First];
		float Mean = MeanIn[Channel];
		Reduct[CoreId] = 0;
		for (unsigned int i=0; i<Iter; i++) {
			*pOut = *pIn++ - Mean;
			Reduct[CoreId] += *pOut * *pOut;
			pOut++;
		}
		gap_waitbarrier(0);
		if (CoreId == 0) {
			for (unsigned int i=1; i<NCore; i++) Reduct[0] += Reduct[i];
			MeanOut[Channel] = fastrsqrt(Reduct[0] / W);
		}
		In += W;
		Out += W;
		gap_waitbarrier(0);
	}
}

void KerGlobalMulStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	float * __restrict__ Out = Arg->Out;
	float * __restrict__ MeanIn = Arg->MeanIn;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	for (int Channel=0; Channel<H; Channel++) {
		float * pIn = &In[First];
		float * pOut = &Out[First];
		float Mean = MeanIn[Channel];
		for (unsigned int i=0; i<Iter/2; i++) {
			*pOut++ = *pIn++ * Mean;
			*pOut++ = *pIn++ * Mean;
		}
		if (Iter&0x1) {
			*pOut = *pIn * Mean;
		}
		In += W;
		Out += W;
	}
	gap_waitbarrier(0);
}

// 1D global average across complex tensor of dimension H (H*2 items) - partial float32 reduction
void KerGlobalCplxAverage1D_fp32(KerGlobalAverage1D_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W; // Number of complex elements
	float * __restrict__ MeanOut = Arg->MeanOut;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		float * pIn = &In[First*2];
		float SumReal = 0.0f, SumImag = 0.0f;
		for (unsigned int i=0; i<Iter; i++) {
			SumReal += *pIn++;
			SumImag += *pIn++;
		}
		float * pReduct = &Reduct[CoreId*2];
		pReduct[0] = SumReal;
		pReduct[1] = SumImag;
		gap_waitbarrier(0);
		// 1 core real 1 core imaginary
		if (CoreId < 2) {
			pReduct = &Reduct[2+CoreId];
			for (unsigned int i=1; i<NCore; i++) {
				Reduct[CoreId] += *pReduct;
				pReduct += 2;
			}
			MeanOut[Channel*2+CoreId] = (Reduct[CoreId] / W);
		}
		In += W*2;
		gap_waitbarrier(0);
	}
}

// Compute RSqrt(Sum((In - MeanIn)^2)/N) across complex tensor of dimension H - full float32 reduction
// Output MeanOut and Out = In - MeanIn
void KerGlobalCplxMeanNormRStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	float * __restrict__ MeanIn = Arg->MeanIn;
	float * __restrict__ MeanOut = Arg->MeanOut;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	float * __restrict__ Out = Arg->Out;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		float * __restrict__ pIn = &In[First*2];
		float * __restrict__ pOut = &Out[First*2];
		float * pReduct = &Reduct[2*CoreId];
		pReduct[0] = 0.0f;
		pReduct[1] = 0.0f;
		float MeanReal = MeanIn[(Channel*2)];
		float MeanImag = MeanIn[(Channel*2)+1];
		for (unsigned int i=0; i<Iter; i++) {
			*pOut = *pIn++ - MeanReal;
			pReduct[0] += *pOut * *pOut;
			pOut++;
			*pOut = *pIn++ - MeanImag;
			pReduct[1] += *pOut * *pOut;
			pOut++;
		}
		gap_waitbarrier(0);
		if (CoreId < 2) {
			// 1 core real 1 core imaginary
			pReduct = &Reduct[2+CoreId];
			for (unsigned int i=1; i<NCore; i++) {
				Reduct[CoreId] += *pReduct;
				pReduct += 2;
			}
			MeanOut[Channel*2+CoreId] = fastrsqrt(Reduct[CoreId] / W);
		}
		In += W*2;
		Out += W*2;
		gap_waitbarrier(0);
	}
}

void KerGlobalCplxMulStd1D_fp32(KerGlobalAverage1D_fp32_T *Arg)

{
	float * __restrict__ In = Arg->In;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	float * __restrict__ Out = Arg->Out;
	float * __restrict__ MeanIn = Arg->MeanIn;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	for (int Channel=0; Channel<H; Channel++) {
		float * __restrict__ pIn = &In[First*2];
		float * __restrict__ pOut = &Out[First*2];
		float MeanReal = MeanIn[(Channel*2)];
		float MeanImag = MeanIn[(Channel*2)+1];
		for (unsigned int i=0; i<Iter; i++) {
			*pOut++ = *pIn++ * MeanReal;
			*pOut++ = *pIn++ * MeanImag;
		}
		In += W*2;
		Out += W*2;
	}
	gap_waitbarrier(0);
}

#pragma GCC diagnostic pop
