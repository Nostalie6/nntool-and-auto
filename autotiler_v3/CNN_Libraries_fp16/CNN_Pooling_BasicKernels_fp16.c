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
#include "CNN_BasicKernels_fp16.h"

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

static void KerMaxPool2x2Stride2_fp16(
	F16 * __restrict__ In,
	unsigned short int W,
	unsigned short int H,
	F16 * __restrict__ Out,
	unsigned short int Wo,
	unsigned short int Wo_F,
	unsigned short int Wo_L,
	unsigned short int Ho,
	unsigned short int Ho_F,
	unsigned short int Ho_L,
	v4s PadIn,
	v4s PadOrg,
	unsigned short int DoReLU
	)

{
	int PadL = PadIn[0], PadR = PadIn[1], PadT = PadIn[2], PadB = PadIn[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];

	if (PadL) for (unsigned int i=Ho_F; i<Ho_L; i++) Out[Wo*i+0] = MaxF(MaxF((F16) 0.0, In[(2*i-PadTOrg)*W+0]), In[(2*i+1-PadTOrg)*W+0]);
	if (PadT) {
	       	F16V * __restrict__ Line1 = (F16V *) (&In[Wo_F*2-PadLOrg]);
		unsigned int Iter=(Wo_L-Wo_F);
		for (unsigned int j=0; j<Iter; j++) {
		       	F16V M = MaxF2(Line1[j], ((F16V){0.0,0.0}));
		       	Out[j+Wo_F] = MaxF(M[0], M[1]);
	       	}
		if (PadL) Out[0] = MaxF(In[0], 0.0);
	       	if (PadR) Out[Wo-1] = MaxF(In[W-1], 0.0);
	}
	if (DoReLU) {
		for (unsigned int i=Ho_F; i<Ho_L; i++) {
			F16V *__restrict__ Line1 = (F16V *) (In + (i*2  -PadTOrg)*W + Wo_F*2-PadLOrg);
			F16V *__restrict__ Line2 = (F16V *) (In + (i*2+1-PadTOrg)*W + Wo_F*2-PadLOrg);
			unsigned int Iter=(Wo_L-Wo_F);
			for (unsigned int j=0; j<Iter; j++) {
				F16V M = MaxF2(Line1[j], Line2[j]);
				Out[Wo*i+j+Wo_F] = MaxF(0.0, MaxF(M[0], M[1]));
			}
		}
	} else {
		for (unsigned int i=Ho_F; i<Ho_L; i++) {
			F16V *__restrict__ Line1 = (F16V *) (In + (i*2  -PadTOrg)*W + Wo_F*2-PadLOrg);
			F16V *__restrict__ Line2 = (F16V *) (In + (i*2+1-PadTOrg)*W + Wo_F*2-PadLOrg);
			unsigned int Iter=(Wo_L-Wo_F);
			for (unsigned int j=0; j<Iter; j++) {
				F16V M = MaxF2(Line1[j], Line2[j]);
				Out[Wo*i+j+Wo_F] = MaxF(M[0], M[1]);
			}
		}
	}
       	if (PadR) for (unsigned int i=Ho_F; i<Ho_L; i++) Out[Wo*i+Wo-1] = MaxF(MaxF(0.0, In[(2*i-PadTOrg)*W+W-1]), In[(2*i+1-PadTOrg)*W+W-1]);
       	if (PadB) {
	       	F16V * __restrict__ Line1 = (F16V *) (&In[(H-1)*W + Wo_F*2-PadLOrg]);
		unsigned int Iter=(Wo_L-Wo_F);
		for (unsigned int j=0; j<Iter; j++) {
		       	F16V M = MaxF2(Line1[j], ((F16V){0.0,0.0}));
		       	Out[Wo*(Ho-1)+j+Wo_F] = MaxF(M[0], M[1]);
	       	}
		if (PadL) Out[Wo*(Ho-1)] = MaxF(In[W*(H-1)], 0.0);
	       	if (PadR) Out[Wo*Ho-1] = MaxF(In[W*H-1], 0.0);
       	}
}

static void KerAvgPool2x2Stride2_fp16(
	F16 * __restrict__ In,
	unsigned short int W,
	unsigned short int H,
	F16 * __restrict__ Out,
	unsigned short int Wo,
	unsigned short int Wo_F,
	unsigned short int Wo_L,
	unsigned short int Ho,
	unsigned short int Ho_F,
	unsigned short int Ho_L,
	v4s PadIn,
	v4s PadOrg,
	unsigned short int DoReLU
	)

{
	int PadL = PadIn[0], PadR = PadIn[1], PadT = PadIn[2], PadB = PadIn[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];
	F16 ReVal = ((int)DoReLU)?((F16)0.0):-MAX_FLT16;

	if (PadL) for (unsigned int i=Ho_F; i<Ho_L; i++) Out[Wo*i+0] = MaxF(ReVal, (In[(2*i-PadTOrg)*W+0]+In[(2*i+1-PadTOrg)*W+0])*((F16)0.25));
	if (PadT) {
		F16 * __restrict__ Line1 = (F16 *) (&In[Wo_F*2-PadLOrg]);
		unsigned int Iter=(Wo_L-Wo_F);
		for (unsigned int j=0; j<Iter; j++) {
			Out[j+Wo_F] = MaxF(ReVal, (Line1[2*j]+Line1[2*j+1])*((F16)0.25));
		}
		if (PadL) Out[0] = MaxF(In[0]*((F16)0.25), ReVal);
		if (PadR) Out[Wo-1] = MaxF(In[W-1]*((F16)0.25), ReVal);
	}
	for (unsigned int i=Ho_F; i<Ho_L; i++) {
		F16V *__restrict__ Line1 = (F16V *) (In + (i*2  -PadTOrg)*W + Wo_F*2-PadLOrg);
		F16V *__restrict__ Line2 = (F16V *) (In + (i*2+1-PadTOrg)*W + Wo_F*2-PadLOrg);
		unsigned int Iter=(Wo_L-Wo_F);
		for (unsigned int j=0; j<Iter; j++) {
			F16V S = Line1[j] + Line2[j];
			Out[Wo*i+j+Wo_F] = MaxF(ReVal, (S[0]+S[1])*((F16)0.25));
	       	}
	}
       	if (PadR) for (unsigned int i=Ho_F; i<Ho_L; i++) Out[Wo*i+Wo-1] = MaxF(ReVal, (In[(2*i-PadTOrg)*W+W-1]+In[(2*i+1-PadTOrg)*W+W-1])*((F16)0.25));
	if (PadB) {
		F16 * __restrict__ Line1 = (F16 *) (&In[(H-1)*W + Wo_F*2-PadLOrg]);
		unsigned int Iter=(Wo_L-Wo_F);
		for (unsigned int j=0; j<Iter; j++) {
			Out[Wo*(Ho-1)+j+Wo_F] =  MaxF(ReVal, (Line1[2*j]+Line1[2*j+1])*((F16)0.25));
		}
		if (PadL) Out[Wo*(Ho-1)] = MaxF(ReVal, In[W*(H-1)]*((F16)0.25));
		if (PadR) Out[Wo*Ho-1] = MaxF(ReVal, In[W*H-1]*((F16)0.25));
       	}
}

static void __attribute__ ((noinline)) KerMaxPoolNxNStrideS_Border_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 ReVal)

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
				F16 Acc = (F16) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				ht -= Stride; hb -= Stride;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				F16 Acc = (F16) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				hb -= Stride;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				wl -= Stride; wr -= Stride;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				wr -= Stride;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					F16 Acc = (F16) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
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
					F16 Acc = (F16) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
					wr -= Stride;
				}
				hb -= Stride;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerMaxPoolNxMStrideSxSy_Border_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 ReVal)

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
				F16 Acc = (F16) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				ht -= StrideY; hb -= StrideY;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				F16 Acc = (F16) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				hb -= StrideY;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				wl -= StrideX; wr -= StrideX;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
				Out[Wo*h+w] = MaxF(ReVal, Acc);
				wr -= StrideX;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					F16 Acc = (F16) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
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
					F16 Acc = (F16) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc = MaxF(Acc, In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)]);
					Out[Wo*h+w] = MaxF(ReVal, Acc);
					wr -= StrideX;
				}
				hb -= StrideY;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerAvgPoolNxNStrideS_Border_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 ReVal)

{
	unsigned int PadL=Pad[0], PadR=Pad[1], PadT=Pad[2], PadB=Pad[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];
	int PadROrg = PadOrg[1], PadBOrg = PadOrg[3];
	F16 PoolFactor = ((F16)1.0)/((F16)(Fw*Fh));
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
				F16 Acc = (F16) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				ht -= Stride; hb -= Stride;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+Stride) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				F16 Acc = (F16) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				hb -= Stride;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				wl -= Stride; wr -= Stride;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+Stride) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				wr -= Stride;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					F16 Acc = (F16) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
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
					F16 Acc = (F16) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*Stride-PadTOrg+i)*W + (w*Stride-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
					wr -= Stride;
				}
				hb -= Stride;
			}
		}
	}
}


static void __attribute__ ((noinline)) KerAvgPoolNxMStrideSxSy_Border_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 ReVal)

{
	unsigned int PadL=Pad[0], PadR=Pad[1], PadT=Pad[2], PadB=Pad[3];
	int PadLOrg = PadOrg[0], PadTOrg = PadOrg[2];
	int PadROrg = PadOrg[1], PadBOrg = PadOrg[3];
	F16 PoolFactor = ((F16)1.0)/((F16)(Fw*Fh));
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
				F16 Acc = (F16) 0.0;
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				ht -= StrideY; hb -= StrideY;
			}
		}
	if (PadB) 
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			int ht = 0, hb = H - (Hi_L+StrideY) + Fh2;
			/* Bottom stripe.  Exists only if Ho_L>Ho_F, then in this case Fh_min is = 0 by construction */
			for (unsigned int h=Ho_L; h<Ho; h++) {
				int Fh_min = ht, Fh_max = Min(Fh, hb); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				F16 Acc = (F16) 0.0;
				for (unsigned int i=Fh_min; i<Fh_max; i++) 
					for (unsigned int j=0; j<Fw; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				hb -= StrideY;
			}
		}
	if (PadL)
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = PadLOrg, wr = W - Wi_F + Fw2;
			for (unsigned int w=0; w<Wo_F; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // wh Can't be < 0 by definition of Wo_F so we can remove and use wl only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				wl -= StrideX; wr -= StrideX;
			}
		}
	if (PadR) 
		for (unsigned int h=Ho_F; h<Ho_L; h++) {
			int wl = 0, wr = W - (Wi_L+StrideX) + Fw2;
			for (unsigned int w=Wo_L; w<Wo; w++) {
				F16 Acc = (F16) 0.0;
				int Wh_min = wl, Wh_max = Min(Fw, wr); // ht Can't be > F by definition of Ho_L so we can remove and use ht only
				for (unsigned int i=0; i<Fh; i++) 
			       		for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
				Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
				wr -= StrideX;
			}
		}
	if (PadT) {
		if (PadL) { /* Upper left corner */
			int ht = PadTOrg, hb = H - Hi_F + Fh2;
			for (unsigned int h=0; h<Ho_F; h++) {
				int wl = PadLOrg, wr = W - Wi_F + Fw2;
				for (unsigned int w=0; w<Wo_F; w++) {
					F16 Acc = (F16) 0.0;
					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only. ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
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
					F16 Acc = (F16) 0.0;
					// ht Can't be > F by definition of Ho_L so we can remove and use ht only. ht Can't be > F by definition of Ho_L so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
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
					F16 Acc = (F16) 0.0;
 					// wh Can't be < 0 by definition of Wo_F so we can remove and use wl only.  ht Can't be < 0 by definition of Ho_F so we can remove and use ht only
					int Wh_min = wl, Wh_max = Min(Fw, wr), Fh_min = ht, Fh_max = Min(Fh, hb);
					for (unsigned int i=Fh_min; i<Fh_max; i++) 
						for (unsigned int j=Wh_min; j<Wh_max; j++) Acc += In[(h*StrideY-PadTOrg+i)*W + (w*StrideX-PadLOrg+j)];
					Out[Wo*h+w] = MaxF(ReVal, Acc*PoolFactor);
					wr -= StrideX;
				}
				hb -= StrideY;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerMaxPoolNxNStrideS_Body_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 ReVal)

{
	int W_Odd = (Fw&0x1), H_Odd = (Fh&0x1);
	if (W_Odd && H_Odd) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 Acc = ReVal;
				F16V *Line0, *Line1;
				for (unsigned int i=0; i<(Fh/2); i++) {
					Line0 = (F16V*) &In[(h*Stride-PadT+2*i  )*W + (w*Stride-PadL)];
					Line1 = (F16V*) &In[(h*Stride-PadT+2*i+1)*W + (w*Stride-PadL)];
					for (unsigned int j=0; j<(Fw/2); j++) {
						F16V M0 = MaxF2(Line0[j], Line1[j]);
						Acc = MaxF(Acc, MaxF(M0[0], M0[1]));
					}
					Acc = MaxF(Acc, In[(h*Stride-PadT+2*i  )*W + (w*Stride-PadL) + Fw - 1]);
					Acc = MaxF(Acc, In[(h*Stride-PadT+2*i+1)*W + (w*Stride-PadL) + Fw - 1]);
				}
				for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*Stride-PadT+Fh-1)*W + (w*Stride-PadL+j)]);
				Out[Wo*h+w] = Acc;
			}
		}
	} else if ((W_Odd==0)&&(H_Odd==0)) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 Acc = ReVal;
				for (unsigned int i=0; i<(Fh/2); i++) {
					F16V *Line0 = (F16V *) &In[(h*Stride-PadT+2*i  )*W + (w*Stride-PadL)];
					F16V *Line1 = (F16V *) &In[(h*Stride-PadT+2*i+1)*W + (w*Stride-PadL)];
					for (unsigned int j=0; j<(Fw/2); j++) {
						F16V M0 = MaxF2(Line0[j], Line1[j]);
						Acc = MaxF(M0[0], M0[1]);
					}
				}
				Out[Wo*h+w] = Acc;
			}
		}
	} else {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 Acc = ReVal;
				for (unsigned int i=0; i<Fh; i++) {
					for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*Stride-PadT+i)*W + (w*Stride-PadL+j)]);
				}
				Out[Wo*h+w] = Acc;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerMaxPoolNxMStrideSxSy_Body_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 ReVal)

{
	int W_Odd = (Fw&0x1), H_Odd = (Fh&0x1);
	if (W_Odd && H_Odd) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 Acc = ReVal;
				F16V *Line0, *Line1;
				for (unsigned int i=0; i<(Fh/2); i++) {
					Line0 = (F16V*) &In[(h*StrideY-PadT+2*i  )*W + (w*StrideX-PadL)];
					Line1 = (F16V*) &In[(h*StrideY-PadT+2*i+1)*W + (w*StrideX-PadL)];
					for (unsigned int j=0; j<(Fw/2); j++) {
						F16V M0 = MaxF2(Line0[j], Line1[j]);
						Acc = MaxF(Acc, MaxF(M0[0], M0[1]));
					}
					Acc = MaxF(Acc, In[(h*StrideY-PadT+2*i  )*W + (w*StrideX-PadL) + Fw - 1]);
					Acc = MaxF(Acc, In[(h*StrideY-PadT+2*i+1)*W + (w*StrideX-PadL) + Fw - 1]);
				}
				for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*StrideY-PadT+Fh-1)*W + (w*StrideX-PadL+j)]);
				Out[Wo*h+w] = Acc;
			}
		}
	} else if ((W_Odd==0)&&(H_Odd==0)) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 Acc = ReVal;
				for (unsigned int i=0; i<(Fh/2); i++) {
					F16V *Line0 = (F16V *) &In[(h*StrideY-PadT+2*i  )*W + (w*StrideX-PadL)];
					F16V *Line1 = (F16V *) &In[(h*StrideY-PadT+2*i+1)*W + (w*StrideX-PadL)];
					for (unsigned int j=0; j<(Fw/2); j++) {
						F16V M0 = MaxF2(Line0[j], Line1[j]);
						Acc = MaxF(M0[0], M0[1]);
					}
				}
				Out[Wo*h+w] = Acc;
			}
		}
	} else {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 Acc = ReVal;
				for (unsigned int i=0; i<Fh; i++) {
					for (unsigned int j=0; j<Fw; j++) Acc = MaxF(Acc, In[(h*StrideY-PadT+i)*W + (w*StrideX-PadL+j)]);
				}
				Out[Wo*h+w] = Acc;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerAvgPoolNxNStrideS_Body_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 PoolFactor = ((F16)1.0)/((F16)(Fw*Fh));
	if (DoReLU) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					F16 *Line = (F16 *) &In[(h*Stride-PadT+i)*W + (w*Stride-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = MaxF((F16)0.0, S*PoolFactor);
			}
		}
	} else {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					F16 *Line = (F16 *) &In[(h*Stride-PadT+i)*W + (w*Stride-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = S*PoolFactor;
			}
		}
	}
}

static void __attribute__ ((noinline)) KerAvgPoolNxMStrideSxSy_Body_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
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
	F16 PoolFactor = ((F16)1.0)/((F16)(Fw*Fh));
	if (DoReLU) {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					F16 *Line = (F16 *) &In[(h*StrideY-PadT+i)*W + (w*StrideX-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = MaxF((F16)0.0, S*PoolFactor);
			}
		}
	} else {
		for (unsigned int w=Wo_F; w<Wo_L; w++) {
			for (unsigned int h=Ho_F; h<Ho_L; h++) {
				F16 S = 0;
				for (unsigned int i=0; i<Fh; i++) {
					F16 *Line = (F16 *) &In[(h*StrideY-PadT+i)*W + (w*StrideX-PadL)];
					for (unsigned int j=0; j<Fw; j++) S += Line[j];
				}
				Out[Wo*h+w] = S*PoolFactor;
			}
		}
	}
}

static void KerGlobalMaxPool_fp16(
        F16 * __restrict__ In,
        F16 * __restrict__ Out,
        unsigned int W,
        unsigned int H,
        int Init)

{
	F16 m = Init?(-MAX_FLT16):*Out;
	F16V M = (F16V) {m,m};
	F16V *Vi = (F16V *) In;

        for (int i=0; i<((W*H)/(2*2)); i++) {
		M = MaxF2(Vi[2*i],   M);
		M = MaxF2(Vi[2*i+1], M);
        }
	if ((W*H)&0x2) M = MaxF2(Vi[(W*H)/2-1], M);
	m = MaxF(M[0], M[1]);
	m = MaxF(In[W*H-1], m);
	*Out = m;
}

static void KerGlobalMaxPoolFullFeat_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
	int W,
	int H)

{
	F16 m = -MAX_FLT16;
	F16V M = (F16V) {m,m};
	F16V *Vi = (F16V *) In;

	for (int i=0; i<((W*H)/(2*2)); i++) {
		M = MaxF2(Vi[2*i],   M);
		M = MaxF2(Vi[2*i+1], M);
	}
	if ((W*H)&0x2) M = MaxF2(Vi[(W*H)/2-1], M);
	m = MaxF(M[0], M[1]);
	m = MaxF(In[W*H-1], m);
	*Out = m;
}

static void KerGlobalAvgPool_fp16(
        F16 * __restrict__ In,
        F16 * __restrict__ Out,
        int W,
        int H,
	int Init)

{
	F16V Sum = Init ? ((F16V) {(F16) 0, (F16) 0}):((F16V){*Out, (F16) 0});
        F16V *Vi = (F16V *) In;

        for (int i=0; i<((W*H)/(2*2)); i++) {
                Sum += Vi[2*i] + Vi[2*i+1];
        }
        if ((W*H)&0x2) Sum += Vi[(W*H)/2-1];
        F16 S = Sum[0]+Sum[1];
        if ((W*H)&0x1) S += In[W*H-1];

        *Out = S; ///(W*H);
}

static void KerGlobalAvgPool_fp32_fp16(
        F16 * __restrict__ In,
        float * __restrict__ Out,
        int W,
        int H,
	int Init)

{
	F16V Sum = (F16V) {(F16) 0, (F16) 0};
        F16V *Vi = (F16V *) In;

        for (int i=0; i<((W*H)/(2*2)); i++) {
                Sum += Vi[2*i] + Vi[2*i+1];
        }
        if ((W*H)&0x2) Sum += Vi[(W*H)/2-1];
        float S = (float) Sum[0] + (float) Sum[1] + ((Init)?0.0f:*Out);
        if ((W*H)&0x1) S += (float) In[W*H-1];

        *Out = S; ///(W*H);
}

void KerParHWGlobalAvgPool_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;
	static L1_CL_MEM F16 Reduct[8];

	unsigned int CoreId = gap_coreid();
	int FirstTile = Arg->TileIndex==0;
	unsigned int Chunk = ChunkSize(H*W);
	unsigned int First = Min(Chunk*CoreId, H*W);
	unsigned int Last = Min(First+Chunk, H*W);
        unsigned int Iter = Last-First;

	for (unsigned int of=0; of<OutFeatures; of++) {
                F16V Sum = (FirstTile || (CoreId != 0)) ? ((F16V) {(F16) 0, (F16) 0}):((F16V){*(Out+of), (F16) 0});
                F16V *Vi = (F16V *) (In + of*W*H + First);

                for (int i=0; i<(Iter/2); i++) {
                        Sum += Vi[i];
                }
                Reduct[CoreId] = Sum[0]+Sum[1];
                if (Iter&0x1) Reduct[CoreId] += In[of*W*H + Last-1];
		gap_waitbarrier(0);
		if (CoreId==0) {
                        Out[of] = Reduct[0];
			for (int i=1; i<gap_ncore(); i++) Out[of] += Reduct[i];
                        if (LastTile) Out[of] /= FullHW;
		}
		gap_waitbarrier(0);
        }
}

void KerParHWGlobalAvgPool_fp32_fp16(KerGlobalPool_fp32_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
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
                F16V Sum = (F16V) {(F16) 0, (F16) 0};
                F16V *Vi = (F16V *) (In + of*W*H + First);

                for (int i=0; i<(Iter/2); i++) {
                        Sum += Vi[i];
                }
                Reduct[CoreId] = (float)Sum[0]+(float)Sum[1];
                if (Iter&0x1) Reduct[CoreId] += (float)In[of*W*H + Last-1];
		gap_waitbarrier(0);
		if (CoreId==0) {
			if (FirstTile) Out[of] = 0.0f;
			for (int i=0; i<gap_ncore(); i++) Out[of] += Reduct[i];
                        if (LastTile) Out[of] /= FullHW;
		}
		gap_waitbarrier(0);
        }
}

void KerParGlobalAvgPool_fp32_fp16(KerGlobalPool_fp32_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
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
                KerGlobalAvgPool_fp32_fp16(In+of*W*H, Out+of, W, H, FirstTile);
                if (LastTile) Out[of] /= FullHW;
        }
	gap_waitbarrier(0);
}


void KerParHWGlobalSum_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;
	static L1_CL_MEM F16 Reduct[8];

	unsigned int CoreId = gap_coreid();
	int FirstTile = Arg->TileIndex==0;
	unsigned int Chunk = ChunkSize(H*W);
	unsigned int First = Min(Chunk*CoreId, H*W);
	unsigned int Last = Min(First+Chunk, H*W);
        unsigned int Iter = Last-First;

	for (unsigned int of=0; of<OutFeatures; of++) {
                F16V Sum = (FirstTile || (CoreId != 0)) ? ((F16V) {(F16) 0, (F16) 0}):((F16V){*(Out+of), (F16) 0});
                F16V *Vi = (F16V *) (In + of*W*H + First);

                for (int i=0; i<(Iter/2); i++) {
                        Sum += Vi[i];
                }
                Reduct[CoreId] = Sum[0]+Sum[1];
                if (Iter&0x1) Reduct[CoreId] += In[of*W*H + Last-1];
		gap_waitbarrier(0);
		if (CoreId==0) {
                        Out[of] = Reduct[0];
			for (int i=1; i<gap_ncore(); i++) Out[of] += Reduct[i];
		}
		gap_waitbarrier(0);
        }
}

static void KerGlobalAvgPoolFullFeat_fp16(
	F16 * __restrict__ In,
	F16 * __restrict__ Out,
	int W,
	int H)

{
	F16V Sum = (F16V) {(F16) 0, (F16) 0};
	F16V *Vi = (F16V *) In;

	for (int i=0; i<((W*H)/(2*2)); i++) {
		Sum += Vi[2*i] + Vi[2*i+1];
	}
	if ((W*H)&0x2) Sum += Vi[(W*H)/2-1];
	F16 S = Sum[0]+Sum[1];
	if ((W*H)&0x1) S += In[W*H-1];

	*Out = S/(W*H);
}

/* Pooling group.
	Performs Max or Average pooling followed by an optional linear rectification (ReLU). Several output feature maps are evaluated in parallel, one output map per core

	Zero padding is optional (Arg->Pad)

	Arg->Oper == 0	Max Pooling, No ReLU
	Arg->Oper == 1	Max Pooling then ReLU
	Arg->Oper == 2	Average Pooling, No ReLU
	Arg->Oper == 3	Average Pooling then ReLU

	Input and output feature maps are short floats:
		KerPool2x2Stride2_fp16		Special case: Stride=2 and PoolSize=2, Padding management is embedded
			|------ KerMaxPool2x2Stride2_fp16
			|------	KerAvgPool2x2Stride2_fp16
		KerPoolNxNStrideS_fp16		General case. Padding management: KerAvgPoolNxNStrideS_Border_fp16 or KerMaxPoolNxNStrideS_Border_fp16
			|------	KerMaxPoolNxNStrideS_Body_fp16
			|------	KerMaxPoolNxNStrideS_Border_fp16
			|------	KerAvgPoolNxNStrideS_Body_fp16
			|------	KerAvgPoolNxNStrideS_Border_fp16
		KerPoolNxMStrideSxSy_fp16		General case. Padding management: KerAvgPoolNxMStrideSxSy_Border_fp16 or KerMaxPoolNxMStrideSxSy_Border_fp16
			|------	KerMaxPoolNxMStrideSxSy_Body_fp16
			|------	KerMaxPoolNxMStrideSxSy_Border_fp16
			|------	KerAvgPoolNxMStrideSxSy_Body_fp16
			|------	KerAvgPoolNxMStrideSxSy_Border_fp16
		KerParGlobalMaxPoolFullFeat_fp16
		KerParGlobalAvgPoolFullFeat_fp16
	
*/

void KerParPool2x2Stride2_fp16(KerPool_fp16_T *Arg)

{
	unsigned int FS=2,S=2;
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int PoolMax = ((Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	v4s PadIn = Arg->Pad;

	int Wo = (Arg->UsedW-FS+PadIn[0]+PadIn[1])/S + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FS, PadIn[0], S)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FS, PadIn[0], S));
	int Ho = (Arg->UsedH-FS+PadIn[2]+PadIn[3])/S + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FS, PadIn[2], S)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FS, PadIn[2], S));

	if (PoolMax) for (unsigned int of=First; of<Last; of++) KerMaxPool2x2Stride2_fp16(In+of*W*H, W, H, Out+of*Wo*Ho, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, PadIn, PadIn, ReLU);
	else	 for (unsigned int of=First; of<Last; of++) KerAvgPool2x2Stride2_fp16(In+of*W*H, W, H, Out+of*Wo*Ho, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, PadIn, PadIn, ReLU);
	gap_waitbarrier(0);

}

void KerParPoolNxNStrideS_fp16(KerPool_fp16_T *Arg)

{
	unsigned int FS=Arg->M, S=Arg->S;
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int Wref = W, Href = H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int PoolMax = (((int)Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	v4s PadIn = Arg->Pad;
	F16 ReVal = ((int)ReLU)?((F16)0.0):-MAX_FLT16;

	int Wo = (Arg->UsedW-FS+PadIn[0]+PadIn[1])/S + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FS, PadIn[0], S)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FS, PadIn[0], S));
	int Ho = (Arg->UsedH-FS+PadIn[2]+PadIn[3])/S + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FS, PadIn[2], S)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FS, PadIn[2], S));

	if (PoolMax) {
		for (unsigned int of=First; of<Last; of++) {
			KerMaxPoolNxNStrideS_Body_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReVal);
			if ((int) PadIn) KerMaxPoolNxNStrideS_Border_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReVal);
		}
	} else {
		for (unsigned int of=First; of<Last; of++) {
			KerAvgPoolNxNStrideS_Body_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReLU);
			if ((int) PadIn) KerAvgPoolNxNStrideS_Border_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FS, FS, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, S, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerParPoolNxMStrideSxSy_fp16(KerPool_fp16_T *Arg)

{
	unsigned int FSx=Arg->M, Sx=Arg->S;
	unsigned int FSy=Arg->My, Sy=Arg->Sy;
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int Wref = W, Href = H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int PoolMax = (((int)Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	v4s PadIn = Arg->Pad;
	F16 ReVal = ((int)ReLU)?(F16)0.0:-MAX_FLT16;

	int Wo = (Arg->UsedW-FSx+PadIn[0]+PadIn[1])/Sx + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FSx, PadIn[0], Sx)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FSx, PadIn[0], Sx));
	int Ho = (Arg->UsedH-FSy+PadIn[2]+PadIn[3])/Sy + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FSy, PadIn[2], Sy)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FSy, PadIn[2], Sy));

	if (PoolMax) {
		for (unsigned int of=First; of<Last; of++) {
			KerMaxPoolNxMStrideSxSy_Body_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
			if ((int) PadIn) KerMaxPoolNxMStrideSxSy_Border_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		}
	} else {
		for (unsigned int of=First; of<Last; of++) {
			KerAvgPoolNxMStrideSxSy_Body_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn[0], PadIn[2], W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReLU);
			if ((int) PadIn) KerAvgPoolNxMStrideSxSy_Border_fp16(In+of*Wref*Href, Out+of*Wo*Ho, FSx, FSy, PadIn, PadIn, W, H, Wo, Wo_F, Wo_L, Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerParGlobalMaxPool_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int FirstTile = Arg->TileIndex==0;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);

	for (unsigned int of=First; of<Last; of++) KerGlobalMaxPool_fp16(In+of*W*H, Out+of, W, H, FirstTile);
	gap_waitbarrier(0);
}

void KerParGlobalMaxPoolFullFeat_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);

	for (unsigned int of=First; of<Last; of++) KerGlobalMaxPoolFullFeat_fp16(In+of*W*H, Out+of, W, H);
	gap_waitbarrier(0);
}

void KerParHWGlobalMaxPool_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;
	static L1_CL_MEM F16 Reduct[8];

	unsigned int CoreId = gap_coreid();
	int FirstTile = Arg->TileIndex==0;
	unsigned int Chunk = ChunkSize(H*W);
	unsigned int First = Min(Chunk*CoreId, H*W);
	unsigned int Last = Min(First+Chunk, H*W);
        unsigned int Iter = Last-First;

	for (unsigned int of=0; of<OutFeatures; of++) {

                F16V M = (FirstTile || (CoreId != 0)) ? ((F16V) {(F16) -MAX_FLT16, (F16) -MAX_FLT16}):((F16V){*(Out+of), *(Out+of)});
                F16V *Vi = (F16V *) (In + of*W*H + First);

                for (int i=0; i<(Iter/2); i++) {
                        M = MaxF2(Vi[i], M);
                }
                Reduct[CoreId] = MaxF(M[0], M[1]);
                if (Iter&0x1) Reduct[CoreId] = MaxF(In[of*W*H + Last-1], Reduct[CoreId]);
		gap_waitbarrier(0);
		if (CoreId==0) {
                        Out[of] = Reduct[0];
			for (int i=1; i<gap_ncore(); i++) Out[of] = MaxF(Reduct[i], Out[of]);
		}
		gap_waitbarrier(0);
        }
}

void KerParGlobalAvgPoolFullFeat_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);

	for (unsigned int of=First; of<Last; of++) KerGlobalAvgPoolFullFeat_fp16(In+of*W*H, Out+of, W, H);
	gap_waitbarrier(0);
}

void KerParGlobalAvgPool_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int FirstTile = Arg->TileIndex==0;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	for (unsigned int of=First; of<Last; of++) {
                KerGlobalAvgPool_fp16(In+of*W*H, Out+of, W, H, FirstTile);
                if (LastTile) Out[of] /= FullHW;
        }
	gap_waitbarrier(0);
}

// Not currently used
void KerGlobalGainNorm1D_fp16(KerGlobalGainNorm1D_fp16_T *Arg)
{
	F16 * __restrict__ InOut = Arg->InOut;		// size H
	F16 * __restrict__ Reduct = Arg->Reduct;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	F16 GainRange = Arg->GainRange;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(H),
			First = Min(Chunk*CoreId, H),
			Last = Min(First+Chunk, H),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();

	for (int Channel=0; Channel<H; Channel++) {
		// Initialize reduction buffer
		if (CoreId == 0) {
			for (unsigned int i=0; i<NCore; i++) Reduct[i] = -MAX_FLT16;
		}

		gap_waitbarrier(0);

		F16V * __restrict__ vInOut = (F16V * __restrict__) &InOut[First];
		F16V vMax = {-MAX_FLT16, -MAX_FLT16};
		for (unsigned int i=0; i<Iter/4; i++) {
			vMax = MaxF2(*vInOut++, vMax);
			vMax = MaxF2(*vInOut++, vMax);
		}
		// Loop unroll
		if (Iter&0x2) {
			vMax = MaxF2(*vInOut++, vMax);
		}
		Reduct[CoreId] = MaxF(Reduct[CoreId], MaxF(vMax[0], vMax[1]));
		// Loop unroll
		if (Iter&0x1) {
			Reduct[CoreId] = MaxF(Reduct[CoreId], *((F16 *) vInOut));
		}
		gap_waitbarrier(0);
		// Final reduction
		if (CoreId == 0) {
			for (unsigned int i=1; i<NCore; i++) {
				Reduct[0] = MaxF(Reduct[0], Reduct[i]);
			}
			Reduct[0] -= GainRange;
		}
		gap_waitbarrier(0);

		F16 MinClip = Reduct[0];
		F16V vMinClip = (F16V) {MinClip, MinClip};
		// Reset input
		vInOut = (F16V * __restrict__) &InOut[First];

		for (unsigned int i=0; i<Iter/2; i++) {
			*vInOut = MaxF2(*vInOut, vMinClip) - vMinClip;
			vInOut++;
		}
		// Loop unroll
		if (Iter&0x1) {
			*((F16 *)vInOut) = MaxF(*((F16 *)vInOut), MinClip) - MinClip;
		}
		InOut += W;
		gap_waitbarrier(0);
	}
}

// 1D global average across tensor of dimension H - partial float32 reduction
void KerGlobalAverage1D_fp16(KerGlobalAverage1D_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;		// size H * W
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	F16 * __restrict__ MeanOut = Arg->MeanOut;	// size 1
	float * Reduct = Arg->Reduct; 		// size ncore

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		F16V * __restrict__ vIn = (F16V * __restrict__) &In[First];
		// Partially sum in F16
		F16V vSum = {0.0f, 0.0f};
		for (unsigned int i=0; i<Iter/2; i++) {
			vSum += *vIn++;
		}
		// Reduct in float 32
		Reduct[CoreId] = (float)(vSum[0] + vSum[1]);
		// Loop unroll
		if (Iter&0x1) Reduct[CoreId] += *((F16 *) vIn);
		gap_waitbarrier(0);
		// Final reduction
		if (CoreId == 0) {
			for (unsigned int i=1; i<NCore; i++) Reduct[0] += Reduct[i];
			MeanOut[Channel] = (F16) (Reduct[0] / W);
		}
		In += W;
		gap_waitbarrier(0);
	}
}

// Compute RSqrt(Sum((In - MeanIn)^2)/N) across tensor of dimension H - full float32 reduction
// Output MeanOut and Out = In - MeanIn
void KerGlobalMeanNormRStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	F16 * __restrict__ MeanIn = Arg->MeanIn;
	F16 * __restrict__ MeanOut = Arg->MeanOut;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	F16 * __restrict__ Out = Arg->Out;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		F16V * __restrict__ vIn = (F16V * __restrict__) &In[First];
		F16V * __restrict__ vOut = (F16V * __restrict__) &Out[First];
		F16V vMean = {MeanIn[Channel], MeanIn[Channel]};
		// Reduct all in float32
		Reduct[CoreId] = 0.0f;
		for (unsigned int i=0; i<Iter/2; i++) {
			*vOut = *vIn++ - vMean;
			F16V vSquared = *vOut * *vOut;
			vOut++;
			Reduct[CoreId] += (float) vSquared[0];
			Reduct[CoreId] += (float) vSquared[1];
		}
		// Unroll loop
		if (Iter&0x1) {
			*((F16 *)vOut) = *((F16 *) vIn) - MeanIn[Channel];
			Reduct[CoreId] += (float)(*((F16 *)vOut) * *((F16 *)vOut));
		}
		gap_waitbarrier(0);
		if (CoreId == 0) {
			for (unsigned int i=1; i<NCore; i++) Reduct[0] += Reduct[i];
			MeanOut[Channel] = (F16) fastrsqrt(Reduct[0] / W);
		}
		In += W;
		Out += W;
		gap_waitbarrier(0);
	}
}

void KerGlobalMulStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	F16 * __restrict__ Out = Arg->Out;
	F16 * __restrict__ MeanIn = Arg->MeanIn;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	for (int Channel=0; Channel<H; Channel++) {
		F16V * __restrict__ vIn = ((F16V * __restrict__) &In[First]);
		F16V * __restrict__ vOut = ((F16V * __restrict__) &Out[First]);
		F16V vMean = (F16V){MeanIn[Channel],MeanIn[Channel]};
		for (unsigned int i=0; i<Iter/2; i++) {
			*vOut++ = *vIn++ * vMean;
		}
		if (Iter&0x1) {
			*((F16 *)vOut) = *((F16 *)vIn) * MeanIn[Channel];
		}
		In += W;
		Out += W;
	}
	gap_waitbarrier(0);
}

// 1D global average across complex tensor of dimension H (H*2 items) - partial float32 reduction
void KerGlobalCplxAverage1D_fp16(KerGlobalAverage1D_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W; // Number of complex elements
	F16 * __restrict__ MeanOut = Arg->MeanOut;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		F16V * __restrict__ vIn = &(((F16V * __restrict__) In)[First]);
		F16V vSum = {0.0f, 0.0f};
		for (unsigned int i=0; i<Iter; i++) {
			vSum += *vIn++;
		}
		float * pReduct = &Reduct[CoreId*2];
		pReduct[0] = vSum[0];
		pReduct[1] = vSum[1];
		gap_waitbarrier(0);
		// 1 core real 1 core imaginary
		if (CoreId < 2) {
			pReduct = &Reduct[2+CoreId];
			for (unsigned int i=1; i<NCore; i++) {
				Reduct[CoreId] += *pReduct;
				pReduct += 2;
			}
			MeanOut[Channel*2+CoreId] = (F16) (Reduct[CoreId] / W);
		}
		In += W*2;
		gap_waitbarrier(0);
	}
}

// Compute RSqrt(Sum((In - MeanIn)^2)/N) across complex tensor of dimension H - full float32 reduction
// Output MeanOut and Out = In - MeanIn
void KerGlobalCplxMeanNormRStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	F16 * __restrict__ MeanIn = Arg->MeanIn;
	F16 * __restrict__ MeanOut = Arg->MeanOut;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	F16 * __restrict__ Out = Arg->Out;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	int NCore;
	if (CoreCountDynamic) NCore = ActiveCore; else NCore = gap_ncore();
	for (int Channel=0; Channel<H; Channel++) {
		F16V * __restrict__ vIn = &((F16V * __restrict__) In)[First];
		F16V * __restrict__ vOut = &((F16V * __restrict__) Out)[First];
		float * pReduct = &Reduct[2*CoreId];
		pReduct[0] = 0.0f;
		pReduct[1] = 0.0f;
		F16V vMean = ((F16V *)MeanIn)[Channel];
		for (unsigned int i=0; i<Iter; i++) {
			*vOut = *vIn++ - vMean;
			F16V vSquared = *vOut * *vOut;
			pReduct[0] += (float) vSquared[0];
			pReduct[1] += (float) vSquared[1];
			vOut++;
		}
		gap_waitbarrier(0);
		if (CoreId < 2) {
			// 1 core real 1 core imaginary
			pReduct = &Reduct[2+CoreId];
			for (unsigned int i=1; i<NCore; i++) {
				Reduct[CoreId] += *pReduct;
				pReduct += 2;
			}
			MeanOut[Channel*2+CoreId] = (F16) fastrsqrt(Reduct[CoreId] / W);
		}
		In += W*2;
		Out += W*2;
		gap_waitbarrier(0);
	}
}

void KerGlobalCplxMulStd1D_fp16(KerGlobalAverage1D_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int H = Arg->H;
	unsigned int W = Arg->W;
	F16 * __restrict__ Out = Arg->Out;
	F16 * __restrict__ MeanIn = Arg->MeanIn;
	float * Reduct = Arg->Reduct;

	unsigned int 	CoreId = gap_coreid(),
			Chunk = ChunkSize(W),
			First = Min(Chunk*CoreId, W),
			Last = Min(First+Chunk, W),
			Iter = Last-First;

	for (int Channel=0; Channel<H; Channel++) {
		F16V * __restrict__ vIn = &((F16V * __restrict__) In)[First];
		F16V * __restrict__ vOut = &((F16V * __restrict__) Out)[First];
		F16V vMean = ((F16V *)MeanIn)[Channel];
		for (unsigned int i=0; i<Iter; i++) {
			*vOut++ = *vIn++ * vMean;
		}
		In += W*2;
		Out += W*2;
	}
	gap_waitbarrier(0);
}

void KerParGlobalSum_fp16(KerGlobalPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int OutFeatures = Arg->OutFeatures;
	F16 * __restrict__ Out = Arg->Out;
	int FirstTile = Arg->TileIndex==0;
	int LastTile = Arg->LastTile;
	int FullHW = Arg->FullHW;

	unsigned int CoreId = gap_coreid();
	unsigned int Chunk = ChunkSize(OutFeatures);
	unsigned int First = Min(Chunk*CoreId, OutFeatures);
	unsigned int Last = Min(First+Chunk, OutFeatures);
	for (unsigned int of=First; of<Last; of++) {
                KerGlobalAvgPool_fp16(In+of*W*H, Out+of, W, H, FirstTile);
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
		KerPool2x2Stride2_fp16		Special case: Stride=2 and PoolSize=2, Padding management is embedded
			|------	KerMaxPool2x2Stride2_fp16
			|------	KerAvgPool2x2Stride2_fp16
		KerPoolNxNStrideS_fp16		General case. Padding management: KerAvgPoolNxNStrideS_Border_fp16 or KerMaxPoolNxNStrideS_Border_fp16
			|------	KerMaxPoolNxNStrideS_Body_fp16
			|------	KerMaxPoolNxNStrideS_Border_fp16
			|------	KerAvgPoolNxNStrideS_Body_fp16
			|------	KerAvgPoolNxNStrideS_Border_fp16
		KerPoolNxMStrideSxSy_fp16		General case. Padding management: KerAvgPoolNxMStrideSxSy_Border_fp16 or KerMaxPoolNxMStrideSxSy_Border_fp16
			|------	KerMaxPoolNxMStrideSxSy_Body_fp16
			|------	KerMaxPoolNxMStrideSxSy_Border_fp16
			|------	KerAvgPoolNxMStrideSxSy_Body_fp16
			|------	KerAvgPoolNxMStrideSxSy_Border_fp16
	
*/

void KerPool2x2Stride2_fp16(KerPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int FS = 2, S = 2;
	v4s PadIn = Arg->Pad;
	int PoolMax = ((int)(Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	int Wo = (Arg->UsedW-FS+PadIn[0]+PadIn[1])/S + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FS, PadIn[0], S)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FS, PadIn[0], S));
	int Ho = (Arg->UsedH-FS+PadIn[2]+PadIn[3])/S + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FS, PadIn[2], S)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FS, PadIn[2], S));
	F16 ReVal = ((int)ReLU)?(F16)0.0:-MAX_FLT16;

	unsigned int CoreId = gap_coreid();

	if (Arg->Orientation) { // Horizontal
		unsigned int Chunk = ChunkSize(Wo);
		unsigned int First = Min(Chunk*CoreId, Wo);
		unsigned int Last = Min(First+Chunk, Wo);
		v4s PadOrg = PadIn;
		PadIn[0] *= (First==0); PadIn[1] *= (Last==Wo);
		if (PoolMax) KerMaxPool2x2Stride2_fp16(In, W, H, Out, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, PadIn, PadOrg, ReLU);
		else	 KerAvgPool2x2Stride2_fp16(In, W, H, Out, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, PadIn, PadOrg, ReLU);
	} else {
		unsigned int Chunk = ChunkSize(Ho);
		unsigned int First = Min(Chunk*CoreId, Ho);
		unsigned int Last = Min(First+Chunk, Ho);
		v4s PadOrg = PadIn;
		PadIn[2] *= (First==0); PadIn[3] *= (Last==Ho);
		if (PoolMax) KerMaxPool2x2Stride2_fp16(In, W, H, Out, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), PadIn, PadOrg, ReLU);
		else	 KerAvgPool2x2Stride2_fp16(In, W, H, Out, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), PadIn, PadOrg, ReLU);
	}
	gap_waitbarrier(0);
}

void KerPoolNxNStrideS_fp16(KerPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	F16 * __restrict__ Out = Arg->Out;
	unsigned int W = Arg->W, H = Arg->H;
	unsigned int FS = Arg->M, S = Arg->S;
	v4s PadIn = Arg->Pad;
	int PoolMax = ((Arg->Oper&0x2)==0);
	int ReLU = ((int)Arg->Oper&0x1);

	int Wo = (Arg->UsedW-FS+PadIn[0]+PadIn[1])/S + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(FS, PadIn[0], S)), Wo_L = Max(Wo_F, LastDefinedOutput(Arg->UsedW, FS, PadIn[0], S));
	int Ho = (Arg->UsedH-FS+PadIn[2]+PadIn[3])/S + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(FS, PadIn[2], S)), Ho_L = Max(Ho_F, LastDefinedOutput(Arg->UsedH, FS, PadIn[2], S));
	F16 ReVal = ((int)ReLU)?(F16)0.0:-MAX_FLT16;

	unsigned int CoreId = gap_coreid();

	if (Arg->Orientation) { // Horizontal
		unsigned int Chunk = ChunkSize(Wo);
		unsigned int First = Min(Chunk*CoreId, Wo);
		unsigned int Last = Min(First+Chunk, Wo);
		v4s PadOrg = PadIn;
		PadIn[0] *= (First==0); PadIn[1] *= (Last==Wo);
		if (PoolMax) {
			KerMaxPoolNxNStrideS_Body_fp16(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReVal);
			if ((int) PadIn) KerMaxPoolNxNStrideS_Border_fp16(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReVal);
		} else {
			KerAvgPoolNxNStrideS_Body_fp16(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReLU);
			if ((int) PadIn) KerAvgPoolNxNStrideS_Border_fp16(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, S, ReVal);
		}
	} else {
		unsigned int Chunk = ChunkSize(Ho);
		unsigned int First = Min(Chunk*CoreId, Ho);
		unsigned int Last = Min(First+Chunk, Ho);
		v4s PadOrg = PadIn;
		PadIn[2] *= (First==0); PadIn[3] *= (Last==Ho);
		if (PoolMax) {
			KerMaxPoolNxNStrideS_Body_fp16(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReVal);
			if ((int) PadIn) KerMaxPoolNxNStrideS_Border_fp16(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReVal);
		} else {
			KerAvgPoolNxNStrideS_Body_fp16(In, Out, FS, FS, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReLU);
			if ((int) PadIn) KerAvgPoolNxNStrideS_Border_fp16(In, Out, FS, FS, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), S, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerPoolNxMStrideSxSy_fp16(KerPool_fp16_T *Arg)

{
	F16 * __restrict__ In = Arg->In;
	F16 * __restrict__ Out = Arg->Out;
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
	F16 ReVal = ((int)ReLU)?(F16)0.0:-MAX_FLT16;

	unsigned int CoreId = gap_coreid();

	if (Arg->Orientation) { // Horizontal
		unsigned int Chunk = ChunkSize(Wo);
		unsigned int First = Min(Chunk*CoreId, Wo);
		unsigned int Last = Min(First+Chunk, Wo);
		v4s PadOrg = PadIn;
		PadIn[0] *= (First==0); PadIn[1] *= (Last==Wo);
		if (PoolMax) {
			KerMaxPoolNxMStrideSxSy_Body_fp16(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
			if ((int) PadIn) KerMaxPoolNxMStrideSxSy_Border_fp16(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		} else {
			KerAvgPoolNxMStrideSxSy_Body_fp16(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReLU);
			if ((int) PadIn) KerAvgPoolNxMStrideSxSy_Border_fp16(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Max(First, Wo_F), Min(Last, Wo_L), Ho, Ho_F, Ho_L, Sx, Sy, ReVal);
		}
	} else {
		unsigned int Chunk = ChunkSize(Ho);
		unsigned int First = Min(Chunk*CoreId, Ho);
		unsigned int Last = Min(First+Chunk, Ho);
		v4s PadOrg = PadIn;
		PadIn[2] *= (First==0); PadIn[3] *= (Last==Ho);
		if (PoolMax) {
			KerMaxPoolNxMStrideSxSy_Body_fp16(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReVal);
			if ((int) PadIn) KerMaxPoolNxMStrideSxSy_Border_fp16(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReVal);
		} else {
			KerAvgPoolNxMStrideSxSy_Body_fp16(In, Out, FSx, FSy, PadOrg[0], PadOrg[2], W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReLU);
			if ((int) PadIn) KerAvgPoolNxMStrideSxSy_Border_fp16(In, Out, FSx, FSy, PadIn, PadOrg, W, H, Wo, Wo_F, Wo_L, Ho, Max(First, Ho_F), Min(Last, Ho_L), Sx, Sy, ReVal);
		}
	}
	gap_waitbarrier(0);
}

void KerParMaxPoolNxMStrideSxSy_HWC_fp16(Ker_MM_Pool_fp16_T *Arg)

{
        F16 *__restrict__ In = Arg->In;
        int W = Arg->W, H = Arg->H;
        int Fx = Arg->Fx, Sx = Arg->Sx;
        int Fy = Arg->Fy, Sy = Arg->Sy;
        int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
        int Feat = Arg->Feat;
        F16 * __restrict__ Out = Arg->Out;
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
                                F16V M = ((F16V *)(In+Tb*W*Feat + Lb*Feat+First))[f];
                                for (int j=Tb; j<Db; j++) {
                                        for (int i=Lb; i<Rb; i++) M = MaxF2(M, ((F16V *)(In+j*W*Feat + i*Feat+First))[f]);
                                }
                                ((F16V *)(Out+l*Wo*Feat + c*Feat+First))[f] = M;
                        }
                        if (Iter&0x1) {
                                F16 M = (In+Tb*W*Feat + Lb*Feat+First)[Iter-1];
                                for (int j=Tb; j<Db; j++) {
                                        for (int i=Lb; i<Rb; i++) M = MaxF(M, (In+j*W*Feat + i*Feat+First)[Iter-1]);
                                }
                                ((F16 *)(Out+l*Wo*Feat + c*Feat+First))[Iter-1] = M;
                        }
                        PosC += Sx;
                }
                PosL += Sy;
        }
        gap_waitbarrier(0);
}


void KerParAvgPoolNxMStrideSxSy_HWC_fp16(Ker_MM_Pool_fp16_T *Arg)

{
        F16 *__restrict__ In = Arg->In;
        int W = Arg->W, H = Arg->H;
        int Fx = Arg->Fx, Sx = Arg->Sx;
        int Fy = Arg->Fy, Sy = Arg->Sy;
        int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
        int Feat = Arg->Feat;
        F16 * __restrict__ Out = Arg->Out;
        int Wo = Arg->Wo, Ho = Arg->Ho;
	F16 PoolFactor = ((F16)1.0)/((F16)(Fx*Fy));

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
                                F16 S = (F16) 0.0;
                                for (int j=Tb; j<Db; j++) {
                                        for (int i=Lb; i<Rb; i++) S += (In+j*W*Feat + i*Feat+First)[f];
                                }
                                ((F16 *)(Out+l*Wo*Feat + c*Feat+First))[f] = S*PoolFactor;
                        }
                        PosC += Sx;
                }
                PosL += Sy;
        }
        gap_waitbarrier(0);
}

void KerSubPowInplace_fp16(KerLayerNorm_fp16_T *Arg)

{

        unsigned int OutFeatures = Arg->OutFeatures;
        unsigned int InnerDim = Arg->InnerDim;
        F16 *__restrict__  InOut = Arg->InOut;
        F16 *__restrict__  Mean = Arg->Mean;
        F16 *__restrict__  Out = Arg->Out;
        unsigned int CoreId = gap_coreid();
        unsigned int Chunk = ChunkSize(OutFeatures);
        unsigned int First = Min(Chunk*CoreId, OutFeatures);
        unsigned int Last = gap_min(First+Chunk, OutFeatures);

        for (int of=First; of<Last; of++) {
                for (int i1=0; i1<InnerDim; i1++) {
                        F16 Sub = (InOut[(of*InnerDim)+i1]-Mean[of]);
                        InOut[(of*InnerDim)+i1] = Sub;
                        Out[(of*InnerDim)+i1] = Sub*Sub;
                }
        }
}


void KerAddAndRSqrt_fp16(KerLayerNorm_fp16_T *Arg)

{
        unsigned int OutFeatures = Arg->OutFeatures;
        unsigned int InnerDim = Arg->InnerDim;
        F16 *__restrict__  InOut = Arg->InOut;
        F16 *__restrict__  Mean = Arg->Mean;
        F16 *__restrict__  Weights = Arg->Weights;
        F16 *__restrict__  Out = Arg->Out;
        unsigned int CoreId = gap_coreid();
        unsigned int Chunk = ChunkSize(OutFeatures);
        unsigned int First = Min(Chunk*CoreId, OutFeatures);
        unsigned int Last = gap_min(First+Chunk, OutFeatures);

        for (int of=First; of<Last; of++) {
                F16 Rsqrt = rsqrt_f16a((Mean[of]+(F16)(1e-05f)));
                for (int i1=0; i1<InnerDim; i1++) {
                        Out[(of*InnerDim)+i1] = ((InOut[(of*InnerDim)+i1]*Rsqrt)*Weights[i1]);
                }
        }
}


void KerAttnNormRowSum_fp16(KerAttnNorm_fp16_T *Arg) {

	int W = Arg->W;
	int H = Arg->H;
	F16 * __restrict__ In = (F16 *__restrict__) Arg->InOut;
	F16 * __restrict__ RowBuf = (F16 *__restrict__) Arg->RowBuf;

	unsigned int CoreId = gap_coreid(), ChunkCell = ChunkSize(H), First = Min(CoreId*ChunkCell, H), Last  = Min(First+ChunkCell, H);

	for (int Row=First;Row<Last;Row++) {
		F16V VSum = (F16V) {0.0f, 0.0f}; 				// Input is unsigned. Start negative with ZP offset
		F16V * __restrict__ Vin = (F16V * __restrict__) &In[Row*W];
		for (int Col=0; Col<W/4; Col+=2) { 				// Unroll loop. Sum vectored
			VSum += *Vin++;
			VSum += *Vin++;
		}
		if (W&0x2) VSum += *Vin++;
		F16 Sum = VSum[0] + VSum[1];
		// W always even
		// if (W&0x1) Sum += *((F16 *)Vin);
		RowBuf[Row] = MaxF(MinF(Sum/W, (F16)1.0f), (F16) -1.0f);	// RowBuf contains clipped mean of each Row
	}
	gap_waitbarrier();
}

void KerAttnNormColSum_fp16(KerAttnNorm_fp16_T *Arg) {

	int W = Arg->W;
	int H = Arg->H;
	F16 * __restrict__ In = (F16 *__restrict__) Arg->InOut;
	F16 * __restrict__ RowBuf = (F16 *__restrict__) Arg->RowBuf;
	unsigned int CoreId = gap_coreid(), ChunkCell = ChunkSize(W), First = Min(CoreId*ChunkCell, W), Last  = Min(First+ChunkCell, W);
	F16 * __restrict__ ColBuf = &(((F16 *__restrict__) Arg->ColBuf)[CoreId*H]);

	for (int Col=First; Col<Last; Col++) {				// Unlike fixed version this can be vectorized
									// Not unrolled since there is a lot going on
		F16V VSum = {(F16) 0.0f, (F16) 0.0f};
		F16V * VColBuf = (F16V *)ColBuf;
		for (int Row=0;Row<H;Row+=2) {				// Finish row normalization for this column
			F16V VIn = (F16V) {In[Row*W+Col], In[(Row+1)*W+Col]};
			*VColBuf = VIn + VIn * *((F16V *)&RowBuf[Row]);
			VSum += *VColBuf;
		}
		F16 Sum = VSum[0] + VSum[1];
		// H always even
		// if (H%0x1) {
		// 	F16 SIn = In[(H-1)*W+Col];
		// 	ColBuf[H-1] = SIn + SIn * RowBuf[H-1];
		// 	Sum += ColBuf[H-1];
		// }
		Sum = MaxF(MinF(Sum/H, (F16)1.0f), (F16) -1.0f); 	// Sum now contains clipped mean of one column
		VSum = (F16V) {Sum, Sum};
		for (int Row=0;Row<H;Row+=2) { 				// Now do column normalization
			F16V VIn = *((F16V *)&ColBuf[Row]);
			VIn = VIn + VIn * VSum;
			In[Row*W+Col] = VIn[0]; In[(Row+1)*W+Col] = VIn[1];
		}
		// H always even
		// if (H&0x1) {
		// 	F16 SIn = ColBuf[H-1];
		// 	SIn = SIn + SIn * Sum;
		// 	In[(H-1)*W+Col] = SIn;
		// }
	}
	gap_waitbarrier();
}
#pragma GCC diagnostic pop
