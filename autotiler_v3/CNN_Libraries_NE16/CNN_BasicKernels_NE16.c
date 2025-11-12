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
#pragma GCC diagnostic ignored "-Wint-conversion"
#include "at_api.h"
#include "CNN_BasicKernels_NE16.h"

static inline unsigned int __attribute__((always_inline)) ChunkSize(unsigned int X)

{
	unsigned int NCore;
	unsigned int Log2Core;
	unsigned int Chunk;

	NCore = gap_ncore();
	Log2Core = gap_fl1(NCore);
	Chunk = (X>>Log2Core) + ((X&(NCore-1))!=0);
	return Chunk;
}

static int FirstDefinedOutput(int F, int Pad, int Stride)

{
        // k*S - (F-1)/2 >=0 => k >= (((F-1)/2) + S-1)/S

        return ((Pad+Stride-1)/Stride);
}

static int LastDefinedOutput(int DimIn, int F, int PadL, int Stride, int D)

{
        // k*S + ((F-1)/2 - PadL + F/2) < Dim  => k < (Dim-((F-1)/2 - PadL + (F/2)) + S-1)/S

        return ((DimIn - ((F-1)/2*D - PadL + (F/2)*D) + Stride-1)/Stride);
}

#define B_CLR(x, bits) ((x) & (~((1 << (bits)) - 1)))
static inline void Copy(void *__restrict__ To, void *__restrict__ From, unsigned int Size, unsigned int CoreId)

{
        unsigned int Chunk = ChunkSize(Size), First = Min(Chunk * CoreId, Size), Last = Min(First + Chunk, Size);
        unsigned int Iter = Max(0, Last - First);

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

static inline void __attribute__((always_inline)) CopySeq(char *__restrict__ To, char *__restrict__ From, unsigned int Size)

{
	int *pFrom = (int *) (From), *pTo = (int *) (To);
        for (int i=0; i<Size/8; i++) {
                int V0 = pFrom[2*i], V1 = pFrom[2*i+1];
		pTo[2*i] = V0; pTo[2*i+1] = V1;
	}
	if (Size & 0x4) *((int *) (To + B_CLR(Size, 3))) = *((int *) (From + B_CLR(Size, 3)));
	if (Size & 0x2) *((short int *) (To + B_CLR(Size, 2))) = *((short int *) (From + B_CLR(Size, 2)));
	if (Size & 0x1) *((signed char *) (To + Size - 1)) = *((signed char *) (From + Size - 1));
}


void NE16_ComputeBorders(KerConv_NE16_T *Arg, int Wo_F, int Wo_L, int Wo, int Ho_F, int Ho_L, int Ho) {
	unsigned char * __restrict__ In      = (unsigned char *__restrict__) Arg->In;
	int 	      * __restrict__ Out     = (int           *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias    = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter  = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale   = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN  = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned char * InPointer;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int PadL = Arg->Pad[0], PadR = Arg->Pad[1], PadT = Arg->Pad[2], PadB = Arg->Pad[3];
	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Nb_LoadedKI = Arg->TotalInFeatures/(Mode16?8:16) + (Arg->TotalInFeatures%(Mode16?8:16)?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Sx = Arg->Sx, Fx = Arg->Fx, Dx = Arg->Dx;
	int Sy = Arg->Sy, Fy = Arg->Fy, Dy = Arg->Dy;
	int Rem_H_Subtiles = (Ho_L - Ho_F) % 3, H_SubTiles = (Ho_L - Ho_F) / 3 + (Rem_H_Subtiles?1:0);
	int Rem_W_Subtiles = (Wo_L - Wo_F) % 3, W_SubTiles = (Wo_L - Wo_F) / 3 + (Rem_W_Subtiles?1:0);
        unsigned int res_quant_out_flag, set_quant_out_flag, streamin_flag, Gen_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes = (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	res_quant_out_flag  = ~(NE16_MASK_OUTQUANT << NE16_SHIFT_OUTQUANT);
	res_quant_out_flag &= ~(NE16_MASK_NORM_SHIFT << NE16_SHIFT_NORM_SHIFT);
	res_quant_out_flag &= ~(NE16_MASK_NORM_BIAS << NE16_SHIFT_NORM_BIAS);
	streamin_flag = (NE16_MASK_STREAMIN << NE16_SHIFT_STREAMIN);
	set_quant_out_flag  = Default_cfg & (NE16_MASK_OUTQUANT     << NE16_SHIFT_OUTQUANT);
	set_quant_out_flag |= Default_cfg & (NE16_MASK_NORM_SHIFT   << NE16_SHIFT_NORM_SHIFT);
	set_quant_out_flag |= Default_cfg & (NE16_MASK_NORM_BIAS    << NE16_SHIFT_NORM_BIAS);
	int ApplyRect = (Default_cfg & (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT)) == 0;

        volatile int job_id;
	if (PadL && H_SubTiles) {
		InPointer = In;
		for (int w=0; w<Wo_F; w++) {
			Gen_Cfg = Default_cfg;
			for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
				int LastSubfilterH = (subfilter_j+1) >= Fy;
				for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
					int DoPad = ((subfilter_i*Dx) < (PadL-w*Sx))?1:0;
				        int LastSubfilterW = (subfilter_i+1) >= Fx;
					if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
						// Do not apply reduction if not last
						Gen_Cfg |= set_quant_out_flag;
						if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
					} else {
						Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
					}
				        // acquire job
				        NE16_BARRIER_ACQUIRE(job_id);
					SetNE16_InPointer     ((void *) Max((unsigned int) In, (unsigned int) InPointer + Tile_InFeat*(subfilter_i*Dx + w*Sx-PadL + Tile_InW*(Ho_F*Sy-PadT + subfilter_j*Dy))));
					SetNE16_OutPointer    (Out + Tile_OutFeat*(w + Ho_F*Tile_OutW));
					// TODO - checkme I think here you need the total number of loaded chin
					SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
					SetNE16_Reminders     (1, Rem_H_Subtiles, Rem_KI, Rem_KO, 1, Rem_H_Subtiles);
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, H_SubTiles);
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
							       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
					SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_WOffset       (Arg->W_Offset);
					// Always Apply streamin because you preset the bias on the borders
					Gen_Cfg |= streamin_flag;
					// already commit and trigger NE16 computation, while programming the next one
					NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
				}
			}
		}	
	}
	if (PadR && H_SubTiles) {
		InPointer = In; // + Tile_InFeat*(Wo_L*Sx-PadL + Tile_InW*(Ho_F*Sy-PadT));
		for (int w=Wo_L; w<Wo; w++) {
			Gen_Cfg = Default_cfg;
			for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
				int LastSubfilterH = (subfilter_j+1) >= Fy;
				for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
					int DoPad = ((subfilter_i*Dx + w*Sx-PadL) >= (Tile_InW))?1:0;
				        int LastSubfilterW = (subfilter_i+1) >= Fx;
					if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
						// Do not apply reduction if not last
						Gen_Cfg |= set_quant_out_flag;
						if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
					} else {
						Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
					}
				        // acquire job
				        NE16_BARRIER_ACQUIRE(job_id);
					SetNE16_InPointer     (InPointer + Tile_InFeat*(w*Sx-PadL + subfilter_i*Dx + Tile_InW*(Ho_F*Sy-PadT + subfilter_j*Dy)));
					SetNE16_OutPointer    (Out + Tile_OutFeat*(w + Ho_F*Tile_OutW));
					// TODO - checkme I think here you need the total number of loaded chin
					SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
					SetNE16_Reminders     (1, Rem_H_Subtiles, Rem_KI, Rem_KO, 1, Rem_H_Subtiles);
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, H_SubTiles);
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
							       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
					SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_WOffset       (Arg->W_Offset);
					// Always Apply streamin because you preset the bias on the borders
					Gen_Cfg |= streamin_flag;
					// already commit and trigger NE16 computation, while programming the next one
					NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
				}
			}
		}	
	}
	if (PadT && W_SubTiles) {
		InPointer = In;
		for (int h=0; h<Ho_F; h++) {
			Gen_Cfg = Default_cfg;
			for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
				int DoPad = ((subfilter_j*Dy) < (PadT-h*Sy))?1:0;
				int LastSubfilterH = (subfilter_j+1) >= Fy;
				for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
				        int LastSubfilterW = (subfilter_i+1) >= Fx;
					if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
						// Do not apply reduction if not last
						Gen_Cfg |= set_quant_out_flag;
						if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
					} else {
						Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
					}
				        // acquire job
				        NE16_BARRIER_ACQUIRE(job_id);
					SetNE16_InPointer     ((void *) Max((unsigned int) InPointer, (unsigned int) InPointer + Tile_InFeat*(Wo_F*Sx-PadL + subfilter_i*Dx + (subfilter_j*Dy+h*Sy-PadT)*Tile_InW)));
					SetNE16_OutPointer    (Out + Tile_OutFeat*(Wo_F + h*Tile_OutW));
					// TODO - checkme I think here you need the total number of loaded chin
					SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
					SetNE16_Reminders     (Rem_W_Subtiles, 1, Rem_KI, Rem_KO, Rem_W_Subtiles, 1);
					SetNE16_Dim           (Nb_KI, Nb_KO, W_SubTiles, 1);
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    	    // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
							       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   		    // Weights_D0, Weights_D1, Weights_D2
					SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_WOffset       (Arg->W_Offset);
					// Always Apply streamin because you preset the bias on the borders
					Gen_Cfg |= streamin_flag;
					// already commit and trigger NE16 computation, while programming the next one
					NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
				}
			}
		}	
	}
	if (PadB && W_SubTiles) {
		InPointer = In; // + Tile_InFeat*Tile_InW*(-PadT+(Tile_OutH-PadB)*Sy);
		for (unsigned int h=Ho_L; h<Ho; h++) {
			Gen_Cfg = Default_cfg;
			for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
				int DoPad = ((subfilter_j*Dy + h*Sy-PadT) >= Tile_InH)?1:0;
				int LastSubfilterH = (subfilter_j+1) >= Fy;
				for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
				        int LastSubfilterW = (subfilter_i+1) >= Fx;
					if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
						// Do not apply reduction if not last
						Gen_Cfg |= set_quant_out_flag;
						if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
					} else {
						Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
					}
				        // acquire job
				        NE16_BARRIER_ACQUIRE(job_id);
					SetNE16_InPointer     (InPointer + Tile_InFeat*(Wo_F*Sx-PadL + subfilter_i*Dx + (subfilter_j*Dy+h*Sy-PadT)*Tile_InW));
					SetNE16_OutPointer    (Out + Tile_OutFeat*(Wo_F + h*Tile_OutW));
					// TODO - checkme I think here you need the total number of loaded chin
					SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
					SetNE16_Reminders     (Rem_W_Subtiles, 1, Rem_KI, Rem_KO, Rem_W_Subtiles, 1);
					SetNE16_Dim           (Nb_KI, Nb_KO, W_SubTiles, 1);
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    	    // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
							       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   		    // Weights_D0, Weights_D1, Weights_D2
					SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_WOffset       (Arg->W_Offset);
					// Always Apply streamin because you preset the bias on the borders
					Gen_Cfg |= streamin_flag;
					// already commit and trigger NE16 computation, while programming the next one
					NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
				}
			}
		}	
	}
	/* Corners */
	if (PadL && PadT) {
		InPointer = In;
		for (int h=0; h<Ho_F; h++) {
			for (int w=0; w<Wo_F; w++) {
				Gen_Cfg = Default_cfg;
				for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
					int LastSubfilterH = (subfilter_j+1) >= Fy;
					for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
						int DoPad = (((subfilter_j*Dy) < (PadT-h*Sy)) || ((subfilter_i*Dx) < (PadL-w*Sx)))?1:0;
					        // acquire job
					        NE16_BARRIER_ACQUIRE(job_id);
					        int LastSubfilterW = (subfilter_i+1) >= Fx;
						if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
							// Do not apply reduction if not last
							Gen_Cfg |= set_quant_out_flag;
							if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						} else {
							Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
							if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
						}
						SetNE16_InPointer     ((void *) Max((unsigned int) In, (unsigned int) InPointer + Tile_InFeat*(subfilter_i*Dx + w*Sx - PadL + (subfilter_j*Dy+h*Sy-PadT)*Tile_InW)));
						SetNE16_OutPointer    (Out + Tile_OutFeat*(w + h*Tile_OutW));
						// TODO - checkme I think here you need the total number of loaded chin
						SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
						SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
						SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
						SetNE16_GenConfig     (Gen_Cfg);
						SetNE16_BiasPointer   (Bias);
						SetNE16_ScalePointer  (Scale);
						SetNE16_ScaleNPointer (ScaleN);
						SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    // In_D0, In_D1, In_D2 - unused
								       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
								       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
						SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
						SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
						SetNE16_WOffset       (Arg->W_Offset);
						// Always Apply streamin because you preset the bias on the borders
						Gen_Cfg |= streamin_flag;
						// already commit and trigger NE16 computation, while programming the next one
						NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
					}
				}
			}
		}
	}
	if (PadR && PadT) {
		Gen_Cfg = Default_cfg;
		InPointer = In; // + Tile_InFeat*(-PadL+(Tile_OutW-PadR)*Sx-PadT*Tile_InW);
		for (int h=0; h<Ho_F; h++) {
			for (int w=Wo_L; w<Wo; w++) {
				Gen_Cfg = Default_cfg;
				for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
					int LastSubfilterH = (subfilter_j+1) >= Fy;
					for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
						int DoPad = (((subfilter_i*Dx + w*Sx-PadL) >= (Tile_InW)) || ((subfilter_j*Dy) < (PadT-h*Sy)))?1:0;
					        // acquire job
					        NE16_BARRIER_ACQUIRE(job_id);
					        int LastSubfilterW = (subfilter_i+1) >= Fx;
						if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
							// Do not apply reduction if not last
							Gen_Cfg |= set_quant_out_flag;
							if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						} else {
							Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
							if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
						}
						SetNE16_InPointer     ((void *) Max((unsigned int) In, (unsigned int) InPointer + Tile_InFeat*(subfilter_i*Dx + (w*Sx-PadL) + (subfilter_j*Dy+h*Sy-PadT)*Tile_InW)));
						SetNE16_OutPointer    (Out + Tile_OutFeat*(w + h*Tile_OutW));
						// TODO - checkme I think here you need the total number of loaded chin
						SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
						SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
						SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
						SetNE16_GenConfig     (Gen_Cfg);
						SetNE16_BiasPointer   (Bias);
						SetNE16_ScalePointer  (Scale);
						SetNE16_ScaleNPointer (ScaleN);
						SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    // In_D0, In_D1, In_D2 - unused
								       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
								       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
						SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
						SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
						SetNE16_WOffset       (Arg->W_Offset);
						// Always Apply streamin because you preset the bias on the borders
						Gen_Cfg |= streamin_flag;
						// already commit and trigger NE16 computation, while programming the next one
						NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
					}
				}
			}
		}	
	}
	if (PadB && PadL) {
		Gen_Cfg = Default_cfg;
		InPointer = In;
		for (unsigned int h=Ho_L; h<Ho; h++) {
			for (int w=0; w<Wo_F; w++) {
				Gen_Cfg = Default_cfg;
				for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
					int LastSubfilterH = (subfilter_j+1) >= Fy;
					for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
						int DoPad = ((((subfilter_j*Dy + h*Sy-PadT) >= Tile_InH) || ((subfilter_i*Dx) < (PadL-w*Sx))))?1:0;
					        // acquire job
					        NE16_BARRIER_ACQUIRE(job_id);
					        int LastSubfilterW = (subfilter_i+1) >= Fx;
						if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
							// Do not apply reduction if not last
							Gen_Cfg |= set_quant_out_flag;
							if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						} else {
							Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
							if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
						}
						SetNE16_InPointer     ((void *) Max((unsigned int) In, (unsigned int) InPointer + Tile_InFeat*(subfilter_i*Dx + w*Sx - PadL + (subfilter_j*Dy+h*Sy-PadT)*Tile_InW)));
						SetNE16_OutPointer    (Out + Tile_OutFeat*(h*Tile_OutW + w));
						// TODO - checkme I think here you need the total number of loaded chin
						SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
						SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
						SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
						SetNE16_GenConfig     (Gen_Cfg);
						SetNE16_BiasPointer   (Bias);
						SetNE16_ScalePointer  (Scale);
						SetNE16_ScaleNPointer (ScaleN);
						SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    // In_D0, In_D1, In_D2 - unused
								       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
								       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
						SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
						SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
						SetNE16_WOffset       (Arg->W_Offset);
						// Always Apply streamin because you preset the bias on the borders
						Gen_Cfg |= streamin_flag;
						// already commit and trigger NE16 computation, while programming the next one
						NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
					}
				}
			}
		}
	}
	if (PadB && PadR) {
		Gen_Cfg = Default_cfg;
		InPointer = In; // + Tile_InFeat*(-PadL);
		for (unsigned int h=Ho_L; h<Ho; h++) {
			for (int w=Wo_L; w<Wo; w++) {
				Gen_Cfg = Default_cfg;
				for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
					int LastSubfilterH = (subfilter_j+1) >= Fy;
					for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
						int DoPad = (((subfilter_j*Dy + h*Sy-PadT) >= Tile_InH) || (subfilter_i*Dx + w*Sx-PadL) >= (Tile_InW))?1:0;
					        // acquire job
					        NE16_BARRIER_ACQUIRE(job_id);
					        int LastSubfilterW = (subfilter_i+1) >= Fx;
						if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
							// Do not apply reduction if not last
							Gen_Cfg |= set_quant_out_flag;
							if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
						} else {
							Gen_Cfg = (Gen_Cfg & res_quant_out_flag) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
							if (!Arg->FirstD0) Gen_Cfg |= streamin_flag;
						}
						SetNE16_InPointer     (InPointer + Tile_InFeat*(subfilter_i*Dx + w*Sx-PadL + (subfilter_j*Dy+h*Sy-PadT)*Tile_InW));
						SetNE16_OutPointer    (Out + Tile_OutFeat*(h*Tile_OutW + w));
						// TODO - checkme I think here you need the total number of loaded chin
						SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*Fx*subfilter_j);
						SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
						SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
						SetNE16_GenConfig     (Gen_Cfg);
						SetNE16_BiasPointer   (Bias);
						SetNE16_ScalePointer  (Scale);
						SetNE16_ScaleNPointer (ScaleN);
						SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*Tile_InW, 0,	    // In_D0, In_D1, In_D2 - unused
								       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
								       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
						SetNE16_ConfigPad     ((v4s) {DoPad, DoPad, DoPad, DoPad}, Arg->Pad_Val);
						SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
						SetNE16_WOffset       (Arg->W_Offset);
						// Always Apply streamin because you preset the bias on the borders
						Gen_Cfg |= streamin_flag;
						// already commit and trigger NE16 computation, while programming the next one
						NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
					}
				}
			}
		}
	}
}

void KerConv3x3Stride1_NE16(KerConv_NE16_T *Arg) {
	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32; // TO CHECK !!!!!! may be only Tile_OutFeat%32
	int Rem_WO	= Tile_OutW % 3;
	int Nb_WO	= Tile_OutW / 3 + (Rem_WO?1:0);
	int Rem_HO	= Tile_OutH % 3;
	int Nb_HO	= Tile_OutH / 3 + (Rem_HO?1:0);
	int Rem_WI	= Rem_WO?(Rem_WO+2):0;
	int Rem_HI	= Rem_HO?(Rem_HO+2):0;
        int W_Stride1   = 2*3*3*Arg->Qw*Nb_KI;
        unsigned int Gen_Cfg = Default_cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        int PadL = Arg->Pad[0], PadT = Arg->Pad[2], PadR = Arg->Pad[1]?((Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1]):0, PadB = Arg->Pad[3]?((Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3]):0;

	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

        volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        // acquire job
        NE16_BARRIER_ACQUIRE(job_id);

	SetNE16_InPointer     (Arg->In - Tile_InFeat*PadL - Tile_InFeat*Tile_InW*PadT);
	SetNE16_OutPointer    (Arg->Out);
	SetNE16_WeightsPointer(Arg->Filter);
	SetNE16_BiasPointer   (Arg->Bias);
	SetNE16_ScalePointer  (Arg->Scale);
	SetNE16_ScaleNPointer (Arg->ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 5*5*Tile_InFeat,			// In_D0, In_D1, In_D2 - unused
			       Out_Stride0, OutBytes * Tile_OutFeat, OutBytes * Tile_OutFeat * Tile_OutW,	// Out_D0, Out_D1, Out_D2
			       (Mode16?1:2)*3*3, (Mode16?1:2)*3*3*Arg->Qw*Nb_KI, 0);	
	SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_ConfigPad     ((v4s) {PadL, PadR, PadT, PadB}, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_GenConfig     (Gen_Cfg);

	// commit and trigger NE16 computation
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

static inline void __attribute__((always_inline)) KerConv3x3Stride1Act_NE16(
        KerConv_NE16_T *Arg,
        CNN_ActivationOper_T Activation,
        int OutDatasize,
        int OutUnsigned
)
{
	void * Out = (void *) Arg->Out;
	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	unsigned int CoreId = gap_coreid();

        int Rem_WO	= Tile_OutW % 3;
        int Rem_HO	= Tile_OutH % 3;
        int Nb_WO	= Tile_OutW / 3 + (Rem_WO?1:0);
        int Nb_HO	= Tile_OutH / 3 + (Rem_HO?1:0);
	int *  BuffOut1 = (int *) Arg->BuffOut;
	int *  BuffOut2 = BuffOut1 + 3*3*Tile_OutFeat;
        int *  BuffOut = BuffOut1;

        if (CoreId == 8) {

                unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
                int Mode16 = 0;
                if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
                        Tile_InFeat *= 2;
                        Mode16 = 1;
                }

                int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
                int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
                int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
                int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32; // TO CHECK !!!!!! may be only Tile_OutFeat%32
                int Rem_WI	= Rem_WO?(Rem_WO+2):0;
                int Rem_HI	= Rem_HO?(Rem_HO+2):0;
                int W_Stride1   = 2*3*3*Arg->Qw*Nb_KI;
                unsigned int Gen_Cfg = Default_cfg;
                int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
                int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
                int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
                int PadL = Arg->Pad[0], PadT = Arg->Pad[2], PadR = Arg->Pad[1]?((Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1]):0, PadB = Arg->Pad[3]?((Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3]):0;

                if (!Arg->LastD0){
                        // Do not apply reduction if not last
                        Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
                }
                if (!Arg->FirstD0){
                        Gen_Cfg |= SET_STREAMIN;
                }

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
                // acquire job
                NE16_BARRIER_ACQUIRE(job_id);

                int job_counter = 0;
                for (int iy=0; iy < Nb_HO; iy ++) {
                        int RemH = (iy == (Nb_HO-1))?Rem_HO:0;
                        for (int ix=0; ix < Nb_WO; ix++) {
                                int RemW = (ix == (Nb_WO-1))?Rem_WO:0;

                                SetNE16_InPointer     (Arg->In + Tile_InFeat * ((3 * iy - PadT) * Tile_InW + (3 * ix - PadL)));
                                SetNE16_OutPointer    (BuffOut);
                                SetNE16_Reminders     (RemW?Rem_WI:0, RemH?Rem_HI:0, Rem_KI, Rem_KO, RemW, RemH);
                                SetNE16_ConfigPad     ((v4s) {(ix==0)?PadL:0, (ix==(Nb_WO-1))?PadR:0, (iy==0)?PadT:0, (iy==(Nb_HO-1))?PadB:0}, Arg->Pad_Val);
                                if (job_counter < 2) {
                                        SetNE16_WeightsPointer(Arg->Filter);
                                        SetNE16_BiasPointer   (Arg->Bias);
                                        SetNE16_ScalePointer  (Arg->Scale);
                                        SetNE16_ScaleNPointer (Arg->ScaleN);
                                        SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 5*5*Tile_InFeat,			// In_D0, In_D1, In_D2 - unused
                                                               Out_Stride0, OutBytes * Tile_OutFeat, OutBytes * Tile_OutFeat * 3,	// Out_D0, Out_D1, Out_D2
                                                               (Mode16?1:2)*3*3, (Mode16?1:2)*3*3*Arg->Qw*Nb_KI, 0);	
                                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                        SetNE16_WOffset       (Arg->W_Offset);
                                        SetNE16_GenConfig     (Gen_Cfg);
                                }
				BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;

                                if (job_counter > 0) {
				        NE16_BARRIER();
                                        gap_waitbarrier_cc();
                                }
                                job_counter++;
                                // commit and trigger NE16 computation
                                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                        }
                }
                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc();
                // set priority to core side
                NE16_SETPRIORITY_CORE();
        } else {
                int Last_WO = Rem_WO?Rem_WO:3;
                int Last_HO = Rem_HO?Rem_HO:3;
                unsigned char * __restrict__ Infos = (unsigned char *__restrict__) Arg->Infos;
                unsigned int ActScale = ((unsigned char *)Infos)[AT_INF_ACTSCALE], ActScaleN = ((unsigned char *)Infos)[AT_INF_ACTSCALEN];
                int A0 = *((unsigned char *) &Infos[AT_INF_A0]); int B0 = *((unsigned char *) &Infos[AT_INF_B0]); int C0 = *((unsigned char *) &Infos[AT_INF_C0]);
	        unsigned int ChunkCell = ChunkSize(Tile_OutFeat), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, Tile_OutFeat);
                for (int iy=0; iy < Nb_HO; iy ++) {
                        int nBuffH = (iy == (Nb_HO-1))?Last_HO:3;
                        for (int ix=0; ix < Nb_WO; ix++) {
                                int nBuffW = (ix == (Nb_WO-1))?Last_WO:3;
                                gap_waitbarrier_cc();

                                unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + ((3 * iy) * Tile_OutW + (3 * ix)) * Tile_OutFeat * (OutDatasize >> 3);
                                for (int hi=0; hi<nBuffH; hi++) {
                                        for (int wi=0; wi<nBuffW; wi++) {
                                                for (int i=First; i<Last; i++) {
                                                        int Acc0 = BuffOut[(hi*3 + wi)*Tile_OutFeat + i];
                                                        ACT_SWITCH(Acc0, Activation, ActScale, ActScaleN, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                                        pOut[(hi*Tile_OutW + wi)*Tile_OutFeat + i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                                }
                                        }
                                }
                                BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;
                        }
                }
        }
        // gap_waitbarrier_cc();
}

void KerConv3x3Stride1ReLU_NE16(KerConv_NE16_T *Arg) {
        KerConv3x3Stride1Act_NE16(Arg, ACT_RELU, 8, 1);
}

void KerConv3x3Stride1Sigmoid_NE16(KerConv_NE16_T *Arg) {
        KerConv3x3Stride1Act_NE16(Arg, ACT_SIGMOID_FAST, 8, 1);
}

void KerConv3x3Stride1Leaky_NE16(KerConv_NE16_T *Arg) {
        KerConv3x3Stride1Act_NE16(Arg, ACT_LEAKYRELU, 8, 1);
}

void KerConv3x3Stride1ReLU_OutSigned_NE16(KerConv_NE16_T *Arg) {
        KerConv3x3Stride1Act_NE16(Arg, ACT_RELU, 8, 0);
}

void KerConv3x3Stride1Sigmoid_OutSigned_NE16(KerConv_NE16_T *Arg) {
        KerConv3x3Stride1Act_NE16(Arg, ACT_SIGMOID_FAST, 8, 0);
}

void KerConv3x3Stride1Leaky_OutSigned_NE16(KerConv_NE16_T *Arg) {
        KerConv3x3Stride1Act_NE16(Arg, ACT_LEAKYRELU, 8, 0);
}


inline void __attribute__((always_inline)) KerConv3x3Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int * __restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int Tile_InFeat, // == TileInFeat
                unsigned int Tile_InW, // == TileInW
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg)
{
        unsigned int Gen_Cfg = NE16JobCfg;
	if (!LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
	int Mode16 = (NE16JobCfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16;
	int PadL = Pad[0], PadT = Pad[2], PadR = (Rem_WI?(5 - Rem_WI):0) + Pad[1], PadB = (Rem_HI?(5 - Rem_HI):0) + Pad[3];

        // volatile int job_id;
        // NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        // // acquire job
        // NE16_BARRIER_ACQUIRE(job_id);

	// load configuration for the layer
	SetNE16_InPointer     (((unsigned char *) In) - (Mode16?2:1)*(Tile_InFeat*PadL + Tile_InFeat*Tile_InW*PadT));
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 5*5*Tile_InFeat, 				// In_D0, In_D1, In_D2 - unused
			       OutD0, OutD1, OutD2,	// Out_D0, Out_D1, Out_D2
			       WD0, WD1*Nb_KI, 0);				                        // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_ConfigPad     ((v4s) {PadL, PadR, PadT, PadB}, PadVal);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (WOffset);
	SetNE16_GenConfig     (Gen_Cfg);

	// // commit and trigger NE16 computation
	// NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// // wait for end of computation
	// NE16_BARRIER();

	// // set priority to core side
	// NE16_SETPRIORITY_CORE();
}


void KerConvDW3x3Stride1_NE16(KerConv_NE16_T *Arg)
{	
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	void * __restrict__ Out = (void *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned short int * __restrict__ Filter = (unsigned short int *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Nb_KI;
	int Rem_KO	= Rem_KI;
	int Rem_WO	= Tile_OutW % 3;
	int Nb_WO	= Tile_OutW / 3 + (Rem_WO?1:0);
	int Rem_HO	= Tile_OutH % 3;
	int Nb_HO	= Tile_OutH / 3 + (Rem_HO?1:0);
	int Rem_WI	= Rem_WO?(Rem_WO+2):0;
	int Rem_HI	= Rem_HO?(Rem_HO+2):0;
        int W_Stride1   = 0;
        unsigned int quant_out_flag, streamin_flag, Gen_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2], PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1], PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	Gen_Cfg = Default_cfg;

        volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        // acquire job
        NE16_BARRIER_ACQUIRE(job_id);

	// load configuration for the layer
	SetNE16_InPointer     (In - Tile_InFeat*PadL - Tile_InFeat*Tile_InW*PadT);
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 				// In_D0, In_D1, In_D2 - unused
			       Out_Stride0, OutBytes * Tile_OutFeat, OutBytes * Tile_OutFeat * Tile_OutW,	// Out_D0, Out_D1, Out_D2
			       2*3*3, W_Stride1, 0);				                        // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_ConfigPad     ((v4s) {PadL, PadR, PadT, PadB}, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_GenConfig     (Gen_Cfg);

	// commit and trigger NE16 computation
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

inline void __attribute__((always_inline)) KerConvDW3x3Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int * __restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int Tile_InFeat, // == TileInFeat
                unsigned int Tile_InW, // == TileInW
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg)
{
	int PadL = Pad[0], PadT = Pad[2], PadR = (Rem_WI?(5 - Rem_WI):0) + Pad[1], PadB = (Rem_HI?(5 - Rem_HI):0) + Pad[3];

        // volatile int job_id;
        // NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        // // acquire job
        // NE16_BARRIER_ACQUIRE(job_id);

	// load configuration for the layer
	SetNE16_InPointer     (((unsigned char *) In) - Tile_InFeat*PadL - Tile_InFeat*Tile_InW*PadT);
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 				// In_D0, In_D1, In_D2 - unused
			       OutD0, OutD1, OutD2,	// Out_D0, Out_D1, Out_D2
			       2*3*3, 0, 0);				                        // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_ConfigPad     ((v4s) {PadL, PadR, PadT, PadB}, PadVal);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (WOffset);
	SetNE16_GenConfig     (NE16JobCfg);

	// commit and trigger NE16 computation
	// NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// // wait for end of computation
	// NE16_BARRIER();

	// // set priority to core side
	// NE16_SETPRIORITY_CORE();
}

void KerConv3x3Stride1_DxDy_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	void * __restrict__ Out = (void *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned short int * __restrict__ Filter = (unsigned short int *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;

	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}
	int Dx 		= Arg->Dx;
	int Dy 		= Arg->Dy;
	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PadR = Arg->Pad[1], PadB = Arg->Pad[3];
	int Nb_WO = 1;
	int Nb_HO = 1;
	int Last_Rem_WO, Last_Rem_HO, Last_Rem_HI, Last_Rem_WI;

        int W_Stride1   = 2*3*3*Arg->Qw*Nb_KI;
        unsigned int Gen_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	int InD0  = Dx * Tile_InFeat;
	int InD1  = Dy * Tile_InFeat * Tile_InW;
	int OutD0 = Out_Stride0;
	int OutD1 = Dx * OutBytes * Tile_OutFeat;
	int OutD2 = Dy * OutBytes * Tile_OutFeat * Tile_OutW;
	int WD0   = (Mode16?1:2)*3*3;
	int WD1   = (Mode16?1:2)*3*3*Arg->Qw*Nb_KI;

	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

        volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        int job_cnt = 0;
        for (int j=0; j<Dy; j++) {
        	int HO = (((Tile_OutH - j) / Dy) + (((Tile_OutH - j) % Dy)?1:0));
		int Nb_HO_Subtiles =  HO/3 + (HO%3?1:0);
		Last_Rem_HO = HO % 3;
		Last_Rem_HI = Last_Rem_HO?(Last_Rem_HO+2):0;
        	for (int i=0; i<Dx; i++) {
        		int WO = (((Tile_OutW - i) / Dx) + (((Tile_OutW - i) % Dx)?1:0));
			int Nb_WO_Subtiles = WO/3 + (WO%3?1:0);
			Last_Rem_WO = WO % 3;
			Last_Rem_WI = Last_Rem_WO?(Last_Rem_WO+2):0;
			int PadRii = (Last_Rem_WI?(5 - Last_Rem_WI):0) + 1, PadBii = (Last_Rem_HI?(5 - Last_Rem_HI):0) + 1;
        		for (int ho=0; ho<Nb_HO_Subtiles; ho++){
        			int PadTi = ((ho==0) && PadT)?1:0, PadBi = ((ho==(Nb_HO_Subtiles-1)) && PadB)?PadBii:0;
		        	for (int wo=0; wo<Nb_WO_Subtiles; wo++){
        				int PadLi = ((wo==0) && PadL)?1:0, PadRi = ((wo==(Nb_WO_Subtiles-1)) && PadR)?PadRii:0;
		        		if (job_cnt++) {
						NE16_BARRIER_ACQUIRE(job_id);
					}
					if (job_cnt <= 2) {
						SetNE16_WeightsPointer(Filter);
						SetNE16_BiasPointer   (Bias);
						SetNE16_ScalePointer  (Scale);
						SetNE16_ScaleNPointer (ScaleN);
						SetNE16_WOffset    (Arg->W_Offset);
						SetNE16_GenConfig  (Gen_Cfg);
						SetNE16_ConfigFMask((v4s) {0, 0, 0, 0});
					}

					//printf("%d -> (%d/%d %d/%d) InPtr: %x Pad = {%d %d %d %d}\n", job_cnt-1, ho, Nb_HO_Subtiles-1, wo, Nb_WO_Subtiles-1, In, PadLi, PadRi, PadTi, PadBi);
					//printf("%d %d  %d-%d %d-%d\n", Last_Rem_WI, Last_Rem_WO, (Dy*3*ho+j), ho==(Nb_HO_Subtiles-1)?(Last_Rem_HO?Last_Rem_HO:3):3, (Dx*3*wo+i), wo==(Nb_WO_Subtiles-1)?(Last_Rem_WO?Last_Rem_WO:3):3);
					/* First JOB */
					// TODO - Check spatial counters
					SetNE16_InPointer (In  + Tile_InFeat           * ((Dx*3*wo+i) + Tile_InW *(Dy*3*ho+j)) - Tile_InFeat*(PadL + Tile_InW*PadT));
					SetNE16_OutPointer(Out + Tile_OutFeat*OutBytes * ((Dx*3*wo+i) + Tile_OutW*(Dy*3*ho+j)) );
					// Strides consider dilation, i.e. 2 consecutive pixels in the W dimension will be at Dx*Chin stride
					SetNE16_Strides       ( InD0,  InD1,     0,
							       OutD0, OutD1, OutD2,
							         WD0,   WD1,     0);
					// load configuration for the layer
					SetNE16_Reminders (wo==(Nb_WO_Subtiles-1)?Last_Rem_WI:0, ho==(Nb_HO_Subtiles-1)?Last_Rem_HI:0, Rem_KI, Rem_KO, 
							   wo==(Nb_WO_Subtiles-1)?Last_Rem_WO:0, ho==(Nb_HO_Subtiles-1)?Last_Rem_HO:0);
					SetNE16_Dim       (Nb_KI, Nb_KO, 1, 1);
					SetNE16_ConfigPad  ((v4s) {PadLi, PadRi, PadTi, PadBi}, Arg->Pad_Val);

					// commit and trigger NE16 computation
					NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
		        	}
		        }
		}
	}

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

void KerConv3x3Stride2_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	void * __restrict__ Out = (void *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned short int * __restrict__ Filter = (unsigned short int *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;

	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}
	// In each subtile we compute 2 output pixel in both spatial dimensions
        int H_subtiles  = Tile_OutH / 2 + (Tile_OutH % 2);
        int W_subtiles  = Tile_OutW / 2 + (Tile_OutW % 2);
	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Rem_WO	= 0;
	int Nb_WO	= 1;
	int Rem_HO	= 0;
	int Nb_HO	= 1;
	int Rem_WI	= 0;
	int Rem_HI	= 0;
	int Last_Rem_HO = Tile_OutH % 2;
	int Last_Rem_WO = Tile_OutW % 2;
	int W_Stride1   = 2*3*3*Arg->Qw*Nb_KI;
	int IsLastSubtileW = 0;
	int IsLastSubtileH = 0;

	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int TilePadL = PadL, TilePadT = PadT;
	int PadR = 0, PadB = 0;
        unsigned int Gen_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	int ApplyRect = (Default_cfg & (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT)) == 0;

	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	// acquire first job
	NE16_BARRIER_ACQUIRE(job_id);

	// define strided conv iteration indeces
	int subtile_i_major=0;
	int subtile_j_major=0;
	IsLastSubtileH = subtile_i_major==(H_subtiles-1);
	IsLastSubtileW = subtile_j_major==(W_subtiles-1);
	// update input / output pointers
	if(IsLastSubtileH && IsLastSubtileW) {
		Rem_HO = Last_Rem_HO;  Rem_WO = Last_Rem_WO;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileH) {
		Rem_HO = Last_Rem_HO;  Rem_WO = 0;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileW) {
		Rem_HO = 0; Rem_WO = Last_Rem_WO;
		Rem_HI = 0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = 0;
	}
	else {
		Rem_HO = 0; Rem_WO = 0;
		Rem_HI = 0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = 0;
	}
	// preload all common configuration for the layer in the first job
       	// update input / output pointers
	SetNE16_InPointer (In  +          4*Tile_InW  * Tile_InFeat  * subtile_i_major   +          4*Tile_InFeat  * subtile_j_major - Tile_InFeat*TilePadL - Tile_InFeat*Tile_InW*TilePadT);
	SetNE16_OutPointer(Out + OutBytes*2*Tile_OutW * Tile_OutFeat * subtile_i_major   + OutBytes*2*Tile_OutFeat * subtile_j_major);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 	        			// In_D0, In_D1, In_D2 - unused
		      	       Out_Stride0, OutBytes * Tile_OutFeat / 2, OutBytes * Tile_OutFeat * Tile_OutW / 2,	// Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
		      	       (Mode16?1:2)*3*3, (Mode16?1:2)*3*3*Arg->Qw*Nb_KI, 0);                                				// Weights_D0, Weights_D1, Weights_D2
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	// Assume first subtile no need for right/bottom pad
	SetNE16_ConfigPad     ((v4s) {PadL, IsLastSubtileW?PadR:0, PadT, IsLastSubtileH?PadB:0}, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_GenConfig     (Gen_Cfg);

	// already commit and trigger NE16 computation, while programming the next one
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
	if (IsLastSubtileH && IsLastSubtileW) {
		// wait for end of computation
		NE16_BARRIER();
		// set priority to core side
		NE16_SETPRIORITY_CORE();
		return;
	}

	subtile_j_major ++;
	if(subtile_j_major==W_subtiles) {
		subtile_j_major = 0;
		subtile_i_major ++;
		IsLastSubtileH = subtile_i_major>=(H_subtiles-1);
	}
	IsLastSubtileW = subtile_j_major==(W_subtiles-1);

	// acquire second job
	NE16_BARRIER_ACQUIRE(job_id);

	// update input / output pointers
	if(IsLastSubtileH && IsLastSubtileW) {
		Rem_HO = Last_Rem_HO;  Rem_WO = Last_Rem_WO;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileH) {
		Rem_HO = Last_Rem_HO;  Rem_WO = 0;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileW) {
		Rem_HO = 0; Rem_WO = Last_Rem_WO;
		Rem_HI = 0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = 0;
	}
	else {
		Rem_HO = 0; Rem_WO = 0;
		Rem_HI = 0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = 0;
	}
	// preload all common configuration for the layer in the second job
	// update input / output pointers
	SetNE16_InPointer (In  +          4*Tile_InW  * Tile_InFeat  * subtile_i_major   +          4*Tile_InFeat  * subtile_j_major - Tile_InFeat*TilePadL - Tile_InFeat*Tile_InW*TilePadT);
	SetNE16_OutPointer(Out + OutBytes*2*Tile_OutW * Tile_OutFeat * subtile_i_major   + OutBytes*2*Tile_OutFeat * subtile_j_major);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 				        // In_D0, In_D1, In_D2 - unused
		      	       Out_Stride0, OutBytes * Tile_OutFeat / 2, OutBytes * Tile_OutFeat * Tile_OutW / 2,	// Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
		      	       (Mode16?1:2)*3*3, (Mode16?1:2)*3*3*Arg->Qw*Nb_KI, 0);				                                // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	// Moving to next spatial subtile means consider less padding (2 because of the stride)
	PadL = Max(0, TilePadL-2*subtile_j_major);
	PadT = Max(0, TilePadT-2*subtile_i_major);
	SetNE16_ConfigPad     ((v4s) {PadL, IsLastSubtileW?PadR:0, PadT, IsLastSubtileH?PadB:0}, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_GenConfig     (Gen_Cfg);

	// already commit and trigger NE16 computation, while programming the next one
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
	if (IsLastSubtileH && IsLastSubtileW) {
		// wait for end of computation
		NE16_BARRIER();
		// set priority to core side
		NE16_SETPRIORITY_CORE();
		return;
	}

	subtile_j_major ++;
	if(subtile_j_major==W_subtiles) {
		subtile_j_major = 0;
		subtile_i_major ++;
		IsLastSubtileH = subtile_i_major>=(H_subtiles-1);
	}
	IsLastSubtileW = subtile_j_major==(W_subtiles-1);

	// main iteration strided conv iteration loop (does not need ne16_c0_config any more)
	do {
                // acquire job
                NE16_BARRIER_ACQUIRE(job_id);

		IsLastSubtileH = subtile_i_major>=(H_subtiles-1);
		IsLastSubtileW = subtile_j_major>=(W_subtiles-1);
		// update input / output pointers
		if(IsLastSubtileH && IsLastSubtileW) {
			Rem_HO = Last_Rem_HO;  Rem_WO = Last_Rem_WO;
			Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = Rem_WO?(Rem_WO+2):0;
                        // printf("%d %d\n", Rem_WI, Rem_HI);
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
			PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
		}
		else if(IsLastSubtileH) {
			Rem_HO = Last_Rem_HO;  Rem_WO = 0;
			Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = 0;
                        // printf("%d %d\n", Rem_WI, Rem_HI);
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = 0;
			PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
		}
		else if(IsLastSubtileW) {
			Rem_HO = 0; Rem_WO = Last_Rem_WO;
			Rem_HI = 0; Rem_WI = Rem_WO?(Rem_WO+2):0;
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
			PadB = 0;
		}
		else {
			Rem_HO = 0; Rem_WO = 0;
			Rem_HI = 0; Rem_WI = 0;
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = 0;
			PadB = 0;
		}
		// Moving to next spatial subtile means consider less padding (2 because of the stride)
		PadL = Max(0, TilePadL-2*subtile_j_major);
		PadT = Max(0, TilePadT-2*subtile_i_major);
		SetNE16_ConfigPad ((v4s) {PadL, PadR, PadT, PadB}, Arg->Pad_Val);

		SetNE16_InPointer (In  +          4*Tile_InW  * Tile_InFeat  * subtile_i_major   +          4*Tile_InFeat  * subtile_j_major - Tile_InFeat*TilePadL - Tile_InFeat*Tile_InW*TilePadT);
		SetNE16_OutPointer(Out + OutBytes*2*Tile_OutW * Tile_OutFeat * subtile_i_major   + OutBytes*2*Tile_OutFeat * subtile_j_major);

		// commit and trigger NE16 computation
		NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

		// update indeces
		subtile_j_major ++;
		if(subtile_j_major==W_subtiles) {
			subtile_j_major = 0;
			subtile_i_major ++;
		}

	} while((subtile_i_major<H_subtiles) && (subtile_j_major<W_subtiles));

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

void KerConvDW3x3Stride2_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	void * __restrict__ Out = (void *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned short int * __restrict__ Filter = (unsigned short int *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;

	// In each subtile we compute 2 output pixel in both spatial dimensions
        int H_subtiles  = Tile_OutH / 2 + (Tile_OutH % 2);
        int W_subtiles  = Tile_OutW / 2 + (Tile_OutW % 2);
	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Nb_KI;
	int Rem_KO	= Rem_KI;
	int Rem_WO	= 0;
	int Nb_WO	= 1;
	int Rem_HO	= 0;
	int Nb_HO	= 1;
	int Rem_WI	= 0;
	int Rem_HI	= 0;
	int Last_Rem_HO = Tile_OutH % 2;
	int Last_Rem_WO = Tile_OutW % 2;
	int W_Stride1   = 0;
	int IsLastSubtileW = 0;
	int IsLastSubtileH = 0;

	int PadL = Arg->Pad[0], PadR = Arg->Pad[1], PadT = Arg->Pad[2], PadB = Arg->Pad[3];
	int TilePadL = PadL, TilePadT = PadT;
        unsigned int res_quant_out_flag, streamin_flag, Gen_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	Gen_Cfg = Default_cfg;

	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	// define strided conv iteration indeces
	int subtile_i_major=0;
	int subtile_j_major=0;
	IsLastSubtileH = subtile_i_major==(H_subtiles-1);
	IsLastSubtileW = subtile_j_major==(W_subtiles-1);

	// acquire first job
	NE16_BARRIER_ACQUIRE(job_id);
	// update input / output pointers
	if(IsLastSubtileH && IsLastSubtileW) {
		Rem_HO = Last_Rem_HO;  Rem_WO = Last_Rem_WO;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileH) {
		Rem_HO = Last_Rem_HO;  Rem_WO = 0;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileW) {
		Rem_HO = 0; Rem_WO = Last_Rem_WO;
		Rem_HI = 0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = 0;
	}
	else {
		Rem_HO = 0; Rem_WO = 0;
		Rem_HI = 0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = 0;
	}
	// preload all common configuration for the layer in the first job
       	// update input / output pointers
	SetNE16_InPointer (In  +          4*Tile_InW  * Tile_InFeat  * subtile_i_major   +          4*Tile_InFeat  * subtile_j_major - Tile_InFeat*TilePadL - Tile_InFeat*Tile_InW*TilePadT);
	SetNE16_OutPointer(Out + OutBytes*2*Tile_OutW * Tile_OutFeat * subtile_i_major   + OutBytes*2*Tile_OutFeat * subtile_j_major);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 	        			// In_D0, In_D1, In_D2 - unused
		      	       Out_Stride0, OutBytes * Tile_OutFeat / 2, OutBytes * Tile_OutFeat * Tile_OutW / 2,	// Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
		      	       2*3*3, 0, 0);                                				// Weights_D0, Weights_D1, Weights_D2
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	// Assume first subtile no need for right/bottom pad
	SetNE16_ConfigPad     ((v4s) {PadL, IsLastSubtileW?PadR:0, PadT, IsLastSubtileH?PadB:0}, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_GenConfig     (Gen_Cfg);

	// already commit and trigger NE16 computation, while programming the next one
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
	if (IsLastSubtileH && IsLastSubtileW) {
		// wait for end of computation
		NE16_BARRIER();
		// set priority to core side
		NE16_SETPRIORITY_CORE();
		return;
	}

	subtile_j_major ++;
	if(subtile_j_major==W_subtiles) {
		subtile_j_major = 0;
		subtile_i_major ++;
		IsLastSubtileH = subtile_i_major>=(H_subtiles-1);
	}
	IsLastSubtileW = subtile_j_major==(W_subtiles-1);

	// acquire second job
	NE16_BARRIER_ACQUIRE(job_id);

	// update input / output pointers
	if(IsLastSubtileH && IsLastSubtileW) {
		Rem_HO = Last_Rem_HO;  Rem_WO = Last_Rem_WO;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileH) {
		Rem_HO = Last_Rem_HO;  Rem_WO = 0;
		Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
	}
	else if(IsLastSubtileW) {
		Rem_HO = 0; Rem_WO = Last_Rem_WO;
		Rem_HI = 0; Rem_WI = Rem_WO?(Rem_WO+2):0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
		PadB = 0;
	}
	else {
		Rem_HO = 0; Rem_WO = 0;
		Rem_HI = 0; Rem_WI = 0;
		SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
		PadR = 0;
		PadB = 0;
	}
	// preload all common configuration for the layer in the second job
	// update input / output pointers
	SetNE16_InPointer (In  +          4*Tile_InW  * Tile_InFeat  * subtile_i_major   +          4*Tile_InFeat  * subtile_j_major  - Tile_InFeat*TilePadL - Tile_InFeat*Tile_InW*TilePadT);
	SetNE16_OutPointer(Out + OutBytes*2*Tile_OutW * Tile_OutFeat * subtile_i_major   + OutBytes*2*Tile_OutFeat * subtile_j_major);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 				        // In_D0, In_D1, In_D2 - unused
		      	       Out_Stride0, OutBytes * Tile_OutFeat / 2, OutBytes * Tile_OutFeat * Tile_OutW / 2,	// Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
		      	       2*3*3, 0, 0);				                                // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	// Moving to next spatial subtile means consider less padding (2 because of the stride)
	PadL = Max(0, TilePadL-2*subtile_j_major);
	PadT = Max(0, TilePadT-2*subtile_i_major);
	SetNE16_ConfigPad     ((v4s) {PadL, IsLastSubtileW?PadR:0, PadT, IsLastSubtileH?PadB:0}, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_GenConfig     (Gen_Cfg);

	// already commit and trigger NE16 computation, while programming the next one
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
	if (IsLastSubtileH && IsLastSubtileW) {
		// wait for end of computation
		NE16_BARRIER();
		// set priority to core side
		NE16_SETPRIORITY_CORE();
		return;
	}

	subtile_j_major ++;
	if(subtile_j_major==W_subtiles) {
		subtile_j_major = 0;
		subtile_i_major ++;
		IsLastSubtileH = subtile_i_major>=(H_subtiles-1);
	}
	IsLastSubtileW = subtile_j_major==(W_subtiles-1);

	// main iteration strided conv iteration loop (does not need ne16_c0_config any more)
	do {
	        // acquire second job
	        NE16_BARRIER_ACQUIRE(job_id);

		IsLastSubtileH = subtile_i_major>=(H_subtiles-1);
		IsLastSubtileW = subtile_j_major>=(W_subtiles-1);
		// update input / output pointers
		if(IsLastSubtileH && IsLastSubtileW) {
			Rem_HO = Last_Rem_HO;  Rem_WO = Last_Rem_WO;
			Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = Rem_WO?(Rem_WO+2):0;
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
			PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
		}
		else if(IsLastSubtileH) {
			Rem_HO = Last_Rem_HO;  Rem_WO = 0;
			Rem_HI = Rem_HO?(Rem_HO+2):0; Rem_WI = 0;
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = 0;
			PadB = (Rem_HI?(5 - Rem_HI):0) + Arg->Pad[3];
		}
		else if(IsLastSubtileW) {
			Rem_HO = 0; Rem_WO = Last_Rem_WO;
			Rem_HI = 0; Rem_WI = Rem_WO?(Rem_WO+2):0;
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = (Rem_WI?(5 - Rem_WI):0) + Arg->Pad[1];
			PadB = 0;
		}
		else {
			Rem_HO = 0; Rem_WO = 0;
			Rem_HI = 0; Rem_WI = 0;
			SetNE16_Reminders(Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			PadR = 0;
			PadB = 0;
		}
		// Moving to next spatial subtile means consider less padding (2 because of the stride)
		PadL = Max(0, TilePadL-2*subtile_j_major);
		PadT = Max(0, TilePadT-2*subtile_i_major);
		SetNE16_ConfigPad ((v4s) {PadL, PadR, PadT, PadB}, Arg->Pad_Val);

		SetNE16_InPointer (In  +          4*Tile_InW  * Tile_InFeat  * subtile_i_major   +          4*Tile_InFeat  * subtile_j_major - Tile_InFeat*TilePadL - Tile_InFeat*Tile_InW*TilePadT);
		SetNE16_OutPointer(Out + OutBytes*2*Tile_OutW * Tile_OutFeat * subtile_i_major   + OutBytes*2*Tile_OutFeat * subtile_j_major);

		// commit and trigger NE16 computation
		NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

		// update indeces
		subtile_j_major ++;
		if(subtile_j_major==W_subtiles) {
			subtile_j_major = 0;
			subtile_i_major ++;
		}

	} while((subtile_i_major<H_subtiles) && (subtile_j_major<W_subtiles));

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

void KerConv1D_StrideS_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In     = (unsigned char *__restrict__) Arg->In;
	unsigned char * __restrict__ Out    = (unsigned char *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias   = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale  = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int Tile_InFeat  = Arg->Tile_InFeat, Tile_InW = Arg->Tile_InW;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = 3;
	int Sx = Arg->Sx, Fx = Arg->Fx, Dx = Arg->Dx;

	int Wo = (Tile_InW-Fx+Arg->Pad[0]+Arg->Pad[1])/Sx + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(Fx, Arg->Pad[0], Sx)), Wo_L = Max(Wo_F, LastDefinedOutput(Tile_InW, Fx, Arg->Pad[0], Sx, Dx));

	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}
	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Nb_LoadedKI = Arg->TotalInFeatures/(Mode16?8:16) + (Arg->TotalInFeatures%(Mode16?8:16)?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;

	int NoPadWo = (Wo_L - Wo_F);
	int SubtileRem = (NoPadWo) % 9;
	int LastSubtileHeight = SubtileRem / 3;
	int LastRemW = SubtileRem % 3;
	int LastSubtileSize = LastSubtileHeight?(LastSubtileHeight*3):9;

	int Rem_WI = 0, Rem_HI = 0;
	unsigned int Gen_Cfg = Default_cfg;
	int ApplyRect = (Default_cfg & (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT)) == 0;

	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		// Apply streamin if not first
		Gen_Cfg |= SET_STREAMIN;
	}
	int QuantBitsFlag = (Gen_Cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
        if ((int) Arg->Pad) {
        	Arg->Fy=1; Arg->Sy=1; Arg->Dy=1;
        	NE16_ComputeBorders(Arg, Wo_F, Wo_L, Wo, 0, 1, 0);
        }
        int subfilter_i = 0, w = Wo_F, LastSubtile = 0, SubTileCount = 0;
        do {
	        // acquire second job
	        NE16_BARRIER_ACQUIRE(job_id);

        	int LastSubtileW   = w >= (Wo_L - LastSubtileSize - LastRemW);
		int LastSubfilterW = subfilter_i >= (Fx-1);
		if (Arg->LastD0 && LastSubfilterW){
			// Do not apply reduction if not last
			if (!Mode16) Gen_Cfg |= SET_QUANTOUT;
			if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
		} else {
			Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
		}
		// Apply streamin after finished the first subfilter
		if (subfilter_i > 0) Gen_Cfg = Gen_Cfg | SET_STREAMIN;

		unsigned char *pIn   = In + Tile_InFeat*(w*Sx - Arg->Pad[0] + subfilter_i*Dx);
		unsigned char *pOut  = Out    + OutBytes*Tile_OutFeat*w;
		unsigned char *pFilt = Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*subfilter_i;
		if (LastSubtileW) {
			Rem_HI = LastSubtileHeight;
			w += LastSubtileSize;
			if (w >= Wo_L){
				if (LastRemW) {Rem_WI = LastRemW, Rem_HI = 1;}
				w = Wo_F;
				subfilter_i++;
				LastSubtile = LastSubfilterW;
			}
		} else {
			Rem_WI = 0, Rem_HI = 0;
			w += 9;
		}

		// preload all common configuration for the layer in the first job
		// update input / output pointers
		SetNE16_InPointer     (pIn);
		SetNE16_OutPointer    (pOut);
		SetNE16_WeightsPointer(pFilt);
		SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WI, Rem_HI);
		SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
		SetNE16_GenConfig     (Gen_Cfg);
		if (SubTileCount < 2) {
			SetNE16_BiasPointer   (Bias);
			SetNE16_ScalePointer  (Scale);
			SetNE16_ScaleNPointer (ScaleN);
			SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sx*3, 0,		    // In_D0, In_D1, In_D2 - unused
					       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*3, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
					       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);			  	    // Weights_D0, Weights_D1, Weights_D2
			SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
			SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
			SetNE16_WOffset       (Arg->W_Offset);
			SubTileCount++;
		}
		// already commit and trigger NE16 computation, while programming the next one
		NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

        } while (!LastSubtile);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

void KerConv1D_StrideS_New_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In     = (unsigned char *__restrict__) Arg->In;
	unsigned char * __restrict__ Out    = (unsigned char *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias   = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale  = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int Tile_InFeat  = Arg->Tile_InFeat, Tile_InW = Arg->Tile_InW;
	int Tile_OutFeat = Arg->Tile_OutFeat, Wo = Arg->Tile_OutW;
	int Sx = Arg->Sx, Fx = Arg->Fx, Dx = Arg->Dx;
	unsigned int Gen_Cfg = Arg->Default_NE16_Job_Cfg;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_HO 	= Wo / 9;
	int Rem_HO 	= (Wo % 9) / 3;
	int NJobs 	= Nb_HO + (Rem_HO?1:0);

	int Rem_WO 	= (Wo % 9) % 3;

	int Nb_KI	= (Fx*Tile_InFeat)/16 + (Fx*Tile_InFeat%16?1:0);
	int Rem_KI	= (Fx*Tile_InFeat)%16?(Fx*Tile_InFeat)%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;	

	int InD0 = Tile_InFeat * Sx;
	int InD1 = Tile_InFeat * Sx * 3;

	int QuantBitsFlag = (Gen_Cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int OutD0 	= (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	int OutD1 	= OutBytes*Tile_OutFeat;
	int OutD2 	= OutBytes*Tile_OutFeat*3;

	int WD0 = (Mode16?1:2)*Arg->Qw;
	int WD1 = (Mode16?1:2)*Arg->Qw*Nb_KI;

        // if ((int) Arg->Pad) {
        // 	printf("PADDING NOT SUPPORTED\n");
        // }

	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_GenConfig     (Gen_Cfg);
	SetNE16_Strides       ( InD0,  InD1,     0,  // In_D0, In_D1, In_D2 - unused
			       OutD0, OutD1, OutD2,  // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
			         WD0,   WD1,     0); // Weights_D0, Weights_D1, Weights_D2
	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
        if (NJobs) {
        	for (int i=0; i<NJobs; i++) {
        		NE16_BARRIER_ACQUIRE(job_id);
        		int Rem = (i==(NJobs-1))?Rem_HO:0;
			SetNE16_InPointer     (In + 9*i*InD0);
			SetNE16_OutPointer    (Out + 9*i*OutD1);
			SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
			SetNE16_Reminders     (0, Rem, Rem_KI, Rem_KO, 0, Rem);

			NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

			if (i==0) {
				SetNE16_WeightsPointer(Filter);
				SetNE16_BiasPointer   (Bias);
				SetNE16_ScalePointer  (Scale);
				SetNE16_ScaleNPointer (ScaleN);
				SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
				SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
				SetNE16_WOffset       (Arg->W_Offset);
				SetNE16_GenConfig     (Gen_Cfg);
				SetNE16_Strides       ( InD0,  InD1,     0,  // In_D0, In_D1, In_D2 - unused
						       OutD0, OutD1, OutD2,  // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
						         WD0,   WD1,     0); // Weights_D0, Weights_D1, Weights_D2
			}
			// NE16_BARRIER();
		}
	}
	if (Rem_WO) {
        	NE16_BARRIER_ACQUIRE(job_id);
		SetNE16_InPointer     (In  + InD1  * 3*Nb_HO + InD0  *3* Rem_HO);
		SetNE16_OutPointer    (Out + OutD2 * 3*Nb_HO + OutD1 *3* Rem_HO);
		SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
		SetNE16_Reminders     (Rem_WO, 1, Rem_KI, Rem_KO, Rem_WO, 1);
		NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
	}
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}


inline void __attribute__((always_inline)) KerConv1D_StrideS_New_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int * __restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
)
{
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_WOffset       (WOffset);
	SetNE16_GenConfig     (NE16JobCfg);
	SetNE16_Strides       ( InD0,  InD1,     0,  // In_D0, In_D1, In_D2 - unused
			       OutD0, OutD1, OutD2,  // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
			         WD0,   WD1,     0); // Weights_D0, Weights_D1, Weights_D2
	volatile int job_id;
	int NJobs 	= Nb_HO + (Rem_HO?1:0);
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
        if (NJobs) {
        	for (int i=0; i<NJobs; i++) {
        		NE16_BARRIER_ACQUIRE(job_id);
        		int Rem = (i==(NJobs-1))?Rem_HO:0;
			SetNE16_InPointer     (In + 9*i*InD0);
			SetNE16_OutPointer    (Out + 9*i*OutD1);
			SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
			SetNE16_Reminders     (0, Rem, Rem_KI, Rem_KO, 0, Rem);

			NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

			if (i==0) {
				SetNE16_WeightsPointer(Filter);
				SetNE16_BiasPointer   (Bias);
				SetNE16_ScalePointer  (Scale);
				SetNE16_ScaleNPointer (ScaleN);
				SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
				SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
				SetNE16_WOffset       (WOffset);
				SetNE16_GenConfig     (NE16JobCfg);
				SetNE16_Strides       ( InD0,  InD1,     0,  // In_D0, In_D1, In_D2 - unused
						       OutD0, OutD1, OutD2,  // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
						         WD0,   WD1,     0); // Weights_D0, Weights_D1, Weights_D2
			}
			// NE16_BARRIER();
		}
	}
	if (Rem_WO) {
        	NE16_BARRIER_ACQUIRE(job_id);
		SetNE16_InPointer     (In  + InD1  * 3*Nb_HO + InD0  *3* Rem_HO);
		SetNE16_OutPointer    (Out + OutD2 * 3*Nb_HO + OutD1 *3* Rem_HO);
		SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
		SetNE16_Reminders     (Rem_WO, 1, Rem_KI, Rem_KO, Rem_WO, 1);
		NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
	}
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

void KerConvNxMDxDy_StrideSxSy_NE16(KerConv_NE16_T *Arg) 
{
	unsigned char * __restrict__ In     = (unsigned char *__restrict__) Arg->In;
	unsigned char * __restrict__ Out    = (unsigned char *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias   = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale  = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;

	int Tile_InFeat  = Arg->Tile_InFeat, Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;

	unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	unsigned int Gen_Cfg = Default_cfg;
	int ApplyRect = (Default_cfg & (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT)) == 0;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}
	int OutBytes	= 4;
	int Out_Stride0 = 32;
	int SubTileCount = 0;

	int Sx = Arg->Sx, Fx = Arg->Fx, Dx = Arg->Dx;
	int Sy = Arg->Sy, Fy = Arg->Fy, Dy = Arg->Dy;
	int Ho = (Tile_InH-Dy*(Fy-1)-1+Arg->Pad[2]+Arg->Pad[3])/Sy + 1;
	int Ho_F = Min(Ho, FirstDefinedOutput(Fy, Arg->Pad[2], Sy)), Ho_L = Max(Ho_F, LastDefinedOutput(Tile_InH, Fy, Arg->Pad[2], Sy, Dy));
	int Wo = (Tile_InW-Dx*(Fx-1)-1+Arg->Pad[0]+Arg->Pad[1])/Sx + 1;
	int Wo_F = Min(Wo, FirstDefinedOutput(Fx, Arg->Pad[0], Sx)), Wo_L = Max(Wo_F, LastDefinedOutput(Tile_InW, Fx, Arg->Pad[0], Sx, Dx));
	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Nb_LoadedKI = Arg->TotalInFeatures/(Mode16?8:16) + (Arg->TotalInFeatures%(Mode16?8:16)?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Rem_WO	= (Wo_L - Wo_F) % 3;
	int Nb_WO	= (Wo_L - Wo_F) / 3 + (Rem_WO?1:0);
	int Rem_HO	= (Ho_L - Ho_F) % 3;
	int Nb_HO	= (Ho_L - Ho_F) / 3 + (Rem_HO?1:0);

	volatile int job_id;
	NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	if ((int) Arg->Pad) NE16_ComputeBorders(Arg, Wo_F, Wo_L, Wo, Ho_F, Ho_L, Ho);
	/* You can have cases where Ho_L-Ho_F=0, in such cases you have to do nothing */
	if (Nb_WO && Nb_HO)
	for (int subfilter_j=0; subfilter_j<Fy; subfilter_j++) {
		int LastSubfilterH = subfilter_j >= (Fy-1);
		for (int subfilter_i=0; subfilter_i<Fx; subfilter_i++) {
			int LastSubfilterW = subfilter_i >= (Fx-1);
			if (Arg->LastD0 && LastSubfilterW && LastSubfilterH){
				// Do not apply reduction if not last
				if (!Mode16) Gen_Cfg |= SET_QUANTOUT;
				if (ApplyRect) Gen_Cfg &= ~(NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
			} else {
				Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
			}
			// Apply streamin after finished the first subfilter
			if ((subfilter_i > 0) || (subfilter_j > 0)) Gen_Cfg = Gen_Cfg | SET_STREAMIN;

			// acquire second job
			NE16_BARRIER_ACQUIRE(job_id);
			// preload all common configuration for the layer in the first job
			// update input / output pointers
			SetNE16_InPointer     (In + Tile_InFeat*(Wo_F*Sx - Arg->Pad[0] + subfilter_i*Dx + Tile_InW*(Ho_F*Sy - Arg->Pad[2] + subfilter_j*Dy)));
			SetNE16_OutPointer    (Out + OutBytes*Tile_OutFeat*(Wo_F + Tile_OutW*Ho_F));
			SetNE16_WeightsPointer(Filter + Tile_OutFeat*(Mode16?1:2)*Arg->Qw*Nb_LoadedKI*(subfilter_i + Fx*subfilter_j));
			SetNE16_Reminders     (Rem_WO, Rem_HO, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
			SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
			SetNE16_GenConfig     (Gen_Cfg);
			if (SubTileCount < 2) {
				SetNE16_BiasPointer   (Bias);
				SetNE16_ScalePointer  (Scale);
				SetNE16_ScaleNPointer (ScaleN);
				SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Tile_InW*Sy, 0,	    // In_D0, In_D1, In_D2 - unused
						       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*Tile_OutW, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
						       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);			  	    // Weights_D0, Weights_D1, Weights_D2
				SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
				SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
				SetNE16_WOffset       (Arg->W_Offset);
				SubTileCount++;
			}
			// already commit and trigger NE16 computation, while programming the next one
			NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
		}
	}
	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

inline void __attribute__((always_inline)) KerConv1x1Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int * __restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
)
{
        unsigned int Gen_Cfg = NE16JobCfg;
	if (!LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
 	// volatile int job_id;
        // NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        // // acquire job
        // NE16_BARRIER_ACQUIRE(job_id);

	// load configuration for the layer
	SetNE16_InPointer     (In);
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (InD0,  InD1,  0, 				 // In_D0, In_D1, In_D2 - unused
			       OutD0, OutD1, OutD2, // Out_D0, Out_D1, Out_D2
                               WD0,   Nb_KI*WD0,   0);				 // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_WOffset       (WOffset);
	SetNE16_ConfigPad     (Pad, PadVal);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_GenConfig     (Gen_Cfg);

	// commit and trigger NE16 computation
	// NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// // wait for end of computation
	// NE16_BARRIER();

	// // set priority to core side
	// NE16_SETPRIORITY_CORE();
}

#if 1
void KerConv1x1Stride1_NE16(KerConv_NE16_T *Arg)
{
	//if (Arg->Tile_OutH == 1) {KerConv1x1_SmallHW_Stride1_NE16(Arg); return;}
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	void * __restrict__ Out = (void *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned short int * __restrict__ Filter = (unsigned short int *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned int Gen_Cfg;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat, Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Rem_WO	= Tile_OutW % 3;
	int Nb_WO	= Tile_OutW / 3 + (Rem_WO?1:0);
	int Rem_HO	= Tile_OutH % 3;
	int Nb_HO	= Tile_OutH / 3 + (Rem_HO?1:0);
	int Rem_WI	= Tile_InW % 3;
	int Rem_HI	= Tile_InH % 3;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

 	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        // acquire job
        NE16_BARRIER_ACQUIRE(job_id);

	// load configuration for the layer
	SetNE16_InPointer     (In);
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 				 // In_D0, In_D1, In_D2 - unused
			       Out_Stride0, OutBytes * Tile_OutFeat, OutBytes * Tile_OutFeat * Tile_OutW, // Out_D0, Out_D1, Out_D2
                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_ConfigPad     (Arg->Pad, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_GenConfig     (Gen_Cfg);

	// commit and trigger NE16 computation
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}
#else
void KerConv1x1Stride1_NE16(KerConv_NE16_T *Arg)
{
	//if (Arg->Tile_OutH == 1) {KerConv1x1_SmallHW_Stride1_NE16(Arg); return;}
	unsigned char *  In = (unsigned char *) Arg->In;
	void * Out = (void *) Arg->Out;
	int *  Bias = (int *) Arg->Bias;
	unsigned short int *  Filter = (unsigned short int *) Arg->Filter;
	unsigned char *  Scale = (unsigned char *) Arg->Scale;
	unsigned char *  ScaleN = (unsigned char *) Arg->ScaleN;
        unsigned int Gen_Cfg;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat, Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Rem_WO	= Tile_OutW % 3;
	int Nb_WO	= Tile_OutW / 3 + (Rem_WO?1:0);
	int Rem_HO	= Tile_OutH % 3;
	int Nb_HO	= Tile_OutH / 3 + (Rem_HO?1:0);
	int Rem_WI	= Tile_InW % 3;
	int Rem_HI	= Tile_InH % 3;

	int LastH = (Tile_OutH % 3)?(Tile_OutH % 3):3;
	int LastW = (Tile_OutW % 3)?(Tile_OutW % 3):3;
	int N_H = Tile_OutH / 3 + ((Tile_OutH%3)?1:0);
	int N_W = Tile_OutW / 3 + ((Tile_OutW%3)?1:0);
        // if (CoreId == 0) printf("%d %d %d %d\n\n", N_H, N_W, LastH, LastW);

	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

        volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA


        int job_counter = 0;
        for (int iy=0; iy < N_H; iy ++) {
                int RemH = (iy == (N_H-1))?LastH:0;
                for (int ix=0; ix < N_W; ix++) {
                        int RemW = (ix == (N_W-1))?LastW:0;
                        // printf("Core8: %d %d [%d %d]: %x\n", iy, ix, JobRem_HO, JobRem_WO, BuffOut);
                        // load configuration for the layer
                        SetNE16_InPointer     (In + (3* iy * Tile_InW + 3 * ix) * Tile_InFeat);
                        SetNE16_OutPointer    (Out + ((3 * iy) * Tile_OutW + (3 * ix)) * Tile_OutFeat * OutBytes);
                        SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                        if (job_counter++ < 2) {
                                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                SetNE16_WeightsPointer(Filter);
                                SetNE16_BiasPointer   (Bias);
                                SetNE16_ScalePointer  (Scale);
                                SetNE16_ScaleNPointer (ScaleN);
                                SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                        Out_Stride0, OutBytes * Tile_OutFeat, OutBytes * Tile_OutFeat * Tile_OutW, // Out_D0, Out_D1, Out_D2
                                                        (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                SetNE16_WOffset       (Arg->W_Offset);
                                SetNE16_ConfigPad     (Arg->Pad, Arg->Pad_Val);
                                SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                SetNE16_GenConfig     (Gen_Cfg);
                        }

                        if (job_counter > 1) {
                                NE16_BARRIER();
                                // printf("%d %d\n", RemH, RemW);
                                // gap_waitbarrier_cc();
                        }
                        // commit and trigger NE16 computation
                        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                }
        }
        // wait for end of computation
        NE16_BARRIER();
        // set priority to core side
        NE16_SETPRIORITY_CORE();
}
#endif

static inline void __attribute__((always_inline)) KerConv1x1Stride1Act_NE16(
        KerConv_NE16_T *Arg,
        CNN_ActivationOper_T Activation,
        int OutDatasize,
        int OutUnsigned
)
{
	//if (Arg->Tile_OutH == 1) {KerConv1x1_SmallHW_Stride1_NE16(Arg); return;}
	unsigned char *  In = (unsigned char *) Arg->In;
	void * Out = (void *) Arg->Out;
	int *  Bias = (int *) Arg->Bias;
	unsigned short int *  Filter = (unsigned short int *) Arg->Filter;
	unsigned char *  Scale = (unsigned char *) Arg->Scale;
	unsigned char *  ScaleN = (unsigned char *) Arg->ScaleN;
        unsigned int Gen_Cfg;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	unsigned int CoreId = gap_coreid();

	int Tile_InFeat  = Arg->Tile_InFeat, Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int *  BuffOut1 = (int *) Arg->BuffOut;
	int *  BuffOut2 = BuffOut1 + 3*3*Tile_OutFeat;
        int *  BuffOut = BuffOut1;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Rem_WO	= Tile_OutW % 3;
	int Nb_WO	= Tile_OutW / 3 + (Rem_WO?1:0);
	int Rem_HO	= Tile_OutH % 3;
	int Nb_HO	= Tile_OutH / 3 + (Rem_HO?1:0);
	int Rem_WI	= Tile_InW % 3;
	int Rem_HI	= Tile_InH % 3;

	int LastH = (Tile_OutH % 3)?(Tile_OutH % 3):3;
	int LastW = (Tile_OutW % 3)?(Tile_OutW % 3):3;
	int N_H = Tile_OutH / 3 + ((Tile_OutH%3)?1:0);
	int N_W = Tile_OutW / 3 + ((Tile_OutW%3)?1:0);
        // if (CoreId == 0) printf("%d %d %d %d\n\n", N_H, N_W, LastH, LastW);

	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

        if (CoreId == 8) {
                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                int job_counter = 0;
                for (int iy=0; iy < N_H; iy ++) {
                        int RemH = (iy == (N_H-1))?LastH:0;
                        for (int ix=0; ix < N_W; ix++) {
                                int RemW = (ix == (N_W-1))?LastW:0;
                                // printf("Core8: %d %d [%d %d]: %x\n", iy, ix, JobRem_HO, JobRem_WO, BuffOut);
                                // load configuration for the layer
                                SetNE16_InPointer     (In + (3* iy * Tile_InW + 3 * ix) * Tile_InFeat);
                                SetNE16_OutPointer    (BuffOut);
                                SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                                if (job_counter < 2) {
                                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                        SetNE16_WeightsPointer(Filter);
                                        SetNE16_BiasPointer   (Bias);
                                        SetNE16_ScalePointer  (Scale);
                                        SetNE16_ScaleNPointer (ScaleN);
                                        SetNE16_Strides       (Tile_InFeat, Tile_InFeat * Tile_InW, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                               Out_Stride0, OutBytes * Tile_OutFeat, OutBytes * Tile_OutFeat * 3, // Out_D0, Out_D1, Out_D2
                                                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                        SetNE16_WOffset       (Arg->W_Offset);
                                        SetNE16_ConfigPad     (Arg->Pad, Arg->Pad_Val);
                                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                        SetNE16_GenConfig     (Gen_Cfg);
                                }
				BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;

                                if (job_counter > 0) {
				        NE16_BARRIER();
                                        // printf("%d %d\n", RemH, RemW);
                                        gap_waitbarrier_cc();
                                }
                                job_counter++;
                                // commit and trigger NE16 computation
                                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                        }
                }
                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc();
                // set priority to core side
                NE16_SETPRIORITY_CORE();
        } else {
                unsigned char * __restrict__ Infos = (unsigned char *__restrict__) Arg->Infos;
                unsigned int ActScale = ((unsigned char *)Infos)[AT_INF_ACTSCALE], ActScaleN = ((unsigned char *)Infos)[AT_INF_ACTSCALEN];
                int A0 = *((unsigned char *) &Infos[AT_INF_A0]); int B0 = *((unsigned char *) &Infos[AT_INF_B0]); int C0 = *((unsigned char *) &Infos[AT_INF_C0]);
	        unsigned int ChunkCell = ChunkSize(Tile_OutFeat), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, Tile_OutFeat);
                if (ActScale && (ActScale!=1 || ActScaleN)) {
                        for (int iy=0; iy < N_H; iy ++) {
                                int nBuffH = (iy == (N_H-1))?LastH:3;
                                for (int ix=0; ix < N_W; ix++) {
                                        int nBuffW = (ix == (N_W-1))?LastW:3;
                                        gap_waitbarrier_cc();

                                        unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + ((3 * iy) * Tile_OutW + (3 * ix)) * Tile_OutFeat * (OutDatasize >> 3);
                                        for (int hi=0; hi<nBuffH; hi++) {
                                                for (int wi=0; wi<nBuffW; wi++) {
                                                        for (int i=First; i<Last; i++) {
                                                                int Acc0 = BuffOut[(hi*3 + wi)*Tile_OutFeat + i];
                                                                ACT_SWITCH(Acc0, Activation, ActScale, ActScaleN, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                                                pOut[(hi*Tile_OutW + wi)*Tile_OutFeat + i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                                        }
                                                }
                                        }
                                        BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;
                                }
                        }
                } else {
                        for (int iy=0; iy < N_H; iy ++) {
                                int nBuffH = (iy == (N_H-1))?LastH:3;
                                for (int ix=0; ix < N_W; ix++) {
                                        int nBuffW = (ix == (N_W-1))?LastW:3;
                                        gap_waitbarrier_cc();

                                        unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + ((3 * iy) * Tile_OutW + (3 * ix)) * Tile_OutFeat * (OutDatasize >> 3);
                                        for (int hi=0; hi<nBuffH; hi++) {
                                                for (int wi=0; wi<nBuffW; wi++) {
                                                        for (int i=First; i<Last; i++) {
                                                                int Acc0 = BuffOut[(hi*3 + wi)*Tile_OutFeat + i];
                                                                ACT_SWITCH_NOASCALE(Acc0, Activation, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                                                pOut[(hi*Tile_OutW + wi)*Tile_OutFeat + i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                                        }
                                                }
                                        }
                                        BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;
                                }
                        }
                }
        }
        // gap_waitbarrier_cc();
}


void KerConv1x1Stride1ReLU_NE16(KerConv_NE16_T *Arg) {
        KerConv1x1Stride1Act_NE16(Arg, ACT_RELU, 8, 1);
}

void KerConv1x1Stride1Sigmoid_NE16(KerConv_NE16_T *Arg) {
        KerConv1x1Stride1Act_NE16(Arg, ACT_SIGMOID_FAST, 8, 1);
}

void KerConv1x1Stride1Leaky_NE16(KerConv_NE16_T *Arg) {
        KerConv1x1Stride1Act_NE16(Arg, ACT_LEAKYRELU, 8, 1);
}

void KerConv1x1Stride1ReLU_OutSigned_NE16(KerConv_NE16_T *Arg) {
        KerConv1x1Stride1Act_NE16(Arg, ACT_RELU, 8, 0);
}

void KerConv1x1Stride1Sigmoid_OutSigned_NE16(KerConv_NE16_T *Arg) {
        KerConv1x1Stride1Act_NE16(Arg, ACT_SIGMOID_FAST, 8, 0);
}

void KerConv1x1Stride1Leaky_OutSigned_NE16(KerConv_NE16_T *Arg) {
        KerConv1x1Stride1Act_NE16(Arg, ACT_LEAKYRELU, 8, 0);
}

inline void __attribute__((always_inline)) KerConv1x1StrideS_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int * __restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
)
{
        unsigned int Gen_Cfg = NE16JobCfg;
	if (!LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
 	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        // acquire job
        NE16_BARRIER_ACQUIRE(job_id);

	// load configuration for the layer
	SetNE16_InPointer     (In);
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (InD0,  InD1,  0, 				 // In_D0, In_D1, In_D2 - unused
			       OutD0, OutD1, OutD2, // Out_D0, Out_D1, Out_D2
                               WD0,   Nb_KI*WD0,   0);				 // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Reminders     (Rem_WO, Rem_HO, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_WOffset       (WOffset);
	SetNE16_ConfigPad     (Pad, PadVal);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_GenConfig     (Gen_Cfg);

	// // commit and trigger NE16 computation
	// NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// // wait for end of computation
	// NE16_BARRIER();

	// // set priority to core side
	// NE16_SETPRIORITY_CORE();
}

void KerConv1x1StrideS_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	void * __restrict__ Out = (void *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned short int * __restrict__ Filter = (unsigned short int *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
	int Sx = Arg->Sx;
	int Sy = Arg->Sy;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat,  Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Rem_WO	= Tile_OutW % 3;
	int Nb_WO	= Tile_OutW / 3 + (Rem_WO?1:0);
	int Rem_HO	= Tile_OutH % 3;
	int Nb_HO	= Tile_OutH / 3 + (Rem_HO?1:0);
        unsigned int Gen_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);


	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

 	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	// acquire job
	NE16_BARRIER_ACQUIRE(job_id);

	// load configuration for the layer
	SetNE16_InPointer     (In);
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Tile_InW*Sy, 0,			 // In_D0, In_D1, In_D2 - unused
			       Out_Stride0, OutBytes * Tile_OutFeat, OutBytes * Tile_OutFeat * Tile_OutW, // Out_D0, Out_D1, Out_D2
                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		                 // Weights_D0, Weights_D1, Weights_D2
	SetNE16_Reminders     (Rem_WO, Rem_HO, Rem_KI, Rem_KO, Rem_WO, Rem_HO);
	SetNE16_Dim           (Nb_KI, Nb_KO, Nb_WO, Nb_HO);
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_ConfigPad     (Arg->Pad, Arg->Pad_Val);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_GenConfig     (Gen_Cfg);

	// commit and trigger NE16 computation
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

#if 0
void KerConv1x1_SmallHW_Stride1_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In     = (unsigned char *__restrict__) Arg->In;
	unsigned char * __restrict__ Out    = (unsigned char *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias   = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale  = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned char * __restrict__ InPointer;
	unsigned char * __restrict__ OutPointer;
	unsigned char * __restrict__ FilterPointer;
	unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat; //Tile_InW  = Arg->Tile_InW  / 3, Tile_InH  = 3;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;

	int SubtileRem = (Tile_OutW*Tile_OutH) % 9;
	int NSubtiles = (Tile_OutW*Tile_OutH/9) + ((Tile_OutW*Tile_OutH)%9?1:0);
	int LastRemH = SubtileRem / 3 + (SubtileRem%3?1:0);
	int LastRemW = SubtileRem % 3;

	int Rem_WI = 0;
	int Rem_HI = 0;
        int W_Stride1   = 2*Arg->Fx*1*Arg->Qw*Nb_KI;

        unsigned int Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
	int QuantBitsFlag = (Gen_Cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
        int subtile_i = 0;
        int subtile_j = 0;
        int LastSubtile = 0;
        int SubTileCount = 0;
        do {
        	int LastSubtileW = subtile_i == (NSubtiles-1);
        	int LastSubtileH = subtile_j == (LastRemH-1);

		InPointer     = In     + 9*Tile_InFeat*subtile_i + 3*Tile_InFeat*subtile_j;
		OutPointer    = Out    + OutBytes*Tile_OutFeat*9*subtile_i + 3*OutBytes*Tile_OutFeat*subtile_j;
		FilterPointer = Filter;
		if (LastSubtileW) {
			Rem_HI = LastRemH;
			subtile_j++;
			if (LastSubtileH){
				Rem_WI = LastRemW;
				Rem_HI = 1;
				subtile_i = 0;
				subtile_j = 0;
				LastSubtile = 1;
			}
		} else {
			subtile_i++;
		}

		// preload all common configuration for the layer in the first job
		// update input / output pointers
		SetNE16_InPointer     (InPointer);
		SetNE16_OutPointer    (OutPointer);
		SetNE16_WeightsPointer(FilterPointer);
		SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WI, Rem_HI);
		SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
		SetNE16_GenConfig     (Gen_Cfg);
		if (SubTileCount < 2) {
			SetNE16_BiasPointer   (Bias);
			SetNE16_ScalePointer  (Scale);
			SetNE16_ScaleNPointer (ScaleN);
			SetNE16_Strides       (Tile_InFeat, Tile_InFeat*3, 0,			   // In_D0, In_D1, In_D2 - unused
					       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*3, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
					       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
			SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
			SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
			SetNE16_WOffset       (Arg->W_Offset);
			SubTileCount++;
		}
		// acquire first job
		NE16_BARRIER_ACQUIRE(job_id);
		// already commit and trigger NE16 computation, while programming the next one
		NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

        } while (!LastSubtile);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}
#else
void KerConv1x1_SmallHW_Stride1_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In     = (unsigned char *__restrict__) Arg->In;
	unsigned char * __restrict__ Out    = (unsigned char *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias   = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale  = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
	unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;

        int W_Stride1   = 2*Arg->Fx*1*Arg->Qw*Nb_KI;

        unsigned int Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
	int QuantBitsFlag = (Gen_Cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

        /* Think of the input/output as 1xHW and rethink of it as 3x(HW/3) + extra row if HW%3
                                                HW
                ------------------------------------------------------------
                |                                                          |
                ------------------------------------------------------------

                        HW/3
                --------------------
                |                  |
                --------------------
                |                  |
                --------------------
                |                  |
                --------------------
                |      |
                --------
                  HW%3
                
        */ 
	int RowLength = (Tile_OutW*Tile_OutH) / 3;
        int RowReminder = (Tile_OutW*Tile_OutH) % 3;
        int NSubtiles = RowLength / 3 + (RowLength%3?1:0);

	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

        NE16_BARRIER_ACQUIRE(job_id);

        SetNE16_InPointer     (In);
        SetNE16_OutPointer    (Out);
        SetNE16_WeightsPointer(Filter);
        SetNE16_Reminders     (RowLength%3, 0, Rem_KI, Rem_KO, RowLength%3, 0);
        SetNE16_Dim           (Nb_KI, Nb_KO, NSubtiles, 1);
        SetNE16_GenConfig     (Gen_Cfg);
        SetNE16_BiasPointer   (Bias);
        SetNE16_ScalePointer  (Scale);
        SetNE16_ScaleNPointer (ScaleN);
        SetNE16_Strides       (Tile_InFeat, Tile_InFeat*RowLength, 0,			   // In_D0, In_D1, In_D2 - unused
                               Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*RowLength, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
        SetNE16_WOffset       (Arg->W_Offset);

        // already commit and trigger NE16 computation, while programming the next one
        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

        if (RowReminder) {
                NE16_BARRIER_ACQUIRE(job_id);
                SetNE16_InPointer     (In + Tile_InFeat*RowLength*3);
                SetNE16_OutPointer    (Out + OutBytes*Tile_OutFeat*RowLength*3);
                SetNE16_WeightsPointer(Filter);
                SetNE16_Reminders     (RowReminder, 1, Rem_KI, Rem_KO, RowReminder, 1);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_GenConfig     (Gen_Cfg);
                SetNE16_BiasPointer   (Bias);
                SetNE16_ScalePointer  (Scale);
                SetNE16_ScaleNPointer (ScaleN);
                SetNE16_Strides       (Tile_InFeat, Tile_InFeat*RowLength, 0,			   // In_D0, In_D1, In_D2 - unused
                                       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*RowLength, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
                                       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
                SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                SetNE16_WOffset       (Arg->W_Offset);
                // already commit and trigger NE16 computation, while programming the next one
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
        }

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}
#endif


inline void __attribute__((always_inline)) KerConv1x1_SmallHW_Stride1_NE16Seq(
                unsigned char *__restrict__ In,
                unsigned char *__restrict__ Out,
                int * __restrict__ Bias,
                unsigned char *__restrict__ Filter,
                unsigned char *__restrict__ Scale,
                unsigned char *__restrict__ ScaleN,
                unsigned int Nb_KI,
                unsigned int Rem_KI,
                unsigned int Nb_KO,
                unsigned int Rem_KO,
                unsigned int Nb_HO,
                unsigned int Rem_HO,
                unsigned int Nb_WO,
                unsigned int Rem_WO,
                unsigned int Rem_HI,
                unsigned int Rem_WI,
                unsigned int InD0,
                unsigned int InD1,
                unsigned int InD2,
                unsigned int WD0,
                unsigned int WD1,
                unsigned int WD2,
                unsigned int OutD0,
                unsigned int OutD1,
                unsigned int OutD2,
                v4s          Pad,
                unsigned int PadVal,
                unsigned int WOffset,
                unsigned char LastD0,
                unsigned char FirstD0,
                unsigned int NE16JobCfg
)
{
        unsigned int Gen_Cfg = NE16JobCfg;
	if (!LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}

        /* Think of the input/output as 1xHW and rethink of it as 3x(HW/3) + extra row if HW%3
                                                HW
                ------------------------------------------------------------
                |                                                          |
                ------------------------------------------------------------

                        HW/3
                --------------------
                |                  |
                --------------------
                |                  |
                --------------------
                |                  |
                --------------------
                |      |
                --------
                  HW%3
                
        */ 
	int RowLength = Nb_HO; //(Tile_OutW*Tile_OutH) / 3;
        int RowReminder = Rem_HO; //(Tile_OutW*Tile_OutH) % 3;
        int NbSubtiles = RowLength / 3 + (RowLength%3?1:0);

        // printf("%d %d %d\n", RowLength, RowReminder, NbSubtiles);
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	volatile int job_id;
        NE16_BARRIER_ACQUIRE(job_id);

        SetNE16_InPointer     (In);
        SetNE16_OutPointer    (Out);
        SetNE16_WeightsPointer(Filter);
        SetNE16_Reminders     (RowLength%3, 0, Rem_KI, Rem_KO, RowLength%3, 0);
        SetNE16_Dim           (Nb_KI, Nb_KO, NbSubtiles, 1);
        SetNE16_GenConfig     (Gen_Cfg);
        SetNE16_BiasPointer   (Bias);
        SetNE16_ScalePointer  (Scale);
        SetNE16_ScaleNPointer (ScaleN);
        SetNE16_Strides       (InD0, InD0*RowLength, 0,			   // In_D0, In_D1, In_D2 - unused
                               OutD0, OutD1, OutD1*RowLength, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
                               WD0, WD0*Nb_KI, 0);		   // Weights_D0, Weights_D1, Weights_D2
        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
        SetNE16_WOffset       (WOffset);

        // already commit and trigger NE16 computation, while programming the next one
        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

        if (RowReminder) {
                NE16_BARRIER_ACQUIRE(job_id);
                SetNE16_InPointer     (In + InD0*RowLength*3);
                SetNE16_OutPointer    (Out + OutD1*RowLength*3);
                SetNE16_WeightsPointer(Filter);
                SetNE16_Reminders     (RowReminder, 1, Rem_KI, Rem_KO, RowReminder, 1);
                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                SetNE16_GenConfig     (Gen_Cfg);
                SetNE16_BiasPointer   (Bias);
                SetNE16_ScalePointer  (Scale);
                SetNE16_ScaleNPointer (ScaleN);
                SetNE16_Strides       (InD0, InD0*RowLength, 0,			   // In_D0, In_D1, In_D2 - unused
                                        OutD0, OutD1, OutD1*RowLength, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
                                        WD0, WD0*Nb_KI, 0);		   // Weights_D0, Weights_D1, Weights_D2
                SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                SetNE16_WOffset       (WOffset);
                // already commit and trigger NE16 computation, while programming the next one
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
        }

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}


static inline void __attribute__((always_inline)) KerConv1x1_SmallHW_Stride1Act_NE16(
        KerConv_NE16_T * __restrict__ Arg,
        CNN_ActivationOper_T Activation,
        int OutDatasize,
        int OutUnsigned)
{
	unsigned char * __restrict__ In     = (unsigned char *__restrict__) Arg->In;
	unsigned char * __restrict__ Out    = (unsigned char *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias   = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale  = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
	unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	unsigned int CoreId = gap_coreid();

	int Tile_InFeat  = Arg->Tile_InFeat, Tile_InW  = Arg->Tile_InW,  Tile_InH  = Arg->Tile_InH;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int * __restrict__ BuffOut1 = (int * __restrict__) Arg->BuffOut;
	int * __restrict__ BuffOut2 = BuffOut1 + 3*3*Tile_OutFeat;
        int * __restrict__ BuffOut = BuffOut1;

	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}

	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;

        int W_Stride1   = 2*Arg->Fx*1*Arg->Qw*Nb_KI;

        unsigned int Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
	int QuantBitsFlag = (Gen_Cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

        int RowLength = (Tile_OutW*Tile_OutH) / 3;
        int RowReminder = (Tile_OutW*Tile_OutH) % 3;
        int NSubtiles = RowLength / 3 + (RowLength%3?1:0);
        if (CoreId == 8) {
                // printf("HW: %d %d %d\n", RowLength, RowReminder, NSubtiles);
                /* Think of the input/output as 1xHW and rethink of it as 3x(HW/3) + extra row if HW%3
                                                        HW
                        ------------------------------------------------------------
                        |                                                          |
                        ------------------------------------------------------------

                                HW/3
                        --------------------
                        |                  |
                        --------------------
                        |                  |
                        --------------------
                        |                  |
                        --------------------
                        |      |
                        --------
                        HW%3
                        
                */ 

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

                for (int job_counter=0; job_counter<NSubtiles; job_counter ++) {
                        int RemW = (job_counter == (NSubtiles-1))?(RowLength%3):0;
                        SetNE16_InPointer     (In + 9*Tile_InFeat*job_counter);
                        SetNE16_OutPointer    (BuffOut);
                        SetNE16_Reminders     (0, RemW, Rem_KI, Rem_KO, 0, RemW);
                        if (job_counter < 2) {
                                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                SetNE16_WeightsPointer(Filter);
                                SetNE16_GenConfig     (Gen_Cfg);
                                SetNE16_BiasPointer   (Bias);
                                SetNE16_ScalePointer  (Scale);
                                SetNE16_ScaleNPointer (ScaleN);
                                SetNE16_Strides       (Tile_InFeat, Tile_InFeat*3, 0,			   // In_D0, In_D1, In_D2 - unused
                                                       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*3, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
                                                       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
                                SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                SetNE16_WOffset       (Arg->W_Offset);
                        }
                        BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;

                        if (job_counter > 0) {
                                NE16_BARRIER();
                                // printf("%d %d\n", RemH, RemW);
                                gap_waitbarrier_cc();
                        }
                        // already commit and trigger NE16 computation, while programming the next one
                        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                }
                if (RowReminder) {
                        SetNE16_InPointer     (In + Tile_InFeat*RowLength*3);
                        // SetNE16_OutPointer    (Out + OutBytes*Tile_OutFeat*RowLength*3);
                        SetNE16_OutPointer    (BuffOut);
                        SetNE16_WeightsPointer(Filter);
                        SetNE16_Reminders     (RowReminder, 1, Rem_KI, Rem_KO, RowReminder, 1);
                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                        SetNE16_GenConfig     (Gen_Cfg);
                        SetNE16_BiasPointer   (Bias);
                        SetNE16_ScalePointer  (Scale);
                        SetNE16_ScaleNPointer (ScaleN);
                        SetNE16_Strides       (Tile_InFeat, Tile_InFeat*3, 0,			   // In_D0, In_D1, In_D2 - unused
                                               Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*3, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
                                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
                        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                        SetNE16_WOffset       (Arg->W_Offset);
                        if (NSubtiles) {
                                NE16_BARRIER();
                                gap_waitbarrier_cc();
                        }
                        // already commit and trigger NE16 computation, while programming the next one
                        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                }
                NE16_BARRIER();
                gap_waitbarrier_cc();

                // set priority to core side
                NE16_SETPRIORITY_CORE();

        } else {
                unsigned char * __restrict__ Infos = (unsigned char *__restrict__) Arg->Infos;
                unsigned int ActScale = ((unsigned char *)Infos)[AT_INF_ACTSCALE], ActScaleN = ((unsigned char *)Infos)[AT_INF_ACTSCALEN];
                int A0 = *((unsigned char *) &Infos[AT_INF_A0]); int B0 = *((unsigned char *) &Infos[AT_INF_B0]); int C0 = *((unsigned char *) &Infos[AT_INF_C0]);
                if (ActScale && (ActScale!=1 || ActScaleN)) {
                        for (int job_counter=0; job_counter<NSubtiles; job_counter ++) {
                                int SubTileSize = 3 * (( (job_counter == (NSubtiles-1)) && (RowLength%3) )?(RowLength%3):3);
                                unsigned int ChunkCell = ChunkSize(SubTileSize*Tile_OutFeat), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, SubTileSize*Tile_OutFeat);

                                unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + (3 * 3 * job_counter) * Tile_OutFeat;
                                gap_waitbarrier_cc();
                                for (int i=First; i<Last; i++) {
                                        int Acc0 = BuffOut[i];
                                        ACT_SWITCH(Acc0, Activation, ActScale, ActScaleN, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                        pOut[i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                }
                                BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;
                        }
                } else {
                        for (int job_counter=0; job_counter<NSubtiles; job_counter ++) {
                                int SubTileSize = 3 * (( (job_counter == (NSubtiles-1)) && (RowLength%3) )?(RowLength%3):3);
                                unsigned int ChunkCell = ChunkSize(SubTileSize*Tile_OutFeat), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, SubTileSize*Tile_OutFeat);

                                unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + (3 * 3 * job_counter) * Tile_OutFeat;
                                gap_waitbarrier_cc();
                                for (int i=First; i<Last; i++) {
                                        int Acc0 = BuffOut[i];
                                        ACT_SWITCH_NOASCALE(Acc0, Activation, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                        pOut[i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                }
                                BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;
                        }
                }
                if (RowReminder) {
                        // printf("reminder\n");
	                unsigned int ChunkCell = ChunkSize(RowReminder*Tile_OutFeat), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, RowReminder*Tile_OutFeat);

                        unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + (RowLength*3) * Tile_OutFeat;
                        gap_waitbarrier_cc();
                        if (ActScale && (ActScale!=1 || ActScaleN)) {
                                for (int i=First; i<Last; i++) {
                                        int Acc0 = BuffOut[i];
                                        ACT_SWITCH(Acc0, Activation, ActScale, ActScaleN, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                        pOut[i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                }
                        } else {
                                for (int i=First; i<Last; i++) {
                                        int Acc0 = BuffOut[i];
                                        ACT_SWITCH_NOASCALE(Acc0, Activation, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                        pOut[i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                }                                
                        }
                }
        }
}

void KerConv1x1_SmallHW_Stride1ReLU_NE16(KerConv_NE16_T * __restrict__ Arg) {
        KerConv1x1_SmallHW_Stride1Act_NE16(Arg, ACT_RELU, 8, 1);
}

void KerConv1x1_SmallHW_Stride1Leaky_NE16(KerConv_NE16_T * __restrict__ Arg) {
        KerConv1x1_SmallHW_Stride1Act_NE16(Arg, ACT_LEAKYRELU, 8, 1);
}

void KerConv1x1_SmallHW_Stride1Sigmoid_NE16(KerConv_NE16_T * __restrict__ Arg) {
        KerConv1x1_SmallHW_Stride1Act_NE16(Arg, ACT_SIGMOID_FAST, 8, 1);
}

void KerConv1x1_SmallHW_Stride1ReLU_OutSigned_NE16(KerConv_NE16_T * __restrict__ Arg) {
        KerConv1x1_SmallHW_Stride1Act_NE16(Arg, ACT_RELU, 8, 0);
}

void KerConv1x1_SmallHW_Stride1Leaky_OutSigned_NE16(KerConv_NE16_T * __restrict__ Arg) {
        KerConv1x1_SmallHW_Stride1Act_NE16(Arg, ACT_LEAKYRELU, 8, 0);
}

void KerConv1x1_SmallHW_Stride1Sigmoid_OutSigned_NE16(KerConv_NE16_T * __restrict__ Arg) {
        KerConv1x1_SmallHW_Stride1Act_NE16(Arg, ACT_SIGMOID_FAST, 8, 0);
}

void KerConv1x1_SmallHW_StrideS_NE16(KerConv_NE16_T *Arg)
{
	unsigned char * __restrict__ In     = (unsigned char *__restrict__) Arg->In;
	unsigned char * __restrict__ Out    = (unsigned char *__restrict__) Arg->Out;
	int 	      * __restrict__ Bias   = (int           *__restrict__) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	unsigned char * __restrict__ Scale  = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;
        unsigned char * __restrict__ InPointer;
	unsigned char * __restrict__ OutPointer;
	unsigned char * __restrict__ FilterPointer;
	unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;

	int Tile_InFeat  = Arg->Tile_InFeat; //Tile_InW  = Arg->Tile_InW  / 3, Tile_InH  = 3;
	int Tile_OutFeat = Arg->Tile_OutFeat, Tile_OutW = Arg->Tile_OutW, Tile_OutH = Arg->Tile_OutH;
	int Mode16 = 0;
        if ((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
        	Tile_InFeat *= 2;
        	Mode16 = 1;
	}
	int Nb_KI	= Tile_InFeat/16 + (Tile_InFeat%16?1:0);
	int Rem_KI	= Tile_InFeat%16?Tile_InFeat%16:16;
	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32;
	int Sx = Arg->Sx;
	int Sy = Arg->Sy;

	int SubtileRem = (Tile_OutW*Tile_OutH) % 9;
	int NSubtiles = (Tile_OutW*Tile_OutH/9) + ((Tile_OutW*Tile_OutH)%9?1:0);
	int LastRemH = SubtileRem / 3 + (SubtileRem%3?1:0);
	int LastRemW = SubtileRem % 3;

	int Rem_WI = 0;
	int Rem_HI = 0;
        int W_Stride1   = 2*Arg->Fx*1*Arg->Qw*Nb_KI;

        unsigned int Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
	int QuantBitsFlag = (Gen_Cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
        int subtile_i = 0;
        int subtile_j = 0;
        int LastSubtile = 0;
        int SubTileCount = 0;
        do {
        	int LastSubtileW = subtile_i == (NSubtiles-1);
        	int LastSubtileH = subtile_j == (LastRemH-1);

		InPointer     = In     + 9*Tile_InFeat*subtile_i*Sx + 3*Tile_InFeat*subtile_j;
		OutPointer    = Out    + OutBytes*Tile_OutFeat*9*subtile_i + 3*OutBytes*Tile_OutFeat*subtile_j;
		FilterPointer = Filter;
		if (LastSubtileW) {
			Rem_HI = LastRemH;
			subtile_j++;
			if (LastSubtileH){
				Rem_WI = LastRemW;
				Rem_HI = 1;
				subtile_i = 0;
				subtile_j = 0;
				LastSubtile = 1;
			}
		} else {
			subtile_i++;
		}

		// preload all common configuration for the layer in the first job
		// update input / output pointers
		SetNE16_InPointer     (InPointer);
		SetNE16_OutPointer    (OutPointer);
		SetNE16_WeightsPointer(FilterPointer);
		SetNE16_Reminders     (Rem_WI, Rem_HI, Rem_KI, Rem_KO, Rem_WI, Rem_HI);
		SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
		SetNE16_GenConfig     (Gen_Cfg);
		if (SubTileCount < 2) {
			SetNE16_BiasPointer   (Bias);
			SetNE16_ScalePointer  (Scale);
			SetNE16_ScaleNPointer (ScaleN);
			SetNE16_Strides       (Tile_InFeat*Sx, Tile_InFeat*Sy*3, 0,			   // In_D0, In_D1, In_D2 - unused
					       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat*3, // Out_D0, Out_D1, Out_D2 div 2 to take into account strideness
					       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);		   // Weights_D0, Weights_D1, Weights_D2
			SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
			SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
			SetNE16_WOffset       (Arg->W_Offset);
			SubTileCount++;
		}
		// acquire first job
		NE16_BARRIER_ACQUIRE(job_id);
		// already commit and trigger NE16 computation, while programming the next one
		NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

        } while (!LastSubtile);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

#if 1
void KerLinear_8a_NE16(KerLinear_NE16_T *Arg)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	unsigned char * __restrict__ Out = (unsigned char *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;

	int Tile_InFeat  = Arg->Tile_InFeat;
	int UsedKI 	 = Tile_InFeat;
	int Tile_OutFeat = Arg->Tile_OutFeat;

	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32; // Check different wrt simulator
        unsigned int res_quant_out_flag, streamin_flag, Gen_Cfg;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	// int Weights_KI = Tile_InFeat / 16 + (Tile_InFeat%16?1:0);

	if (Tile_InFeat % 16) {
		UsedKI = (Tile_InFeat/16+1)*16;
		for (int i=Tile_InFeat; i<UsedKI; i++) In[i] = 0;
	}
	int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
	int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;

	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
 	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	// acquire job
	NE16_BARRIER_ACQUIRE(job_id);
	// load configuration for the layer
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
	SetNE16_InPointer     (In);
	SetNE16_Strides       (16, 0, 0, 	                                // In_D0, In_D1 - unused, In_D2 - unused
			       Out_Stride0, 0, 0,				// Out_D0, Out_D1 - unused, Out_D2 - unused
			       UsedKI*2/16, Arg->Qw*UsedKI*2/16, Arg->Qw*2*UsedKI*2);	// Weights_D0, Weights_D1, Weights_D2
	SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_GenConfig     (Gen_Cfg);

	// commit and trigger NE16 computation
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}
#else
void KerLinear_8a_NE16(KerLinear_NE16_T *Arg)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	unsigned char * __restrict__ Out = (unsigned char *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;

	int Tile_InFeat  = Arg->Tile_InFeat;
	int UsedKI 	 = Tile_InFeat;
	int Tile_OutFeat = Arg->Tile_OutFeat;

	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32; // Check different wrt simulator
        unsigned int res_quant_out_flag, streamin_flag, Gen_Cfg;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	// int Weights_KI = Tile_InFeat / 16 + (Tile_InFeat%16?1:0);

	if (Tile_InFeat % 16) {
		UsedKI = (Tile_InFeat/16+1)*16;
		for (int i=Tile_InFeat; i<UsedKI; i++) In[i] = 0;
	}
	int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
	int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;

	Gen_Cfg = Default_cfg;
	if (!Arg->LastD0){
		// Do not apply reduction if not last
		Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
	}
	if (!Arg->FirstD0){
		Gen_Cfg |= SET_STREAMIN;
	}
 	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	// acquire job
	NE16_BARRIER_ACQUIRE(job_id);
	// load configuration for the layer
        for (int i=0; i<Nb_KO; i++) {
                SetNE16_OutPointer    (Out + 32*OutBytes*i);
                SetNE16_WeightsPointer(Filter + i*32*Tile_InFeat);
                SetNE16_BiasPointer   (Bias + 32*i);
                SetNE16_ScalePointer  (Scale + 32*i);
                SetNE16_ScaleNPointer (ScaleN + 32*i);
                SetNE16_Reminders     (0, 0, Rem_KI, (i==(Nb_KO-1))?Rem_KO:32, 0, 0);
                if (i < 2) {
                        SetNE16_InPointer     (In);
                        SetNE16_Strides       (16, 0, 0, 	                                // In_D0, In_D1 - unused, In_D2 - unused
                                                Out_Stride0, 0, 0,				// Out_D0, Out_D1 - unused, Out_D2 - unused
                                                UsedKI*2/16, Arg->Qw*UsedKI*2/16, Arg->Qw*2*UsedKI*2);	// Weights_D0, Weights_D1, Weights_D2
                        SetNE16_Dim           (Nb_KI, 1, 1, 1);
                        SetNE16_WOffset       (Arg->W_Offset);
                        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                        SetNE16_GenConfig     (Gen_Cfg);
                }

                if (i) {
                        // wait for end of computation
                        NE16_BARRIER();
                }
                // commit and trigger NE16 computation
                NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
        }

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}
#endif

static inline void __attribute__((always_inline)) KerLinear_8aAct_NE16(
        KerLinear_NE16_T * __restrict__ Arg,
        CNN_ActivationOper_T Activation,
        int OutDatasize,
        int OutUnsigned)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	unsigned char * __restrict__ Out = (unsigned char *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;

	int Tile_InFeat  = Arg->Tile_InFeat;
	int UsedKI 	 = Tile_InFeat;
	int Tile_OutFeat = Arg->Tile_OutFeat;

	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:32; // Check different wrt simulator
        unsigned int res_quant_out_flag, streamin_flag, Gen_Cfg;
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	// int Weights_KI = Tile_InFeat / 16 + (Tile_InFeat%16?1:0);

	unsigned int CoreId = gap_coreid();

	int * __restrict__ BuffOut1 = (int * __restrict__) Arg->BuffOut;
	int * __restrict__ BuffOut2 = BuffOut1 + 32;
        int * __restrict__ BuffOut = BuffOut1;

        if (CoreId == 8) {
                if (Tile_InFeat % 16) {
                        UsedKI = (Tile_InFeat/16+1)*16;
                        for (int i=Tile_InFeat; i<UsedKI; i++) In[i] = 0;
                }
                int Nb_KI  = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
                int Rem_KI = ((UsedKI % 256) / 16) == 0 ? 16 : (UsedKI % 256) / 16;

                Gen_Cfg = Default_cfg;
                if (!Arg->LastD0){
                        // Do not apply reduction if not last
                        Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
                }
                if (!Arg->FirstD0){
                        Gen_Cfg |= SET_STREAMIN;
                }

                volatile int job_id;
                NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA
                // acquire job
                NE16_BARRIER_ACQUIRE(job_id);
                // load configuration for the layer
                for (int i=0; i<Nb_KO; i++) {
                        SetNE16_OutPointer    (BuffOut);
                        SetNE16_WeightsPointer(Filter + i*32*UsedKI);
                        SetNE16_BiasPointer   (Bias + 32*i);
                        SetNE16_ScalePointer  (Scale + 32*i);
                        SetNE16_ScaleNPointer (ScaleN + 32*i);
                        SetNE16_Reminders     (0, 0, Rem_KI, (i==(Nb_KO-1))?Rem_KO:32, 0, 0);
                        if (i < 2) {
                                SetNE16_InPointer     (In);
                                SetNE16_Strides       (16, 0, 0, 	                                // In_D0, In_D1 - unused, In_D2 - unused
                                                        Out_Stride0, 0, 0,				// Out_D0, Out_D1 - unused, Out_D2 - unused
                                                        UsedKI*2/16, Arg->Qw*UsedKI*2/16, Arg->Qw*2*UsedKI*2);	// Weights_D0, Weights_D1, Weights_D2
                                SetNE16_Dim           (Nb_KI, 1, 1, 1);
                                SetNE16_WOffset       (Arg->W_Offset);
                                SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                SetNE16_GenConfig     (Gen_Cfg);
                        }
                        BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;

                        if (i > 0) {
                                // wait for end of computation
                                NE16_BARRIER();
                                gap_waitbarrier_cc();
                        }
                        // commit and trigger NE16 computation
                        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                }
                // wait for end of computation
                NE16_BARRIER();
                gap_waitbarrier_cc();

                // set priority to core side
                NE16_SETPRIORITY_CORE();
        } else {
                unsigned char * __restrict__ Infos = (unsigned char *__restrict__) Arg->Infos;
                unsigned int ActScale = ((unsigned char *)Infos)[AT_INF_ACTSCALE], ActScaleN = ((unsigned char *)Infos)[AT_INF_ACTSCALEN];
                int A0 = *((unsigned char *) &Infos[AT_INF_A0]); int B0 = *((unsigned char *) &Infos[AT_INF_B0]); int C0 = *((unsigned char *) &Infos[AT_INF_C0]);
                if (ActScale && (ActScale!=1 || ActScaleN)) {
                        for (int i=0; i<Nb_KO; i ++) {
                                int SubTileSize = (i == (Nb_KO-1))?Rem_KO:32;
                                unsigned int ChunkCell = ChunkSize(SubTileSize), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, SubTileSize);

                                unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + (32 * i);
                                gap_waitbarrier_cc();
                                for (int i=First; i<Last; i++) {
                                        int Acc0 = BuffOut[i];
                                        ACT_SWITCH(Acc0, Activation, ActScale, ActScaleN, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                        pOut[i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                }
                                BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;
                        }
                } else {
                        for (int i=0; i<Nb_KO; i ++) {
                                int SubTileSize = (i == (Nb_KO-1))?Rem_KO:32;
                                unsigned int ChunkCell = ChunkSize(SubTileSize), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, SubTileSize);

                                unsigned char * __restrict__ pOut =  ((unsigned char *) Out) + (32 * i);
                                gap_waitbarrier_cc();
                                for (int i=First; i<Last; i++) {
                                        int Acc0 = BuffOut[i];
                                        ACT_SWITCH_NOASCALE(Acc0, Activation, A0, B0, C0, 32, 0, OutDatasize, OutUnsigned, Arg->Extra);
                                        pOut[i] = OUT_CLIP(Acc0, OutUnsigned, OutDatasize);
                                }
                                BuffOut = (BuffOut==BuffOut1)?BuffOut2:BuffOut1;
                        }
                }

        }

}

void KerLinear_8aReLU_NE16(KerLinear_NE16_T * __restrict__ Arg) {
        KerLinear_8aAct_NE16(Arg, ACT_RELU, 8, 1);
}

void KerLinear_8aLeaky_NE16(KerLinear_NE16_T * __restrict__ Arg) {
        KerLinear_8aAct_NE16(Arg, ACT_LEAKYRELU, 8, 1);
}

void KerLinear_8aSigmoid_NE16(KerLinear_NE16_T * __restrict__ Arg) {
        KerLinear_8aAct_NE16(Arg, ACT_SIGMOID_FAST, 8, 1);
}

void KerLinear_8aReLU_OutSigned_NE16(KerLinear_NE16_T * __restrict__ Arg) {
        KerLinear_8aAct_NE16(Arg, ACT_RELU, 8, 0);
}

void KerLinear_8aLeaky_OutSigned_NE16(KerLinear_NE16_T * __restrict__ Arg) {
        KerLinear_8aAct_NE16(Arg, ACT_LEAKYRELU, 8, 0);
}

void KerLinear_8aSigmoid_OutSigned_NE16(KerLinear_NE16_T * __restrict__ Arg) {
        KerLinear_8aAct_NE16(Arg, ACT_SIGMOID_FAST, 8, 0);
}


void KerLinear_16a_NE16(KerLinear_NE16_T *Arg)
{
	unsigned char * __restrict__ In = (unsigned char *) Arg->In;
	unsigned char * __restrict__ Out = (unsigned char *) Arg->Out;
	int * __restrict__ Bias = (int *) Arg->Bias;
	unsigned char * __restrict__ Filter = (unsigned char *) Arg->Filter;
	unsigned char * __restrict__ Scale = (unsigned char *__restrict__) Arg->Scale;
	unsigned char * __restrict__ ScaleN = (unsigned char *__restrict__) Arg->ScaleN;

	int Tile_InFeat  = Arg->Tile_InFeat;
	int Tile_InFeat16 = ( (Tile_InFeat / 16) + ((Tile_InFeat % 16)?1:0) ) * 16;
	int UsedKI 	 = Tile_InFeat;
	int Tile_OutFeat = Arg->Tile_OutFeat;


	int Nb_KO	= Tile_OutFeat/32 + (Tile_OutFeat%32?1:0);
	int Rem_KO	= Tile_OutFeat%32?Tile_OutFeat%32:0; // Check different wrt simulator
        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
	int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
	// int Weights_KI = Tile_InFeat / 16 + (Tile_InFeat%16?1:0);

	if (Tile_InFeat % 128) {
		UsedKI = (Tile_InFeat/128+1)*128;
	 	for (int i=Tile_InFeat; i<UsedKI; i++) ((unsigned short int *) In)[i] = 0;
	}
        int Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
        int Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

        int Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
        int Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

        int Nb_KI_small  = Tile_InFeat16 / 16 + ((Tile_InFeat16 % 16) ? 1:0) ;
        int bytes_all_ki =  2 * Nb_KI_small;
        // In the NE16_tb there is this routine but it seems wrong...
        // if ( ( ((Tile_InFeat16 / 256) == 1) && ((Tile_InFeat16 % 256) == 0) ) || ( Tile_InFeat16 > 256 ) ) {
        // 	Nb_KI_small  = 256 / 16;
        // 	bytes_all_ki = ((Tile_InFeat16 % 256) == 0) ? (Nb_KI_small * 2 * Nb_KI_big) : (Nb_KI_small * 2 * (Nb_KI_big-1) + Rem_KI_big );
        // }

 	volatile int job_id;
        NE16_SETPRIORITY_NE16(); // priority to NE16 w.r.t. cores, DMA

	// acquire job
	NE16_BARRIER_ACQUIRE(job_id);
	// load configuration for the layer
	SetNE16_OutPointer    (Out);
	SetNE16_WeightsPointer(Filter);
	SetNE16_BiasPointer   (Bias);
	SetNE16_ScalePointer  (Scale);
	SetNE16_ScaleNPointer (ScaleN);
	SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
	SetNE16_InPointer     (In);
	SetNE16_Strides       (16, 2*UsedKI, 0, 	                                  // In_D0, In_D1 - unused, In_D2 - unused
			       Out_Stride0, OutBytes*Tile_OutFeat, OutBytes*Tile_OutFeat, // Out_D0, Out_D1 - unused, Out_D2 - unused
			       bytes_all_ki, bytes_all_ki*Arg->Qw, bytes_all_ki*Arg->Qw*32);	// Weights_D0, Weights_D1, Weights_D2
	SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
	SetNE16_WOffset       (Arg->W_Offset);
	SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
	SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
	SetNE16_GenConfig     (Default_cfg);

	// commit and trigger NE16 computation
	NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

	// wait for end of computation
	NE16_BARRIER();

	// set priority to core side
	NE16_SETPRIORITY_CORE();
}

/*
	This function uses the 8 cores to prepare 2 Im2Col (producer) and NE16 in Linear Mode (consumer) to compute the convolution.
	The coordination between producer and consumer is done using semaphores in order to fully pipeline the jobs (producer fills 
	the next buffers while consumer computes on the previous ones).
	It works well if you have enough input channels so that the im2col parallelization is well distributed among the cores
*/
void Ker_MM_Conv2D_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;
        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int W_In1 = InFeat*Fx*Fy;
	unsigned int CoreId = gap_coreid();
	unsigned int C = ChunkSize(InFeat), F = Min(CoreId*C, InFeat), L = Min(InFeat, F+C);
	unsigned int ChunkCell = ChunkSize(OutFeat), First = Min(CoreId*ChunkCell, OutFeat), Last  = Min(OutFeat, First+ChunkCell);

	if (CoreId == 0) {
		Semaphores[0] = pi_cl_sem_alloc();
		Semaphores[1] = pi_cl_sem_alloc();
		pi_cl_sem_set(Semaphores[0], 0);
		pi_cl_sem_set(Semaphores[1], 2);
	}
	gap_waitbarrier_cc();

	int ColBuffSize = ((W_In1+15)/16)*16;
	int Tail = ColBuffSize / 4;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + ColBuffSize;
	((int *)ColBuff1)[Tail-1] = 0; ((int *)ColBuff1)[Tail-2] = 0; ((int *)ColBuff1)[Tail-3] = 0; ((int *)ColBuff1)[Tail-4] = 0;
	((int *)ColBuff2)[Tail-1] = 0; ((int *)ColBuff2)[Tail-2] = 0; ((int *)ColBuff2)[Tail-3] = 0; ((int *)ColBuff2)[Tail-4] = 0;
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
	int Iter = L-F;
	unsigned int C1 = ChunkSize(InFeat*FS), F1 = Min(CoreId*C1, InFeat*FS), L1 = Min(InFeat*FS, F1+C1);
	int Iter1 = FS*Iter;

	unsigned int Gen_Cfg, Default_cfg = Arg->Default_NE16_Job_Cfg;
	int Nb_KI=0, Rem_KI=0, Nb_KO=0, Rem_KO=0, OutBytes=0, Out_Stride0=0;
	if (CoreId == 8) {
		Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
		Rem_KO	= OutFeat%32?OutFeat%32:32; // Check different wrt simulator
		int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
		OutBytes    = (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
		Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

		if((Default_cfg >> NE16_SHIFT_MODE16) & NE16_MASK_MODE16) {
			Rem_KI = ((ColBuffSize % 512) / 16) == 0 ? 16 : (ColBuffSize % 512) / 16;
			Nb_KI  = ColBuffSize / 512 + (ColBuffSize % 512 ? 1 : 0);
		} else {
			Rem_KI = ((ColBuffSize % 256) / 16) == 0 ? 16 : (ColBuffSize % 256) / 16;
			Nb_KI  = ColBuffSize / 256 + (ColBuffSize % 256 ? 1 : 0);
		}

		Gen_Cfg = Default_cfg;
		if (!Arg->LastD0){
			// Do not apply reduction if not last
			Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
		}
		if (!Arg->FirstD0){
			Gen_Cfg |= SET_STREAMIN;
		}
		NE16_SETPRIORITY_NE16();
	}
	volatile int job_id;

	unsigned char * __restrict__ ColBuff = ColBuff1;
	for (int l=0; l<Ho; l++) {
		int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
		int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
		int OffL = -Tb - Min(PosL, 0);
		for (int c=0; c<Wo; c++) {
			if (CoreId != 8) {
				/* Producer: Im2Col in 8 cores onto 2 pingpong buffers */

				if (CoreId == 0)
					pi_cl_sem_dec(Semaphores[1]);
				gap_waitbarrier(0);

				/* Im2Col */
				for (int i=0; i<(Iter1/4); i++) ((int *)(ColBuff+F*FS))[i]=PadValV4;
				if (Iter1&0x2) ((short int *)(ColBuff+F*FS))[Iter1/2-1]=PadValV2;
				if (Iter1&0x1) ((unsigned char *)(ColBuff+F*FS))[Iter1-1]=PadValChar;
				gap_waitbarrier(0);

				// printf("%d %d\n",CoreId, Iter1 );
				// for (int i=0; i<Iter1; i++) printf("%d, ", ColBuff[i]);
				// printf("\n");
				int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
				int OffC = -Lb - Min(PosC, 0);
				int Size = Rb-Lb;
				if (Iter>=4) {
					for (int f=0; f<(Iter/4); f++)
						for (int j=Tb; j<Db; j++)
							for (int i=Lb; i<Rb; i++)
								((int *)(ColBuff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[f] = ((int *)(In+j*W*InFeat + i*InFeat+F))[f];
					if (Iter&0x2)
						for (int j=Tb; j<Db; j++)
							for (int i=Lb; i<Rb; i++)
								((short int *)(ColBuff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat+F))[Iter/2-1];
					if (Iter&0x1)
						for (int j=Tb; j<Db; j++)
							for (int i=Lb; i<Rb; i++)
								((signed char *)(ColBuff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter-1] = ((signed char *)(In+j*W*InFeat + i*InFeat+F))[Iter-1];
				} else if (Iter>=2) {
					if (Iter&0x2)
						for (int j=Tb; j<Db; j++)
							for (int i=Lb; i<Rb; i++)
								((short int *)(ColBuff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat+F))[Iter/2-1];
					if (Iter&0x1)
						for (int j=Tb; j<Db; j++)
							for (int i=Lb; i<Rb; i++)
								((signed char *)(ColBuff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter-1] = ((signed char *)(In+j*W*InFeat + i*InFeat+F))[Iter-1];
				} else if (Iter>0)
					for (int j=Tb; j<Db; j++)
						for (int i=Lb; i<Rb; i++)
							ColBuff[(j+OffL)*InFeat*Fx+(i+OffC)*InFeat + F] = In[j*W*InFeat + i*InFeat + F];
				PosC += Sx;

				if (CoreId == 0)
					pi_cl_sem_inc(Semaphores[0], 1);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
				gap_waitbarrier(0);
			} else {
				/* Consumer: Master core set the job and trigger NE16 on the prepared buffers */
				pi_cl_sem_dec(Semaphores[0]);

				// load configuration for the layer
				SetNE16_InPointer     (ColBuff);
				//SetNE16_OutPointer    (Out + W_In2*(i + OutFirstCol));
				SetNE16_OutPointer    (Out + ((l*Wo+c)*OutFeat)*OutBytes);
				SetNE16_WeightsPointer(Filter);
				SetNE16_BiasPointer   (Bias);
				SetNE16_ScalePointer  (Scale);
				SetNE16_ScaleNPointer (ScaleN);
				SetNE16_Reminders     (0, 0, Rem_KI, Rem_KO, 0, 0);
				SetNE16_Strides       (16, 0, 0, 	                                // In_D0, In_D1 - unused, In_D2 - unused
						       Out_Stride0, 0, 0,				// Out_D0, Out_D1 - unused, Out_D2 - unused
						       ColBuffSize*2/16, Arg->Qw*ColBuffSize*2/16, Arg->Qw*ColBuffSize*4);	// Weights_D0, Weights_D1, Weights_D2
				SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				SetNE16_WOffset       (Arg->W_Offset);
				SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
				SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
				SetNE16_GenConfig     (Gen_Cfg);

				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

				NE16_BARRIER();
				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;

				pi_cl_sem_inc(Semaphores[1], 1);
		        }
		}
		PosL += Sy;
	}
	if (CoreId == 8) {
		// set priority to core side
		NE16_SETPRIORITY_CORE();
	}
	gap_waitbarrier_cc();
}

void Ker_MM_Conv2D_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
	int Trace = 0;
	unsigned short *__restrict__ In = (unsigned short *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	unsigned short PadValShort = (unsigned short) Arg->Pad_Val;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int W_In1 = InFeat*Fx*Fy;
	unsigned int CoreId = gap_coreid();
	unsigned int C = ChunkSize(InFeat), F = Min(CoreId*C, InFeat), L = Min(InFeat, F+C);
	unsigned int ChunkCell = ChunkSize(OutFeat), First = Min(CoreId*ChunkCell, OutFeat), Last  = Min(OutFeat, First+ChunkCell);

	if (CoreId == 0) {
		Semaphores[0] = pi_cl_sem_alloc();
		Semaphores[1] = pi_cl_sem_alloc();
		pi_cl_sem_set(Semaphores[0], 0);
		pi_cl_sem_set(Semaphores[1], 2);
	}
	gap_waitbarrier_cc();

	int ColBuffSize = InFeat * Fx * Fy;
	int UsedKI = (ColBuffSize/128+1)*128;
        unsigned short * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned short * __restrict__ ColBuff2 = ColBuff1 + UsedKI;
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
	int Iter = L-F;
	unsigned int C1 = ChunkSize(InFeat*FS), F1 = Min(CoreId*C1, InFeat*FS), L1 = Min(InFeat*FS, F1+C1);
	int Iter1 = FS*Iter;

	unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
	int Nb_KI=0, Rem_KI=0, Nb_KI_small=0, bytes_all_ki=0, Nb_KI_big=0, Rem_KI_big=0, Nb_KO=0, Rem_KO=0, OutBytes=0, Out_Stride0=0;
	if (CoreId == 8) {
		int ColBuffSize16 = ( (ColBuffSize / 16) + ((ColBuffSize % 16)?1:0) ) * 16;

		Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
		Rem_KO	= OutFeat%32?OutFeat%32:0; // Check different wrt simulator
		int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
	        OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
		Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
		// int Weights_KI = Tile_InFeat / 16 + (Tile_InFeat%16?1:0);

		if (ColBuffSize % 128) {
		 	for (int i=ColBuffSize; i<UsedKI; i++) {
		 		((unsigned short int *) ColBuff1)[i] = 0;
		 		((unsigned short int *) ColBuff2)[i] = 0;
		 	}
		}
	        Nb_KI  = (2*UsedKI) / 512 + ((2*UsedKI) % 512 ? 1 : 0);
	        Rem_KI = (((2*UsedKI) % 512) / 16) == 0 ? 0 : ((2*UsedKI) % 512) / 16;

	        Nb_KI_big    = UsedKI / 256 + (UsedKI % 256 ? 1 : 0);
	        Rem_KI_big   = (UsedKI % 256) == 0 ? 256 : (UsedKI % 256);

	        Nb_KI_small  = ColBuffSize16 / 16 + ((ColBuffSize16 % 16) ? 1:0) ;
	        bytes_all_ki =  2 * Nb_KI_small;

		NE16_SETPRIORITY_NE16();
	}
	volatile int job_id;

	unsigned short * __restrict__ ColBuff = ColBuff1;
	for (int l=0; l<Ho; l++) {
		int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
		int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
		int OffL = -Tb - Min(PosL, 0);
		for (int c=0; c<Wo; c++) {
			if (CoreId != 8) {
				/* Producer: Im2Col in 8 cores onto 2 pingpong buffers */

				if (CoreId == 0)
					pi_cl_sem_dec(Semaphores[1]);
				gap_waitbarrier(0);

				/* Im2Col */
				for (int i=0; i<(Iter1/2); i++) ((int *)(ColBuff+F*FS))[i]=PadValV2;
				if (Iter1&0x2) ((short int *)(ColBuff+F*FS))[Iter1/2-1]=PadValShort;
				gap_waitbarrier(0);

				int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
				int OffC = -Lb - Min(PosC, 0);
				int Size = Rb-Lb;
				if (Iter>=2) {
					for (int f=0; f<(Iter/2); f++)
						for (int j=Tb; j<Db; j++)
							for (int i=Lb; i<Rb; i++)
								((int *)(ColBuff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[f] = ((int *)(In+j*W*InFeat + i*InFeat+F))[f];
					if (Iter&0x1)
						for (int j=Tb; j<Db; j++)
							for (int i=Lb; i<Rb; i++)
								((short int *)(ColBuff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat+F))[Iter/2-1];
				} else if (Iter>0)
					for (int j=Tb; j<Db; j++)
						for (int i=Lb; i<Rb; i++)
							ColBuff[(j+OffL)*InFeat*Fx+(i+OffC)*InFeat + F] = In[j*W*InFeat + i*InFeat + F];
				// if (Trace) {
				// 	if (CoreId == 0) {
				// 		for (int i=0; i<UsedKI; i++) printf("%10x, ", &ColBuff[i]); printf("\n");
				// 		for (int i=0; i<UsedKI; i++) printf("%10d, ", i); printf("\n");
				// 		for (int i=0; i<UsedKI; i++) printf("%10d, ", ColBuff[i]); printf("\n");
				// 	}
				// }

				PosC += Sx;

				if (CoreId == 0)
					pi_cl_sem_inc(Semaphores[0], 1);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
				gap_waitbarrier(0);
			} else {
				/* Consumer: Master core set the job and trigger NE16 on the prepared buffers */
				pi_cl_sem_dec(Semaphores[0]);
				if (Trace) {
					printf("Master Core Ready to process ColBuff: %#010x\n", ColBuff);
				}

				// load configuration for the layer
				SetNE16_InPointer     (ColBuff);
				//SetNE16_OutPointer    (Out + W_In2*(i + OutFirstCol));
				SetNE16_OutPointer    (Out + ((l*Wo+c)*OutFeat)*OutBytes);

				SetNE16_WeightsPointer(Filter);
				SetNE16_BiasPointer   (Bias);
				SetNE16_ScalePointer  (Scale);
				SetNE16_ScaleNPointer (ScaleN);
				SetNE16_Reminders     (1, 1, Rem_KI, Rem_KO, 1, 1);
				SetNE16_Strides       (16, 2*UsedKI, 0, 	                                  // In_D0, In_D1 - unused, In_D2 - unused
						       Out_Stride0, OutBytes*OutFeat, OutBytes*OutFeat, // Out_D0, Out_D1 - unused, Out_D2 - unused
						       bytes_all_ki, bytes_all_ki*Arg->Qw, bytes_all_ki*Arg->Qw*32);	// Weights_D0, Weights_D1, Weights_D2
				SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				SetNE16_WOffset       (Arg->W_Offset);
				SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
				SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});

				SetNE16_GenConfig     (Default_cfg);

				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

				NE16_BARRIER();
				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;

				pi_cl_sem_inc(Semaphores[1], 1);
		        }
		}
		PosL += Sy;
	}
	if (CoreId == 8) {
		// set priority to core side
		NE16_SETPRIORITY_CORE();
	}
	gap_waitbarrier_cc();
}


static inline void __attribute__((always_inline)) ZeroBuffer(unsigned char * __restrict__ buff, int ColBuffSize, unsigned char PadValChar, short int PadValV2, int PadValV4) {
	for (int i=0; i<(ColBuffSize/4); i++) ((int *)     (buff)) [i]			= PadValV4;
	if (ColBuffSize&0x2) 		 ((short int *)    (buff)) [ColBuffSize/2-1]	= PadValV2;
	if (ColBuffSize&0x1) 		 ((unsigned char *)(buff)) [ColBuffSize-1]	= PadValChar;
}

static inline void __attribute__((always_inline)) FillBuffer(unsigned char * In, unsigned char * __restrict__ buff, int InFeat, int W, int Fx, int Tb, int Db, int OffL, int Lb, int Rb, int OffC) {
	if (InFeat>=4) {
		for (int f=0; f<(InFeat/4); f++)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((int *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat))[f] = ((int *)(In+j*W*InFeat + i*InFeat))[f];
		if (InFeat&0x2)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((short int *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat))[InFeat/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat))[InFeat/2-1];
		if (InFeat&0x1)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((signed char *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat))[InFeat-1] = ((signed char *)(In+j*W*InFeat + i*InFeat))[InFeat-1];
	} else if (InFeat>=2) {
		if (InFeat&0x2)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((short int *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat))[InFeat/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat))[InFeat/2-1];
		if (InFeat&0x1)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((signed char *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat))[InFeat-1] = ((signed char *)(In+j*W*InFeat + i*InFeat))[InFeat-1];
	} else //if (InFeat>0)
		for (int j=Tb; j<Db; j++)
			for (int i=Lb; i<Rb; i++) {
				buff[(j+OffL)*InFeat*Fx+(i+OffC)*InFeat] = In[j*W*InFeat + i*InFeat ];
			}
}

static inline void __attribute__((always_inline)) ParZeroBuffer(unsigned char * __restrict__ buff, unsigned int F, int Iter1, int FS, unsigned char PadValChar, short int PadValV2, int PadValV4) {
	for (int i=0; i<(Iter1/4); i++) ((int *)(buff+F*FS))[i]=PadValV4;
	if (Iter1&0x2) ((short int *)(buff+F*FS))[Iter1/2-1]=PadValV2;
	if (Iter1&0x1) ((unsigned char *)(buff+F*FS))[Iter1-1]=PadValChar;
 }

static inline void __attribute__((always_inline)) ParFillBuffer(unsigned char * In, unsigned char * __restrict__ buff, unsigned int F, int Iter, int InFeat, int W, int Fx, int Tb, int Db, int OffL, int Lb, int Rb, int OffC) {
	if (Iter>=4) {
		for (int f=0; f<(Iter/4); f++)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((int *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[f] = ((int *)(In+j*W*InFeat + i*InFeat+F))[f];
		if (Iter&0x2)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((short int *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat+F))[Iter/2-1];
		if (Iter&0x1)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((signed char *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter-1] = ((signed char *)(In+j*W*InFeat + i*InFeat+F))[Iter-1];
	} else if (Iter>=2) {
		if (Iter&0x2)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((short int *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat+F))[Iter/2-1];
		if (Iter&0x1)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((signed char *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F))[Iter-1] = ((signed char *)(In+j*W*InFeat + i*InFeat+F))[Iter-1];
	} else if (Iter>0)
		for (int j=Tb; j<Db; j++)
			for (int i=Lb; i<Rb; i++) {
				// printf("%d\n", In[j*W*InFeat + i*InFeat + F]);
				buff[(j+OffL)*InFeat*Fx+(i+OffC)*InFeat+F] = In[j*W*InFeat + i*InFeat + F];
			}
}

/* 
	This function uses the all (9) cores to prepare (up to) 9 Im2Col (producer) and NE16 in 1x1 Mode (consumer) to compute the convolution on the 3x3 ColBuffers.
	The coordination between producer and consumer is done using semaphores in order to fully pipeline the jobs (producer fills the next buffers while consumer
	computes on the previous ones). Each core produce one im2col so even with small number of channels the parallelization is ok. It is problematic when you have
	a lot of jobs with less than 3x3 im2cols.
*/
#define PARALLEL_IM2COL
#if 0
void Ker_MM_Conv2DSmall_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	if (CoreId == 0) {
		Semaphores[0] = pi_cl_sem_alloc();
		Semaphores[1] = pi_cl_sem_alloc();
		pi_cl_sem_set(Semaphores[0], 0);
		pi_cl_sem_set(Semaphores[1], 2);
	}
	gap_waitbarrier_cc();

	int LastH = (Ho % 3)?(Ho % 3):3;
	int LastW = (Wo % 3)?(Wo % 3):3;
	int N_H = Ho / 3 + ((Ho%3)?1:0);
	int N_W = Wo / 3 + ((Wo%3)?1:0);
	
	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );
	if (CoreId != 8) {

                #ifndef PARALLEL_IM2COL
		unsigned int C = ChunkSize(InFeat), F = Min(CoreId*C, InFeat), L = Min(InFeat, F+C);
		int Iter = L-F;
		unsigned int C1 = ChunkSize(InFeat*FS), F1 = Min(CoreId*C1, InFeat*FS), L1 = Min(InFeat*FS, F1+C1);
		int Iter1 = FS*Iter;
                #endif

		/* Producer: Im2Col in 8 cores onto 2 pingpong buffers */
		for (int l=0; l<N_H; l++) {
			int nBuffH = (l == (N_H-1))?LastH:3;

			int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
			int InitPosL = PosL;
			for (int c=0; c<N_W; c++) {
				int nBuffW = (c == (N_W-1))?LastW:3;

				if (CoreId == 0)
					pi_cl_sem_dec(Semaphores[1]);
				gap_waitbarrier(0);

				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						#ifdef PARALLEL_IM2COL
							if (CoreId == (3*buffH + buffW)) {
								unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
								ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
							}
						#else
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ParZeroBuffer(buff, F, Iter1, FS, PadValChar, PadValV2, PadValV4);
						#endif
					}
				}
				#ifndef PARALLEL_IM2COL
				gap_waitbarrier(0);
				#endif

				int InitPosL = PosL;
				int InitPosC = PosC;
				for (int buffH=0; buffH<nBuffH; buffH++) {
					int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
					int OffL = -Tb - Min(PosL, 0);
					PosC = InitPosC;
					for (int buffW=0; buffW<nBuffW; buffW++) {

						#ifdef PARALLEL_IM2COL
							if (CoreId == (3*buffH + buffW)) {
								unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
								int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
								int OffC = -Lb - Min(PosC, 0);
								FillBuffer(In, buff, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC );
							}
						#else
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
							int OffC = -Lb - Min(PosC, 0);
							ParFillBuffer(In, buff, F, Iter, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC);
						#endif
						PosC += Sx;
					}
					PosL += Sy;
				}
				PosL = InitPosL;
				#ifdef PARALLEL_IM2COL
				gap_waitbarrier_cc();
				#else
				gap_waitbarrier(0);
				#endif

				if (CoreId == 0)
					pi_cl_sem_inc(Semaphores[0], 1);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
				gap_waitbarrier(0);
			}
			PosL += Sy * nBuffH;
		}
	} else {
	        int * __restrict__ Bias = Arg->Bias;
	        signed char * __restrict__ Out = Arg->Out;
	        unsigned char * __restrict__ Scale = Arg->Scale;
	        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

		unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
		int Mode16 = 0;
		int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
		int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
		int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
		int Rem_KO	= OutFeat%32?OutFeat%32:32;
		int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
		int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
		int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
                unsigned int Gen_Cfg = Default_cfg;
                if (!Arg->LastD0){
                        // Do not apply reduction if not last
                        Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
                }
                if (!Arg->FirstD0){
                        Gen_Cfg |= SET_STREAMIN;
                }
		NE16_SETPRIORITY_NE16();

		volatile int job_id;
		int job_counter = 0;
		/* Consumer: Master core set the job and trigger NE16 on the prepared buffers */
		for (int l=0; l<N_H; l++) {
			int nBuffH = (l == (N_H-1))?LastH:3;
			int RemH = (l == (N_H-1))?LastH:0;

			int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
			int InitPosL = PosL;

			for (int c=0; c<N_W; c++) {
				int nBuffW = (c == (N_W-1))?LastW:3;
				int RemW = (c == (N_W-1))?LastW:0;

				#ifdef PARALLEL_IM2COL
				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
						}
					}
				}
				int InitPosL = PosL;
				int InitPosC = PosC;
				for (int buffH=0; buffH<nBuffH; buffH++) {
					int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
					int OffL = -Tb - Min(PosL, 0);
					PosC = InitPosC;
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (Trace) printf("Input Im2Col: (%d %d) [%d %d - %d %d %d]\n", buffH, buffW, PosL, PosC, Tb, Db, OffL);

						if (CoreId == (3*buffH + buffW)) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
							int OffC = -Lb - Min(PosC, 0);
							FillBuffer(In, buff, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC );
						}
						PosC += Sx;
					}
					PosL += Sy;
				}
				PosL = InitPosL;
				gap_waitbarrier_cc();
                                #endif

				/* Wait the producer finished */
				pi_cl_sem_dec(Semaphores[0]);

				if (Trace) {
					int nBuffH = (l == (N_H-1))?LastH:3;
					int nBuffW = (c == (N_W-1))?LastW:3;
					printf("Master %31s -->", "Indexes"); for(int i=0; i<ColBuffSize; i++) printf("%3d, ", i); printf("\n"); 
					for (int buffH=0; buffH<nBuffH; buffH++) {
						for (int buffW=0; buffW<nBuffW; buffW++) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							printf("Master %x colbuff: %d (SIZE: %3d) -->", buff, 3*buffH + buffW, ColBuffSize); for(int i=0; i<ColBuffSize; i++) printf("%3d, ", buff[i]); printf("\n"); 
						}
					}
					printf("\n");
					printf("ColBuff: %x Output: [%d %d] (%dx%d)\n", ColBuff, l*3, c*3, nBuffH, nBuffW);
				}

				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * Wo, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
				SetNE16_OutPointer    (Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
				if (job_counter > 1) {
					NE16_BARRIER();
					pi_cl_sem_inc(Semaphores[1], 1);
				}

				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;

		        }
			PosL += Sy * nBuffH;
		}
		NE16_BARRIER();
		NE16_SETPRIORITY_CORE();
	}
	gap_waitbarrier_cc();
}
#endif

/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv2DSmallv2_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	int LastH = (Ho % 3)?(Ho % 3):3;
	int LastW = (Wo % 3)?(Wo % 3):3;
	int N_H = Ho / 3 + ((Ho%3)?1:0);
	int N_W = Wo / 3 + ((Wo%3)?1:0);
	
	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 0;
        int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
        int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int l=0; l<N_H; l++) {
                int nBuffH = (l == (N_H-1))?LastH:3;
		int RemH = (l == (N_H-1))?LastH:0;

                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                int InitPosL = PosL;
                for (int c=0; c<N_W; c++) {
                        int nBuffW = (c == (N_W-1))?LastW:3;
			int RemW = (c == (N_W-1))?LastW:0;

                        int InitPosL = PosL;
                        int InitPosC = PosC;
                        if ((nBuffH * nBuffW) > CoreId) {
                                int buffH = CoreId / nBuffW;
                                int buffW = CoreId % nBuffW;
                                unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
                                ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
                                PosL = InitPosL + buffH*Sy;
                                PosC = InitPosC + buffW*Sx;
                                int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
                                int OffL = -Tb - Min(PosL, 0);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
                                int OffC = -Lb - Min(PosC, 0);
                                // printf("\t[%d %d] Core: %d, %d %d (%d %d) (%d %d)\n", l, c, CoreId, buffH, buffW, Tb, Db, Lb, Rb);
                                FillBuffer(In, buff, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC );
                                // printf("CoreId %d --> ", CoreId); for (int i=0; i<ColBuffSize; i++) printf("%d, ", buff[i]); printf("\n");
                        }
                        PosC = InitPosC + nBuffW*Sx;
                        PosL = InitPosL;

                        if (CoreId == 8) {
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d %d\n", 3*l, 3*l+(RemH?RemH:3), 3*c, 3*c+(RemW?RemW:3), nBuffH, nBuffW);
				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * Wo, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
                                // printf("%d %d, %d\n", l, c, ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_OutPointer    (Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
                PosL += nBuffH*Sy;
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv2DSmallv2_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_Conv2DSmallv2Seq_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_NE16(Arg, 1);
}

/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv2DSmallv2_DxDy_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx, Dx = Arg->Dx;
	int Fy = Arg->Fy, Sy = Arg->Sy, Dy = Arg->Dy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	int LastH = (Ho % 3)?(Ho % 3):3;
	int LastW = (Wo % 3)?(Wo % 3):3;
	int N_H = Ho / 3 + ((Ho%3)?1:0);
	int N_W = Wo / 3 + ((Wo%3)?1:0);
	
	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

	int DFx = Dx*(Fx-1)+1;
	int DFy = Dy*(Fy-1)+1;
	int InvDx = ((1<<10)+Dx-1)/Dx;
	int InvDy = ((1<<10)+Dy-1)/Dy;

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 0;
        int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
        int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int l=0; l<N_H; l++) {
                int nBuffH = (l == (N_H-1))?LastH:3;
		int RemH = (l == (N_H-1))?LastH:0;

                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                int InitPosL = PosL;
                for (int c=0; c<N_W; c++) {
                        int nBuffW = (c == (N_W-1))?LastW:3;
			int RemW = (c == (N_W-1))?LastW:0;

                        int InitPosL = PosL;
                        int InitPosC = PosC;
                        if ((nBuffH * nBuffW) > CoreId) {
                                int buffH = CoreId / nBuffW;
                                int buffW = CoreId % nBuffW;
                                unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
                                PosL = InitPosL + buffH*Sy;
                                PosC = InitPosC + buffW*Sx;
                                // printf("\t[%d %d] Core: %d, %d %d (%d %d) - %d\n", l, c, CoreId, buffH, buffW, PosL, PosC, (3*l + buffH)*Wo + 3*c + buffW);
                                int Tb = Max(PosL, 0), Db = Min(PosL+DFy, H);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+DFx, W);
                                int OffLBuffY = (Tb==0)?Max(0, gap_mulsN(-PosL+Dy-1, InvDy, 10)):0;
                                int OffLInY = OffLBuffY?(Dy*OffLBuffY+PosL):0;
                                int OffCBuffX = (Lb==0)?Max(0, gap_mulsN(-PosC+Dx-1, InvDx, 10)):0;
                                int OffCInX = OffCBuffX?(Dx*OffCBuffX+PosC):0;
                                int IterY = gap_mulsN(Db-Tb-1, InvDy, 10) + 1;
                                int IterX = gap_mulsN(Rb-Lb-1, InvDx, 10) + 1;
                                ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
                                for (int f=0; f<InFeat; f++) {
                                        for (int j=0; j<IterY; j++) {
                                                for (int i=0; i<IterX; i++) {
                                                        buff[(j+OffLBuffY)*InFeat*Fx + (i+OffCBuffX)*InFeat + f] = In[(Tb+j*Dy+OffLInY)*W*InFeat + (Lb+i*Dx+OffCInX)*InFeat + f];
                                                }
                                        }
                                }
                        }
                        PosC = InitPosC + nBuffW*Sx;
                        PosL = InitPosL;

                        if (CoreId == 8) {
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d %d\n", 3*l, 3*l+(RemH?RemH:3), 3*c, 3*c+(RemW?RemW:3), nBuffH, nBuffW);
				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * Wo, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
                                // printf("%d %d, %d\n", l, c, ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_OutPointer    (Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
                PosL += nBuffH*Sy;
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}


void Ker_MM_Conv2DSmallv2_DxDy_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_DxDy_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_Conv2DSmallv2Seq_DxDy_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_DxDy_NE16(Arg, 1);
}

/* In v3 we treat each consecutive 9 columns as in one line (more logic to calculate the oh/ow) */
static inline void __attribute__((always_inline)) __Ker_MM_Conv2DSmallv3_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 0;
        int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
        int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        int RemSubtiles = (Wo * Ho) % 9;
        int HRemSubtiles = RemSubtiles / 3;
        int RemRemSubtiles = RemSubtiles % 3;
        int NumSubtiles = ((Wo * Ho) / 9) + (RemSubtiles ? 1 : 0) + (RemRemSubtiles ? 1 : 0);

        int oh = 0, ow = 0;

        // if (CoreId == 0) printf("%d %d %d %d (%d %d)\n", NumSubtiles, RemSubtiles, HRemSubtiles, RemRemSubtiles, Ho, Wo);
        // if (CoreId == 0) {
        //         for (int i=0; i<10; i++) printf("%d, ", Bias[i]); printf("\n");
        // }
        int SubTileCounter = 0;
        int IsLastSubtile = 0;
	do {
                IsLastSubtile         = SubTileCounter == (NumSubtiles - 1);
                int IsNextLastSubtile = (SubTileCounter == (NumSubtiles - 2)) && RemRemSubtiles;
                int NumCol = 9;
                if (IsLastSubtile && RemRemSubtiles)
                        NumCol = RemRemSubtiles;
                else if (IsNextLastSubtile || IsLastSubtile)
                        NumCol = 3*HRemSubtiles;
                // if (CoreId == 0) {
                //         printf("%3d (%3d %3d) %3d - ", SubTileCounter, oh, ow, NumCol); for (int i=0; i<10; i++) printf("%d, ", Bias[i]); printf("\n");
                // }

                if (NumCol > CoreId) {
                        int curr_w = ((ow + CoreId) > (Wo-1)) ? ((ow + CoreId) % Wo) : (ow + CoreId);
                        int curr_h = oh + ((ow + CoreId) / Wo);
                        unsigned char * __restrict__ buff = ColBuff + ColBuffSize*CoreId;
                        ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
                        int PosL = ((Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT)) + curr_h*Sy;
                        int PosC = ((Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL)) + curr_w*Sx;
                        int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
                        int OffL = -Tb - Min(PosL, 0);
                        int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
                        int OffC = -Lb - Min(PosC, 0);
                        // printf("\t[%d %d] Core: %d, %d %d (%d %d) (%d %d)\n", oh, ow, CoreId, curr_h, curr_w, Tb, Db, Lb, Rb);
                        FillBuffer(In, buff, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC );
                        // printf("CoreId %d --> ", CoreId); for (int i=0; i<ColBuffSize; i++) printf("%d, ", buff[i]); printf("\n");
                }

                if (CoreId == 8) {
                        int RemW = (IsLastSubtile && RemRemSubtiles) ? RemRemSubtiles : 0;
                        int RemH = (IsLastSubtile && RemRemSubtiles) ? 1 : ((IsNextLastSubtile || IsLastSubtile) ? HRemSubtiles : 0);
                        // printf("Out [%d %d] -> %d %d\n", oh, ow, RemH?RemH:3, RemW?RemW:3);
                        if (job_counter++ < 2) {
                                // load configuration for the layer
                                SetNE16_WeightsPointer(Filter);
                                SetNE16_BiasPointer   (Bias);
                                SetNE16_ScalePointer  (Scale);
                                SetNE16_ScaleNPointer (ScaleN);
                                SetNE16_WOffset       (Arg->W_Offset);
                                SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                SetNE16_GenConfig     (Gen_Cfg);
                                SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
                                                       (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                        }
                        SetNE16_InPointer     (ColBuff);
                        // printf("%d %d, %d\n", l, c, ((l*3*Wo+c*3)*OutFeat)*OutBytes);
                        SetNE16_OutPointer    (Out + ((oh*Wo+ow)*OutFeat)*OutBytes);
                        SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                }
                gap_waitbarrier_cc();

                if (CoreId == 8) {
                        if (!Sequential && job_counter > 1) NE16_BARRIER();
                        // commit and trigger NE16 computation
                        NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                        if (Sequential) NE16_BARRIER();
                }
                gap_waitbarrier_cc();
                if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;

		// update indeces
                oh = oh + ((ow + NumCol) / Wo);
                ow = ((ow + NumCol) > (Wo-1)) ? ((ow + NumCol) % Wo) : (ow + NumCol);
                // if (CoreId == 0) printf("%d %d\n\n", oh, ow);
                SubTileCounter ++;
        } while(!IsLastSubtile);
        // if (CoreId == 0) printf("Finished %d %d\n", oh, ow);

        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv2DSmallv3_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv3_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_Conv2DSmallv3Seq_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv3_NE16(Arg, 1);
}


#if 0
void Ker_MM_Conv1DSmall_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
	int Trace = 0;
	unsigned char * In = (unsigned char *) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = 1, Sy = 1;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	if (CoreId == 0) {
		Semaphores[0] = pi_cl_sem_alloc();
		Semaphores[1] = pi_cl_sem_alloc();
	}
	gap_waitbarrier_cc();

	int LastGroupRem = (Wo % 9) % 3;
	int LastGroupH = (Wo % 9) / 3;
	int NextLastH = LastGroupRem==0?3:(LastGroupH?LastGroupH:3);
	int LastH = LastGroupRem?1:(LastGroupH?LastGroupH:3);
	int N_Groups = (Wo / 9) + ((LastGroupH)?1:0) + ((LastGroupRem)?1:0);

	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );


	for (int line=0; line<Ho; line++) {
		if (CoreId == 0) {
			pi_cl_sem_set(Semaphores[0], 0);
			pi_cl_sem_set(Semaphores[1], 2);
		}
		gap_waitbarrier_cc();

		unsigned char * __restrict__ ColBuff = ColBuff1;
		int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
		unsigned char *  pIn = In + W*InFeat*line*Sy;

		if (CoreId != 8) {
			unsigned int C = ChunkSize(InFeat), F = Min(CoreId*C, InFeat), L = Min(InFeat, F+C);
			int Iter = L-F;

			/* Producer: Im2Col in 8 cores onto 2 pingpong buffers */
			for (int l=0; l<N_Groups; l++) {

				int nBuffH = (l == (N_Groups-2)) ? NextLastH : ( (l == (N_Groups-1)) ? LastH : 3);
				int nBuffW = ( (l == (N_Groups-1)) && LastGroupRem) ? LastGroupRem : 3;

				if (CoreId == 0)
					pi_cl_sem_dec(Semaphores[1]);
				gap_waitbarrier(0);

				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
						}
					}
				}

				int InitPosC = PosC;
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
							int OffC = -Lb - Min(PosC, 0);
							FillBuffer(pIn, buff, InFeat, W, Fx, 0, 1, 0, Lb, Rb, OffC );
						}
						PosC += Sx;
					}
				}
				gap_waitbarrier_cc();

				if (CoreId == 0)
					pi_cl_sem_inc(Semaphores[0], 1);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
				gap_waitbarrier(0);
			}
		} else {
		        int * __restrict__ Bias = Arg->Bias;
		        unsigned char * __restrict__ Scale = Arg->Scale;
		        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

			unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
			int Mode16 = 0;
			int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
			int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
			int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
			int Rem_KO	= OutFeat%32?OutFeat%32:32;
			int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
			int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
			int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
		        signed char * __restrict__ pOut = Arg->Out + Wo*OutFeat*line*OutBytes;
                        unsigned int Gen_Cfg = Default_cfg;
                        if (!Arg->LastD0){
                                // Do not apply reduction if not last
                                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
                        }
                        if (!Arg->FirstD0){
                                Gen_Cfg |= SET_STREAMIN;
                        }
			NE16_SETPRIORITY_NE16();

			volatile int job_id;
			int job_counter = 0;
			int out_counter = 0;
			/* Consumer: Master core set the job and trigger NE16 on the prepared buffers */
			for (int l=0; l<N_Groups; l++) {

				int nBuffH = (l == (N_Groups-2)) ? NextLastH : ( (l == (N_Groups-1)) ? LastH : 3);
				int nBuffW = ( (l == (N_Groups-1)) && LastGroupRem) ? LastGroupRem : 3;
				int RemH = (nBuffH == 3)?0:nBuffH ;
				int RemW = (nBuffW == 3)?0:nBuffW ;

				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
						}
					}
				}

				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
							int OffC = -Lb - Min(PosC, 0);
							FillBuffer(pIn, buff, InFeat, W, Fx, 0, 1, 0, Lb, Rb, OffC );
						}
						PosC += Sx;
					}
				}
				gap_waitbarrier_cc();

				if (Trace) {
					printf("Master %31s -->", "Indexes"); for(int i=0; i<ColBuffSize; i++) printf("%3d, ", i); printf("\n"); 
					for (int buffH=0; buffH<nBuffH; buffH++) {
						for (int buffW=0; buffW<nBuffW; buffW++) {
							unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							printf("Master %x colbuff: %d (SIZE: %3d) -->", buff, 3*buffH + buffW, ColBuffSize); for(int i=0; i<ColBuffSize; i++) printf("%3d, ", buff[i]); printf("\n");
						}
					}
					printf("\n");
					printf("ColBuff: %x Output: [%d] (%dx%d) (%dx%d) %x\n", ColBuff, out_counter, nBuffH, nBuffW, RemH, RemW, pOut);
					out_counter += nBuffH * nBuffW;
				}

				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Default_cfg);
					SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
				SetNE16_OutPointer    (pOut);

				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);

				/* Wait the producer finished */
				pi_cl_sem_dec(Semaphores[0]);

				if (job_counter > 1) {
					NE16_BARRIER();
					pi_cl_sem_inc(Semaphores[1], 1);
				}
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

				pOut += nBuffH * nBuffW * OutFeat * OutBytes;

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
			}
			NE16_BARRIER();
			NE16_SETPRIORITY_CORE();
		}
		gap_waitbarrier_cc();
		if (Trace) printf("%d finished line %d\n", CoreId, line);
	}
}
#endif

/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv1DSmallv2_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = 1, Sy = 1;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

        int LastWBuffs = Wo % 9;
	int NextLastW = LastWBuffs?(3 * (LastWBuffs / 3)):0;
	int LastW     = (LastWBuffs % 3)?(LastWBuffs % 3):0;
	int N_W = Wo / 9 + (NextLastW?1:0) + (LastW?1:0);
        // if (CoreId==0) printf("N_W = %d %d %d\n", N_W, NextLastW, LastW);

	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = 0;
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 0;
        int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
        int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int ho=0; ho<Ho; ho++) {
	        signed char * __restrict__ pOut = Arg->Out + ho*Wo*OutFeat*OutBytes;
                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                for (int c=0; c<N_W; c++) {
                        int nBuffW = ((c == (N_W-1)) && LastW)?LastW:(
                                     ((c == (N_W-2)) && NextLastW)?NextLastW:
                                     9);

                        int InitPosC = PosC;
                        if ((nBuffW) > CoreId) {
                                unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(CoreId);
                                PosC = PosC + CoreId*Sx;
                                // ZeroBuffer(ColBuff1, ColBuffSize, PadValChar, PadValV2, PadValV4);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
                                int OffC = -Lb - Min(PosC, 0);
                                int PadBefore = OffC > 0;
                                int PadAfter = (Lb + Fx) > W;
                                if (PadBefore) ZeroBuffer(buff, OffC*InFeat, PadValChar, PadValV2, PadValV4);
                                if (PadAfter)  ZeroBuffer(buff+InFeat*(Rb-Lb), (Fx-Rb+Lb)*InFeat, PadValChar, PadValV2, PadValV4);
                                // printf("[Core%d] %4d %4d %4d %4d %4d\n", CoreId, OffC, Lb, Rb, PadBefore, PadAfter);
                                CopySeq(buff + (Lb+OffC)*InFeat, In + W*ho*InFeat + Lb*InFeat, (Rb-Lb)*InFeat);
                        }
                        PosC = InitPosC + nBuffW*Sx;

                        if (CoreId == 8) {
                                int RemH = (nBuffW!=9)?((nBuffW<3)?1:(nBuffW / 3)):0;
                                int RemW = (nBuffW!=9)?(nBuffW % 3):0;
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d (%d %d)\n", ho, ho+1, 9*c, 9*c+(3*(RemH?RemH:3) + (RemW?RemW:3)), nBuffW, RemH, RemW);
                                if (job_counter++ < 2) {
                                        // load configuration for the layer
                                        SetNE16_WeightsPointer(Filter);
                                        SetNE16_BiasPointer   (Bias);
                                        SetNE16_ScalePointer  (Scale);
                                        SetNE16_ScaleNPointer (ScaleN);
                                        SetNE16_WOffset       (Arg->W_Offset);
                                        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                        SetNE16_GenConfig     (Gen_Cfg);
                                        SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                               Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
                                                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                }
                                SetNE16_InPointer     (ColBuff);
                                SetNE16_OutPointer    (pOut);
                                SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                                pOut += nBuffW * OutFeat * OutBytes;
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv1DSmallv2_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv1DSmallv2_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_Conv1DSmallv2Seq_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv1DSmallv2_NE16(Arg, 1);
}


/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv1DSmallv2_DxDy_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx, Dx = Arg->Dx;
	int Fy = 1, Sy = 1;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

        int LastWBuffs = Wo % 9;
	int NextLastW = LastWBuffs?(3 * (LastWBuffs / 3)):0;
	int LastW     = (LastWBuffs % 3)?(LastWBuffs % 3):0;
	int N_W = Wo / 9 + (NextLastW?1:0) + (LastW?1:0);
        // if (CoreId==0) printf("N_W = %d %d %d\n", N_W, NextLastW, LastW);

	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = 0;
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

	int DFx = Dx*(Fx-1)+1;
	int InvDx = ((1<<10)+Dx-1)/Dx;

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 0;
        int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
        int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int ho=0; ho<Ho; ho++) {
	        signed char * __restrict__ pOut = Arg->Out + ho*Wo*OutFeat*OutBytes;
	        unsigned char * pIn = In + ho*W*InFeat;
                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                for (int c=0; c<N_W; c++) {
                        int nBuffW = ((c == (N_W-1)) && LastW)?LastW:(
                                     ((c == (N_W-2)) && NextLastW)?NextLastW:
                                     9);

                        int InitPosC = PosC;
                        if ((nBuffW) > CoreId) {
                                unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(CoreId);
                                PosC = PosC + CoreId*Sx;
                                ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+DFx, W);
                                int OffCBuffX = (Lb==0)?Max(0, gap_mulsN(-PosC+Dx-1, InvDx, 10)):0;
                                int OffCInX = OffCBuffX?(Dx*OffCBuffX+PosC):0;
                                int IterX = gap_mulsN(Rb-Lb-1, InvDx, 10) + 1;
                                for (int f=0; f<InFeat; f++) {
                                        for (int i=0; i<IterX; i++) {
                                                buff[(i+OffCBuffX)*InFeat + f] = pIn[(Lb+i*Dx+OffCInX)*InFeat + f];
                                        }
                                }
                        }
                        PosC = InitPosC + nBuffW*Sx;

                        if (CoreId == 8) {
                                int RemH = (nBuffW!=9)?((nBuffW<3)?1:(nBuffW / 3)):0;
                                int RemW = (nBuffW!=9)?(nBuffW % 3):0;
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d (%d %d)\n", ho, ho+1, 9*c, 9*c+(3*(RemH?RemH:3) + (RemW?RemW:3)), nBuffW, RemH, RemW);
                                if (job_counter++ < 2) {
                                        // load configuration for the layer
                                        SetNE16_WeightsPointer(Filter);
                                        SetNE16_BiasPointer   (Bias);
                                        SetNE16_ScalePointer  (Scale);
                                        SetNE16_ScaleNPointer (ScaleN);
                                        SetNE16_WOffset       (Arg->W_Offset);
                                        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                        SetNE16_GenConfig     (Gen_Cfg);
                                        SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                               Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
                                                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                }
                                SetNE16_InPointer     (ColBuff);
                                SetNE16_OutPointer    (pOut);
                                SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                                pOut += nBuffW * OutFeat * OutBytes;
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv1DSmallv2_DxDy_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv1DSmallv2_DxDy_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_Conv1DSmallv2Seq_DxDy_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
        __Ker_MM_Conv1DSmallv2_DxDy_NE16(Arg, 1);
}


static inline void __attribute__((always_inline)) ZeroBufferShort(unsigned short * __restrict__ buff, int ColBuffSize, unsigned short PadValShort, int PadValV2) {
	for (int i=0; i<(ColBuffSize/2); i++) ((int *)      (buff)) [i]			= PadValV2;
	if (ColBuffSize&0x1) 		 ((unsigned short *)(buff)) [ColBuffSize-1]	= PadValShort;
}

static inline void __attribute__((always_inline)) FillBufferShort(unsigned short * In, unsigned short * __restrict__ buff, int InFeat, int W, int Fx, int Tb, int Db, int OffL, int Lb, int Rb, int OffC) {
	if (InFeat>=2) {
		for (int f=0; f<(InFeat/2); f++)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((int *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat))[f] = ((int *)(In+j*W*InFeat + i*InFeat))[f];
		if (InFeat&0x1)
			for (int j=Tb; j<Db; j++)
				for (int i=Lb; i<Rb; i++)
					((signed short *)(buff+(j+OffL)*InFeat*Fx+(i+OffC)*InFeat))[InFeat-1] = ((signed short *)(In+j*W*InFeat + i*InFeat))[InFeat-1];
	} else
		for (int j=Tb; j<Db; j++)
			for (int i=Lb; i<Rb; i++) {
				buff[(j+OffL)*InFeat*Fx+(i+OffC)*InFeat] = In[j*W*InFeat + i*InFeat ];
			}
}

#if 0
void Ker_MM_Conv2DSmall_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
	int Trace = 0;
	unsigned short *__restrict__ In = (unsigned short *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned short * __restrict__ ColBuff1 = (unsigned short * __restrict__) Arg->ColBuff;
        unsigned short * __restrict__ ColBuff2 = ColBuff1 + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	if (CoreId == 0) {
		Semaphores[0] = pi_cl_sem_alloc();
		Semaphores[1] = pi_cl_sem_alloc();
		pi_cl_sem_set(Semaphores[0], 0);
		pi_cl_sem_set(Semaphores[1], 2);
	}
	gap_waitbarrier_cc();

	int LastH = (Ho % 3)?(Ho % 3):3;
	int LastW = (Wo % 3)?(Wo % 3):3;
	int N_H = Ho / 3 + ((Ho%3)?1:0);
	int N_W = Wo / 3 + ((Wo%3)?1:0);
	
	unsigned short * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
	unsigned short PadValShort = (unsigned short) Arg->Pad_Val;
	short int PadValV2 = (short int) ((PadValShort << 16) | PadValShort );
	if (CoreId != 8) {
		/* Producer: Im2Col in 8 cores onto 2 pingpong buffers */
		for (int l=0; l<N_H; l++) {
			int nBuffH = (l == (N_H-1))?LastH:3;

			int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
			int InitPosL = PosL;
			for (int c=0; c<N_W; c++) {
				int nBuffW = (c == (N_W-1))?LastW:3;

				if (CoreId == 0)
					pi_cl_sem_dec(Semaphores[1]);
				gap_waitbarrier(0);

				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ZeroBufferShort(buff, ColBuffSize, PadValShort, PadValV2);
						}
					}
				}
				gap_waitbarrier(0);

				int InitPosL = PosL;
				int InitPosC = PosC;
				for (int buffH=0; buffH<nBuffH; buffH++) {
					int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
					int OffL = -Tb - Min(PosL, 0);
					PosC = InitPosC;
					for (int buffW=0; buffW<nBuffW; buffW++) {

						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
							int OffC = -Lb - Min(PosC, 0);
							FillBufferShort(In, buff, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC );
						}
						PosC += Sx;
					}
					PosL += Sy;
				}
				PosL = InitPosL;
				gap_waitbarrier_cc();

				if (CoreId == 0)
					pi_cl_sem_inc(Semaphores[0], 1);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
				gap_waitbarrier(0);
			}
			PosL += Sy * nBuffH;
		}
	} else {
	        int * __restrict__ Bias = Arg->Bias;
	        signed char * __restrict__ Out = Arg->Out;
	        unsigned char * __restrict__ Scale = Arg->Scale;
	        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

		unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
		int Mode16 = 1;
		int Nb_KI	= 2*ColBuffSize/16 + (2*ColBuffSize%16?1:0);
		int Rem_KI	= 2*ColBuffSize%16?2*ColBuffSize%16:16;
		int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
		int Rem_KO	= OutFeat%32?OutFeat%32:32;
		int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
		int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
		int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
                unsigned int Gen_Cfg = Default_cfg;
                if (!Arg->LastD0){
                        // Do not apply reduction if not last
                        Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
                }
                if (!Arg->FirstD0){
                        Gen_Cfg |= SET_STREAMIN;
                }
		NE16_SETPRIORITY_NE16();

		volatile int job_id;
		int job_counter = 0;
		/* Consumer: Master core set the job and trigger NE16 on the prepared buffers */
		for (int l=0; l<N_H; l++) {
			int nBuffH = (l == (N_H-1))?LastH:3;
			int RemH = (l == (N_H-1))?LastH:0;

			int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
			int InitPosL = PosL;

			for (int c=0; c<N_W; c++) {
				int nBuffW = (c == (N_W-1))?LastW:3;
				int RemW = (c == (N_W-1))?LastW:0;

				#ifdef PARALLEL_IM2COL
				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ZeroBufferShort(buff, ColBuffSize, PadValShort, PadValV2);
						}
					}
				}
				int InitPosL = PosL;
				int InitPosC = PosC;
				for (int buffH=0; buffH<nBuffH; buffH++) {
					int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
					int OffL = -Tb - Min(PosL, 0);
					PosC = InitPosC;
					for (int buffW=0; buffW<nBuffW; buffW++) {
						int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
						int OffC = -Lb - Min(PosC, 0);
						if (Trace) printf("Input Im2Col: (%d %d) [%d %d - (%d %d %d) (%d %d %d)]\n", buffH, buffW, PosL, PosC, Tb, Db, OffL, Lb, Rb, OffC);

						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							FillBufferShort(In, buff, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC );
						}
						PosC += Sx;
					}
					PosL += Sy;
				}
				PosL = InitPosL;
				gap_waitbarrier_cc();
				#endif

				/* Wait the producer finished */
				pi_cl_sem_dec(Semaphores[0]);

				if (Trace) {
					int nBuffH = (l == (N_H-1))?LastH:3;
					int nBuffW = (c == (N_W-1))?LastW:3;
					printf("Master %31s -->", "Indexes"); for(int i=0; i<ColBuffSize; i++) printf("%6d, ", i); printf("\n"); 
					for (int buffH=0; buffH<nBuffH; buffH++) {
						for (int buffW=0; buffW<nBuffW; buffW++) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							printf("Master %x colbuff: %d (SIZE: %3d) -->", buff, 3*buffH + buffW, ColBuffSize); for(int i=0; i<ColBuffSize; i++) printf("%6d, ", buff[i]); printf("\n"); 
						}
					}
					printf("\n");
					printf("ColBuff: %x Output: [%d %d] (%dx%d) OutPtr: %x\n", ColBuff, l*3, c*3, nBuffH, nBuffW, Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				}

				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Default_cfg);
					SetNE16_Strides       (2*ColBuffSize, 2*ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * Wo, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
				SetNE16_OutPointer    (Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
				if (job_counter > 1) {
					NE16_BARRIER();
					pi_cl_sem_inc(Semaphores[1], 1);
				}

				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;

		        }
			PosL += Sy * nBuffH;
		}
		NE16_BARRIER();
		NE16_SETPRIORITY_CORE();
	}
	gap_waitbarrier_cc();
}


void Ker_MM_Conv1DSmall_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
	int Trace = 0;
	unsigned short * In = (unsigned short *) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = 1, Sy = 1;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned short * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned short * __restrict__ ColBuff2 = ColBuff1 + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	if (CoreId == 0) {
		Semaphores[0] = pi_cl_sem_alloc();
		Semaphores[1] = pi_cl_sem_alloc();
	}
	gap_waitbarrier_cc();

	int LastGroupRem = (Wo % 9) % 3;
	int LastGroupH = (Wo % 9) / 3;
	int NextLastH = LastGroupRem==0?3:(LastGroupH?LastGroupH:3);
	int LastH = LastGroupRem?1:(LastGroupH?LastGroupH:3);
	int N_Groups = (Wo / 9) + ((LastGroupH)?1:0) + ((LastGroupRem)?1:0);
	if(Trace && (CoreId==0)) printf("N: %d  %d %d %d %d %d\n", Wo, N_Groups, LastGroupH, LastGroupRem, NextLastH, LastH);

	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	unsigned short PadValShort = (unsigned short) Arg->Pad_Val;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );


	for (int line=0; line<Ho; line++) {
		if (CoreId == 0) {
			pi_cl_sem_set(Semaphores[0], 0);
			pi_cl_sem_set(Semaphores[1], 2);
		}
		gap_waitbarrier_cc();

		unsigned short * __restrict__ ColBuff = ColBuff1;
		int PosC = -PadL;
		unsigned short *  pIn = In + W*InFeat*line*Sy;

		if (CoreId != 8) {

			/* Producer: Im2Col in 8 cores onto 2 pingpong buffers */
			for (int l=0; l<N_Groups; l++) {

				int nBuffH = (l == (N_Groups-2)) ? NextLastH : ( (l == (N_Groups-1)) ? LastH : 3);
				int nBuffW = ( (l == (N_Groups-1)) && LastGroupRem) ? LastGroupRem : 3;

				if (CoreId == 0)
					pi_cl_sem_dec(Semaphores[1]);
				gap_waitbarrier(0);

				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ZeroBufferShort(buff, ColBuffSize, PadValShort, PadValV2);
						}
					}
				}

				int InitPosC = PosC;
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
							int OffC = -Lb - Min(PosC, 0);
							FillBufferShort(pIn, buff, InFeat, W, Fx, 0, 1, 0, Lb, Rb, OffC );
						}
						PosC += Sx;
					}
				}
				gap_waitbarrier_cc();

				if (CoreId == 0)
					pi_cl_sem_inc(Semaphores[0], 1);

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
				gap_waitbarrier(0);
			}
		} else {
		        int * __restrict__ Bias = Arg->Bias;
		        unsigned char * __restrict__ Scale = Arg->Scale;
		        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

			unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
			int Mode16 = 1;
			int Nb_KI	= 2*ColBuffSize/16 + (2*ColBuffSize%16?1:0);
			int Rem_KI	= 2*ColBuffSize%16?2*ColBuffSize%16:16;
			int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
			int Rem_KO	= OutFeat%32?OutFeat%32:32;
			int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
			int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
			int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);

		        signed char * __restrict__ pOut = Arg->Out + Wo*OutFeat*line*OutBytes;
                        unsigned int Gen_Cfg = Default_cfg;
                        if (!Arg->LastD0){
                                // Do not apply reduction if not last
                                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
                        }
                        if (!Arg->FirstD0){
                                Gen_Cfg |= SET_STREAMIN;
                        }
			NE16_SETPRIORITY_NE16();

			volatile int job_id;
			int job_counter = 0;
			int out_counter = 0;
			/* Consumer: Master core set the job and trigger NE16 on the prepared buffers */
			for (int l=0; l<N_Groups; l++) {

				int nBuffH = (l == (N_Groups-2)) ? NextLastH : ( (l == (N_Groups-1)) ? LastH : 3);
				int nBuffW = ( (l == (N_Groups-1)) && LastGroupRem) ? LastGroupRem : 3;
				int RemH = (nBuffH == 3)?0:nBuffH ;
				int RemW = (nBuffW == 3)?0:nBuffW ;

				/* Im2Col */
				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							ZeroBufferShort(buff, ColBuffSize, PadValShort, PadValV2);
						}
					}
				}

				for (int buffH=0; buffH<nBuffH; buffH++) {
					for (int buffW=0; buffW<nBuffW; buffW++) {
						if (CoreId == (3*buffH + buffW)) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
							int OffC = -Lb - Min(PosC, 0);
							FillBufferShort(pIn, buff, InFeat, W, Fx, 0, 1, 0, Lb, Rb, OffC );
						}
						PosC += Sx;
					}
				}
				gap_waitbarrier_cc();

				if (Trace) {
					printf("Master %31s -->", "Indexes"); for(int i=0; i<ColBuffSize; i++) printf("%6d, ", i); printf("\n"); 
					for (int buffH=0; buffH<nBuffH; buffH++) {
						for (int buffW=0; buffW<nBuffW; buffW++) {
							unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
							printf("Master %x colbuff: %d (SIZE: %3d) -->", buff, 3*buffH + buffW, ColBuffSize); for(int i=0; i<ColBuffSize; i++) printf("%6d, ", buff[i]); printf("\n");
						}
					}
					printf("\n");
					printf("ColBuff: %x Output: [%d] (%dx%d) (%dx%d) %x\n", ColBuff, out_counter, nBuffH, nBuffW, RemH, RemW, pOut);
					out_counter += nBuffH * nBuffW;
				}

				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Default_cfg);
					SetNE16_Strides       (2*ColBuffSize, 2*ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
				SetNE16_OutPointer    (pOut);

				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);

				/* Wait the producer finished */
				pi_cl_sem_dec(Semaphores[0]);

				if (job_counter > 1) {
					NE16_BARRIER();
					pi_cl_sem_inc(Semaphores[1], 1);
				}
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);

				pOut += nBuffH * nBuffW * OutFeat * OutBytes;

				ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
			}
			NE16_BARRIER();
			NE16_SETPRIORITY_CORE();
		}
		gap_waitbarrier_cc();
		if (Trace) printf("%d finished line %d\n", CoreId, line);
	}
}
#endif

/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv2DSmallv2_16a_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned short *__restrict__ In = (unsigned short *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned short * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned short * __restrict__ ColBuff2 = ColBuff1 + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	int LastH = (Ho % 3)?(Ho % 3):3;
	int LastW = (Wo % 3)?(Wo % 3):3;
	int N_H = Ho / 3 + ((Ho%3)?1:0);
	int N_W = Wo / 3 + ((Wo%3)?1:0);
	
	unsigned short * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
        unsigned short PadValShort = (unsigned short) Arg->Pad_Val;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = (signed char * __restrict__) Arg->Out;
        unsigned char * __restrict__ Scale = (unsigned char * __restrict__) Arg->Scale;
        unsigned char * __restrict__ ScaleN = (unsigned char * __restrict__) Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 1;
        int Nb_KI	= ((2*ColBuffSize)/16) + ((2*ColBuffSize)%16?1:0);
        int Rem_KI	= ((2*ColBuffSize)%16)?((2*ColBuffSize)%16):16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int l=0; l<N_H; l++) {
                int nBuffH = (l == (N_H-1))?LastH:3;
		int RemH = (l == (N_H-1))?LastH:0;

                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                int InitPosL = PosL;
                for (int c=0; c<N_W; c++) {
                        int nBuffW = (c == (N_W-1))?LastW:3;
			int RemW = (c == (N_W-1))?LastW:0;

                        int InitPosL = PosL;
                        int InitPosC = PosC;
                        if ((nBuffH * nBuffW) > CoreId) {
                                int buffH = CoreId / nBuffW;
                                int buffW = CoreId % nBuffW;
                                unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
                                ZeroBufferShort(buff, ColBuffSize, PadValShort, PadValV2);
                                PosL = InitPosL + buffH*Sy;
                                PosC = InitPosC + buffW*Sx;
                                int Tb = Max(PosL, 0), Db = Min(PosL+Fy, H);
                                int OffL = -Tb - Min(PosL, 0);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
                                int OffC = -Lb - Min(PosC, 0);
                                // printf("\t[%d %d] Core: %d, %d %d (%d %d) (%d %d)\n", l, c, CoreId, buffH, buffW, Tb, Db, Lb, Rb);
                                FillBufferShort(In, buff, InFeat, W, Fx, Tb, Db, OffL, Lb, Rb, OffC );
                                // printf("CoreId %d --> ", CoreId); for (int i=0; i<ColBuffSize; i++) printf("%d, ", buff[i]); printf("\n");
                        }
                        PosC = InitPosC + nBuffW*Sx;
                        PosL = InitPosL;

                        if (CoreId == 8) {
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d %d\n", 3*l, 3*l+(RemH?RemH:3), 3*c, 3*c+(RemW?RemW:3), nBuffH, nBuffW);
				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_Strides       (2*ColBuffSize, 2*ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * Wo, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
                                // printf("%d %d, %d\n", l, c, ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_OutPointer    (Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
                PosL += nBuffH*Sy;
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv2DSmallv2_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_16a_NE16(Arg, 0);
}

void Ker_MM_Conv2DSmallv2Seq_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_16a_NE16(Arg, 1);
}


/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv2DSmallv2_DxDy_16a_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned short *__restrict__ In = (unsigned short *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx, Dx = Arg->Dx;
	int Fy = Arg->Fy, Sy = Arg->Sy, Dy = Arg->Dy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned short * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned short * __restrict__ ColBuff2 = ColBuff1 + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	int LastH = (Ho % 3)?(Ho % 3):3;
	int LastW = (Wo % 3)?(Wo % 3):3;
	int N_H = Ho / 3 + ((Ho%3)?1:0);
	int N_W = Wo / 3 + ((Wo%3)?1:0);
	
	unsigned short * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
        unsigned short PadValShort = (unsigned short) Arg->Pad_Val;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );

	int DFx = Dx*(Fx-1)+1;
	int DFy = Dy*(Fy-1)+1;
	int InvDx = ((1<<10)+Dx-1)/Dx;
	int InvDy = ((1<<10)+Dy-1)/Dy;

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = (signed char * __restrict__) Arg->Out;
        unsigned char * __restrict__ Scale = (unsigned char * __restrict__) Arg->Scale;
        unsigned char * __restrict__ ScaleN = (unsigned char * __restrict__) Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 1;
        int Nb_KI	= ((2*ColBuffSize)/16) + ((2*ColBuffSize)%16?1:0);
        int Rem_KI	= ((2*ColBuffSize)%16)?((2*ColBuffSize)%16):16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int l=0; l<N_H; l++) {
                int nBuffH = (l == (N_H-1))?LastH:3;
		int RemH = (l == (N_H-1))?LastH:0;

                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                int InitPosL = PosL;
                for (int c=0; c<N_W; c++) {
                        int nBuffW = (c == (N_W-1))?LastW:3;
			int RemW = (c == (N_W-1))?LastW:0;

                        int InitPosL = PosL;
                        int InitPosC = PosC;
                        if ((nBuffH * nBuffW) > CoreId) {
                                int buffH = CoreId / nBuffW;
                                int buffW = CoreId % nBuffW;
                                unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
                                PosL = InitPosL + buffH*Sy;
                                PosC = InitPosC + buffW*Sx;
                                // printf("\t[%d %d] Core: %d, %d %d (%d %d) - %d\n", l, c, CoreId, buffH, buffW, PosL, PosC, (3*l + buffH)*Wo + 3*c + buffW);
                                int Tb = Max(PosL, 0), Db = Min(PosL+DFy, H);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+DFx, W);
                                int OffLBuffY = (Tb==0)?Max(0, gap_mulsN(-PosL+Dy-1, InvDy, 10)):0;
                                int OffLInY = OffLBuffY?(Dy*OffLBuffY+PosL):0;
                                int OffCBuffX = (Lb==0)?Max(0, gap_mulsN(-PosC+Dx-1, InvDx, 10)):0;
                                int OffCInX = OffCBuffX?(Dx*OffCBuffX+PosC):0;
                                int IterY = gap_mulsN(Db-Tb-1, InvDy, 10) + 1;
                                int IterX = gap_mulsN(Rb-Lb-1, InvDx, 10) + 1;
                                ZeroBufferShort(buff, ColBuffSize, PadValShort, PadValV2);
                                for (int f=0; f<InFeat; f++) {
                                        for (int j=0; j<IterY; j++) {
                                                for (int i=0; i<IterX; i++) {
                                                        buff[(j+OffLBuffY)*InFeat*Fx + (i+OffCBuffX)*InFeat + f] = In[(Tb+j*Dy+OffLInY)*W*InFeat + (Lb+i*Dx+OffCInX)*InFeat + f];
                                                }
                                        }
                                }
                        }
                        PosC = InitPosC + nBuffW*Sx;
                        PosL = InitPosL;

                        if (CoreId == 8) {
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d %d\n", 3*l, 3*l+(RemH?RemH:3), 3*c, 3*c+(RemW?RemW:3), nBuffH, nBuffW);
				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_Strides       (2*ColBuffSize, 2*ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * Wo, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
                                // printf("%d %d, %d\n", l, c, ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_OutPointer    (Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
                PosL += nBuffH*Sy;
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv2DSmallv2_DxDy_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_DxDy_16a_NE16(Arg, 0);
}

void Ker_MM_Conv2DSmallv2Seq_DxDy_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv2DSmallv2_DxDy_16a_NE16(Arg, 1);
}


/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv1DSmallv2_16a_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned short *__restrict__ In = (unsigned short *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = 1, Sy = 1;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned short * __restrict__ ColBuff1 = (unsigned short * __restrict__) Arg->ColBuff;
        unsigned short * __restrict__ ColBuff2 = ColBuff1 + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

        int LastWBuffs = Wo % 9;
	int NextLastW = LastWBuffs?(3 * (LastWBuffs / 3)):0;
	int LastW     = (LastWBuffs % 3)?(LastWBuffs % 3):0;
	int N_W = Wo / 9 + (NextLastW?1:0) + (LastW?1:0);
        // if (CoreId==0) printf("N_W = %d %d %d\n", N_W, NextLastW, LastW);

	unsigned short * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = 0;
	unsigned short PadValShort = (unsigned short) Arg->Pad_Val;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = (signed char * __restrict__) Arg->Out;
        unsigned char * __restrict__ Scale = (unsigned char * __restrict__) Arg->Scale;
        unsigned char * __restrict__ ScaleN = (unsigned char * __restrict__) Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 1;
        int Nb_KI	= ((2*ColBuffSize)/16) + ((2*ColBuffSize)%16?1:0);
        int Rem_KI	= ((2*ColBuffSize)%16)?((2*ColBuffSize)%16):16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int ho=0; ho<Ho; ho++) {
	        signed char * __restrict__ pOut = Arg->Out + ho*Wo*OutFeat*OutBytes;
                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                for (int c=0; c<N_W; c++) {
                        int nBuffW = ((c == (N_W-1)) && LastW)?LastW:(
                                     ((c == (N_W-2)) && NextLastW)?NextLastW:
                                     9);
                        // if (CoreId == 0) printf("%d: %d\n", c, nBuffW);

                        int InitPosC = PosC;
                        if ((nBuffW) > CoreId) {
                                unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(CoreId);
                                PosC = PosC + CoreId*Sx;
                                int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, W);
                                int OffC = -Lb - Min(PosC, 0);
                                int PadBefore = OffC > 0;
                                int PadAfter = (Lb + Fx) > W;
                                if (PadBefore) ZeroBufferShort(buff, OffC*InFeat, PadValShort, PadValV2);
                                if (PadAfter)  ZeroBufferShort(buff+InFeat*(Rb-Lb), (Fx-Rb+Lb)*InFeat, PadValShort, PadValV2);
                                // printf("[Core%d] %4d %4d %4d %4d %4d\n", CoreId, OffC, Lb, Rb, PadBefore, PadAfter);
                                CopySeq((char *) (buff + (Lb+OffC)*InFeat), (char *) (In + W*ho*InFeat + Lb*InFeat), 2*(Rb-Lb)*InFeat);
                                // if (CoreId == 0) {
                                // printf("[%d]", CoreId); for (int i=0; i<ColBuffSize; i++) printf("%6d, ", buff[i]); printf("\n");
                                // }
                        }
                        PosC = InitPosC + nBuffW*Sx;

                        if (CoreId == 8) {
                                int RemH = (nBuffW!=9)?((nBuffW<3)?1:(nBuffW / 3)):0;
                                int RemW = (nBuffW!=9)?(nBuffW % 3):0;
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d (%d %d)\n", ho, ho+1, 9*c, 9*c+(3*(RemH?RemH:3) + (RemW?RemW:3)), nBuffW, RemH, RemW);
                                if (job_counter++ < 2) {
                                        // load configuration for the layer
                                        SetNE16_WeightsPointer(Filter);
                                        SetNE16_BiasPointer   (Bias);
                                        SetNE16_ScalePointer  (Scale);
                                        SetNE16_ScaleNPointer (ScaleN);
                                        SetNE16_WOffset       (Arg->W_Offset);
                                        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                        SetNE16_GenConfig     (Gen_Cfg);
                                        SetNE16_Strides       (2*ColBuffSize, 2*ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                               Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
                                                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                }
                                SetNE16_InPointer     (ColBuff);
                                SetNE16_OutPointer    (pOut);
                                SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                                pOut += nBuffW * OutFeat * OutBytes;
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv1DSmallv2_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv1DSmallv2_16a_NE16(Arg, 0);
}

void Ker_MM_Conv1DSmallv2Seq_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv1DSmallv2_16a_NE16(Arg, 1);
}


/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_Conv1DSmallv2_DxDy_16a_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned short *__restrict__ In = (unsigned short *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx, Dx = Arg->Dx;
	int Fy = 1, Sy = 1;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned short * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned short * __restrict__ ColBuff2 = ColBuff1 + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

        int LastWBuffs = Wo % 9;
	int NextLastW = LastWBuffs?(3 * (LastWBuffs / 3)):0;
	int LastW     = (LastWBuffs % 3)?(LastWBuffs % 3):0;
	int N_W = Wo / 9 + (NextLastW?1:0) + (LastW?1:0);
        // if (CoreId==0) printf("N_W = %d %d %d\n", N_W, NextLastW, LastW);

	unsigned short * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = 0;
        unsigned short PadValShort = (unsigned short) Arg->Pad_Val;
	int PadValV2 = (int) ((PadValShort << 16) | PadValShort );


	int DFx = Dx*(Fx-1)+1;
	int InvDx = ((1<<10)+Dx-1)/Dx;

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = (signed char * __restrict__) Arg->Out;
        unsigned char * __restrict__ Scale = (unsigned char * __restrict__) Arg->Scale;
        unsigned char * __restrict__ ScaleN = (unsigned char * __restrict__) Arg->ScaleN;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 1;
        int Nb_KI	= ((2*ColBuffSize)/16) + ((2*ColBuffSize)%16?1:0);
        int Rem_KI	= ((2*ColBuffSize)%16)?((2*ColBuffSize)%16):16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int ho=0; ho<Ho; ho++) {
	        signed char * __restrict__ pOut = Arg->Out + ho*Wo*OutFeat*OutBytes;
	        unsigned short * pIn = In + ho*W*InFeat;
                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                for (int c=0; c<N_W; c++) {
                        int nBuffW = ((c == (N_W-1)) && LastW)?LastW:(
                                     ((c == (N_W-2)) && NextLastW)?NextLastW:
                                     9);

                        int InitPosC = PosC;
                        if ((nBuffW) > CoreId) {
                                unsigned short * __restrict__ buff = ColBuff + ColBuffSize*(CoreId);
                                PosC = PosC + CoreId*Sx;
                                ZeroBufferShort(buff, ColBuffSize, PadValShort, PadValV2);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+DFx, W);
                                int OffCBuffX = (Lb==0)?Max(0, gap_mulsN(-PosC+Dx-1, InvDx, 10)):0;
                                int OffCInX = OffCBuffX?(Dx*OffCBuffX+PosC):0;
                                int IterX = gap_mulsN(Rb-Lb-1, InvDx, 10) + 1;
                                for (int f=0; f<InFeat; f++) {
                                        for (int i=0; i<IterX; i++) {
                                                buff[(i+OffCBuffX)*InFeat + f] = pIn[(Lb+i*Dx+OffCInX)*InFeat + f];
                                        }
                                }
                        }
                        PosC = InitPosC + nBuffW*Sx;

                        if (CoreId == 8) {
                                int RemH = (nBuffW!=9)?((nBuffW<3)?1:(nBuffW / 3)):0;
                                int RemW = (nBuffW!=9)?(nBuffW % 3):0;
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d (%d %d)\n", ho, ho+1, 9*c, 9*c+(3*(RemH?RemH:3) + (RemW?RemW:3)), nBuffW, RemH, RemW);
                                if (job_counter++ < 2) {
                                        // load configuration for the layer
                                        SetNE16_WeightsPointer(Filter);
                                        SetNE16_BiasPointer   (Bias);
                                        SetNE16_ScalePointer  (Scale);
                                        SetNE16_ScaleNPointer (ScaleN);
                                        SetNE16_WOffset       (Arg->W_Offset);
                                        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                        SetNE16_GenConfig     (Gen_Cfg);
                                        SetNE16_Strides       (2*ColBuffSize, 2*ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                               Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
                                                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                }
                                SetNE16_InPointer     (ColBuff);
                                SetNE16_OutPointer    (pOut);
                                SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                                pOut += nBuffW * OutFeat * OutBytes;
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_Conv1DSmallv2_DxDy_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_Conv1DSmallv2_DxDy_16a_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_Conv1DSmallv2Seq_DxDy_16a_NE16(
	KerConv_MM_NE16_T *Arg
	)

{
        __Ker_MM_Conv1DSmallv2_DxDy_16a_NE16(Arg, 1);
}

static inline void __attribute__((always_inline)) FillBufferTransposedConv2D(unsigned char * In, unsigned char * __restrict__ buff, int InFeat, int W, int Fx, int TbIn, int DbIn, int OffL, int Sy, int LbIn, int RbIn, int OffC, int Sx) {
	if (InFeat>=4) {
		for (int f=0; f<(InFeat/4); f++)
			for (int j=TbIn, jj=(OffL); j<DbIn; j++, jj+=Sy)
				for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
					((int *)(buff+(jj)*InFeat*Fx+(ii)*InFeat))[f] = ((int *)(In+j*W*InFeat + i*InFeat))[f];
		if (InFeat&0x2)
			for (int j=TbIn, jj=(OffL); j<DbIn; j++, jj+=Sy)
				for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
					((short int *)(buff+(jj)*InFeat*Fx+(ii)*InFeat))[InFeat/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat))[InFeat/2-1];
		if (InFeat&0x1)
			for (int j=TbIn, jj=(OffL); j<DbIn; j++, jj+=Sy)
				for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
					((signed char *)(buff+(jj)*InFeat*Fx+(ii)*InFeat))[InFeat-1] = ((signed char *)(In+j*W*InFeat + i*InFeat))[InFeat-1];
	} else if (InFeat>=2) {
		if (InFeat&0x2)
			for (int j=TbIn, jj=(OffL); j<DbIn; j++, jj+=Sy)
				for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
					((short int *)(buff+(jj)*InFeat*Fx+(ii)*InFeat))[InFeat/2-1] = ((short int *)(In+j*W*InFeat + i*InFeat))[InFeat/2-1];
		if (InFeat&0x1)
			for (int j=TbIn, jj=(OffL); j<DbIn; j++, jj+=Sy)
				for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
					((signed char *)(buff+(jj)*InFeat*Fx+(ii)*InFeat))[InFeat-1] = ((signed char *)(In+j*W*InFeat + i*InFeat))[InFeat-1];
	} else //if (InFeat>0)
                for (int j=TbIn, jj=(OffL); j<DbIn; j++, jj+=Sy)
                        for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx) {
				buff[(jj)*InFeat*Fx+(ii)*InFeat] = In[j*W*InFeat + i*InFeat ];
			}
}

static inline void __attribute__((always_inline)) FillBufferTransposedConv1D(unsigned char * In, unsigned char * __restrict__ buff, int InFeat, int W, int Fx, int LbIn, int RbIn, int OffC, int Sx) {
	if (InFeat>=4) {
		for (int f=0; f<(InFeat/4); f++)
                        for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
                                ((int *)(buff+(ii)*InFeat))[f] = ((int *)(In+i*InFeat))[f];
		if (InFeat&0x2)
                        for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
                                ((short int *)(buff+(ii)*InFeat))[InFeat/2-1] = ((short int *)(In+i*InFeat))[InFeat/2-1];
		if (InFeat&0x1)
                        for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
                                ((signed char *)(buff+(ii)*InFeat))[InFeat-1] = ((signed char *)(In+i*InFeat))[InFeat-1];
	} else if (InFeat>=2) {
		if (InFeat&0x2)
                        for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
                                ((short int *)(buff+(ii)*InFeat))[InFeat/2-1] = ((short int *)(In+i*InFeat))[InFeat/2-1];
		if (InFeat&0x1)
                        for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx)
                                ((signed char *)(buff+(ii)*InFeat))[InFeat-1] = ((signed char *)(In+i*InFeat))[InFeat-1];
	} else //if (InFeat>0)
                for (int i=LbIn, ii=(OffC); i<RbIn; i++, ii+=Sx) 
                        buff[(ii)*InFeat] = In[i*InFeat];
}


/* Transpose conv derived from __Ker_MM_Conv2DSmallv2_NE16 */
static inline void __attribute__((always_inline)) __Ker_MM_TransposedConv2D_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = Arg->Fy, Sy = Arg->Sy;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

	int LastH = (Ho % 3)?(Ho % 3):3;
	int LastW = (Wo % 3)?(Wo % 3):3;
	int N_H = Ho / 3 + ((Ho%3)?1:0);
	int N_W = Wo / 3 + ((Wo%3)?1:0);
	
	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	int PosL = (Arg->Orientation==0) ? (Arg->FirstTile?(-PadT):0) : (-PadT);
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

        int InternalW = (W-1)*Sx + 1;
        int InternalH = (H-1)*Sy + 1;

	int InvSx = ((1<<Prec)+Sx-1)/Sx;
	int InvSy = ((1<<Prec)+Sy-1)/Sy;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 0;
        int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
        int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int l=0; l<N_H; l++) {
                int nBuffH = (l == (N_H-1))?LastH:3;
		int RemH = (l == (N_H-1))?LastH:0;

                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                int InitPosL = PosL;
                for (int c=0; c<N_W; c++) {
                        int nBuffW = (c == (N_W-1))?LastW:3;
			int RemW = (c == (N_W-1))?LastW:0;

                        int InitPosL = PosL;
                        int InitPosC = PosC;
                        if ((nBuffH * nBuffW) > CoreId) {
                                int buffH = CoreId / nBuffW;
                                int buffW = CoreId % nBuffW;
                                unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(3*buffH + buffW);
                                ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
                                PosL = InitPosL + buffH;
                                PosC = InitPosC + buffW;
                                int Tb = Max(PosL, 0), Db = Min(PosL+Fy, InternalH);
                                int TbIn = gap_mulsN(Tb+Sy-1, InvSy, Prec), DbIn = gap_mulsN(Db+Sy-1, InvSy, Prec);
                                int OffL = TbIn*Sy - Tb - Min(PosL, 0);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, InternalW);
                                int LbIn = gap_mulsN(Lb+Sx-1, InvSx, Prec), RbIn = gap_mulsN(Rb+Sx-1, InvSx, Prec);
                                int OffC = LbIn*Sx - Lb - Min(PosC, 0);
                                // printf("\t[%d %d] Core: %d, %d %d (%d %d) (%d %d)\n", l, c, CoreId, buffH, buffW, Tb, Db, Lb, Rb);
                                FillBufferTransposedConv2D(In, buff, InFeat, W, Fx, TbIn, DbIn, OffL, Sy, LbIn, RbIn, OffC, Sx);
                                // printf("CoreId %d --> ", CoreId); for (int i=0; i<ColBuffSize; i++) printf("%d, ", buff[i]); printf("\n");
                        }
                        PosC = InitPosC + nBuffW;
                        PosL = InitPosL;

                        if (CoreId == 8) {
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d %d\n", 3*l, 3*l+(RemH?RemH:3), 3*c, 3*c+(RemW?RemW:3), nBuffH, nBuffW);
				if (job_counter++ < 2) {
					// load configuration for the layer
					SetNE16_WeightsPointer(Filter);
					SetNE16_BiasPointer   (Bias);
					SetNE16_ScalePointer  (Scale);
					SetNE16_ScaleNPointer (ScaleN);
					SetNE16_WOffset       (Arg->W_Offset);
					SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
					SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
					SetNE16_GenConfig     (Gen_Cfg);
					SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
							       Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * Wo, // Out_D0, Out_D1, Out_D2
				                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
					SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
				}
				SetNE16_InPointer     (ColBuff);
                                // printf("%d %d, %d\n", l, c, ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_OutPointer    (Out + ((l*3*Wo+c*3)*OutFeat)*OutBytes);
				SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
                PosL += nBuffH;
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_TransposedConv2D_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_TransposedConv2D_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_TransposedConv2DSeq_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_TransposedConv2D_NE16(Arg, 1);
}



/* In v2 there is a better version of the im2col and synchronization */
static inline void __attribute__((always_inline)) __Ker_MM_TransposedConv1D_NE16(
	KerConv_MM_NE16_T *Arg,
        int Sequential
	)

{
	int Trace = 0;
	unsigned char *__restrict__ In = (unsigned char *__restrict__) Arg->In;
	int W = Arg->Tile_InW, H = Arg->Tile_InH;
	unsigned char *__restrict__ Filter = (unsigned char *__restrict__) Arg->Filter;
	int Fx = Arg->Fx, Sx = Arg->Sx;
	int Fy = 1, Sy = 1;
	int FS = Fx*Fy;

	int InFeat = Arg->Tile_InFeat, OutFeat = Arg->Tile_OutFeat;
	/* ColBuff must be large enough to accomodate Align(Fx*InFeat, 8) elements */
	unsigned int ColBuffSize = InFeat*Fx*Fy;

        unsigned char * __restrict__ ColBuff1 = Arg->ColBuff;
        unsigned char * __restrict__ ColBuff2 = Arg->ColBuff + 9*ColBuffSize;
	int Wo = Arg->Tile_OutW, Ho = Arg->Tile_OutH;
	unsigned int * Semaphores = Arg->Semaphores;

	unsigned int CoreId = gap_coreid();

        int LastWBuffs = Wo % 9;
	int NextLastW = LastWBuffs?(3 * (LastWBuffs / 3)):0;
	int LastW     = (LastWBuffs % 3)?(LastWBuffs % 3):0;
	int N_W = Wo / 9 + (NextLastW?1:0) + (LastW?1:0);
        // if (CoreId==0) printf("N_W = %d %d %d\n", N_W, NextLastW, LastW);

	unsigned char * __restrict__ ColBuff = ColBuff1;
	int PadL = Arg->Pad[0], PadT = Arg->Pad[2];
	unsigned char PadValChar = (unsigned char) Arg->Pad_Val;
	int PadValV4 = (int) ((PadValChar << 24) | (PadValChar << 16) | (PadValChar << 8) | PadValChar);
	short int PadValV2 = (short int) ((PadValChar << 8) | PadValChar );

        int * __restrict__ Bias = Arg->Bias;
        signed char * __restrict__ Out = Arg->Out;
        unsigned char * __restrict__ Scale = Arg->Scale;
        unsigned char * __restrict__ ScaleN = Arg->ScaleN;

        int InternalW = (W-1)*Sx + 1;

	int InvSx = ((1<<Prec)+Sx-1)/Sx;

        unsigned int Default_cfg = Arg->Default_NE16_Job_Cfg;
        int Mode16 = 0;
        int Nb_KI	= ColBuffSize/16 + (ColBuffSize%16?1:0);
        int Rem_KI	= ColBuffSize%16?ColBuffSize%16:16;
        int Nb_KO	= OutFeat/32 + (OutFeat%32?1:0);
        int Rem_KO	= OutFeat%32?OutFeat%32:32;
        int QuantBitsFlag = (Default_cfg >> NE16_SHIFT_QUANT_BITS) & NE16_MASK_QUANT_BITS;
        int OutBytes	= (QuantBitsFlag==2)?4: ((QuantBitsFlag==1)?2:1);
        int Out_Stride0 = (QuantBitsFlag==2)?32:((QuantBitsFlag==1)?16:0);
        unsigned int Gen_Cfg = Default_cfg;
        if (!Arg->LastD0){
                // Do not apply reduction if not last
                Gen_Cfg = (Gen_Cfg & RESET_QUANTOUT) | (NE16_MASK_QUANT_NORECT << NE16_SHIFT_QUANT_NORECT);
        }
        if (!Arg->FirstD0){
                Gen_Cfg |= SET_STREAMIN;
        }

        if (CoreId == 8) NE16_SETPRIORITY_NE16();

        volatile int job_id;
        int job_counter = 0;

        for (int ho=0; ho<Ho; ho++) {
	        signed char * __restrict__ pOut = Arg->Out + ho*Wo*OutFeat*OutBytes;
                int PosC = (Arg->Orientation==1) ? (Arg->FirstTile?(-PadL):0) : (-PadL);
                In = In + ho*W*InFeat;
                for (int c=0; c<N_W; c++) {
                        int nBuffW = ((c == (N_W-1)) && LastW)?LastW:(
                                     ((c == (N_W-2)) && NextLastW)?NextLastW:
                                     9);

                        int InitPosC = PosC;
                        if ((nBuffW) > CoreId) {
                                unsigned char * __restrict__ buff = ColBuff + ColBuffSize*(CoreId);
                                PosC = PosC + CoreId;
                                ZeroBuffer(buff, ColBuffSize, PadValChar, PadValV2, PadValV4);
                                int Lb = Max(PosC, 0), Rb = Min(PosC+Fx, InternalW);
                                int LbIn = gap_mulsN(Lb+Sx-1, InvSx, Prec), RbIn = gap_mulsN(Rb+Sx-1, InvSx, Prec);
                                int OffC = LbIn*Sx  -Lb - Min(PosC, 0);
                                // printf("[Core%d] %4d %4d %4d %4d %4d\n", CoreId, OffC, Lb, Rb, PadBefore, PadAfter);
                                FillBufferTransposedConv1D(In, buff, InFeat, W, Fx, LbIn, RbIn, OffC, Sx);
                        }
                        PosC = InitPosC + nBuffW;

                        if (CoreId == 8) {
                                int RemH = (nBuffW!=9)?((nBuffW<3)?1:(nBuffW / 3)):0;
                                int RemW = (nBuffW!=9)?(nBuffW % 3):0;
                                // printf("Out [(%3d %3d) (%3d %3d)] -> %d (%d %d)\n", ho, ho+1, 9*c, 9*c+(3*(RemH?RemH:3) + (RemW?RemW:3)), nBuffW, RemH, RemW);
                                if (job_counter++ < 2) {
                                        // load configuration for the layer
                                        SetNE16_WeightsPointer(Filter);
                                        SetNE16_BiasPointer   (Bias);
                                        SetNE16_ScalePointer  (Scale);
                                        SetNE16_ScaleNPointer (ScaleN);
                                        SetNE16_WOffset       (Arg->W_Offset);
                                        SetNE16_ConfigPad     ((v4s) {0, 0, 0, 0}, 0);
                                        SetNE16_ConfigFMask   ((v4s) {0, 0, 0, 0});
                                        SetNE16_GenConfig     (Gen_Cfg);
                                        SetNE16_Strides       (ColBuffSize, ColBuffSize*3, 0, 				 // In_D0, In_D1, In_D2 - unused
                                                               Out_Stride0, OutBytes * OutFeat, OutBytes * OutFeat * 3, // Out_D0, Out_D1, Out_D2
                                                               (Mode16?1:2)*Arg->Qw, Nb_KI*(Mode16?1:2)*Arg->Qw, 0);				 // Weights_D0, Weights_D1, Weights_D2
                                        SetNE16_Dim           (Nb_KI, Nb_KO, 1, 1);
                                }
                                SetNE16_InPointer     (ColBuff);
                                SetNE16_OutPointer    (pOut);
                                SetNE16_Reminders     (RemW, RemH, Rem_KI, Rem_KO, RemW, RemH);
                                pOut += nBuffW * OutFeat * OutBytes;
                        }
                        gap_waitbarrier_cc();

                        if (CoreId == 8) {
                                if (!Sequential && job_counter > 1) NE16_BARRIER();
				// commit and trigger NE16 computation
				NE16_WRITE_CMD(NE16_COMMIT_AND_TRIGGER, NE16_TRIGGER_CMD);
                                if (Sequential) NE16_BARRIER();
                        }
                        gap_waitbarrier_cc();
			if (!Sequential) ColBuff = (ColBuff==ColBuff1)?ColBuff2:ColBuff1;
                }
        }
        if (!Sequential) {
                if (CoreId == 8) NE16_BARRIER();
        }
}

void Ker_MM_TransposedConv1D_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_TransposedConv1D_NE16(Arg, 0);
}

/* In Seq versions you have the im2col preparation and NE16 job not overlapping (less memory usage and LESS POWER CONSUMPTION !!!!) */
void Ker_MM_TransposedConv1DSeq_NE16(
	KerConv_MM_NE16_T *Arg
	)
{
        __Ker_MM_TransposedConv1D_NE16(Arg, 1);
}


#pragma GCC diagnostic pop