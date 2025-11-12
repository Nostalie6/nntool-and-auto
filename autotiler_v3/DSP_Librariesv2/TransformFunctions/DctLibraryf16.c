#include "at_api.h"
#include "DspLib.h"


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

void DctTypeII_f16(DCT_Arg_T *Args)
{
        unsigned int i,k;
        v2h * in_dct  = (v2h * __restrict__ ) Args->Data;
        f16 * FeatList = (f16 * __restrict__ ) Args->FeatList;
        f16 * DCTCoeff = (f16 * __restrict__) Args->DCTCoeff;
        unsigned int NDCT  = (unsigned int) Args->NDct;
        unsigned int NInputs = (unsigned int) Args->NInputs;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();

        // last dct stage
        Chunk = ChunkSize(NDCT);
        First = CoreId*Chunk; Last = Min(First + Chunk, NDCT);
        for (k=First; k<Last; k++) {
                f16 Acc = 0;
                v2h *DCT_Table = (v2h *) &DCTCoeff[k*NInputs];
                for (i=0; i<NInputs/4; i++){
                        v2h A = in_dct[2*i]   * DCT_Table[2*i]; 
                        v2h B = in_dct[2*i+1] * DCT_Table[2*i+1]; 
                        Acc += A[0] + A[1] + B[0] + B[1];
                }
                for (i=NInputs/4*4; i<NInputs; i++) Acc += ((f16 *) in_dct)[i] * ((f16 *) DCTCoeff)[k*NInputs+i];
                FeatList[k] = Acc;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_dct_ii", f16, FeatList, NDCT)
}
