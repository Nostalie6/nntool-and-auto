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


void DctTypeII_Fix16(DCT_Arg_T *Args)
{
        unsigned int i,k;
        v2s * in_dct   = (v2s * __restrict__ ) Args->Data;
        short int * DCTCoeff = (short int * __restrict__) Args->DCTCoeff;
        short int * FeatList = (short int * __restrict__ ) Args->FeatList;
        unsigned int NDCT  = (unsigned int) Args->NDct;
        unsigned int NInputs = (unsigned int) Args->NInputs;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();

        // last dct stage
        Chunk = ChunkSize(NDCT);
        First = CoreId*Chunk; Last = Min(First + Chunk, NDCT);
        for (k=First; k<Last; k++) {
                int Acc = 0;
                v2s *DCT_Table = (v2s *) &DCTCoeff[k*NInputs];
                for (i=0; i<NInputs/4; i++){
                        Acc = gap_sumdotp2(in_dct[2*i],   DCT_Table[2*i],   Acc);
                        Acc = gap_sumdotp2(in_dct[2*i+1], DCT_Table[2*i+1], Acc);
                }
                for (i=NInputs/4*4; i<NInputs; i++) Acc += ((short int *) in_dct)[i] * ((short int *) DCTCoeff)[k*NInputs+i];
                FeatList[k] = (short int) gap_clip(AT_NORM(Acc, 14), 15);
        }
        gap_waitbarrier(0);
        DumpNpArray("out_dct_ii", short int, FeatList, NDCT)
}
