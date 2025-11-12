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

void DctTypeII_f32(DCT_Arg_T *Args)
{
        unsigned int i,k;
        float * in_dct   = (float * __restrict__ ) Args->Data;
        float * FeatList = (float * __restrict__ ) Args->FeatList;
        float * DCTCoeff = (float * __restrict__) Args->DCTCoeff;
        unsigned int NDCT  = (unsigned int) Args->NDct;
        unsigned int NInputs = (unsigned int) Args->NInputs;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();

        // last dct stage
        Chunk = ChunkSize(NDCT);
        First = CoreId*Chunk; Last = Min(First + Chunk, NDCT);
        for (k=First; k<Last; k++) {
                float Acc = 0;
                for (i=0; i<NInputs/2; i++){
                        Acc += in_dct[2*i]   * DCTCoeff[2*i  +k*NInputs];
                        Acc += in_dct[2*i+1] * DCTCoeff[2*i+1+k*NInputs];
                }
                if (NInputs&0x1) Acc += in_dct[NInputs-1] * DCTCoeff[NInputs-1];
                FeatList[k] = Acc;
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_dct_ii", float, FeatList, NDCT)
}
