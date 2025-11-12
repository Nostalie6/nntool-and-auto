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

void MelFilterBank_f32(MelFilterBank_T *Arg)
{
        unsigned int i, j, k;

        float *__restrict__ FramePower = (float *__restrict__) Arg->FramePower;
        float *__restrict__ Mel_Spectr = (float *__restrict__) Arg->MelSpectr;
        float *__restrict__ Mel_Coeffs = (float *__restrict__) Arg->Mel_Coeffs;
        fbank_type_t *__restrict__ Mel_FilterBank = (fbank_type_t *__restrict__) Arg->Mel_FilterBank;
        unsigned int               Mel_NBanks     = (unsigned int) Arg->Mel_NBanks;

        unsigned int Chunk, First, Last, CoreId=gap_coreid();
        //Chunk = ChunkSize(Mel_NBanks);
        //First = CoreId*Chunk; Last = Min(First + Chunk, Mel_NBanks);
        //for (i=First; i<(unsigned int)Last; i++) {

        First = CoreId; int nb_cores = gap_ncore();
        for (i=First; i< Mel_NBanks; i+=nb_cores) {
                float Coeff = 0;
                int Base = Mel_FilterBank[i].Base;
                int NonZeroItems = Mel_FilterBank[i].Items;
                for (k=0, j=Mel_FilterBank[i].Start; k<(unsigned int) NonZeroItems; j++, k++){
                        Coeff = Coeff + Mel_Coeffs[Base+k]*FramePower[j];
                }
                Mel_Spectr[i] = Coeff; // Avoid 0s for log
        }
        gap_waitbarrier(0);
        DumpNpArrayF("out_melfilterbank", float, Mel_Spectr, Mel_NBanks);
}
