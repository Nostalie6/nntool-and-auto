
#include <stdint.h>
#include "at_api.h"
#include "DspFloatType.h"
#include "FloatDefines.h"

#ifndef DSP_LIB_H
#define DSP_LIB_H

#ifdef PRINTDEB
#define DumpNpArrayF(__name, __type, __arr, __nelem)            \
        if (CoreId==0) {                                        \
                printf("%s = np.array([\n\t", __name);          \
                for(int i=0; i< (int) __nelem ; i++)                 \
                        printf("%f, ", ((__type *) __arr)[i]);  \
                printf("])\n");                                 \
        }                                                       \
        gap_waitbarrier(0);                                     \

#define DumpNpArray(__name, __type, __arr, __nelem)             \
        if (CoreId==0) {                                        \
                printf("%s = np.array([\n\t", __name);          \
                for(int i=0; i< (int) __nelem ; i++)                 \
                        printf("%d, ", ((__type *) __arr)[i]);  \
                printf("])\n");                                 \
        }                                                       \
        gap_waitbarrier(0);                                     \

#else

#define DumpNpArrayF(__name, __type, __arr, __nelem)
#define DumpNpArray(__name, __type, __arr, __nelem)

#endif // PRINTDEB

typedef int cmplx __attribute__((vector_size (8)));

typedef struct fbank_type_ {
	unsigned short int Start;
	unsigned short int Items;
	unsigned short int Base;
} fbank_type_t;

/********************************************************************************************************************************************************************/
/****************** FFT Library  ************************************************************************************************************************************/
/********************************************************************************************************************************************************************/

/** @brief Template for twiddles and swap coefficients copy from L2 to shared L1.

Template for twiddles and swap coefficients copy from L2 to shared L1.

Should always be called before using one of the FFT routines when using it on the cluster, it will speedup operations.
All FFTs routines will also work safely if Twiddles and swap LUT are accessed directly in L2 memory.
*/
typedef struct {
        short int Nfft;                         /**< Size of the fft */
        short int Radix;                        /**< Radix of the fft, 2 or 4 */
        void      * __restrict__ Twiddles;      /**< Pointer to Twiddles in L2 */
        void      * __restrict__ RTwiddles;     /**< Pointer to RTwiddles in L2 */
        short int * __restrict__ SwapLUT;       /**< Pointer to Swap LUT table in L2 */
        void      * __restrict__ L1_Twiddles;   /**< Pointer to Twiddles copy in shared L1 */
        void      * __restrict__ L1_RTwiddles;  /**< Pointer to Twiddles copy in shared L1 */
        short int * __restrict__ L1_SwapLUT;    /**< Pointer to Swap LUT table copy in shared L1 */
} FFT_InstallArg_T;

extern void FFT_InstallTwiddlesAndSwapLUT(FFT_InstallArg_T *Arg, int format);
extern void RFFT_InstallTwiddlesAndSwapLUT(FFT_InstallArg_T *Arg, int format);

/** @brief Template for I,Q samples reordering (bit reverse to/from natural order)

Template for I,Q samples reordering (bit reverse to/from natural order)
*/
typedef struct {
        void *__restrict__ Data;        /**< Pointer to input data (I, Q) pairs, I and Q fixed point format */
        short *__restrict__ SwapTable;  /**< Pointer to lookup table for bit reverse to/from natural order reordering of Data */
        int Ni;                         /**< FFT dimension */
} SwapSamples_Arg_T;

typedef struct {
        void        *__restrict__ Data;         /**< Pointer to input data (I, Q) pairs, I and Q fixed point format */
        signed char *__restrict__ shift_fft;
        short       *__restrict__ SwapTable;    /**< Pointer to lookup table for bit reverse to/from natural order reordering of Data */
        int Ni;                                 /**< FFT dimension */
} SwapSamples_scal_Arg_T;

/* Sequential functions */
extern void SwapSamples_Seq_Fix16(short int *Data, short int *SwapTable, int Ni);
extern void SwapSamples_Seq_f16  (f16  *Data, short int *SwapTable, int Ni);
extern void SwapSamples_Seq_f16a (f16a *Data, short int *SwapTable, int Ni);
extern void SwapSamples_Seq_f32  (float *Data, short int *SwapTable, int Ni);

/* Parallel functions */
extern void SwapSamples_Par      (SwapSamples_Arg_T *Arg);
extern void SwapSamples_Par_f16  (SwapSamples_Arg_T *Arg);
extern void SwapSamples_Par_f16a (SwapSamples_Arg_T *Arg);
extern void SwapSamples_Par_f32  (SwapSamples_Arg_T *Arg);
extern void SwapSamples_Par_Fix32(SwapSamples_Arg_T *Arg);
extern void SwapSamples_scal     (SwapSamples_scal_Arg_T *Arg);

/** @brief Template for FFT/IFFT 1D on a complex input
****
Template for FFT/IFFT 1D on a complex input
*/

typedef struct {
	void * __restrict__ Data;	/**< Pointer to input data (I, Q) pairs, I and Q fixed point format */
	void * __restrict__ Twiddles;	/**< Pointer to fft twiddles (I, Q) pairs, I and Q fixed point Q15 */
	unsigned int N_fft;           /**< FFT dimension, has to be a power of 2 */
	unsigned int Inverse;         /**< FFT direction, direct or inverse */
} FFT_Arg_T;

typedef struct {
	void * __restrict__ Data;	    /**< Pointer to input data (I, Q) pairs, I and Q fixed point format */
	void * __restrict__ Twiddles;	    /**< Pointer to fft twiddles (I, Q) pairs, I and Q fixed point Q15 */
	unsigned int N_fft;               /**< FFT dimension, has to be a power of 2 */
	unsigned int Inverse;             /**< FFT direction, direct or inverse */
	signed char *__restrict__ shift_fft;
} FFT_scal_Arg_T;

/* Sequential functions */
extern void Radix4FFT_DIF_Seq_Fix16(signed short *__restrict__ Data, signed short *__restrict__ Twiddles, int N_fft, int Inverse);
extern void Radix4FFT_DIF_Seq_f16  (f16  *__restrict__ Data, f16  *__restrict__ Twiddles, int N_fft, int Inverse);
extern void Radix4FFT_DIF_Seq_f16a (f16a *__restrict__ Data, f16a *__restrict__ Twiddles, int N_fft, int Inverse);
extern void Radix4FFT_DIF_Seq_f32  (float *__restrict__ Data, float *__restrict__ Twiddles, int N_fft, int Inverse);

extern void Radix2FFT_DIF_Seq_Fix16(signed short *__restrict__ Data, signed short *__restrict__ Twiddles, int N_fft, int Inverse);
extern void Radix2FFT_DIF_Seq_f16  (f16  *__restrict__ Data, f16  *__restrict__ Twiddles, int N_fft, int Inverse);
extern void Radix2FFT_DIF_Seq_f16a (f16a *__restrict__ Data, f16a *__restrict__ Twiddles, int N_fft, int Inverse);
extern void Radix2FFT_DIF_Seq_f32  (float *__restrict__ Data, float *__restrict__ Twiddles, int N_fft, int Inverse);

/* Parallel functions */
extern void Radix4FFT_DIF_Par_Fix16     (FFT_Arg_T *Arg);
extern void Radix4FFT_DIF_Par_Fix32     (FFT_Arg_T *Arg);
extern void Radix4FFT_DIF_Par_f16       (FFT_Arg_T *Arg);
extern void Radix4FFT_DIF_Par_f16a      (FFT_Arg_T *Arg);
extern void Radix4FFT_DIF_Par_f32       (FFT_Arg_T *Arg);

extern void Radix2FFT_DIF_Par_Fix16_Fast(FFT_Arg_T *Arg);
extern void Radix2FFT_DIF_Par_Fix16     (FFT_Arg_T *Arg);
extern void Radix2FFT_DIF_Par_Fix32     (FFT_Arg_T *Arg);
extern void Radix2FFT_DIF_Par_Fix32_Scal(FFT_scal_Arg_T *Arg);
extern void Radix2FFT_DIF_Par_f16       (FFT_Arg_T *Arg);
extern void Radix2FFT_DIF_Par_f16a      (FFT_Arg_T *Arg);
extern void Radix2FFT_DIF_Par_f32       (FFT_Arg_T *Arg);

/** @brief Template for FFT/IFFT 1D on a real input
****
Template for FFT/IFFT 1D on a real input
*/
typedef struct {
	void  * __restrict__ Data;              /**< Pointer to input data (I, Q) pairs, I and Q fixed point format */
	void  * __restrict__ RFFT_Out;          /**< Pointer to output */
	void  * __restrict__ Twiddles;          /**< Pointer to fft twiddles */
	void  * __restrict__ RTwiddles;         /**< Pointer to rfft twiddles */
	short * __restrict__ SwapTable;         /**< Pointer to lookup table for bit reverse to/from natural order reordering of Data */
	unsigned int N_fft;                     /**< FFT dimension, has to be a power of 2 */
	unsigned int NFrames;                   /**< number of frames to process in caso of parseq versions */
	unsigned int FrameStride;               /**< In case of multi frames parseq it is the stride between two frames */
} RFFT_Arg_T;

typedef struct {
	void  * __restrict__ Data; /**< Pointer to input data (I, Q) pairs, I and Q fixed point format */
	void  * __restrict__ RFFT_Out; /**< Pointer to output */
	void  * __restrict__ Twiddles; /**< Pointer to fft twiddles */
	void  * __restrict__ RTwiddles; /**< Pointer to rfft twiddles */
	short * __restrict__ SwapTable;    /**< Pointer to lookup table for bit reverse to/from natural order reordering of Data */
	unsigned int N_fft;           /**< FFT dimension, has to be a power of 2 */
	unsigned int Inverse;         /**< FFT direction, direct or inverse */
	signed char *__restrict__ shift_fft;
	signed char *__restrict__ shift_rfft;
} RFFT_scal_Arg_T;

#define AT_DSP_PARSEQ_HEADER_RFFT(__TYPE, __FUN_NAME)                                       \
        __TYPE *__restrict__ Data = (__TYPE * __restrict__) Arg->Data;                  \
        __TYPE *__restrict__ RFFT_Out = (__TYPE * __restrict__) Arg->RFFT_Out;          \
        __TYPE *__restrict__ Twiddles = (__TYPE * __restrict__) Arg->Twiddles;          \
        __TYPE *__restrict__ RTwiddles = (__TYPE * __restrict__) Arg->RTwiddles;        \
        short *__restrict__ SwapTable = (short int *__restrict__) Arg->SwapTable;       \
        unsigned int N_fft = Arg->N_fft;                                                \
        unsigned int FrameStride = Arg->FrameStride;                                    \
        unsigned int NFrames = Arg->NFrames;                                            \
                                                                                        \
        int First, Last, Chunk, CoreId;                                                 \
        CoreId = gap_coreid();                                                          \
        Chunk = ChunkSize(NFrames);                                                     \
        First = CoreId*Chunk; Last = Min(First+Chunk, NFrames);                         \
                                                                                        \
        for (int ch=First; ch<Last; ch++) {                                             \
                __FUN_NAME(                                                             \
                        Data + FrameStride*ch,                                          \
                        RFFT_Out + (N_fft+2)*ch,                                        \
                        Twiddles,                                                       \
                        RTwiddles,                                                      \
                        SwapTable,                                                      \
                        N_fft                                                           \
                );                                                                      \
        }                                                                               \


/* Sequential functions */
extern void RFFT_DIF_Seq_Fix16(short int *Data, short int *RFFT_Out, short int *Twiddles, short int *RTwiddles, short int *SwapTable, int N_fft);
extern void RFFT_DIF_Seq_f16  (f16  *Data, f16  *RFFT_Out, f16  *Twiddles, f16  *RTwiddles, short int *SwapTable, int N_fft);
extern void RFFT_DIF_Seq_f16a (f16a *Data, f16a *RFFT_Out, f16a *Twiddles, f16a *RTwiddles, short int *SwapTable, int N_fft);
extern void RFFT_DIF_Seq_f32  (float *Data, float *RFFT_Out, float *Twiddles, float *RTwiddles, short int *SwapTable, int N_fft);

extern void IRFFT_DIF_Seq_Fix16(short int *Data, short int *RFFT_Out, short int *Twiddles, short int *RTwiddles, short int *SwapTable, int N_fft);
extern void IRFFT_DIF_Seq_f16  (f16  *Data, f16  *RFFT_Out, f16  *Twiddles, f16  *RTwiddles, short int *SwapTable, int N_fft);
extern void IRFFT_DIF_Seq_f16a (f16a *Data, f16a *RFFT_Out, f16a *Twiddles, f16a *RTwiddles, short int *SwapTable, int N_fft);
extern void IRFFT_DIF_Seq_f32  (float *Data, float *RFFT_Out, float *Twiddles, float *RTwiddles, short int *SwapTable, int N_fft);

/* Parallel functions */
extern void RFFT_DIF_Par_Fix16     (RFFT_Arg_T *Arg);
extern void RFFT_DIF_Par_Fix32_Scal(RFFT_scal_Arg_T *Arg);
extern void RFFT_DIF_Par_f16       (RFFT_Arg_T *Arg);
extern void RFFT_DIF_Par_f16a      (RFFT_Arg_T *Arg);
extern void RFFT_DIF_Par_f32       (RFFT_Arg_T *Arg);

extern void IRFFT_DIF_Par_Fix16(RFFT_Arg_T *Arg);
extern void IRFFT_DIF_Par_f16  (RFFT_Arg_T *Arg);
extern void IRFFT_DIF_Par_f16a (RFFT_Arg_T *Arg);
extern void IRFFT_DIF_Par_f32  (RFFT_Arg_T *Arg);

extern void RFFT_DIF_ParSeq_f32  (RFFT_Arg_T *Arg);
extern void RFFT_DIF_ParSeq_f16  (RFFT_Arg_T *Arg);
extern void RFFT_DIF_ParSeq_f16a (RFFT_Arg_T *Arg);

/********************************************************************************************************************************************************************/
/****************** DCT Functions ***********************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
        void * __restrict__ Data;     /**< Pointer to input data (I, Q) pairs, I and Q fixed point format */
        void * __restrict__ DCTCoeff; /**< Pointer to DCT twiddles (I, Q) pairs, I and Q fixed point Q15 */
        void * __restrict__ FeatList; /**< Pointer to Feature list  */
        short int NInputs;           /**< Number of inputs */
        short int NDct;           /**< DCT dimension, doesn't has to be a power of 2, must be <= NInputss */
} DCT_Arg_T;

extern void DctTypeII_f16(DCT_Arg_T *Args);
extern void DctTypeII_f16a(DCT_Arg_T *Args);
extern void DctTypeII_f32(DCT_Arg_T *Args);

/********************************************************************************************************************************************************************/
/****************** Cmplx Functions *********************************************************************************************************************************/
/********************************************************************************************************************************************************************/

#define AT_DSP_CPLX_PARSEQ_HEADER(__TYPE)                               \
        __TYPE *__restrict__ FrameIn   = (__TYPE*) Arg->FrameIn;        \
        __TYPE *__restrict__ FrameOut  = (__TYPE*) Arg->FrameOut;       \
        int               N            = Arg->N;                        \
        int               NFrames      = Arg->NFrames;                  \
                                                                        \
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();        \
        Chunk = ChunkSize(NFrames);                                     \
        First = CoreId*Chunk; Last = Min(First + Chunk, NFrames);       \

typedef struct {
        void *__restrict__ FrameIn;
        void *__restrict__ FrameOut;
        int N;
        int NFrames;
        short int ExtraQ;
        short int Input_QFormat;
        signed char *__restrict__ shift_fft;
} CmplxMag_T;

extern void CmplxMagSquared_Fix16(CmplxMag_T *Arg);
extern void CmplxMagSquared_Fix32_scal(CmplxMag_T *Arg);
extern void CmplxMagSquared_f32(CmplxMag_T *Arg);
extern void CmplxMagSquared_f16(CmplxMag_T *Arg);
extern void CmplxMagSquared_f16a(CmplxMag_T *Arg);

extern void CmplxMagSquaredSeq_f32(float * FrameIn, float *FrameOut, int N);
extern void CmplxMagSquaredSeq_f16(f16 * FrameIn, f16 *FrameOut, int N);
extern void CmplxMagSquaredSeq_f16a(f16a * FrameIn, f16a *FrameOut, int N);

extern void CmplxMagSquaredParSeq_f32(CmplxMag_T *Arg);
extern void CmplxMagSquaredParSeq_f16(CmplxMag_T *Arg);
extern void CmplxMagSquaredParSeq_f16a(CmplxMag_T *Arg);

extern void CmplxMag_Fix32(CmplxMag_T *Arg);
extern void CmplxMag_Fix32_scal(CmplxMag_T *Arg);
extern void CmplxMag_f32(CmplxMag_T *Arg);
extern void CmplxMag_f16(CmplxMag_T *Arg);
extern void CmplxMag_f16a(CmplxMag_T *Arg);

extern void CmplxMagParSeq_f32(CmplxMag_T *Arg);
extern void CmplxMagParSeq_f16(CmplxMag_T *Arg);
extern void CmplxMagParSeq_f16a(CmplxMag_T *Arg);

/********************************************************************************************************************************************************************/
/****************** Mfcc Basic Kern *********************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
        void *__restrict__ FramePower;
        void *__restrict__ MelSpectr;
        void *__restrict__ Mel_Coeffs;
        short int *__restrict__ Mel_FilterBank;
        short int Mel_NBanks;
} MelFilterBank_T;

extern void MelFilterBank_f32(MelFilterBank_T *Arg);
extern void MelFilterBank_f16(MelFilterBank_T *Arg);
extern void MelFilterBank_f16a(MelFilterBank_T *Arg);

/********************************************************************************************************************************************************************/
/****************** Preprocessing ***********************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
	void * __restrict__ Frame;
	void * __restrict__ Out;
	short int Prev;
	short int PreempFactor; 
	short int *Shift;
        short int QIn_FFT;
	int FrameSize;
	int maxin[8];
} PreEmphasis_T;

typedef struct {
        void * __restrict__ Frame;
        void * __restrict__ Out;
        float Prev;
        float PreempFactor;
        int FrameSize;
} PreEmphasisF_T;

extern void PreEmphasis(PreEmphasis_T *Arg);
extern void PreEmphasis_f32(PreEmphasisF_T *Arg);
extern void PreEmphasis_f16(PreEmphasisF_T *Arg);
extern void PreEmphasis_f16a(PreEmphasisF_T *Arg);

/********************************************************************************************************************************************************************/
/****************** Windowing ***************************************************************************************************************************************/
/********************************************************************************************************************************************************************/

#define AT_DSP_PREPROC_PARSEQ_HEADER(__TYPE)                            \
        __TYPE *__restrict__ Frame     = (__TYPE*) Arg->Frame;          \
        __TYPE *__restrict__ OutFrame  = (__TYPE*) Arg->OutFrame;       \
        __TYPE *__restrict__ Window    = (__TYPE*) Arg->Window;         \
        int               WinSize   = Arg->WinSize;                     \
        int               FrameSize = Arg->FrameSize;                   \
        int               FrameHop  = Arg->FrameHop;                    \
        int               NFrames   = Arg->NFrames;                     \
                                                                        \
        unsigned int i, Chunk, First, Last, CoreId=gap_coreid();        \
        Chunk = ChunkSize(NFrames);                                     \
        First = CoreId*Chunk; Last = Min(First + Chunk, NFrames);       \

typedef struct {
	void *__restrict__ Frame;
	void *__restrict__ OutFrame;
	void *__restrict__ Window;
	int FrameSize;
	int WinSize;
        int NFrames;
        int FrameHop;
} Windowing_T;

extern void ZeroPad_Fix16(Windowing_T *Arg);
extern void ZeroPad_Fix32(Windowing_T *Arg);
extern void ZeroPad_f16(Windowing_T *Arg);
extern void ZeroPad_f16a(Windowing_T *Arg);
extern void ZeroPad_f32(Windowing_T *Arg);

extern void ZeroPadParSeq_f16(Windowing_T *Arg);
extern void ZeroPadParSeq_f16a(Windowing_T *Arg);
extern void ZeroPadParSeq_f32(Windowing_T *Arg);


extern void ZeroPadCenter_Fix16(Windowing_T *Arg);
extern void ZeroPadCenter_Fix32(Windowing_T *Arg);
extern void ZeroPadCenter_f16(Windowing_T *Arg);
extern void ZeroPadCenter_f16a(Windowing_T *Arg);
extern void ZeroPadCenter_f32(Windowing_T *Arg);

extern void ZeroPadCenterParSeq_f16(Windowing_T *Arg);
extern void ZeroPadCenterParSeq_f16a(Windowing_T *Arg);
extern void ZeroPadCenterParSeq_f32(Windowing_T *Arg);

extern void InvWindowing_Fix16(Windowing_T *Arg);

extern void WindowingReal2Cmplx_Fix16(Windowing_T *Arg);
extern void WindowingReal2Cmplx_Fix32(Windowing_T *Arg);
extern void WindowingReal2Cmplx_f32(Windowing_T *Arg);
extern void WindowingReal2Cmplx_f16(Windowing_T *Arg);
extern void WindowingReal2Cmplx_f16a(Windowing_T *Arg);

extern void WindowingReal2CmplxParSeq_f32(Windowing_T *Arg);
extern void WindowingReal2CmplxParSeq_f16(Windowing_T *Arg);
extern void WindowingReal2CmplxParSeq_f16a(Windowing_T *Arg);


extern void WindowingReal2Cmplx_PadCenter_Fix16(Windowing_T *Arg);
extern void WindowingReal2Cmplx_PadCenter_Fix32(Windowing_T *Arg);
extern void WindowingReal2Cmplx_PadCenter_f32(Windowing_T *Arg);
extern void WindowingReal2Cmplx_PadCenter_f16(Windowing_T *Arg);
extern void WindowingReal2Cmplx_PadCenter_f16a(Windowing_T *Arg);

extern void WindowingReal2CmplxParSeq_PadCenter_f32(Windowing_T *Arg);
extern void WindowingReal2CmplxParSeq_PadCenter_f16(Windowing_T *Arg);
extern void WindowingReal2CmplxParSeq_PadCenter_f16a(Windowing_T *Arg);


extern void WindowingReal2Real_Fix16(Windowing_T *Arg);
extern void WindowingReal2Real_Fix32(Windowing_T *Arg);
extern void WindowingReal2Real_f32(Windowing_T *Arg);
extern void WindowingReal2Real_f16(Windowing_T *Arg);
extern void WindowingReal2Real_f16a(Windowing_T *Arg);

extern void WindowingReal2RealParSeq_f32(Windowing_T *Arg);
extern void WindowingReal2RealParSeq_f16(Windowing_T *Arg);
extern void WindowingReal2RealParSeq_f16a(Windowing_T *Arg);


extern void WindowingReal2Real_PadCenter_Fix16(Windowing_T *Arg);
extern void WindowingReal2Real_PadCenter_Fix32(Windowing_T *Arg);
extern void WindowingReal2Real_PadCenter_f32(Windowing_T *Arg);
extern void WindowingReal2Real_PadCenter_f16(Windowing_T *Arg);
extern void WindowingReal2Real_PadCenter_f16a(Windowing_T *Arg);

extern void WindowingReal2RealParSeq_PadCenter_f32(Windowing_T *Arg);
extern void WindowingReal2RealParSeq_PadCenter_f16(Windowing_T *Arg);
extern void WindowingReal2RealParSeq_PadCenter_f16a(Windowing_T *Arg);

/********************************************************************************************************************************************************************/
/****************** Mat Algebric ************************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
        void *__restrict__ In1;                  /**< First input of a matric diadic operation */
        void *__restrict__ In2;                  /**< Second input of a matric diadic operation */
        void *__restrict__ Out;                  /**< Out of a matric diadic operation */
        unsigned short int W;                    /**< Input Width */
        unsigned short int H;                    /**< Input Height */
        unsigned short int Norm;                 /**< Shift for fixed point */
} KerMatAdd_DSP_T;

extern void KerParMatAdd_DSP_Fix16(KerMatAdd_DSP_T *Arg);
extern void KerParMatAdd_DSP_Fix32(KerMatAdd_DSP_T *Arg);
extern void KerParMatAdd_DSP_f16(KerMatAdd_DSP_T *Arg);
extern void KerParMatAdd_DSP_f16a(KerMatAdd_DSP_T *Arg);
extern void KerParMatAdd_DSP_f32(KerMatAdd_DSP_T *Arg);

typedef struct {
        void * __restrict__ In1;
        void * __restrict__ In2;
        void * __restrict__ Out;
        void *BufferColIn2;
        unsigned int W_In1;
        unsigned int H_In1;
        unsigned int W_In2;
        unsigned int W_Out;
        unsigned int OutFirstCol;
        int ColFirst;
        int Norm;
} MatMul_DSP_T;

extern void KerParMatMulDSP_Fix16(MatMul_DSP_T *Arg);
extern void KerParMatMulDSPT_Fix16(MatMul_DSP_T *Arg);
extern void KerParMatMulDSP_f16(MatMul_DSP_T *Arg);
extern void KerParMatMulDSPT_f16(MatMul_DSP_T *Arg);
extern void KerParMatMulDSP_f16a(MatMul_DSP_T *Arg);
extern void KerParMatMulDSPT_f16a(MatMul_DSP_T *Arg);
extern void KerParMatMulDSP_f32(MatMul_DSP_T *Arg);
extern void KerParMatMulDSPT_f32(MatMul_DSP_T *Arg);

extern void KerParCplxMatMulDSP_f16(MatMul_DSP_T *Arg);
extern void KerParCplxMatMulDSPT_f16(MatMul_DSP_T *Arg);
extern void KerParCplxMatMulDSP_f32(MatMul_DSP_T *Arg);
extern void KerParCplxMatMulDSPT_f32(MatMul_DSP_T *Arg);

typedef struct {
        void * __restrict__ In1;
        void * __restrict__ In2;
        void * __restrict__ Out;
        unsigned int InDim;
        unsigned int OutDim;
        int Norm;
} MatVect_DSP_T;

extern void KerParMatVectDSP_f16(MatVect_DSP_T *Arg);
extern void KerParMatVectDSP_f16a(MatVect_DSP_T *Arg);
extern void KerParMatVectDSP_f32(MatVect_DSP_T *Arg);

/********************************************************************************************************************************************************************/
/****************** Fast math ***************************************************************************************************************************************/
/********************************************************************************************************************************************************************/

int square_17_15(int x);

unsigned int sqrt_17_15(unsigned int x);
unsigned int usqrt_17_15(unsigned int x);
unsigned int logn_17_15(unsigned int x);
unsigned int ulogn_17_15(unsigned int x);
unsigned int exp_17_15(unsigned int x);
unsigned int pow_17_15(unsigned int x, unsigned int y);
int arctan_17_15(int x);
signed short int fpsin(signed short int x);
signed short int fpcos(signed short int x);
unsigned int rsqrt_16_16(unsigned int x);

/* Explicit lut argument */
unsigned int sqrt_17_15_lut(unsigned int x, int *sqrt_coeff_table, int *sqrt_2_powers_table);
unsigned int usqrt_17_15_lut(unsigned int x, int *sqrt_coeff_table, int *sqrt_2_powers_table);
unsigned int logn_17_15_lut(unsigned int x, int *logn_coeff_table);
unsigned int ulogn_17_15_lut(unsigned int x, int *logn_coeff_table);
unsigned int exp_17_15_lut(unsigned int x, unsigned short int *integer_exp_lut, unsigned short int *fraction_exp_lut, unsigned short int *exp_coeff_lut);
unsigned int pow_17_15_lut(unsigned int x, unsigned int y, int *logn_coeff_table, unsigned short int *integer_exp_lut, unsigned short int *fraction_exp_lut, unsigned short int *exp_coeff_lut);
unsigned int rsqrt_16_16_lut(unsigned int x, unsigned int *rsqrt_lut);

/********************************************************************************************************************************************************************/
/****************** Piecewise Functions *****************************************************************************************************************************/
/********************************************************************************************************************************************************************/

typedef struct {
        void *__restrict__ In;                   /**< Input of a matric diadic operation */
        void *__restrict__ Out;                  /**< Out of a matric diadic operation */
        unsigned short int N;                    /**< Number of elements in the array */
        unsigned short int Norm;                 /**< Shift for fixed point */
        float ExtraArg0;                         /**< Extra arguments */
        float ExtraArg1;                         /**< Extra arguments */
        void * Extra;                            /**< Extra arguments */
} KerPieceWise_DSP_T;

extern void Log_f32(KerPieceWise_DSP_T *Arg);
extern void Db_f32(KerPieceWise_DSP_T *Arg);

extern void Log_f16(KerPieceWise_DSP_T *Arg);
extern void Log_f16_f32(KerPieceWise_DSP_T *Arg);
extern void Db_f16(KerPieceWise_DSP_T *Arg);
extern void Db_f16_f32(KerPieceWise_DSP_T *Arg);

extern void Log_f16a(KerPieceWise_DSP_T *Arg);
extern void Log_f16a_f32(KerPieceWise_DSP_T *Arg);
extern void Db_f16a(KerPieceWise_DSP_T *Arg);
extern void Db_f16a_f32(KerPieceWise_DSP_T *Arg);

#endif //DSP_LIB_H