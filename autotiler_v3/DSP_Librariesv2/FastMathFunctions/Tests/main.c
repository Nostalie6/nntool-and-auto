#include "at_api.h"
#include "FastFloatApprox.h"
#include "DspLib.h"

#define QUOTE(name) #name
#define STR(macro) QUOTE(macro)

#if DTYPE == 0
#define DATATYPE    float
#endif

#if DTYPE == 1
#define DATATYPE    f16
#endif

#if DTYPE == 2
#define DATATYPE    f16a
#endif

DATATYPE *InArr;
DATATYPE *OutArr;
float *OutArrGt;

DATATYPE *InArrL1;
DATATYPE *OutArrL1;

int elapsed_cl;

#define Mse(REAL, CALC, N) ({ \
    float MSE = 0.0f; \
    for (int i=0; i<N; i++) \
        MSE += ((REAL[i] - ((float) CALC[i])) * (REAL[i] - ((float) CALC[i]))); \
    MSE / N; \
})

#define Snr(REAL, CALC, N) ({ \
    float Err = 0.0f; \
    float Sig = 0.0f; \
    for (int i=0; i<N; i++) { \
        Err += ((REAL[i] - ((float) CALC[i])) * (REAL[i] - ((float) CALC[i]))); \
        Sig += REAL[i] * REAL[i]; \
    } \
    Sig > 0 ? ((int) (10 * fastlog10( Sig / Err ) + 0.5)) : 0; \
})

void ClusterFunc() {

    gap_cl_starttimer();
    gap_cl_resethwtimer();

    int start = gap_cl_readhwtimer();

	AT_L2_EVENT _DmaR_Evt1, *DmaR_Evt1 = &_DmaR_Evt1;
	AT_L2_EVENT _DmaW_Evt1, *DmaW_Evt1 = &_DmaW_Evt1;
	KerPieceWise_DSP_T S_KerArg0, *KerArg0 = &S_KerArg0;
	/*================================= Read Input to L1 ===============================*/
	AT_L2_COPY(0, ((AT_L2_EXT_ADDR_TYPE) InArr), ((AT_L2_INT_ADDR_TYPE) InArrL1), BUFF_SIZE*sizeof(DATATYPE), 0, DmaR_Evt1);
	AT_L2_WAIT(0, DmaR_Evt1); /* Wait previous DMA read In */
	/*============================= End Read Input to L1 ===============================*/

    KerArg0->N = BUFF_SIZE;
    KerArg0->In = InArrL1;
    KerArg0->Out = OutArrL1;
    KerArg0->ExtraArg0 = 0.0f;
    KerArg0->ExtraArg1 = 0.0f;

    AT_FORK(gap_ncore(), (void *) BASIC_KERNEL, (void *) KerArg0);
    __CALL(BASIC_KERNEL, KerArg0);

	/*================================ Write Output to L1 ==============================*/
	AT_L2_COPY(0, ((AT_L2_EXT_ADDR_TYPE) OutArr), ((AT_L2_INT_ADDR_TYPE) OutArrL1), BUFF_SIZE*sizeof(DATATYPE), 1, DmaW_Evt1);
	AT_L2_WAIT(0, DmaW_Evt1); /* Wait previous DMA read In */
	/*============================ End Write Output to L1 ==============================*/
    elapsed_cl = gap_cl_readhwtimer() - start;

}

int main(void)
{
    printf("\n\t /* *** Test function %s **** */\n", STR(BASIC_KERNEL));
    struct pi_device cluster_dev;
    struct pi_cluster_conf cl_conf;

    /* Init cluster configuration structure. */
    pi_cluster_conf_init(&cl_conf);
    cl_conf.id = 0;                /* Set cluster ID. */
                       // Enable the special icache for the master core
    cl_conf.icache_conf = PI_CLUSTER_MASTER_CORE_ICACHE_ENABLE |   
                       // Enable the prefetch for all the cores, it's a 9bits mask (from bit 2 to bit 10), each bit correspond to 1 core
                       PI_CLUSTER_ICACHE_PREFETCH_ENABLE |      
                       // Enable the icache for all the cores
                       PI_CLUSTER_ICACHE_ENABLE;

    /* Configure & open cluster. */
    pi_open_from_conf(&cluster_dev, &cl_conf);
    if (pi_cluster_open(&cluster_dev))
    {
        printf("Cluster open failed !\n");
        pmsis_exit(-1);
    }

    InArr    = (DATATYPE *) AT_L2_ALLOC(0, BUFF_SIZE*sizeof(DATATYPE));
    OutArr   = (DATATYPE *) AT_L2_ALLOC(0, BUFF_SIZE*sizeof(DATATYPE));
    OutArrGt = (float *)    AT_L2_ALLOC(0, BUFF_SIZE*sizeof(float));

    InArrL1  = (DATATYPE *) AT_L1_ALLOC(0, BUFF_SIZE*sizeof(DATATYPE));
    OutArrL1 = (DATATYPE *) AT_L1_ALLOC(0, BUFF_SIZE*sizeof(DATATYPE));

    {
        AT_SWITCH_FS_T fs;
        AT_FS_SEMIHOST_INIT(fs);
        AT_SWITCH_FILE_T File = AT_FS_SEMIHOST_OPEN_READ(fs, STR(INPUT_FILE));
        int ret = AT_FS_SEMIHOST_READ(File, InArr, BUFF_SIZE*sizeof(DATATYPE));
        if (ret != BUFF_SIZE*sizeof(DATATYPE)) {
            printf("Something went wrong reading input file: %d expected: %d\n", ret, BUFF_SIZE*sizeof(DATATYPE)); return -1;
        }
        AT_FS_SEMIHOST_CLOSE(File);
        AT_FS_SEMIHOST_DEINIT(fs);
    }
    {
        AT_SWITCH_FS_T fs;
        AT_FS_SEMIHOST_INIT(fs);
        AT_SWITCH_FILE_T File = AT_FS_SEMIHOST_OPEN_READ(fs, STR(GROUND_TRUTH));
        int ret = AT_FS_SEMIHOST_READ(File, OutArrGt, BUFF_SIZE*sizeof(float));
        if (ret != BUFF_SIZE*sizeof(float)) {
            printf("Something went wrong reading outupt file\n"); return -1;
        }
        AT_FS_SEMIHOST_CLOSE(File);
        AT_FS_SEMIHOST_DEINIT(fs);
    }

    /* Prepare cluster task and send it to cluster. */
    struct pi_cluster_task cl_task;
    pi_cluster_send_task_to_cl(&cluster_dev, pi_cluster_task(&cl_task, ClusterFunc, NULL));

    float MSE = Mse(OutArrGt, OutArr, BUFF_SIZE);
    int SNR = Snr(OutArrGt, OutArr, BUFF_SIZE);
    printf("Mse: %.3e\nSNR: %d\n", MSE, SNR);

    // printf("Output:\n"); for (int i=0; i<BUFF_SIZE; i++) printf("%f, ", OutArrGt[i]); printf("\n");

    int CycOp = ((int) elapsed_cl) / ((int) BUFF_SIZE);
    printf("Processed %d elements in %d cycles (%.2f Op/Cyc - %d Cyc/Op)\n", BUFF_SIZE, elapsed_cl, ((float) BUFF_SIZE) / elapsed_cl, CycOp);

    {
        AT_SWITCH_FS_T fs;
        AT_FS_SEMIHOST_INIT(fs);
        AT_SWITCH_FILE_T File = AT_FS_SEMIHOST_OPEN_WRITE(fs, STR(OUTPUT_FILE));
        int ret = AT_FS_SEMIHOST_WRITE(File, OutArr, BUFF_SIZE*sizeof(DATATYPE));
        if (ret != BUFF_SIZE*sizeof(DATATYPE)) {
            printf("Something went wrong reading outupt file\n"); return -1;
        }
        AT_FS_SEMIHOST_CLOSE(File);
        AT_FS_SEMIHOST_DEINIT(fs);
    }
    int errors = 0;
    return errors;
}
