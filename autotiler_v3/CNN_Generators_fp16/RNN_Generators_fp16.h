#ifndef _RNN_GENERATORS_FP16_H__
#define _RNN_GENERATORS_FP16_H__

#include "at_api.h"
#include "CNN_BasicKernels_fp16.h"
#include "CNN_Copy_Generators.h"

void LoadRNN_fp16_Library();

int RNN_Sequence_fp16(
	int Nc,
	int K0,
	int K1,
	int *n1,
	int *n2,
	int *n3,
	int *n2_io);

int RNN_Stack_fp16(
        char *Name,
        CNN_GenControl_T *Ctrl,

        int NCells,
	int K0,
	int K1,
        int DimState,
        int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_Stack_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_StackBatched_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_StackDynQ_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_StackBatchedDynQ_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_Stack_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_StackBatched_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_StackDynQ_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int LSTM_StackBatchedDynQ_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NBatch,
	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
        );

int GRU_Stack_fp16(
        char *Name,
        CNN_GenControl_T *Ctrl,

        int NCells,
	int K0,
	int K1,
        int DimState,
        int DimIn,
	int AlwaysReset,
	int Revert
        );

int GRU_StackDynQ_fp16(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	);

int GRU_Stack_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	);

int GRU_StackDynQ_fp32(
	char *Name,
	CNN_GenControl_T *Ctrl,

	int NCells,
	int K0,
	int K1,
	int DimState,
	int DimIn,
	int AlwaysReset,
	int Revert
	);

#endif
