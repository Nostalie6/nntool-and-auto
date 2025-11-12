/*
 * Copyright (C) 2023 GreenWaves Technologies
 * All rights reserved.
 */


#ifndef _L1_ALLOCATOR_H_
#define _L1_ALLOCATOR_H_

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "TransactionalList.h"

typedef struct A_MAChunk_T MAChunk_T;
typedef struct A_MAChunk_T {
	void *Next;
	int Size;
	void *Seg;
	MAChunk_T *NextAlloc;
	MAChunk_T *PrevAlloc;
	int NumSteps;
	int *Steps;
} MAChunk_T;

#define MA_CHUNK_IS_FROZEN(__chunk) ((__chunk)->NextAlloc||(__chunk)->PrevAlloc)

typedef struct A_MAMemory_T {
	int NumSteps;
	MAChunk_T **Chunks;
	int NumTransBegin;
} MAMemory_T;

void *MAMemoryInit(int Steps, int Size);
void MAMemoryFree(void *Memory);
int MAPromoteSegment(void *Memory, void *Seg);
void MAAllocateSegment(void *Memory, void *Seg, int Size, int NumSteps, int* Steps, int Frozen);

#endif
