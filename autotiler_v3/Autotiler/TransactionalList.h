/*
 * Copyright (C) 2023 GreenWaves Technologies
 * All rights reserved.
 */


#ifndef _TRANSACTIONAL_LIST_H_
#define _TRANSACTIONAL_LIST_H_

#define TRANS_LIST_ERR_BAD_INDEX -1

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct A_TransListElement_T TransListElement_T;

typedef struct A_TransListElement_T {
	void *Next;
} TransListElement_T;

typedef enum {
	TRANS_LIST_SET_OP,
	TRANS_LIST_DEL_OP,
	TRANS_LIST_INS_OP,
	TRANS_LIST_BEGIN_TRANS_OP,
} TransListOpType_T;

typedef struct A_TransListOp_T {
	TransListOpType_T OpType;
	int Arg;
	TransListElement_T *Element;
} TransListOp_T;

typedef struct A_TransList_T {
	TransListElement_T *Head;
	int Length;
	int TransCapacity;
	int CurTransPos;
	int NumTransBegin;
	TransListOp_T *Trans;
} TransList_T;

void * TransListInit(int Capacity);
void TransListInsert(int Pos, void* Elem);
void TransListSet(int Pos, void* Elem);
void * TransListGet(int Pos);
void TransListDel(int Pos);

#endif
