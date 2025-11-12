/*
 * Copyright (C) 2019 GreenWaves Technologies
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

#ifndef __AT__AT_API_EMUL_H__
#define __AT__AT_API_EMUL_H__

typedef char *AT_DEFAULTRAM_POINTER;

#if defined(__EMUL__)

#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <assert.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <string.h>
#include <stdarg.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>


// requires -fcommon with GCC >= 10
extern unsigned int __L3_Read, __L3_Write, __L2_Read, __L2_Write;

/*
 * Utils
 */

#define AT_COREID()        0
#define AT_CLUSTERID()     0
#define AT_NCORE()         1

typedef int AT_SWITCH_FILE_T;
typedef int AT_SWITCH_FS_T;
#define AT_FS_SEMIHOST_INIT(__X)                              1
#define AT_FS_SEMIHOST_DEINIT(__X)
#define AT_FS_SEMIHOST_OPEN_READ(__FS, __NAME)                   open(__NAME, O_RDONLY, 0)
#define AT_FS_SEMIHOST_OPEN_WRITE(__FS, __NAME)                  open(__NAME, O_RDWR | O_CREAT, S_IRWXU)
#define AT_FS_SEMIHOST_CLOSE(__FD)                               close(__FD)
#define AT_FS_SEMIHOST_SEEK(__FD, __POS)                         lseek(__FD, __POS, SEEK_SET)
#define AT_FS_SEMIHOST_READ(__FD, __BUF, __LEN)                  read(__FD, __BUF, __LEN)
#define AT_FS_SEMIHOST_WRITE(__FD, __BUF, __LEN)                 write(__FD, __BUF, __LEN)
#define AT_FS_SEMIHOST_WRITEATCLUSTER(__FD, __POS, __BUF, __LEN) write(__FD, __BUF, __LEN)

/*
 * Allocators
 */

#define AT_HYPERRAM_ALLOC(dev,size) malloc(size)

#define AT_HYPERRAM_FREE(dev,ptr,size) free(ptr)

#define AT_QSPIRAM_ALLOC(dev,size) malloc(size)

#define AT_QSPIRAM_FREE(dev,ptr,size) free(ptr)

#define AT_OSPIRAM_ALLOC(dev,size) malloc(size)

#define AT_OSPIRAM_FREE(dev,ptr,size) free(ptr)

#define AT_DEFAULTRAM_ALLOC(dev,size) malloc(size)

#define AT_DEFAULTRAM_FREE(dev,ptr,size) free(ptr)

#define AT_L2_ALLOC(dev,size) malloc(size)

#define AT_L2_FREE(dev,ptr,size) free(ptr)


#define AT_L1_ALLOC(dev,size) malloc(size)

#define AT_L1_FREE(dev,ptr,size) free(ptr)



/*
 * Hyperram
 */

#define AT_HYPERRAM_TYPE 0

typedef int AT_HYPERRAM_CONF_T;
typedef int AT_HYPERRAM_T;
typedef char *AT_HYPERRAM_EXT_ADDR_TYPE;
typedef char *AT_HYPERRAM_LOC_ADDR_TYPE;
typedef int AT_HYPERRAM_FC_EVENT;
typedef int AT_HYPERRAM_CL_EVENT;
typedef char *AT_HYPERRAM_POINTER;
typedef char *AT_HYPERRAM_INT_ADDR_TYPE;

#define AT_HYPERRAM_EXT2LOC 0
#define AT_HYPERRAM_LOC2EXT 1
 
#define AT_HYPERRAM_CONF_INIT(dev,type,name)

#define AT_HYPERRAM_OPEN(dev,conf,err) \
  do { *(err) = 0; } while (0)

#define AT_HYPERRAM_CLOSE(dev)

#define AT_HYPERRAM_FC_COPY(dev,ext,loc,size,dir,event) \
do { \
  int i; \
  char *To   = (dir==AT_HYPERRAM_EXT2LOC)?((char *) (loc)):((char *) (ext)); \
  char *From = (dir==AT_HYPERRAM_EXT2LOC)?((char *) (ext)):((char *) (loc)); \
 \
  if (dir==AT_HYPERRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
 \
  for (i=0; i<size; i++) To[i] = From[i]; \
} while (0)

#define AT_HYPERRAM_FC_COPY2D(dev,ext,loc,size,stride,length,dir,event) \
do { \
  int CopyIn = (dir==AT_HYPERRAM_EXT2LOC); \
  char *To   = CopyIn?((char *) (loc)):((char *) (ext)); \
  char *From = CopyIn?((char *) (ext)):((char *) (loc)); \
  int i, j, Chunk; \
 \
  if (dir==AT_HYPERRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
  for (Chunk=0; Chunk<size; Chunk+=length)  { \
    for (i=0; i<length; i++) To[i] = From[i]; \
      if (CopyIn) { \
      From += stride; To += length; \
    } else { \
      To += stride; From += length; \
    } \
  } \
} while (0)

#define AT_HYPERRAM_FC_WAIT(dev,event)

#define AT_HYPERRAM_CL_COPY(dev,ext,loc,size,dir,event) AT_HYPERRAM_FC_COPY(dev,ext,loc,size,dir,event)
#define AT_HYPERRAM_CL_COPY2D(dev,ext,loc,size,stride,length,dir,event) AT_HYPERRAM_FC_COPY2D(dev,ext,loc,size,stride,length,dir,event)
#define AT_HYPERRAM_CL_WAIT(dev,event)

/*
 * Hyperflash
 */

#define AT_HYPERFLASH_TYPE 1

typedef int AT_HYPERFLASH_CONF_T;
typedef int AT_HYPERFLASH_T;
typedef int AT_HYPERFLASH_EXT_ADDR_TYPE;
typedef int AT_HYPERFLASH_LOC_ADDR_TYPE;
typedef int AT_HYPERFLASH_EVENT;

#define AT_HYPERFLASH_EXT2LOC 0
#define AT_HYPERFLASH_LOC2EXT 1
 
#define AT_HYPERFLASH_CONF_INIT(dev,type,name)

#define AT_HYPERFLASH_OPEN(dev,conf,err)

#define AT_HYPERFLASH_CLOSE(dev)

#define AT_HYPERFLASH_COPY(dev,ext,loc,size,dir,event)

#define AT_HYPERFLASH_COPY2D(dev,ext,loc,size,stride,len,dir,event)

#define AT_HYPERFLASH_WAIT(dev,event)


/*
 * Hyperflash FS
 */

#define AT_HYPERFLASH_FS_TYPE 1

static inline void __at_hyperflash_fs_copy(FILE *file, unsigned int ext, void *loc, int size, int dir)
{
  fseek(file, ext, SEEK_SET);
  if (dir==AT_HYPERRAM_LOC2EXT) {
	  fwrite(loc, 1, size, file); __L3_Write += size;
  } else {
	  fread(loc, 1, size, file); __L3_Read += size;
  }
}

static inline void __at_hyperflash_fs_copy_2d(FILE *file, unsigned int ext, void *loc, int size, int stride, int length, int dir)
{
  int Chunk;
  for (Chunk=0; Chunk<size; Chunk+=length)
  {
    if (length > size)
      length = size;

    fseek(file, ext, SEEK_SET);
    if (dir==AT_HYPERRAM_LOC2EXT) {
	    fwrite(loc, 1, length, file); __L3_Write += length;
    } else {
	    fread(loc, 1, length, file); __L3_Read += length;
    }

    loc = ((char *)loc) + length;
    ext += stride;
  }
}

typedef int AT_HYPERFLASH_FS_CONF_T;
typedef FILE *AT_HYPERFLASH_FS_T;
typedef unsigned int AT_HYPERFLASH_FS_EXT_ADDR_TYPE;
typedef void *AT_HYPERFLASH_FS_INT_ADDR_TYPE;
typedef int AT_HYPERFLASH_FS_FC_EVENT;
typedef int AT_HYPERFLASH_FS_CL_EVENT;

#define AT_HYPERFLASH_FS_EXT2LOC 0
#define AT_HYPERFLASH_FS_LOC2EXT 1
 
#define AT_HYPERFLASH_FS_CONF_INIT(dev,type,name)

#define AT_HYPERFLASH_FS_OPEN(file,conf,ctrl,filename,err) \
  do { if (filename) *(file) = fopen(filename, "r"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_HYPERFLASH_FS_OPEN_WRITE(file,conf,filename,err) \
  do { if (filename) *(file) = fopen(filename, "w"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_HYPERFLASH_FS_OPEN_SET_SIZE(file, size)

#define AT_HYPERFLASH_FS_CLOSE(file) \
  fclose(*file)

#define AT_HYPERFLASH_FS_FC_COPY(file,ext,loc,size,dir,event) \
  __at_hyperflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_HYPERFLASH_FS_FC_COPY2D(file, ext,loc,size,stride,len,dir,event) \
  __at_hyperflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_HYPERFLASH_FS_FC_WAIT(file,event)

#define AT_HYPERFLASH_FS_CL_COPY(file,ext,loc,size,dir,event) \
  __at_hyperflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_HYPERFLASH_FS_CL_COPY2D(file, ext,loc,size,stride,len,dir,event) \
  __at_hyperflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_HYPERFLASH_FS_CL_WAIT(file,event)

/*
 * Spiram
 */

#define AT_QSPIRAM_TYPE 0

typedef int         AT_QSPIRAM_CONF_T;
typedef int         AT_QSPIRAM_T;
typedef char *      AT_QSPIRAM_EXT_ADDR_TYPE;
typedef char *      AT_QSPIRAM_LOC_ADDR_TYPE;
typedef int         AT_QSPIRAM_FC_EVENT;
typedef int         AT_QSPIRAM_CL_EVENT;
typedef char *      AT_QSPIRAM_POINTER;
typedef char *      AT_QSPIRAM_INT_ADDR_TYPE;

#define AT_QSPIRAM_EXT2LOC 0
#define AT_QSPIRAM_LOC2EXT 1

#define AT_QSPIRAM_CONF_INIT(dev,type,name) 

#define AT_QSPIRAM_OPEN(dev,conf,err) \
  do { *(err) = 0; } while (0)

#define AT_QSPIRAM_CLOSE(dev) 

#define AT_QSPIRAM_FC_COPY(dev,ext,loc,size,dir,event) \
do { \
  int i; \
  char *To   = (dir==AT_QSPIRAM_EXT2LOC)?((char *) (loc)):((char *) (ext)); \
  char *From = (dir==AT_QSPIRAM_EXT2LOC)?((char *) (ext)):((char *) (loc)); \
 \
  if (dir==AT_QSPIRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
 \
  for (i=0; i<size; i++) To[i] = From[i]; \
} while (0)

#define AT_QSPIRAM_FC_COPY2D(dev,ext,loc,size,stride,length,dir,event) \
do { \
  int CopyIn = (dir==AT_QSPIRAM_EXT2LOC); \
  char *To   = CopyIn?((char *) (loc)):((char *) (ext)); \
  char *From = CopyIn?((char *) (ext)):((char *) (loc)); \
  int i, j, Chunk; \
 \
  if (dir==AT_QSPIRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
  for (Chunk=0; Chunk<size; Chunk+=length)  { \
    for (i=0; i<length; i++) To[i] = From[i]; \
      if (CopyIn) { \
      From += stride; To += length; \
    } else { \
      To += stride; From += length; \
    } \
  } \
} while (0)

#define AT_QSPIRAM_FC_WAIT(dev,event) 

#define AT_QSPIRAM_CL_COPY(dev,ext,loc,size,dir,event) AT_QSPIRAM_FC_COPY(dev,ext,loc,size,dir,event)

#define AT_QSPIRAM_CL_COPY2D(dev,ext,loc,size,stride,len,dir,event) AT_QSPIRAM_FC_COPY2D(dev,ext,loc,size,stride,len,dir,event)

#define AT_QSPIRAM_CL_WAIT(dev,event) 


/*
 * OSpiram
 */

#define AT_OSPIRAM_TYPE 0

typedef int         AT_OSPIRAM_CONF_T;
typedef int         AT_OSPIRAM_T;
typedef char *      AT_OSPIRAM_EXT_ADDR_TYPE;
typedef char *      AT_OSPIRAM_LOC_ADDR_TYPE;
typedef int         AT_OSPIRAM_FC_EVENT;
typedef int         AT_OSPIRAM_CL_EVENT;
typedef char *      AT_OSPIRAM_POINTER;
typedef char *      AT_OSPIRAM_INT_ADDR_TYPE;

#define AT_OSPIRAM_EXT2LOC 0
#define AT_OSPIRAM_LOC2EXT 1

#define AT_OSPIRAM_CONF_INIT(dev,type,name) 

#define AT_OSPIRAM_OPEN(dev,conf,err) \
  do { *(err) = 0; } while (0)

#define AT_OSPIRAM_CLOSE(dev) 

#define AT_OSPIRAM_FC_COPY(dev,ext,loc,size,dir,event) \
do { \
  int i; \
  char *To   = (dir==AT_OSPIRAM_EXT2LOC)?((char *) (loc)):((char *) (ext)); \
  char *From = (dir==AT_OSPIRAM_EXT2LOC)?((char *) (ext)):((char *) (loc)); \
 \
  if (dir==AT_OSPIRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
 \
  for (i=0; i<size; i++) To[i] = From[i]; \
} while (0)

#define AT_OSPIRAM_FC_COPY2D(dev,ext,loc,size,stride,length,dir,event) \
do { \
  int CopyIn = (dir==AT_OSPIRAM_EXT2LOC); \
  char *To   = CopyIn?((char *) (loc)):((char *) (ext)); \
  char *From = CopyIn?((char *) (ext)):((char *) (loc)); \
  int i, j, Chunk; \
 \
  if (dir==AT_OSPIRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
  for (Chunk=0; Chunk<size; Chunk+=length)  { \
    for (i=0; i<length; i++) To[i] = From[i]; \
      if (CopyIn) { \
      From += stride; To += length; \
    } else { \
      To += stride; From += length; \
    } \
  } \
} while (0)

#define AT_OSPIRAM_FC_WAIT(dev,event) 

#define AT_OSPIRAM_CL_COPY(dev,ext,loc,size,dir,event) AT_OSPIRAM_FC_COPY(dev,ext,loc,size,dir,event)

#define AT_OSPIRAM_CL_COPY2D(dev,ext,loc,size,stride,len,dir,event) AT_OSPIRAM_FC_COPY2D(dev,ext,loc,size,stride,len,dir,event)

#define AT_OSPIRAM_CL_WAIT(dev,event) 


/*
 * Spiflash
 */

#define AT_QSPIFLASH_TYPE 1

typedef int     AT_QSPIFLASH_CONF_T;
typedef int     AT_QSPIFLASH_T;
typedef int     AT_QSPIFLASH_EXT_ADDR_TYPE;
typedef int     AT_QSPIFLASH_LOC_ADDR_TYPE;
typedef int     AT_QSPIFLASH_EVENT;

#define AT_QSPIFLASH_EXT2LOC 0
#define AT_QSPIFLASH_LOC2EXT 1

// TODO not yet supported
#define AT_QSPIFLASH_CONF_INIT(dev,type,name) 

// TODO not yet supported
#define AT_QSPIFLASH_OPEN(dev,conf,err) 

// TODO not yet supported
#define AT_QSPIFLASH_CLOSE(dev) 

// TODO not yet supported
#define AT_QSPIFLASH_COPY(dev,ext,loc,size,dir,event)

// TODO not yet supported
#define AT_QSPIFLASH_COPY2D(dev,ext,loc,size,stride,len,dir,event)

// TODO not yet supported
#define AT_QSPIFLASH_WAIT(dev,event)



/*
 * SPIflash FS
 */

#define AT_QSPIFLASH_FS_TYPE 1

typedef int            AT_QSPIFLASH_FS_CONF_T;
typedef FILE*          AT_QSPIFLASH_FS_T;
typedef unsigned int   AT_QSPIFLASH_FS_EXT_ADDR_TYPE;
typedef void *         AT_QSPIFLASH_FS_INT_ADDR_TYPE;
typedef int            AT_QSPIFLASH_FS_FC_EVENT;
typedef int            AT_QSPIFLASH_FS_CL_EVENT;

#define AT_QSPIFLASH_FS_EXT2LOC 0
#define AT_QSPIFLASH_FS_LOC2EXT 1

static inline void __at_qspiflash_fs_copy(FILE *file, unsigned int ext, void *loc, int size, int dir)
{
  fseek(file, ext, SEEK_SET);
  if (dir==AT_QSPIFLASH_FS_EXT2LOC) {
	  fwrite(loc, 1, size, file); __L3_Read += size;
  } else {
	  fread(loc, 1, size, file); __L3_Write += size;
  }
}

static inline void __at_qspiflash_fs_copy_2d(FILE *file, unsigned int ext, void *loc, int size, int stride, int length, int dir)
{
  int Chunk;
  for (Chunk=0; Chunk<size; Chunk+=length)
  {
    if (length > size)
      length = size;

    fseek(file, ext, SEEK_SET);
    if (dir==AT_QSPIFLASH_FS_EXT2LOC) fread(loc, 1, length, file);
    else fwrite(loc, 1, length, file);

    loc = ((char *)loc) + length;
    ext += stride;
  }
}


#define AT_QSPIFLASH_FS_CONF_INIT(dev,type,name) 

#define AT_QSPIFLASH_FS_OPEN(file,conf,ctrl,filename,err) \
  do { if (filename) *(file) = fopen(filename, "r"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_QSPIFLASH_FS_OPEN_WRITE(file,conf,filename,err) \
  do { if (filename) *(file) = fopen(filename, "w"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_QSPIFLASH_FS_OPEN_SET_SIZE(file, size) 

#define AT_QSPIFLASH_FS_CLOSE(file) \
  fclose(*file)

#define AT_QSPIFLASH_FS_FC_COPY(file,ext,loc,size,dir,event) \
  __at_qspiflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_QSPIFLASH_FS_FC_COPY2D(file, dev,ext,loc,size,stride,len,dir,event) \
  __at_qspiflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_QSPIFLASH_FS_FC_WAIT(file,event) 

#define AT_QSPIFLASH_FS_CL_COPY(file,ext,loc,size,dir,event) \
  __at_qspiflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_QSPIFLASH_FS_CL_COPY2D(file, dev,ext,loc,size,stride,len,dir,event) \
  __at_qspiflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_QSPIFLASH_FS_CL_WAIT(file,event) 

/*
 * OSPIflash FS
 */

#define AT_OSPIFLASH_FS_TYPE 1

typedef int            AT_OSPIFLASH_FS_CONF_T;
typedef FILE*          AT_OSPIFLASH_FS_T;
typedef unsigned int   AT_OSPIFLASH_FS_EXT_ADDR_TYPE;
typedef void *         AT_OSPIFLASH_FS_INT_ADDR_TYPE;
typedef int            AT_OSPIFLASH_FS_FC_EVENT;
typedef int            AT_OSPIFLASH_FS_CL_EVENT;

#define AT_OSPIFLASH_FS_EXT2LOC 0
#define AT_OSPIFLASH_FS_LOC2EXT 1

static inline void __at_ospiflash_fs_copy(FILE *file, unsigned int ext, void *loc, int size, int dir)
{
  fseek(file, ext, SEEK_SET);
  if (dir==AT_QSPIFLASH_FS_EXT2LOC) {
    fwrite(loc, 1, size, file); __L3_Read += size;
  } else {
    fread(loc, 1, size, file); __L3_Write += size;
  }
}

static inline void __at_ospiflash_fs_copy_2d(FILE *file, unsigned int ext, void *loc, int size, int stride, int length, int dir)
{
  int Chunk;
  for (Chunk=0; Chunk<size; Chunk+=length)
  {
    if (length > size)
      length = size;

    fseek(file, ext, SEEK_SET);
    if (dir==AT_QSPIFLASH_FS_EXT2LOC) fread(loc, 1, length, file);
    else fwrite(loc, 1, length, file);

    loc = ((char *)loc) + length;
    ext += stride;
  }
}


#define AT_OSPIFLASH_FS_CONF_INIT(dev,type,name) 

#define AT_OSPIFLASH_FS_OPEN(file,conf,ctrl,filename,err) \
  do { if (filename) *(file) = fopen(filename, "r"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_OSPIFLASH_FS_OPEN_WRITE(file,conf,filename,err) \
  do { if (filename) *(file) = fopen(filename, "w"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_OSPIFLASH_FS_OPEN_SET_SIZE(file, size) 

#define AT_OSPIFLASH_FS_CLOSE(file) \
  fclose(*file)

#define AT_OSPIFLASH_FS_FC_COPY(file,ext,loc,size,dir,event) \
  __at_ospiflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_OSPIFLASH_FS_FC_COPY2D(file, dev,ext,loc,size,stride,len,dir,event) \
  __at_ospiflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_OSPIFLASH_FS_FC_WAIT(file,event) 

#define AT_OSPIFLASH_FS_CL_COPY(file,ext,loc,size,dir,event) \
  __at_ospiflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_OSPIFLASH_FS_CL_COPY2D(file, dev,ext,loc,size,stride,len,dir,event) \
  __at_ospiflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_OSPIFLASH_FS_CL_WAIT(file,event) 


/*
 * EMRAMflash
 */

#define AT_EMRAMFLASH_TYPE 1

typedef int     AT_EMRAMFLASH_CONF_T;
typedef int     AT_EMRAMFLASH_T;
typedef int     AT_EMRAMFLASH_EXT_ADDR_TYPE;
typedef int     AT_EMRAMFLASH_LOC_ADDR_TYPE;
typedef int     AT_EMRAMFLASH_EVENT;

#define AT_EMRAMFLASH_EXT2LOC 0
#define AT_EMRAMFLASH_LOC2EXT 1

// TODO not yet supported
#define AT_EMRAMFLASH_CONF_INIT(dev,type,name) 

// TODO not yet supported
#define AT_EMRAMFLASH_OPEN(dev,conf,err) 

// TODO not yet supported
#define AT_EMRAMFLASH_CLOSE(dev) 

// TODO not yet supported
#define AT_EMRAMFLASH_COPY(dev,ext,loc,size,dir,event)

// TODO not yet supported
#define AT_EMRAMFLASH_COPY2D(dev,ext,loc,size,stride,len,dir,event)

// TODO not yet supported
#define AT_EMRAMFLASH_WAIT(dev,event)



/*
 * EMRAMflash FS
 */

#define AT_EMRAMFLASH_FS_TYPE 1

typedef int            AT_EMRAMFLASH_FS_CONF_T;
typedef FILE*          AT_EMRAMFLASH_FS_T;
typedef unsigned int   AT_EMRAMFLASH_FS_EXT_ADDR_TYPE;
typedef void *         AT_EMRAMFLASH_FS_INT_ADDR_TYPE;
typedef int            AT_EMRAMFLASH_FS_FC_EVENT;
typedef int            AT_EMRAMFLASH_FS_CL_EVENT;

#define AT_EMRAMFLASH_FS_EXT2LOC 0
#define AT_EMRAMFLASH_FS_LOC2EXT 1

static inline void __at_emramflash_fs_copy(FILE *file, unsigned int ext, void *loc, int size, int dir)
{
  fseek(file, ext, SEEK_SET);
  if (dir==AT_EMRAMFLASH_FS_EXT2LOC) {
	  fwrite(loc, 1, size, file); __L3_Read += size;
  } else {
	  fread(loc, 1, size, file); __L3_Write += size;
  }
}

static inline void __at_emramflash_fs_copy_2d(FILE *file, unsigned int ext, void *loc, int size, int stride, int length, int dir)
{
  int Chunk;
  for (Chunk=0; Chunk<size; Chunk+=length)
  {
    if (length > size)
      length = size;

    fseek(file, ext, SEEK_SET);
    if (dir==AT_EMRAMFLASH_FS_EXT2LOC) fread(loc, 1, length, file);
    else fwrite(loc, 1, length, file);

    loc = ((char *)loc) + length;
    ext += stride;
  }
}


#define AT_EMRAMFLASH_FS_CONF_INIT(dev,type,name) 

#define AT_EMRAMFLASH_FS_OPEN(file,conf,ctrl,filename,err) \
  do { if (filename) *(file) = fopen(filename, "r"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_EMRAMFLASH_FS_OPEN_WRITE(file,conf,filename,err) \
  do { if (filename) *(file) = fopen(filename, "w"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_EMRAMFLASH_FS_OPEN_SET_SIZE(file, size) 

#define AT_EMRAMFLASH_FS_CLOSE(file) \
  fclose(*file)

#define AT_EMRAMFLASH_FS_FC_COPY(file,ext,loc,size,dir,event) \
  __at_emramflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_EMRAMFLASH_FS_FC_COPY2D(file, dev,ext,loc,size,stride,len,dir,event) \
  __at_emramflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_EMRAMFLASH_FS_FC_WAIT(file,event) 

#define AT_EMRAMFLASH_FS_CL_COPY(file,ext,loc,size,dir,event) \
  __at_emramflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_EMRAMFLASH_FS_CL_COPY2D(file, dev,ext,loc,size,stride,len,dir,event) \
  __at_emramflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_EMRAMFLASH_FS_CL_WAIT(file,event) 

/*
 * DEFAULT RAM: According to the BSP
 */

#define AT_DEFAULTRAM_TYPE 0

typedef int AT_DEFAULTRAM_CONF_T;
typedef int AT_DEFAULTRAM_T;
typedef char *AT_DEFAULTRAM_EXT_ADDR_TYPE;
typedef char *AT_DEFAULTRAM_LOC_ADDR_TYPE;
typedef int AT_DEFAULTRAM_FC_EVENT;
typedef int AT_DEFAULTRAM_CL_EVENT;
typedef char *AT_DEFAULTRAM_INT_ADDR_TYPE;

#define AT_DEFAULTRAM_EXT2LOC 0
#define AT_DEFAULTRAM_LOC2EXT 1
 
#define AT_DEFAULTRAM_CONF_INIT(dev,type,name)

#define AT_DEFAULTRAM_OPEN(dev,conf,err) \
  do { *(err) = 0; } while (0)

#define AT_DEFAULTRAM_CLOSE(dev)

#define AT_DEFAULTRAM_FC_COPY(dev,ext,loc,size,dir,event) \
do { \
  int i; \
  char *To   = (dir==AT_DEFAULTRAM_EXT2LOC)?((char *) (loc)):((char *) (ext)); \
  char *From = (dir==AT_DEFAULTRAM_EXT2LOC)?((char *) (ext)):((char *) (loc)); \
 \
  if (dir==AT_DEFAULTRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
 \
  for (i=0; i<size; i++) To[i] = From[i]; \
} while (0)

#define AT_DEFAULTRAM_FC_COPY2D(dev,ext,loc,size,stride,length,dir,event) \
do { \
  int CopyIn = (dir==AT_DEFAULTRAM_EXT2LOC); \
  char *To   = CopyIn?((char *) (loc)):((char *) (ext)); \
  char *From = CopyIn?((char *) (ext)):((char *) (loc)); \
  int i, j, Chunk; \
 \
  if (dir==AT_DEFAULTRAM_EXT2LOC) { \
    if (1) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (1) __L3_Write += size; else __L2_Write += size; \
  } \
  for (Chunk=0; Chunk<size; Chunk+=length)  { \
    for (i=0; i<length; i++) To[i] = From[i]; \
      if (CopyIn) { \
      From += stride; To += length; \
    } else { \
      To += stride; From += length; \
    } \
  } \
} while (0)

#define AT_DEFAULTRAM_FC_WAIT(dev,event)

#define AT_DEFAULTRAM_CL_COPY(dev,ext,loc,size,dir,event) AT_DEFAULTRAM_FC_COPY(dev,ext,loc,size,dir,event)
#define AT_DEFAULTRAM_CL_COPY2D(dev,ext,loc,size,stride,length,dir,event) AT_DEFAULTRAM_FC_COPY2D(dev,ext,loc,size,stride,length,dir,event)
#define AT_DEFAULTRAM_CL_WAIT(dev,event)

/*
 * DEFAULTflash
 */

#define AT_DEFAULTFLASH_TYPE 1

typedef int AT_DEFAULTFLASH_CONF_T;
typedef int AT_DEFAULTFLASH_T;
typedef int AT_DEFAULTFLASH_EXT_ADDR_TYPE;
typedef int AT_DEFAULTFLASH_LOC_ADDR_TYPE;
typedef int AT_DEFAULTFLASH_EVENT;

#define AT_DEFAULTFLASH_EXT2LOC 0
#define AT_DEFAULTFLASH_LOC2EXT 1
 
#define AT_DEFAULTFLASH_CONF_INIT(dev,type,name)

#define AT_DEFAULTFLASH_OPEN(dev,conf,err)

#define AT_DEFAULTFLASH_CLOSE(dev)

#define AT_DEFAULTFLASH_COPY(dev,ext,loc,size,dir,event)

#define AT_DEFAULTFLASH_COPY2D(dev,ext,loc,size,stride,len,dir,event)

#define AT_DEFAULTFLASH_WAIT(dev,event)


/*
 * DEFAULTflash FS
 */

#define AT_DEFAULTFLASH_FS_TYPE 1

static inline void __at_defaultflash_fs_copy(FILE *file, unsigned int ext, void *loc, int size, int dir)
{
  int ret;
  fseek(file, ext, SEEK_SET);
  if (dir==AT_DEFAULTRAM_LOC2EXT) {
    ret = fwrite(loc, 1, size, file); __L3_Write += size;
  } else {
    ret = fread(loc, 1, size, file); __L3_Read += size;
  }
  assert(ret == size);
}

static inline void __at_defaultflash_fs_copy_2d(FILE *file, unsigned int ext, void *loc, int size, int stride, int length, int dir)
{
  int Chunk;
  for (Chunk=0; Chunk<size; Chunk+=length)
  {
    if (length > size)
      length = size;

    fseek(file, ext, SEEK_SET);
    if (dir==AT_DEFAULTRAM_LOC2EXT) {
      fwrite(loc, 1, length, file); __L3_Write += length;
    } else {
      fread(loc, 1, length, file); __L3_Read += length;
    }

    loc = ((char *)loc) + length;
    ext += stride;
  }
}

typedef int AT_DEFAULTFLASH_FS_CONF_T;
typedef FILE *AT_DEFAULTFLASH_FS_T;
typedef unsigned int AT_DEFAULTFLASH_FS_EXT_ADDR_TYPE;
typedef void *AT_DEFAULTFLASH_FS_INT_ADDR_TYPE;
typedef int AT_DEFAULTFLASH_FS_FC_EVENT;
typedef int AT_DEFAULTFLASH_FS_CL_EVENT;

#define AT_DEFAULTFLASH_FS_EXT2LOC 0
#define AT_DEFAULTFLASH_FS_LOC2EXT 1
 
#define AT_DEFAULTFLASH_FS_CONF_INIT(dev,type,name)

#define AT_DEFAULTFLASH_FS_OPEN(file,conf,ctrl,filename,err) \
  do { if (filename) *(file) = fopen(filename, "r"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_DEFAULTFLASH_FS_OPEN_WRITE(file,conf,filename,err) \
  do { if (filename) *(file) = fopen(filename, "w"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_FLASH_FILE_OPEN(file,is_write,filename,err) \
  do { *(file) = fopen(filename, is_write?"w":"r"); *(err) = *(file) == NULL; } while(0)

#define AT_FLASH_FILE_CLOSE(file) \
  fclose(*file)

#define AT_DEFAULTFLASH_FS_OPEN_SET_SIZE(file, size)

#define AT_DEFAULTFLASH_FS_CLOSE(file) \
  fclose(*file)

#define AT_DEFAULTFLASH_FS_FC_COPY(file,ext,loc,size,dir,event) \
  __at_defaultflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_DEFAULTFLASH_FS_FC_COPY2D(file, ext,loc,size,stride,len,dir,event) \
  __at_defaultflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_DEFAULTFLASH_FS_FC_WAIT(file,event)

#define AT_DEFAULTFLASH_FS_CL_COPY(file,ext,loc,size,dir,event) \
  __at_defaultflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_DEFAULTFLASH_FS_CL_COPY2D(file, ext,loc,size,stride,len,dir,event) \
  __at_defaultflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_DEFAULTFLASH_FS_CL_WAIT(file,event)

/*
 * VFS
 */

typedef int AT_VFS_FS_CONF_T;
typedef FILE *AT_VFS_FS_T;
typedef unsigned int AT_VFS_FS_EXT_ADDR_TYPE;
typedef void *AT_VFS_FS_INT_ADDR_TYPE;
typedef int AT_VFS_FS_FC_EVENT;
typedef int AT_VFS_FS_CL_EVENT;

#define AT_VFS_FS_EXT2LOC 0
#define AT_VFS_FS_LOC2EXT 1
 
#define AT_VFS_FS_CONF_INIT(dev,type,name)

#define AT_VFS_FS_OPEN(file,conf,ctrl,filename,err) \
  do { if (filename) *(file) = fopen(filename, "r"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_VFS_FS_OPEN_WRITE(file,conf,filename,err) \
  do { if (filename) *(file) = fopen(filename, "w"); *(err) = (filename && (*(file) == NULL)); } while(0)

#define AT_VFS_FILE_OPEN(file,is_write,filename,err) \
  do { *(file) = fopen(filename, is_write?"w":"r"); *(err) = *(file) == NULL; } while(0)

#define AT_VFS_FILE_CLOSE(file) \
  fclose(*file)

#define AT_VFS_FS_OPEN_SET_SIZE(file, size)

#define AT_VFS_FS_CLOSE(file) \
  fclose(*file)

#define AT_VFS_FS_FC_COPY(file,ext,loc,size,dir,event) \
  __at_defaultflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_VFS_FS_FC_COPY2D(file, ext,loc,size,stride,len,dir,event) \
  __at_defaultflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_VFS_FS_FC_WAIT(file,event)

#define AT_VFS_FS_CL_COPY(file,ext,loc,size,dir,event) \
  __at_defaultflash_fs_copy(*(file), ext, loc, size, dir)

#define AT_VFS_FS_CL_COPY2D(file, ext,loc,size,stride,len,dir,event) \
  __at_defaultflash_fs_copy_2d(*(file), ext, loc, size, stride, len, dir)

#define AT_VFS_FS_CL_WAIT(file,event)

/*
 * DMA
 */

typedef unsigned int AT_L2_EVENT;
typedef char *AT_L2_EXT_ADDR_TYPE;
typedef char *AT_L2_LOC_ADDR_TYPE;

typedef char *AT_L2_POINTER;
typedef char *AT_L1_POINTER;
typedef char *AT_L2_INT_ADDR_TYPE;

#define AT_L2_EXT2LOC 0
#define AT_L2_LOC2EXT 1
 
/* Internal counter for debug purpose, track the amount of transfered data to/from L2/L3 */
// unsigned int __L3_Read __attribute__((__common__)), __L3_Write __attribute__((__common__)), __L2_Read __attribute__((__common__)), __L2_Write __attribute__((__common__));

#define AT_L2_COPY(dev,ext,loc,size,dir,event) \
do { \
  int i; \
  char *__To   = (dir==AT_L2_EXT2LOC)?((char *) (loc)):((char *) (ext)); \
  char *__From = (dir==AT_L2_EXT2LOC)?((char *) (ext)):((char *) (loc)); \
 \
  if (dir==AT_L2_EXT2LOC) { \
    if (0) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (0) __L3_Write += size; else __L2_Write += size; \
  } \
 \
  for (i=0; i<size; i++) __To[i] = __From[i]; \
} while (0)

#define AT_L2_COPY_MERGED(dev,ext,loc,size,dir,event) AT_L2_COPY(dev,ext,loc,size,dir,event)

#define AT_L2_COPY2D(dev,ext,loc,size,stride,length,dir,event) \
do { \
  int CopyIn = (dir==AT_L2_EXT2LOC); \
  char *__To   = CopyIn?((char *) (loc)):((char *) (ext)); \
  char *__From = CopyIn?((char *) (ext)):((char *) (loc)); \
  int i, j, Chunk; \
 \
  if (dir==AT_L2_EXT2LOC) { \
    if (0) __L3_Read += size; else __L2_Read += size; \
  } else { \
    if (0) __L3_Write += size; else __L2_Write += size; \
  } \
  for (Chunk=0; Chunk<size; Chunk+=length)  { \
    for (i=0; i<length; i++) __To[i] = __From[i]; \
      if (CopyIn) { \
      __From += stride; __To += length; \
    } else { \
      __To += stride; __From += length; \
    } \
  } \
} while (0)

#define AT_L2_COPY2D_MERGED(dev,ext,loc,size,stride,length,dir,event) AT_L2_COPY2D(dev,ext,loc,size,stride,length,dir,event)

#define AT_L2_WAIT(dev,event)



/*
 * Team
 */

typedef void (*AT_FORK_FUN_TYPE)(void *); 
typedef void *AT_FORK_ARG_TYPE;

#define AT_FORK(nb_cores,entry,arg)
#define AT_FORK_CC(nb_cores,entry,arg)
#define AT_FORK_WAIT()

#define AT_FORK_ASYNC(nb_cores,entry,arg)
#define AT_FORK_ASYNC_WAIT()

#define AT_DELEGATE_FC(func, arg) func(arg)
#define AT_DELEGATE_FC_WRAPPER(func, arg)

#define AT_YIELD()	(0)

#define AT_UDMA_MEMCPY_L2_L2(__in, __out, __size) AT_L2_COPY(0,__in,__out,__size,AT_L2_EXT2LOC,0)

typedef enum
{
    PI_CL_DMA_DECOMPRESSOR_TRANSF_EXT_LIN_LOC_LIN = ((uint8_t)0), // linear L2/linear TCDM
    PI_CL_DMA_DECOMPRESSOR_TRANSF_EXT_2D_LOC_LIN  = ((uint8_t)1), // 2D L2/linear TCDM
    PI_CL_DMA_DECOMPRESSOR_TRANSF_EXT_LIN_LOC_2D  = ((uint8_t)2), // linear L2/2D TCDM
} pi_cl_dma_decompressor_transfer_type_e;

typedef struct pi_cl_dma_decompressor_2d_transfer
{
    uint16_t count;  /*!< number of items in a row */
    uint16_t stride; /*!< number of items from the start of a row to the next one*/
} pi_cl_dma_decompressor_2d_transfer_t;

typedef union
{
    struct
    {
        uint32_t decompr_mode       : 2;  //!< Decompression Mode: b00: T1; b01: T2; b11:T3; b10: reserved.
        uint32_t extension_type     : 2;  //!< Extension Type: b00: 8-bit; b01: 16-bit; b11: 32bit; b10: reserved.
        uint32_t item_bit_width     : 5;  //!< Size of compressed data item in L2. Allowed sizes are 1 to 31 for T1, 1 to 15 for T2 and T3. Warning: An illegal configuration will be handled like a 1-bit width configuration
        uint32_t sign_extension     : 1;  //!< Sign extension during decompression: 0: Unsigned; 1: Signed.
        uint32_t start_bit          : 3;  //!< Bit offset (in the byte) for L2 start address during decompression or compression.
        uint32_t decompr_direction  : 1;  //!< Transfer direction: 0: TX (decompression); 1: RX (compression T1).
        uint32_t start_byte         : 2;  //!< Byte offset (in a 32-bit word) in L2 start address during decompression or compression.
        uint32_t items_to_transfer  : 16; //!< Total items to compress/decompress during a transfer.
    };
    uint32_t raw;                         //!< Register content raw version 
}__attribute__((packed))pi_cl_dma_decompressor_conf_reg_t;

typedef union
{
    struct
    {
        uint8_t update_lut      : 1; //!< Trigger a LUT write process during the Exec command
        uint8_t update_2d_ext   : 1; //!< Allows to write L2 2D transfer registers during the Exec command
        uint8_t update_2d_loc   : 1; //!< Allows to write TCDM 2D transfer registers during the Exec command
        uint8_t unused          : 5; //!< Not used
    };
    uint8_t all; //!< Used to check if at least one flag is set. 
}pi_cl_decompressor_flag_t;

typedef struct pi_cl_dma_decompressor_cmd_s
{
    char *                                loc;                //!< Cluster TCDM address
    char *                                ext;                //!< L2 address
    pi_cl_dma_decompressor_conf_reg_t       conf;               //!< CONF_REG register content
    pi_cl_dma_decompressor_transfer_type_e  transf_type;        //!< L2->TCDM (decompression), TCDM->L2 (compression)
    pi_cl_dma_decompressor_2d_transfer_t    l2_2d;              //!< Parameters for the L2 2D transfer
    pi_cl_dma_decompressor_2d_transfer_t    tcdm_2d;            //!< Parameters for the TCDM 2 transfer
    uint32_t                                special_symbol;     //!< special symbol (only used in T3 mode)   
    void                                    *lut;               //!< array containing LUT elements. Can be a uin8_t or uint16_t depending item_bit_width
    uint8_t                                 lut_size;           //!< number of elements in the LUT (max 256)
    uint8_t                                 done;               //!< done flag, set by the internal driver to 1 when transfer is done 
    struct pi_cl_dma_decompressor_cmd_s*    next_cmd;           //!< Pointer to the next command. Reserved for runtime usage
    pi_cl_decompressor_flag_t               flag;               //!< Bitfield structure to gather all decompressor's flags.
    char * lastext;
    char * lastloc;
}pi_cl_dma_decompressor_cmd_t;

typedef char * AT_COMPRESSOR_EXT_ADDR_TYPE;
typedef char * AT_COMPRESSOR_INT_ADDR_TYPE;
typedef pi_cl_dma_decompressor_cmd_t AT_COMPRESSOR_EVENT_TYPE;

#define PI_CL_DMA_DECOMPRESSOR_MODE_T2 0
#define PI_CL_DMA_DECOMPRESSOR_MODE_T3 1
#define PI_CL_DMA_DECOMPRESSOR_DIR_EXT2LOC 0
#define PI_CL_DMA_DECOMPRESSOR_EXT_TYPE_8 0
#define PI_CL_DMA_DECOMPRESSOR_EXT_TYPE_16 1
#define PI_CL_DMA_DECOMPRESSOR_EXT_SIGN_UNSIGNED 0

#define PI_CL_DMA_DECOMPRESSOR_CMD(__CMD) \
do { \
	unsigned char *l2_addr = (__CMD)->ext+(__CMD)->conf.start_byte; \
	unsigned char *l1_addr = (__CMD)->loc; \
	int start_bit = (__CMD)->conf.start_bit; \
	int cnt = 0; \
	int read_bit = 0, idx = 0; \
	int read_prefix = (__CMD)->conf.decompr_mode == PI_CL_DMA_DECOMPRESSOR_MODE_T3; \
  (__CMD)->lastext = l2_addr; (__CMD)->lastloc = l1_addr; \
	while (cnt < (__CMD)->conf.items_to_transfer) { \
		if (read_prefix) { \
			if (*l2_addr&(1<<(start_bit))) { \
				read_prefix = 0; \
			} else { \
				if ((__CMD)->conf.extension_type==PI_CL_DMA_DECOMPRESSOR_EXT_TYPE_16) { \
					*((unsigned short *) l1_addr) = ((unsigned short *)((__CMD)->lut))[(__CMD)->lut_size]; \
					l1_addr += 2; \
				} else { \
					*(l1_addr++) = ((unsigned char *)((__CMD)->lut))[(__CMD)->lut_size]; \
				} \
				cnt++; \
			} \
			start_bit++; \
		} else { \
      if (*l2_addr&(1<<(start_bit))) idx |= (1<<read_bit); \
			start_bit++; \
			read_bit++; \
			if (read_bit >= (__CMD)->conf.item_bit_width) { \
				if ((__CMD)->conf.extension_type==PI_CL_DMA_DECOMPRESSOR_EXT_TYPE_16) { \
					*((unsigned short *)l1_addr) = ((unsigned short *)((__CMD)->lut))[idx]; \
					l1_addr += 2; \
				} else { \
					*(l1_addr++) = ((unsigned char *)((__CMD)->lut))[idx]; \
				} \
				cnt++; \
        read_bit = 0; \
        idx = 0; \
        read_prefix = (__CMD)->conf.decompr_mode == PI_CL_DMA_DECOMPRESSOR_MODE_T3; \
			} \
		} \
		if (start_bit>=8) { \
			l2_addr++; \
			start_bit = 0; \
		} \
	} \
} while(0)

#define AT_INIT_COMPRESS(__event) \
  (__event).lastext = (char * ) 0; \
  (__event).lastloc = (char * ) 0; \

#define AT_COMPRESS_CMD(__lut, __lut_size, __lut_bits, __val_len, __is_sparse, __sparse_val) \
{ \
	.ext            = (char * ) 0,\
	.loc            = (char * ) 0,\
  .conf = { \
    .decompr_mode = ((__is_sparse)?PI_CL_DMA_DECOMPRESSOR_MODE_T3:PI_CL_DMA_DECOMPRESSOR_MODE_T2),\
    .extension_type = (((__val_len)==1)?PI_CL_DMA_DECOMPRESSOR_EXT_TYPE_8:PI_CL_DMA_DECOMPRESSOR_EXT_TYPE_16),\
    .item_bit_width = (__lut_bits),\
    .sign_extension = PI_CL_DMA_DECOMPRESSOR_EXT_SIGN_UNSIGNED, \
    .start_bit = 0, \
    .decompr_direction = PI_CL_DMA_DECOMPRESSOR_DIR_EXT2LOC, \
    .start_byte = 0, \
    .items_to_transfer = 0 \
  },\
  .transf_type = PI_CL_DMA_DECOMPRESSOR_TRANSF_EXT_LIN_LOC_LIN, \
  .l2_2d = { .count = 0, .stride = 0 }, \
  .tcdm_2d = { .count = 0, .stride = 0 }, \
  .special_symbol = __sparse_val, \
  .lut = (__lut), \
  .lut_size = (__lut_size), \
  .done = 0, \
  .next_cmd = 0, \
  .flag = { .all = 0 }, \
  .lastext = (char * ) 0, \
  .lastloc = (char * ) 0 \
}

#define AT_COMPRESSOR_COPY(__file, __ext, __loc, __size, __dir, __event) \
do {                                      	\
	(__event)->ext = (char *)(((uintptr_t)(__ext))&((uintptr_t)-4));               \
	(__event)->loc = (__loc);                    \
	(__event)->conf.start_byte = (unsigned char)(((uintptr_t)(__ext))&(uintptr_t)3);         \
	(__event)->conf.items_to_transfer = (__size);                  \
	PI_CL_DMA_DECOMPRESSOR_CMD(__event);   \
} while(0)

#define AT_COMPRESSOR_WAIT(file,event)

#define AT_SET_COMPRESSOR_UPDATE(__event) \
do { \
  if ((__event)->conf.decompr_mode == PI_CL_DMA_DECOMPRESSOR_MODE_T3) {\
    if ((__event)->conf.extension_type==PI_CL_DMA_DECOMPRESSOR_EXT_TYPE_16) { \
      (__event)->special_symbol = (int)((unsigned short *) (__event)->lut)[1<<(__event)->conf.item_bit_width];\
		} else { \
      (__event)->special_symbol = (int)((unsigned char *) (__event)->lut)[1<<(__event)->conf.item_bit_width];\
		}\
  }\
} while (0) \


#endif

#endif
