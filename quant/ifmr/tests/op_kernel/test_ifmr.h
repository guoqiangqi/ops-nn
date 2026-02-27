#ifndef _FAST_OP_TEST_IFMR_H_
#define _FAST_OP_TEST_IFMR_H_

#include "kernel_tiling/kernel_tiling.h"
struct IfmrTilingData {
    float minPercentile;
    float maxPercentile;
    float searchRange[2];
    float searchStep;
    bool withOffset;
    int quantBits;
    int dataLength;
    int cumsumLength;
};

#define DTYPE_X int64_t

#pragma pack(1)

#pragma pack()

#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
  __ubuf__ tilingStruct* tilingDataPointer =                                \
        reinterpret_cast<__ubuf__ tilingStruct*>((__ubuf__ uint8_t*)(tilingPointer));

#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)    \
  CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer);

#define GET_TILING_DATA(tilingData, tilingPointer)                          \                                
  IfmrTilingData tilingData;                                                \                       
  INIT_TILING_DATA(IfmrTilingData, tilingDataPointer, tilingPointer);       \                       
  (tilingData).minPercentile = tilingDataPointer->minPercentile;            \                                               
  (tilingData).maxPercentile = tilingDataPointer->maxPercentile;            \                                  
  (tilingData).searchRange[0] = tilingDataPointer->searchRange[0];          \                                  
  (tilingData).searchRange[1] = tilingDataPointer->searchRange[1];          \                                         
  (tilingData).searchStep = tilingDataPointer->searchStep;                  \            
  (tilingData).withOffset = tilingDataPointer->withOffset;                  \                             
  (tilingData).quantBits = tilingDataPointer->quantBits;                    \           
  (tilingData).dataLength = tilingDataPointer->dataLength;                  \                       
  (tilingData).cumsumLength = tilingDataPointer->cumsumLength;
#endif // _FAST_OP_TEST_IFMR_H_