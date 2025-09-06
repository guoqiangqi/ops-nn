#ifndef TEST_FATRELU_MUL_H
#define TEST_FATRELU_MUL_H

#include "kernel_tiling/kernel_tiling.h"

#include <cstdint>
#include <cstring>

// #define DT_BF16 bfloat16_t
// #define ORIG_DTYPE_START DT_BF16
#define __CCE_UT_TEST__


#define __aicore__

struct SquaredReluTilingData {
  int32_t elementNum = 8;
  uint32_t needCoreNum = 1;
};

inline void ISquaredReluTilingData(uint8_t* tiling, SquaredReluTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(SquaredReluTilingData));
}

#define GET_TILING_DATA(tilingData, tilingPointer)                            \
  SquaredReluTilingData tilingData;                           \
  ISquaredReluTilingData(tilingPointer, &tilingData)
#endif