#ifndef SCATTER_MAX_TILING_DEF_H
#define SCATTER_MAX_TILING_DEF_H
#include "kernel_tiling/kernel_tiling.h"
#include <cstdint>
#include <cstring>
#define __CCE_UT_TEST__

struct ScatterMaxTilingData;

inline void IScatterMaxTilingDataCopy(uint8_t* tiling, void* dst, size_t sz) { memcpy(dst, tiling, sz); }

#define GET_TILING_DATA(t, p)                                  \
    ScatterMaxTilingData t;                                    \
    IScatterMaxTilingDataCopy(p, &t, sizeof(ScatterMaxTilingData))

#define GET_TILING_DATA_WITH_STRUCT(S, t, p)                   \
    S t;                                                       \
    IScatterMaxTilingDataCopy(p, &t, sizeof(S))
#endif