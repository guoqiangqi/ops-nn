/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * \file sort_lib_params.h
 * \brief SortLib kernel-side parameter struct.
 */

#ifndef SORT_LIB_PARAMS_H
#define SORT_LIB_PARAMS_H

#include <cstdint>

namespace SortLib {

struct SortParams {
    uint32_t numTileData       = 0;
    uint32_t tileCount         = 0;
    uint32_t activeCores       = 0;
    uint32_t tmpUbSize         = 0;
    int64_t  totalElements     = 0;
    uint32_t isSingleCore      = 0;
};

} // namespace SortLib

#endif
