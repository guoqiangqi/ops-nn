/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 */

/*
 * The op-kernel UT build force-includes this file before the generated A5
 * kernel source. Reuse the production tiling definition so the UT and the
 * kernel always agree on field names and layout.
 */
#ifndef __RENORM_TILING_H__
#define __RENORM_TILING_H__

#include <cstdint>
#include <cstring>

#include "../../../op_kernel/arch35/renorm_tiling_data.h"

template <typename T>
inline void InitTilingData(const uint8_t* tiling, T* const_data)
{
    std::memcpy(const_data, tiling, sizeof(T));
}

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData<tiling_struct>(tiling_arg, &tiling_data)
#endif

#endif
