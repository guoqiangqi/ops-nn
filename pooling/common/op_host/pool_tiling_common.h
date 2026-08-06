/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#ifndef POOLING_COMMON_POOL_TILING_COMMON_H_
#define POOLING_COMMON_POOL_TILING_COMMON_H_

#include <algorithm>
#include "op_host/platform_util.h"

namespace PoolingCommon {

static inline int64_t ShrinkInnerStrict(int64_t total, int64_t curInner, int64_t limit = 1)
{
    if (curInner <= limit) {
        return limit;
    }
    const int64_t curOuter = Ops::Base::CeilDiv(total, curInner);
    int64_t nextInner = Ops::Base::CeilDiv(total, curOuter + 1);
    if (nextInner >= curInner) {
        nextInner = curInner - 1;
    }
    return std::max<int64_t>(limit, nextInner);
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_TILING_COMMON_H_
