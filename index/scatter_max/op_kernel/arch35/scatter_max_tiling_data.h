/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_max_tiling_data.h
 * \brief ScatterMax tiling data struct
 */

#ifndef _SCATTER_MAX_TILING_DATA_H_
#define _SCATTER_MAX_TILING_DATA_H_

struct ScatterMaxTilingData {
    int32_t needCoreNum = 0;    // 需要的核数
    int64_t indicesNum = 0;     // M：indices 的元素数量
    int64_t innerSize = 0;      // C*...*K：var 每行的元素数量
    int64_t varFirstDim = 0;    // N：var 的第一维大小
    int64_t totalWork = 0;      // M × innerSize：总工作量
};
#endif