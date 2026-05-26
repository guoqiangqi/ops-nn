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
 * \file foreach_add_list_tiling_data.h
 * \brief Tiling data structure for foreach_add_list operator.
 */

#ifndef FOREACH_ADD_LIST_TILING_DATA_H
#define FOREACH_ADD_LIST_TILING_DATA_H

constexpr int32_t FOREACH_ADD_LIST_MAX_TENSOR_NUM = 24;

class ForeachAddListTilingData {
public:
    int32_t needCoreNum;
    int32_t tensorCount;
    int64_t totalElements;
    int64_t perCoreElements;
    int64_t cumulativeOffsets[FOREACH_ADD_LIST_MAX_TENSOR_NUM];
};

#endif // FOREACH_ADD_LIST_TILING_DATA_H
