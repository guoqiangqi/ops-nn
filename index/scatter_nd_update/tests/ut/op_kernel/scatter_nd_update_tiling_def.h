/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_SCATTER_ND_UPDATE_TILING_DEF_H_
#define _TEST_SCATTER_ND_UPDATE_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <kernel_tiling/kernel_tiling.h>

// 复用 kernel 侧真实 tiling 定义：与本文件同仓库的原始头（include guard 保证与 kernel TU
// 中拷贝副本一致，不产生重定义），fast path 的 ScatterNdUpdateFastHeader 也由该头提供
#include "../../../op_kernel/arch35/scatter_nd_update_struct.h"

// 覆盖生成的 *_tiling_data.h 中基于 TestUtDefaultTilingStruct 的 GET_TILING_DATA：
// CPU 仿真下直接按真实结构 memcpy 初始化（与 index_fill 的 tiling_def 惯例一致；
// GM_ADDR 在该阶段尚未定义，入参使用 uint8_t*）
inline void InitScatterNdUpdateTilingData(uint8_t* tiling, ScatterNdUpdateRegBaseTilingData* data)
{
    (void)memcpy(data, tiling, sizeof(ScatterNdUpdateRegBaseTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)       \
    ScatterNdUpdateRegBaseTilingData tiling_data;      \
    InitScatterNdUpdateTilingData(tiling_arg, &tiling_data)
#endif
