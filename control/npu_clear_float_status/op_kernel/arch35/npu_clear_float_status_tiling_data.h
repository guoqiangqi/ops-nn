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
 * \file npu_clear_float_status_tiling_data.h
 * \brief Tiling data struct for npu_clear_float_status
 *
 * MDE 文档"Tiling参数定义"章节:
 *   struct NPUClearFloatStatusTilingData {
 *       int32_t needCoreNum;  // 需要启动的核数（= 物理核数）
 *   };
 *   ⚠️ 本算子无数据切分参数，输出固定 (8,) float32
 *   ⚠️ 线程数不在 TilingData 中（编译期常量 THREAD_NUM=128）
 */

#ifndef __NPU_CLEAR_FLOAT_STATUS_TILING_DATA_H__
#define __NPU_CLEAR_FLOAT_STATUS_TILING_DATA_H__

struct NPUClearFloatStatusTilingData {
    int32_t needCoreNum = 0;  // 需要启动的核数（= 物理核数）
};

#endif
