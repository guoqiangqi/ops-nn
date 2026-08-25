/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not, except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_clear_float_status_compile_info.h
 * \brief Shared CompileInfo definition for npu_clear_float_status (L7: 方案 B 共享头文件)
 *
 * 消除 tiling_arch35.cpp 和 UT 中 NPUClearFloatStatusCompileInfo 空结构体的重复定义。
 */

#ifndef NPU_CLEAR_FLOAT_STATUS_COMPILE_INFO_H_
#define NPU_CLEAR_FLOAT_STATUS_COMPILE_INFO_H_

namespace optiling {
// NPUClearFloatStatus 无需编译期持久化信息（TilingParse 回调为空操作）
struct NPUClearFloatStatusCompileInfo {};
}  // namespace optiling

#endif  // NPU_CLEAR_FLOAT_STATUS_COMPILE_INFO_H_
