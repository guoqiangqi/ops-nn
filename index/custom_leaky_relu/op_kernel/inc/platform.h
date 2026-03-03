/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file platform.h
 * \brief 平台相关配置头文件
 * \details 定义平台相关的常量，如向量寄存器大小等
 */

#ifndef __PLATFORM_H__
#define __PLATFORM_H__

#include <cstdint>

namespace platform {

/**
 * \brief 获取向量寄存器大小
 * \return 向量寄存器大小（字节）
 * 
 * Ascend 950平台的向量寄存器大小为256字节
 */
constexpr uint32_t GetVRegSize() {
    return 256;  // 256 bytes for Ascend 950
}

} // namespace platform

#endif // __PLATFORM_H__
