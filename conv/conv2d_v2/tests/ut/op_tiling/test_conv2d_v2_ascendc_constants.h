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
 * \file test_conv2d_v2_ascendc_constants.h
 * \brief test_conv2d_v2_ascendc_constants.h
 */

#ifndef CONV2D_TEST_CONSTANTS_H
#define CONV2D_TEST_CONSTANTS_H

namespace conv_api_tiling_test {
// 硬件相关常量
constexpr uint32_t CUBE_M0 = 16;
constexpr uint32_t CUBE_N0 = 16;
constexpr uint32_t CUBE_K0_32 = 32;
constexpr uint32_t CUBE_K0_16 = 16;
constexpr uint32_t CUBE_K0_8 = 8;
constexpr uint32_t CUBE_C0_SIZE = 32;
constexpr uint32_t AIC_NUM = 32;


// 内存相关常量
constexpr uint32_t MEM_SIZE_64B = 64;
constexpr uint32_t MEM_SIZE_128B = 128;
constexpr uint32_t MEM_SIZE_1K = 1024;
constexpr uint32_t MEM_SIZE_4K = 4096;
constexpr uint32_t MEM_SIZE_64K = 65536;
constexpr uint32_t MEM_SIZE_100K = 102400;
constexpr uint32_t MEM_SIZE_212K = 217088;
constexpr uint32_t MEM_SIZE_256K = 262144;
constexpr uint32_t MEM_SIZE_512K = 524288;
constexpr uint32_t MEM_SIZE_300K = 307200;

// 基本块相关常量
constexpr uint32_t BASICBLOCK_BOUNDARY_VALUE_64 = 64;
constexpr uint32_t BASICBLOCK_BOUNDARY_VALUE_128 = 128;
constexpr uint32_t BASICBLOCK_INIT_VALUE_64 = 64;
constexpr uint32_t BASICBLOCK_INIT_VALUE_128 = 128;
constexpr uint32_t BASICBLOCK_INIT_VALUE_256 = 256;
constexpr uint32_t BASICBLOCK_INIT_VALUE_512 = 512;
constexpr uint32_t BASICBLOCK_INIT_VALUE_1024 = 1024;

} // namespace conv_api_tiling_test

#endif // CONV2D_TEST_CONSTANTS_H