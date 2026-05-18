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
 * \file modulate_struct.h
 * \brief modulate tiling data
 */

#ifndef RADIX_TOPK_STRUCT_H
#define RADIX_TOPK_STRUCT_H

#pragma pack(push, 8)
struct RadixTopKTilingData {
    uint64_t coreNum = 48;
    uint64_t formerCoreNum = 33;    // 主核数量
    uint64_t tailCoreNum = 15;      // 尾核数量
    uint64_t formerTileNum = 2;  // 主核tile数
    uint64_t tailTileNum = 1;    // 尾核tile数
    uint64_t formerTileLen = 14336;  // 主核tile长度
    uint64_t tailTileLen = 4160;     // 尾核tile长度
    uint64_t batch = 1;
    uint64_t sortLen = 1151040;   // 排序轴长度
    uint64_t kValue = 31795;      // topk值
    bool largest = true;            // 是否求最大k值
    bool sorted = true;             // 是否排序

    // uint64_t coreNum = 48;
    // uint64_t formerCoreNum = 33;    // 主核数量
    // uint64_t tailCoreNum = 15;      // 尾核数量
    // uint64_t formerTileNum = 897;  // 主核tile数
    // uint64_t tailTileNum = 896;    // 尾核tile数
    // uint64_t formerTileLen = 14336;  // 主核tile长度
    // uint64_t tailTileLen = 4160;     // 尾核tile长度
    // uint64_t batch = 1;
    // uint64_t sortLen = 617025600;   // 排序轴长度
    // uint64_t kValue = 3179520;      // topk值
    // bool largest = true;            // 是否求最大k值
    // bool sorted = true;             // 是否排序

    // uint64_t coreNum = 48;
    // uint64_t formerCoreNum = 22;    // 主核数量
    // uint64_t tailCoreNum = 26;      // 尾核数量
    // uint64_t formerTileNum = 2283;  // 主核tile数
    // uint64_t tailTileNum = 2282;    // 尾核tile数
    // uint64_t formerTileLen = 5632;  // 主核tile长度
    // uint64_t tailTileLen = 576;     // 尾核tile长度
    // uint64_t batch = 1;
    // uint64_t sortLen = 617025600;   // 排序轴长度
    // uint64_t kValue = 3179520;      // topk值
    // bool largest = true;            // 是否求最大k值
    // bool sorted = true;             // 是否排序

    // uint64_t tileNum = 2220;
    // uint64_t tileLen = 5632;
    // uint64_t sortLen = 600145920;
    // uint64_t kValue = 3000000;
    // uint64_t totalTileNum = 106560;
};
#pragma pack(pop)

#endif