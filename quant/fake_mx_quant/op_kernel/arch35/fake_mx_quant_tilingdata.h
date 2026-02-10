/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FAKE_MX_QUANT_TILINGDATA_H
#define FAKE_MX_QUANT_TILINGDATA_H

#include <cstdint>

struct FakeMxQuantTilingData {
    int64_t tilingKey;
    int64_t ubSize;                 // UB字节数大小
    int64_t vfLen;                  // 寄存器长度
    int64_t roundMode;              // 数据类型转换的模式
    int64_t quantDataType;          // 量化结果的数据类型
    int64_t scaleAlg;               // OCP实现/cuBLAS实现/Dynamic Dtype Range实现，默认OCP实现
    int64_t blockSize;              // 仅支持32
    int64_t totalCoreNum;           // 总核数
    int64_t usedCoreNum;            // 实际使用的核数
    int64_t colTileNum;             // 列方向切核数
    int64_t rowTileNum;             // 行方向切核数
    int64_t rowNum;                 // 合轴之后的-2轴大小
    int64_t colNum;                 // 合轴之后的-1轴大小
    int64_t colNormalBlockNum;      // 列方向头核处理的块数（1×256）
    int64_t colTailLen;             // 列方向尾块长度
    int64_t rowNormalBlockNum;      // 行方向头核处理的块数（1行）
    int64_t rowTailLen;             // 行方向尾块长度
    int64_t maxUbBlockNum;          // UB最大能放下的Block（1×32）数
    float dstTypeMax;               // 默认值0代表max_type为目标数据类型的最大值，若传入其他数值则按照传入数值计算scale
    float invDstTypeMax;            // dstTypeMax的倒数值
};
#endif // FAKE_MX_QUANT_TILINGDATA_H