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
 * \file fake_mx_quant_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_H
#include "tiling/tiling_api.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FakeMxQuantTilingData)
TILING_DATA_FIELD_DEF(int64_t, tilingKey);
TILING_DATA_FIELD_DEF(int64_t, ubSize);                 // UB字节数大小
TILING_DATA_FIELD_DEF(int64_t, vfLen);                  // 寄存器长度
TILING_DATA_FIELD_DEF(int64_t, roundMode);              // 数据类型转换的模式
TILING_DATA_FIELD_DEF(int64_t, quantDataType);          // 量化结果的数据类型
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);               // OCP实现或cuBLAS实现，默认OCP实现
TILING_DATA_FIELD_DEF(int64_t, blockSize);              // 仅支持32
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);           // 总核数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);            // 实际使用的核数
TILING_DATA_FIELD_DEF(int64_t, colNormalCoreNum);       // 列方向的头核数
TILING_DATA_FIELD_DEF(int64_t, colTailCoreNum);         // 列方向的尾核数
TILING_DATA_FIELD_DEF(int64_t, rowNormalCoreNum);       // 行方向的头核数
TILING_DATA_FIELD_DEF(int64_t, rowTailCoreNum);         // 行方向的尾核数
TILING_DATA_FIELD_DEF(int64_t, rowNum);                 // 合轴之后的-2轴大小
TILING_DATA_FIELD_DEF(int64_t, colNum);                 // 合轴之后的-1轴大小
TILING_DATA_FIELD_DEF(int64_t, colNormalBlockNum);      // 行方向头核处理的块数
TILING_DATA_FIELD_DEF(int64_t, colTailBlockNum);        // 行方向尾核处理的块数
TILING_DATA_FIELD_DEF(int64_t, colTailLen);             // 行方向尾核的尾块长度
TILING_DATA_FIELD_DEF(int64_t, rowNormalBlockNum);      // 列方向头核处理的块数
TILING_DATA_FIELD_DEF(int64_t, rowTailBlockNum);        // 列方向尾核处理的块数
TILING_DATA_FIELD_DEF(int64_t, rowTailLen);             // 列方向尾核的尾块长度
TILING_DATA_FIELD_DEF(int64_t, maxUbBlockNum);          // UB最大能放下的Block（1×256）数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FakeMxQuant, FakeMxQuantTilingData)

struct FakeMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct FakeMxQuantTilingParam {
    int64_t tilingKey = 0;
    int64_t ubSize = 0;
    int64_t vfLen = 0;
    int64_t roundMode = 0;
    int64_t quantDataType = 0;
    int64_t scaleAlg = 0;
    int64_t blockSize = 0;
    int64_t totalCoreNum = 0;
    int64_t usedCoreNum = 0;
    int64_t colNormalCoreNum = 0;
    int64_t colTailCoreNum = 0;
    int64_t rowNormalCoreNum = 0;
    int64_t rowTailCoreNum = 0;
    int64_t rowNum = 1;
    int64_t colNum = 1;
    int64_t colNormalBlockNum = 0;
    int64_t colTailBlockNum = 0;
    int64_t colTailLen = 0;
    int64_t rowNormalBlockNum = 0;
    int64_t rowTailBlockNum = 0;
    int64_t rowTailLen = 0;
    int64_t maxUbBlockNum = 0;
    int64_t workspaceSize = 0;
};

enum class RoundModeList
{
    MODE_ROUND = 0,
    MODE_FLOOR = 1,
    MODE_CEIL = 2,
    MODE_TRUNC = 3,
    MODE_RINT = 4,
    MODE_HYBRID = 5,
    MODE_UNDEFINED = -1,
};

class FakeMxQuantTiling {
public:
    explicit FakeMxQuantTiling(gert::TilingContext* context) : context_(context)
    {}
    ~FakeMxQuantTiling()
    {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetAttr();
    ge::graphStatus CheckDtype() const;
    ge::graphStatus CheckShape() const;
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus MergeAxis();
    ge::graphStatus SetTilingParams();

    void SetTilingKey();
    void SetTilingData();
    void PrintTilingData();
    void SplitCore(int64_t blockW, int64_t blockSize);

    RoundModeList GetRoundMode(const std::string& roundMode);

private:
    uint64_t roundMode_ = 0;
    uint64_t scaleAlg_ = 0;
    uint64_t mode_ = 0;
    gert::TilingContext* context_ = nullptr;
    FakeMxQuantTilingData tilingData;
    FakeMxQuantTilingParam tilingParams;
};

} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_H