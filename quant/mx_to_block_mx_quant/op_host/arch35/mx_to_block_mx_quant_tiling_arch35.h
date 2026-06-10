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
 * \file mx_to_block_mx_quant_tiling_arch35.h
 * \brief Tiling parameter and class declarations for MxToBlockMxQuant.
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MX_TO_BLOCK_MX_QUANT_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MX_TO_BLOCK_MX_QUANT_H

#include <cstdint>
#include <set>
#include <string>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "quant/mx_to_block_mx_quant/op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h"

namespace optiling {
using namespace Ops::NN::Optiling;

struct MxToBlockMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct MxToBlockMxQuantTilingParam {
    int64_t totalCoreNum{0};
    int64_t ubSize{0};
    uint32_t vfLen{0};
    int64_t dstType{0};
    int64_t usedCoreNum{0};
    int64_t rowNum{1};
    int64_t colNum{1};
    int64_t rowBlockLoopNum{1};
    int64_t colBlockLoopNum{1};
    int64_t rowTileNum{1};
    int64_t colTileNum{1};
    int64_t rowNormalBlockNum{1};
    int64_t colNormalBlockNum{1};
    int64_t rowTailLen{0};
    int64_t colTailLen{0};
    int64_t maxUbBlockNum{1};
    int64_t tilingKey{0};
};

class MxToBlockMxQuantTiling {
public:
    explicit MxToBlockMxQuantTiling(gert::TilingContext* context,
                                    const MxToBlockMxQuantTilingParam& tilingParam)
        : context_(context), tilingParam_(tilingParam), tilingData_{}
    {}
    ~MxToBlockMxQuantTiling() {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus SetTilingData(gert::TilingContext* context, const MxToBlockMxQuantTilingParam& tilingParam,
        MxToBlockMxQuantTilingData& TilingData);
    void CalcAxisSize(const gert::Shape& xShape);
    ge::graphStatus AutoTiling();
    std::set<int64_t> FindSplitCombo(int64_t usedCoreNum) const;
    int64_t CalcBytesPerBlock() const;
    void CalcTilingKey();
    void PrintTilingData();

private:
    gert::TilingContext* context_ = nullptr;
    MxToBlockMxQuantTilingParam tilingParam_;
    MxToBlockMxQuantTilingData tilingData_{};
};

} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_MX_TO_BLOCK_MX_QUANT_H
