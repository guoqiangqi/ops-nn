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
 * \file index_tiling_nocon_broadcast.h
 * \brief Non-continuous view x indices broadcast tiling class for Index operator (priority 5)
 */
#ifndef INDEX_TILING_NOCON_BROADCAST_H
#define INDEX_TILING_NOCON_BROADCAST_H

#include <string>
#include <vector>

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/arch35/index_tiling_data.h"
#include "index_tiling.h"
#include "index_tiling_no_continuous.h"

namespace optiling {
using namespace Index;

// strided view × indices broadcast 组合场景 tiling（仅 Index，dim ≤ 4）。
// 与 nocon(0)/broadcast(7) 的互斥关系：
//   nocon(0)      : indices 需广播 -> 拒绝（已有守卫）
//   nocon_bc(5)   : 需广播 && 存在非连续 view && xDim/B_rank/indicesNum ≤ 4 -> 接管
//   broadcast(7)  : 需广播 && 存在非连续 view -> 拒绝（已有守卫），与本模板严格互斥
class IndexNoConBroadcastTiling : public IndexNonContinuousTiling {
public:
    explicit IndexNoConBroadcastTiling(gert::TilingContext* context) : IndexNonContinuousTiling(context) {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus ComputeBroadcastInfo();
    void SetTilingData();

private:
    static constexpr uint32_t NOCON_BC_MAX_DIM = 4;
    uint32_t broadcastDimNum_ = 0;              // 公共形状 B 的维度数（B_rank）
    int64_t broadcastShape_[NOCON_BC_MAX_DIM] = {0, 0, 0, 0};
    // [index_j][B维d] 广播调整后的 view stride（广播维=0，其余保留 view stride，与 bc_cont 行主序步长的关键差异）
    int64_t indexBcStride_[NOCON_BC_MAX_DIM][NOCON_BC_MAX_DIM] = {{0}};
    int64_t indexInputShape_[NOCON_BC_MAX_DIM] = {0, 0, 0, 0};
    uint64_t indexSize_ = 0;                    // numel(B)
    gert::Shape indexShapesVec_[NOCON_BC_MAX_DIM];
    gert::Stride indexStridesVec_[NOCON_BC_MAX_DIM];
    IndexNoConBroadcastTilingData* tilingData_{nullptr};
};
} // namespace optiling
#endif // INDEX_TILING_NOCON_BROADCAST_H
