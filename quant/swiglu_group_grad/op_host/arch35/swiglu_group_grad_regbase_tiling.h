/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_grad_tiling.h
 * \brief SwigluGroupGrad tiling header for Ascend950 (DAV_3510) architecture
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_SWIGLU_GROUP_GRAD_ARCH35_OPTILING
#define OPS_BUILD_IN_OP_TILING_RUNTIME_SWIGLU_GROUP_GRAD_ARCH35_OPTILING

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_templates_registry.h"
#include "swiglu_group_grad_tiling_base.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;
using Ops::Base::FloorDiv;

class SwigluGroupGradArch35Tiling : public SwigluGroupGradTilingBase {
public:
    explicit SwigluGroupGradArch35Tiling(gert::TilingContext* context) : SwigluGroupGradTilingBase(context) {};
    ~SwigluGroupGradArch35Tiling() override {};

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    ge::graphStatus CalcTilingStrategy();
    ge::graphStatus SetTilingData() const;

    ge::graphStatus ComputeDataTypeParams(int64_t& HA, int64_t& dim2HA, int64_t& dt, int64_t& ubUsable);
    int64_t CalcNormalUbBytes(int64_t rows, int64_t HA, int64_t dim2HA, int64_t dt);
    int64_t CalcSplitUbBytes(int64_t chunkH, int64_t HA, int64_t dt);
    ge::graphStatus TryCalcNormalTiling(
        int64_t HA, int64_t dim2HA, int64_t dt, int64_t ubUsable, int64_t& splitHidden, int64_t& blkH);
    ge::graphStatus TryCalcSplitTiling(
        int64_t HA, int64_t dt, int64_t ubUsable, int64_t& ubChunkH, int64_t& numChunksPerRow, int64_t& blkH);
    void ComputeBlockDist(int64_t blkH, int64_t& rFB);
    void FillTilingFields(
        int64_t HA, int64_t blkH, int64_t splitHidden, int64_t ubChunkH, int64_t numChunksPerRow, int64_t rFB);

    SwigluGroupGradTilingData* tiling = nullptr;
    uint64_t schMode_ = TPL_REGBASE_KERNEL;
};

} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_SWIGLU_GROUP_GRAD_ARCH35_OPTILING