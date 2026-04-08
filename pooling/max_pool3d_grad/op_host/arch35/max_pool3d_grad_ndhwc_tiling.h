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
 * \file max_pool3d_grad_ndhwc_tiling.h
 * \brief
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_TILING_H_
#define MAX_POOL3D_GRAD_NDHWC_TILING_H_

#include "max_pool3d_grad_tiling.h"
#include "../../op_kernel/arch35/max_pool3d_grad_struct.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "util/math_util.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"

namespace optiling {
using namespace Pool3DGradNameSpace;

class MaxPool3DGradNDHWCTiling : public MaxPool3DGradTilingBase {
public:
    explicit MaxPool3DGradNDHWCTiling(gert::TilingContext* context) : MaxPool3DGradTilingBase(context)
    {}

    ~MaxPool3DGradNDHWCTiling() override
    {}

protected:
    void DoUBTiling();
    void InitializationVars();
    void BinarySearch(int64_t start, int64_t end, int64_t* value, int64_t rate = 1);
    bool TrySplitN();
    bool TrySplitAlignD();
    bool TrySplitAlignH();
    bool TrySplitAlignW();
    bool TrySplitAlignC();
    void SplitUnalignDHWC();
    bool IsMeetTargetCoreNum() const;
    bool IsMeetUBSize();
    void SearchBestTiling();
    void DynamicAdjustmentDWH();
    ge::graphStatus SetTilingData();
    uint64_t GetTilingKey() const override;
    void PrintBaseData() const;
    void PrintSplitData() const;
    void DoBlockTiling();
    void DoBufferCalculate();
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;

    Pool3DGradNDHWCBaseInfo baseData;
    Pool3DGradNDHWCSplitInfo splitData;
    uint32_t templateMode_ = 0;
};

} // namespace optiling

#endif