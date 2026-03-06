/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_tiling.h
 * \brief
 */

#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_ADAPTIVE_AVG_POOL3D_GRAD_H_
#define OPS_BUILD_IN_OP_TILING_RUNTIME_ADAPTIVE_AVG_POOL3D_GRAD_H_

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "util/math_util.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AdaptiveAvgPool3dGradTilingData)
TILING_DATA_FIELD_DEF(int64_t, ncNum);

TILING_DATA_FIELD_DEF(int64_t, dIn);
TILING_DATA_FIELD_DEF(int64_t, hIn);
TILING_DATA_FIELD_DEF(int64_t, wIn);

TILING_DATA_FIELD_DEF(int64_t, dOut);
TILING_DATA_FIELD_DEF(int64_t, hOut);
TILING_DATA_FIELD_DEF(int64_t, wOut);

TILING_DATA_FIELD_DEF(int64_t, taskCoreUsed);
TILING_DATA_FIELD_DEF(int64_t, taskNumPerCore);
TILING_DATA_FIELD_DEF(int64_t, taskNumLastCore);
TILING_DATA_FIELD_DEF(int64_t, yNumPerCalc);

TILING_DATA_FIELD_DEF(int64_t, ncSliceNum);
TILING_DATA_FIELD_DEF(int64_t, ncAlignSliceLength);
TILING_DATA_FIELD_DEF(int64_t, ncAlignSliceTail);

TILING_DATA_FIELD_DEF(int64_t, isAtomicAdd);
TILING_DATA_FIELD_DEF(int64_t, deterministicFlag);
END_TILING_DATA_DEF;

struct AdaptiveAvgPool3dGradCompileInfo {
    uint32_t coreNum = 0;
    uint64_t sysWorkspaceSize = 0;
    uint64_t ubSizePlatForm = 0;
};

REGISTER_TILING_DATA_CLASS(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingData);

class AdaptiveAvgPool3dGradTilingLegacy : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit AdaptiveAvgPool3dGradTilingLegacy(gert::TilingContext* context)
        : Ops::NN::Optiling::TilingBaseClass(context)
    {}
    ~AdaptiveAvgPool3dGradTilingLegacy() override = default;

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    bool GetDataTypeKey(ge::DataType dataType);
    void CalTilingPolicy();
    void SetBaseTilingData();
    void PrintTilingData() const;

private:
    AdaptiveAvgPool3dGradTilingData tilingData_;

    uint32_t coreNum_ = 48;
    int64_t sysWorkspaceSize_ = 16L * 1024L * 1024L;
    int64_t useWorkspaceSize_ = 0;
    int64_t ubSize_ = 0;

    int64_t blockBytes_ = 32;
    int64_t dataAlign_ = 4;
    int64_t yGradDSize_ = 4;

    int64_t dOut_ = 1;
    int64_t hOut_ = 1;
    int64_t wOut_ = 1;
    int64_t dIn_ = 1;
    int64_t hIn_ = 1;
    int64_t wIn_ = 1;
    int64_t ncNum_ = 1;
    int64_t ncAlign_ = 1;

    int64_t yNumPerCalc_ = 0;
    int64_t taskNum_ = 0;
    int64_t taskCoreUsed_ = 0;
    int64_t taskNumPerCore_ = 0;
    int64_t taskNumLastCore_ = 0;

    int64_t perCalcSize_ = 0;
    int64_t ncSliceNum_ = 0;
    int64_t ncAlignSliceLength_ = 0;
    int64_t ncAlignSliceTail_ = 0;

    int64_t isAtomicAdd_ = 1;
    int64_t deterministicFlag_ = 0;
    int64_t tilingKey_ = 0;
};

}  // namespace optiling

#endif