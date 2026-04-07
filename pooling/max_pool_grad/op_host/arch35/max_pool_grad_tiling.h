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
 * \file max_pool_grad_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_GRAD_WITH_AGRMAX_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_GRAD_WITH_AGRMAX_TILING_H_

#include "../../../pool_grad_common/op_kernel/arch35/pool_grad_struct_common.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.h"
#include "../../../pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_struct_common.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_nchw_tiling_common.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_nhwc_tiling_common.h"
#include "../../../pool_grad_common/op_host/arch35/util.h"
#include "platform/platform_info.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;
using namespace MaxPoolGradWithArgmaxNHWCNameSpace;

static constexpr int64_t KERNEL_OFFSET = 1;

class MaxPoolGradTilingBase : public MaxPoolGradWithArgmaxTilingCommon {
public:
    explicit MaxPoolGradTilingBase(gert::TilingContext* context) : MaxPoolGradWithArgmaxTilingCommon(context)
    {}
    ~MaxPoolGradTilingBase() override
    {}

    const std::string nodeName = "MaxPoolGrad";
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData* tilingData_ =
        context_->GetTilingData<MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData>();
    PoolGradInputInfoCommon inputData;
    int64_t coreNum_{0};
    int64_t ubSize_{0};

    bool CheckInputShape();
    ge::graphStatus CheckInputDtype();
    ge::graphStatus CheckAttrShape();
    ge::graphStatus CheckAttrVal();
    ge::graphStatus CheckInputValid();
    ge::graphStatus SetInputParams();
    ge::graphStatus SetAttrParams();
    void SetOtherInputParams();

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
};

// Small kernel uses different buffer calculation (includes inputBufferSize)
class MaxPoolGradNCHWSmallKernelTilingCommon : public MaxPoolGradNCHWTilingCommon {
public:
    MaxPoolGradNCHWSmallKernelTilingCommon(PoolGradInputInfoCommon* input) : MaxPoolGradNCHWTilingCommon(input)
    {}

protected:
    void DoBufferCalculate() override;
};

// Big kernel uses different buffer calculation (no inputBuffer, argmax*2)
class MaxPoolGradNCHWBigKernelTilingCommon : public MaxPoolGradNCHWTilingCommon {
public:
    MaxPoolGradNCHWBigKernelTilingCommon(PoolGradInputInfoCommon* input) : MaxPoolGradNCHWTilingCommon(input)
    {}

protected:
    void DoBufferCalculate() override;
};

class MaxPoolGradNCHWSmallKernelTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradNCHWSmallKernelTiling(gert::TilingContext* context) : MaxPoolGradTilingBase(context)
    {}

    ~MaxPoolGradNCHWSmallKernelTiling() override
    {}

private:
    MaxPoolGradNCHWSmallKernelTilingCommon commonTiling{&inputData};
    MaxPoolGradWithArgmaxHardwareInfo hwInfo;
    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetPlatformInfo() override;
};

static constexpr int64_t ARGMAX_BUFFER_LIMIT = 8 * 1024; // 8KB限制

// BigKernel专用tiling数据（包含核级变量）
struct MaxPoolGradNCHWBigKernelTilingData {
    // 公共tiling数据（UB级）
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData common;

    // 核级变量（新增）
    int64_t ncPerCore = 0; // 每个核处理的nc总数
    int64_t ncPerUb = 0;   // 每次搬入UB的nc数
    int64_t ncOuter = 0;   // nc分几次搬入
};

class MaxPoolGradNCHWBigKernelTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradNCHWBigKernelTiling(gert::TilingContext* context) : MaxPoolGradTilingBase(context)
    {}
    ~MaxPoolGradNCHWBigKernelTiling() override
    {}

private:
    MaxPoolGradNCHWBigKernelTilingCommon commonTiling{&inputData};
    MaxPoolGradWithArgmaxHardwareInfo hwInfo_;
    MaxPoolGradNCHWBigKernelTilingData bigKernelTilingData_;

    int64_t BinarySearchBestSplit(int64_t dim, bool isH, int64_t availableUb, MaxPoolGradNCHWSplitInfo& splitData);

    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
};

class MaxPoolGradNHWCSmallKernelTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradNHWCSmallKernelTiling(gert::TilingContext* context) : MaxPoolGradTilingBase(context)
    {}

    ~MaxPoolGradNHWCSmallKernelTiling() override
    {}

private:
    MaxPoolGradWithArgmaxNHWCTilingCommon nhwcCommonTiling{&inputData};
    MaxPoolGradWithArgmaxHardwareInfo nhwcHwInfo;

    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetPlatformInfo() override;
};

} // namespace optiling

#endif