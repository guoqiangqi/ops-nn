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
#include "../../../pool_grad_common/op_host/arch35/util.h"
#include "platform/platform_info.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "op_common/op_host/util/platform_util.h"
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

// Small kernel uses different buffer calculation.
class MaxPoolGradNCHWSmallKernelTilingCommon : public MaxPoolGradNCHWTilingCommon {
public:
    explicit MaxPoolGradNCHWSmallKernelTilingCommon(PoolGradInputInfoCommon* input)
        : MaxPoolGradNCHWTilingCommon(input)
    {}

protected:
    void DoBufferCalculate() override;
};

// Big kernel uses different buffer calculation.
// 第一版按 pure-overlap 实现：HW 不切，只切 NC。
class MaxPoolGradNCHWBigKernelTilingCommon : public MaxPoolGradNCHWTilingCommon {
public:
    explicit MaxPoolGradNCHWBigKernelTilingCommon(PoolGradInputInfoCommon* input)
        : MaxPoolGradNCHWTilingCommon(input)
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

// BigKernel 专用 tiling 数据（common + kernel 辅助字段）
struct MaxPoolGradNCHWBigKernelTilingData {
    // 公共 tiling 数据（严格兼容 backward base）
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData common;

    // big-kernel 专用字段
    int64_t ncPerCore = 0; // 供 kernel 侧辅助使用，不参与 common block 语义
    int64_t ncPerUb = 0;   // 每次 forward/backward 处理的 NC 数
    int64_t ncOuter = 0;   // 全局 highAxis outer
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

    int64_t BinarySearchBestSplit(
        int64_t dim, bool isH, int64_t availableUb, MaxPoolGradNCHWSplitInfo& splitData);

    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
};

} // namespace optiling

#endif