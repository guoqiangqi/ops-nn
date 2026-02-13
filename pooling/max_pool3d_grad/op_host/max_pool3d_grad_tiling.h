 /**
  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
  * CANN Open Software License Agreement Version 2.0 (the "License").
  * Please refer to the License for details. You may not use this file except in compliance with the License.
  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
  * See LICENSE in the root of the software repository for the full text of the License.
  */

/*!
 * \file max_pool_grad_with_argmax_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_GRAD_WITH_AGRMAX_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_GRAD_WITH_AGRMAX_TILING_H_

#include "../../max_pool_grad_with_argmax_common/op_host/pool3d_grad_ncdhw_small_kernel_tiling.h"
#include "../../max_pool_grad_with_argmax_common/op_kernel/pool3d_grad_struct_common.h"
#include "../../max_pool_grad_with_argmax_common/op_host/util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "util/math_util.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;
using namespace Pool3DGradNameSpace;

class MaxPool3DGradTilingBase : public TilingBaseClass {
public:
    explicit MaxPool3DGradTilingBase(gert::TilingContext* context) : TilingBaseClass(context)
    {}
    ~MaxPool3DGradTilingBase() override
    {}

    const std::string nodeName = "MaxPool3DGrad";
    MaxPool3DGradNCDHWBigKernelTilingData* tilingData_ = context_->GetTilingData<MaxPool3DGradNCDHWBigKernelTilingData>();
    MaxPool3DGradBigKernelInputInfo inputData;
    int64_t coreNum_{0};
    int64_t ubSize_{0};

    bool CheckInputShape();
    ge::graphStatus CheckInputDtype();
    ge::graphStatus CheckAttrShape();
    ge::graphStatus CheckInputValid();
    ge::graphStatus SetInputParams();
    ge::graphStatus SetAttrParams();
    void SetCntTailTilingParams();
    void SetOtherInputParams();

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
};

class MaxPool3DGradNCDHWSmallKernelTiling : public MaxPool3DGradTilingBase {
public:
    explicit MaxPool3DGradNCDHWSmallKernelTiling(gert::TilingContext* context)
        : MaxPool3DGradTilingBase(context)
    {
        base = new Pool3DGradNCDHWSmallKernelCommonTiling(&inputData);
    }

    ~MaxPool3DGradNCDHWSmallKernelTiling()
    {
        delete base;
    }
private:
    Pool3DGradNCDHWSmallKernelCommonTiling* base;
    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;

};
}  // namespace optiling

#endif