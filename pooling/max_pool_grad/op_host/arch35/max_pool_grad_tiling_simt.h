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
 * \file max_pool_with_argmax_v2_simt_tiling.h
 * \brief simt imply for max_pool_with_argmax
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_WITH_ARGMAX_V2_SIMT_TILING_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_WITH_ARGMAX_V2_SIMT_TILING_H

#include <array>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_templates_registry.h"
#include "util/math_util.h"
#include "../op_kernel/max_pool_grad_struct.h"
#include "../../pool__common/op_host/arch32/max_pool_grad_tiling_constants.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"

using namespace MaxPoolGradOp;
namespace optiling
{
constexpr int64_t MAX_THREAD_NUM = 256;
constexpr size_t WS_SYS_SIZE = 16 * 1024 * 1024;

class MaxPoolGradSIMTTiling : public Ops::NN::Optiling::MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradSIMTTiling(gert::TilingContext* context) : MaxPoolGradTilingBase(context)
    {
    }

    ~MaxPoolGradSIMTTiling() override
    {
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    MaxPoolGradSIMTTilingData* tilingData_ = 
        context_->GetTilingData<MaxPoolGradSIMTTilingData>();
    int64_t outShapeSize = 0;
    int64_t outputDataCount = 0;
    int64_t coreNum = 0;
    int64_t ubSize = 0;
    ge::DataType dtype = ge::DataType::DT_FLOAT;
};

}  // namespace optiling
#endif  // MAX_POOL_WITH_ARGMAX_V2_SIMT_TILING_H