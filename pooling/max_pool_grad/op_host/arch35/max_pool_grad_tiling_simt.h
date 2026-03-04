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
const int64_t NCDHW_DIMS = 5;
const int64_t DHW_DIMS = 3; 
const int64_t KERNEL_POS = 0;
const int64_t STRIDE_POS = 1;
const int64_t PADDING_MODE_POS = 2;
const int64_t PADDING_POS = 3;
const int64_t DILATION_POS = 3;
const int64_t CEIL_POS = 4;
const int64_t FORMAT_POS = 4;
const int64_t N_DIM_ = 0;
const int64_t C_DIM_ = 1;
const int64_t D_DIM_ = 2;
const int64_t H_DIM_ = 3;
const int64_t W_DIM_ = 4;
const int64_t D_IDX_ = 0;
const int64_t H_IDX_ = 1;
const int64_t W_IDX_ = 2;
const int64_t DOUB = 2;
const int64_t FIRPOS = 0;
const int64_t SECPOS = 1;
const int64_t THIPOS = 2;
constexpr uint64_t SIMT_NCDHW_TILING_KEY_INT32 = 600001;
constexpr uint64_t SIMT_NDHWC_TILING_KEY_INT32 = 600002;
constexpr uint64_t SIMT_NCDHW_TILING_KEY_INT64 = 600011;
constexpr uint64_t SIMT_NDHWC_TILING_KEY_INT64 = 600012;
constexpr int64_t MAX_THREAD_NUM = 256;
constexpr size_t WS_SYS_SIZE = 16 * 1024 * 1024;

struct Tiling4MaxPoolGradCompileInfo {
    platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

struct InputSIMTInfo {
    std::array<uint64_t, NCDHW_DIMS> inputShape;
    std::array<uint64_t, NCDHW_DIMS> gradShape;
    std::array<uint64_t, NCDHW_DIMS> outShape;
    std::array<uint64_t, DHW_DIMS> kernelSize;
    std::array<uint64_t, DHW_DIMS> stride;
    std::array<uint64_t, DHW_DIMS> pad;
    std::array<uint64_t, DHW_DIMS> dilation;
    bool ceilMode;
    std::string data_format;
};

class MaxPoolGradTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit MaxPoolGradTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {
    }

    ~MaxPoolGradTiling() override
    {
    }

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    MaxPoolGradTilingData* tilingData_ = 
        context_->GetTilingData<MaxPoolGradTilingData>();
    InputSIMTInfo inputData;
    int nDimPos = 0;
    int cDimPos = 1;
    int dDimPos = 2;
    int hDimPos = 3;
    int wDimPos = 4;
    int64_t outShapeSize = 0;
    int64_t outputDataCount = 0;
    int64_t coreNum = 0;
    int64_t ubSize = 0;
    ge::DataType dtype = ge::DataType::DT_FLOAT;
};

}  // namespace optiling
#endif  // MAX_POOL_WITH_ARGMAX_V2_SIMT_TILING_H