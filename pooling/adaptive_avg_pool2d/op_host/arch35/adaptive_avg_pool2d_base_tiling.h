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
 * \file adaptive_pool2d_tiling.h
 * \brief
 * ATTENTION: MAKE SURE 'BEGIN_TILING_DATA_DEF' STAY IN THE SAME LINE (51) USING BLANK LINES.
 *
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_POOL2D_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_POOL2D_TILING_H_

#include <array>
#include "log/log.h"
#include "error_util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "../../op_kernel/arch35/adaptive_avg_pool2d_struct.h"

namespace optiling {
using namespace std;
using namespace AdaptiveAvgPool2dOp;
using Ops::NN::Optiling::TilingBaseClass;
constexpr int64_t MAX_INT32 = 2147483647;
constexpr int64_t MAX_THREAD = 1024;
constexpr int64_t MIN_THREAD = 512;
constexpr uint64_t DCACHE_SIZE = 128 * 1024UL;
constexpr uint64_t DIM_N = 0;
constexpr uint64_t DIM_C = 1;
constexpr uint64_t DIM_H = 2;
constexpr uint64_t DIM_W = 3;
constexpr uint64_t OUTPUTSIZE_DIMW = 2;
constexpr uint64_t OUTPUT_DIM_MAX = 2;
constexpr uint64_t DIM_NUM_THREE = 3;
constexpr uint64_t DIM_NUM_FOUR = 4;
constexpr int64_t DTYPE_INT32 = 3;
constexpr int64_t DTYPE_INT64 = 9;
constexpr int64_t ONE_DIM = 1;
constexpr int64_t NONE_DIM = 0;
constexpr int64_t OUTPUT_IDX_SHAPE = 0;
constexpr size_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr uint64_t KERNEL_CALC_COUNT_THERSHOLD = 10000;
constexpr uint64_t TILING_DOUBLE = 2;
constexpr uint64_t TILING_TRANS_ADDR_LEN = 16;
constexpr uint64_t TILING_INT32_MAX_VALUE = 2147483647UL;

struct BaseInput {
    uint64_t coreNum{0};
    uint64_t ubSize{0};
    ge::DataType xDtype{ge::DT_FLOAT};
    ge::DataType indicesDtype{ge::DT_INT32};
    ge::Format dataFormat{ge::Format::FORMAT_NDHWC};
    uint64_t nIn{0};
    uint64_t cIn{0};
    uint64_t hIn{0};
    uint64_t wIn{0};
    uint64_t hOut{0};
    uint64_t wOut{0};
};

struct AdaptivePool2dCompileInfo {
    uint64_t coreNum;
    uint64_t ubSizePlatForm;
};

class AdaptivePool2dBaseTiling : public TilingBaseClass {
public:
    explicit AdaptivePool2dBaseTiling(gert::TilingContext* context) : TilingBaseClass(context) {}
    ~AdaptivePool2dBaseTiling() override {}

    BaseInput input_;
    std::string nodeName = "";

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;
    ge::graphStatus GetAndCheckDataFormat();
    ge::graphStatus GetRealOutDims(const int64_t* outputSize, const gert::Shape& xShape, size_t output_size_len,
                                   size_t input_dim_num);
    ge::graphStatus CheckNpuArch();
    uint64_t CalKernelSizeOneDimMax(uint64_t inSize, uint64_t outSize);
    ge::graphStatus CheckOutDims();

    // Shared block/tail partitioning across NC and Ho, identical for all Split-family
    // templates (SplitW/SplitH/SplitC/UpsampleH). Templated on the per-template
    // ComputeInfo struct; only reads/writes fields common to all of them.
    template <typename ComputeT>
    void CalUbBlockFactor(ComputeT& computeInfo)
    {
        computeInfo.ncOuter = Ops::Base::CeilDiv(input_.nIn * input_.cIn, computeInfo.ncFactor);
        computeInfo.ncTail = input_.nIn * input_.cIn - (computeInfo.ncOuter - 1) * computeInfo.ncFactor;
        computeInfo.hoOuter = Ops::Base::CeilDiv(input_.hOut, computeInfo.hoFactor);
        computeInfo.hoTail = input_.hOut - (computeInfo.hoOuter - 1) * computeInfo.hoFactor;

        computeInfo.totalOuter = computeInfo.ncOuter * computeInfo.hoOuter;
        computeInfo.blockFactor = Ops::Base::CeilDiv(computeInfo.totalOuter, input_.coreNum);
        computeInfo.useCoreNum = Ops::Base::CeilDiv(computeInfo.totalOuter, computeInfo.blockFactor);
        computeInfo.blockTail = computeInfo.totalOuter - (computeInfo.useCoreNum - 1) * computeInfo.blockFactor;
    }

    template <typename ComputeT>
    uint64_t CalTilingKey(uint64_t tplKernel, const ComputeT& computeInfo) const
    {
        int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
        uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < TILING_INT32_MAX_VALUE ?
                               TPL_INT32_UINT32 : TPL_INT64_UINT64;
        uint64_t ncFactor = computeInfo.ncFactor == Ops::Base::GetVRegSize(context_) / sizeof(float) ?
                            TPL_NC_FACTOR_64 : TPL_NC_FACTOR_128;
        return GET_TPL_TILING_KEY(tplKernel, idxTypeMode, ncFactor, TPL_BIG_KERNEL_NDDMA);
    }

    template <typename ComputeT>
    bool InitComputeBase(ComputeT& computeInfo)
    {
        computeInfo.xDtypeSize = ge::GetSizeByDataType(input_.xDtype);
        if (computeInfo.xDtypeSize == 0) {
            OP_LOGE(context_->GetNodeName(), "Get xDtype size is 0, not support");
            return false;
        }
        computeInfo.vfLen = Ops::Base::GetVRegSize(context_) / computeInfo.xDtypeSize;
        computeInfo.alignNum = Ops::Base::GetUbBlockSize(context_) / computeInfo.xDtypeSize;
        computeInfo.availableUbSize = input_.ubSize;
        computeInfo.ncFactor = computeInfo.vfLen;
        computeInfo.hoFactor = 1;
        computeInfo.hiFactor = 1;
        computeInfo.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
        computeInfo.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);
        return true;
    }

    template <typename ComputeT>
    void OptimizeHoFactorForCores(ComputeT& computeInfo)
    {
        CalUbBlockFactor(computeInfo);
        while (computeInfo.useCoreNum < input_.coreNum && computeInfo.hoFactor > 1) {
            uint64_t lastBlockFactor = computeInfo.blockFactor;
            computeInfo.hoFactor--;
            CalUbBlockFactor(computeInfo);
            if (computeInfo.blockFactor > lastBlockFactor) {
                computeInfo.hoFactor++;
                CalUbBlockFactor(computeInfo);
                break;
            }
        }
    }
};

} // namespace optiling

#endif