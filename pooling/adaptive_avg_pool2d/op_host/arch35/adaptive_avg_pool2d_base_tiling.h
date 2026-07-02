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

using namespace std;

namespace optiling {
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
    explicit AdaptivePool2dBaseTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {}
    ~AdaptivePool2dBaseTiling() override
    {}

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
    ge::graphStatus GetRealOutDims(const int64_t* outputSize, const gert::Shape& xShape,
                                    size_t output_size_len, size_t input_dim_num);
    ge::graphStatus CheckNpuArch();
    uint64_t CalKernelSizeOneDimMax(uint64_t inSize, uint64_t outSize);
    ge::graphStatus CheckOutDims();
};

// Shared compute-info for the 5 vectorized templates (MultiW/SplitW/SplitC/
// SplitH/UpsampleH). All fields are common except wInFactor, which only SplitC
// uses; a harmless 0 default keeps the struct usable by the other four.
struct AdaptivePool2dComputeInfo {
    uint64_t xDtypeSize{0};
    uint64_t useCoreNum{0};
    uint64_t totalOuter{0};
    uint64_t blockFactor{0};
    uint64_t blockTail{0};
    uint64_t ncFactor{0};
    uint64_t hoFactor{0};
    uint64_t hiFactor{0};
    uint64_t wInFactor{0};  // SplitC-only; harmless default for the others
    uint64_t ncOuter{0};
    uint64_t hoOuter{0};
    uint64_t ncTail{0};
    uint64_t hoTail{0};
    uint64_t kernelHMax{0};
    uint64_t kernelWMax{0};
    uint64_t vfLen{0};
    uint64_t alignNum{0};
    uint64_t availableUbSize{0};
    uint64_t inputQueSize{0};
    uint64_t resQue1Size{0};
    uint64_t resQue2Size{0};
};

// Intermediate base for the 5 vectorized templates. Holds the shared
// compute-info plus the two byte-identical helpers (CalUbBlockFactor +
// PostTiling). Non-vectorized templates (BigKernel/SmallKernel/Simt) keep
// inheriting AdaptivePool2dBaseTiling directly and are unaffected.
class AdaptivePool2dVecTilingBase : public AdaptivePool2dBaseTiling {
public:
    explicit AdaptivePool2dVecTilingBase(gert::TilingContext* context) : AdaptivePool2dBaseTiling(context)
    {}
    ~AdaptivePool2dVecTilingBase() override
    {}

protected:
    void CalUbBlockFactor();
    ge::graphStatus PostTiling() override;
    AdaptivePool2dComputeInfo computeInfo_;
};

}// namespace optiling

#endif