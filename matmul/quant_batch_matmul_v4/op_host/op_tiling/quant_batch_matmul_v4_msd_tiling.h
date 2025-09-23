/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *This file is a part of the CANN Open Software.
 * Licensed under the CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with th License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_msd_tiling.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V4_MSD_TILING_H
#define QUANT_BATCH_MATMUL_V4_MSD_TILING_H

#include <cstdint>
#include <vector>

#include "tiling/tiling_api.h"
#include "quant_batch_matmul_v4_compile_info.h"
#include "tiling_base/tiling_base.h"

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;

// input IDX
constexpr size_t X1_IDX = 0UL;
constexpr size_t X2_IDX = 1UL;
constexpr size_t BIAS_IDX = 2UL;
constexpr size_t X1_SCALE_IDX = 3UL;
constexpr size_t X2_SCALE_IDX = 4UL;
constexpr size_t X2_OFFSET_IDX = 7UL;
constexpr size_t Y_SCALE_IDX = 5UL;
constexpr size_t Y_OFFSET_IDX = 8UL;
// output IDX
constexpr size_t Y_OUTPUT_IDX = 0UL;
// attr IDX
constexpr size_t TRANSPOSE_X1_IDX = 2UL;
constexpr size_t TRANSPOSE_X2_IDX = 3UL;
constexpr size_t GROUP_SIZE_IDX = 4UL;

enum class QuantBatchMatmulV4QuantType : std::uint8_t {
    NONE = 0,
    PER_TENSOR = 1,
    PER_CHANNEL = 2,
    PER_GROUP = 3,
    MX = 4
};

struct QuantBatchMatmulMsdInfo {
    bool transA;
    bool transB;
    bool weightNz;
    bool hasAntiQuantOffset;
    uint32_t libApiWorkSpaceSize;
    uint64_t groupSize;
    uint64_t mSize;
    uint64_t kSize;
    uint64_t nSize;
    uint32_t useCoreNum;
    ge::DataType aDtype;
    ge::DataType bDtype;
    ge::DataType cDtype;
    ge::DataType x1ScaleDtype;
    ge::DataType x2ScaleDtype;
    ge::DataType yOffsetDtype;
    QuantBatchMatmulV4QuantType antiQuantType;
    const char *opName;
};

enum class MsdKernelTemplateType : std::uint8_t {
    BASIS = 1
};

BEGIN_TILING_DATA_DEF(QuantBatchMatmulV4MsdTilingData)
TILING_DATA_FIELD_DEF(uint8_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, vBaseM);
TILING_DATA_FIELD_DEF(uint32_t, ubRestBytes);
TILING_DATA_FIELD_DEF(uint32_t, parallNum);
TILING_DATA_FIELD_DEF(uint32_t, ubCalSize);
TILING_DATA_FIELD_DEF(uint32_t, mSize);
TILING_DATA_FIELD_DEF(uint32_t, kSize);
TILING_DATA_FIELD_DEF(uint32_t, nSize);
TILING_DATA_FIELD_DEF(uint32_t, groupSize);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(QuantBatchMatmulV4_100400, QuantBatchMatmulV4MsdTilingData)

class QuantBatchMatmulV4MsdTiling : public TilingBaseClass {
public:
    explicit QuantBatchMatmulV4MsdTiling(gert::TilingContext *context) : TilingBaseClass(context)
    {
        Reset();
        if (context->GetCompileInfo() == nullptr) {
            InitCompileInfo();
        }
    }

    explicit QuantBatchMatmulV4MsdTiling(gert::TilingContext *context, QuantBatchMatmulV4MsdTilingData * out)
        : TilingBaseClass(context)
    {
        Reset();
        tilingData_ = out;
        InitCompileInfo();
    }

    ~QuantBatchMatmulV4MsdTiling() override = default;

    void Reset(gert::TilingContext * context) override {
        TilingBaseClass::Reset(context);
        Reset();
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

    bool AnalyzeScaleInputs();
    bool AnalyzeYOffsetInputs();
    void Reset();
    void InitCompileInfo();
    void InitPlatformInfo(const QuantBatchMatmulV4CompileInfo* compileInfoPtr_, matmul_tiling::PlatformInfo& platformInfo) const;
    ge::graphStatus CheckContext();
    ge::graphStatus InstantiateTilingData();
    void PrintTilingData();
    void PrintMatmulTilingData() const;
    bool AnalyzeAttrs();
    bool AnalyzeDtype();
    bool AnalyzeInputs();
    bool SetMatmulTiling();
    QuantBatchMatmulMsdInfo inputParams_;
    const gert::Shape GetShape(const size_t index) const;
    const gert::Shape GetOptionShape(const size_t index) const;
    std::unique_ptr<QuantBatchMatmulV4MsdTilingData> tilingDataManager_;
    QuantBatchMatmulV4MsdTilingData * tilingData_ = nullptr;
    QuantBatchMatmulV4CompileInfo compileInfo_;
    bool compileInfoInit_ = false;
};
}   // namespace optiling
#endif  // QUANT_BATCH_MATMUL_V4_MSD_TILING_H