/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_IMPL_RMS_NORM_S_DYNAMIC_MX_QUANT_TILING_ARCH35_H_
#define OP_IMPL_RMS_NORM_S_DYNAMIC_MX_QUANT_TILING_ARCH35_H_

#include <string>
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

// ===================== TilingData Definitions =====================
BEGIN_TILING_DATA_DEF(RmsNormSDmqFullLoadTilingData)
    // Shape
    TILING_DATA_FIELD_DEF(uint64_t, batchSize);
    TILING_DATA_FIELD_DEF(uint64_t, headNum);
    TILING_DATA_FIELD_DEF(uint64_t, headDim);
    TILING_DATA_FIELD_DEF(uint64_t, headDimAligned);
    TILING_DATA_FIELD_DEF(uint64_t, quantRowLen);
    TILING_DATA_FIELD_DEF(uint64_t, nMxBlock);
    // Multi-core
    TILING_DATA_FIELD_DEF(uint32_t, blockFactor);
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
    // Norm
    TILING_DATA_FIELD_DEF(float,    epsilon);
    TILING_DATA_FIELD_DEF(float,    avgFactor);
    TILING_DATA_FIELD_DEF(int64_t,  scaleAlg);
    TILING_DATA_FIELD_DEF(int64_t,  roundMode);
    TILING_DATA_FIELD_DEF(uint32_t, rowFactor);  // UB 一次处理的行数（多行批处理）
    // 新增：二分累加折叠点 与 xTmpBuf per sub-row 间距
    TILING_DATA_FIELD_DEF(uint64_t, colFlodFactor);
    TILING_DATA_FIELD_DEF(uint64_t, firstVcaddNumCeilAlign);
    // 新增：2 对齐的 mx-block 数 与 UB 批量化因子（每次 Process 迭代处理的 quant 行数）
    TILING_DATA_FIELD_DEF(uint64_t, nMxBlockAligned);
    TILING_DATA_FIELD_DEF(uint64_t, mUbFactor);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RmsNormSDynamicMxQuant, RmsNormSDmqFullLoadTilingData)

// ===================== CompileInfo =====================
struct RmsNormSDynamicMxQuantCompileInfo {
    int64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};

// ===================== Tiling Params (internal) =====================
struct RmsNormSDmqRegbaseTilingParams {
    // Platform
    uint64_t maxUbSize{0};
    int64_t totalCoreNum{0};
    int64_t vecLength{64};         // VL_FP32 = 64 for arch35
    int64_t ubBlockSize{32};

    // Input shape
    int64_t batchSize{1};
    int64_t headNum{0};
    int64_t headDim{0};
    int64_t quantRowLen{0};
    int64_t headDimAligned{0};
    int64_t nMxBlock{0};
    int64_t nMxBlockAligned{0};  // = (nMxBlock + 1) / 2 * 2，永远偶数

    // Dtype
    int64_t xDtypeSize{0};
    int64_t gammaDtypeSize{0};
    int64_t xElemSize{0};
    bool hasSmoothScale{false};

    // Computed
    int64_t colFlodFactor{0};
    int64_t firstVcaddNumCeilAlign{0};
    int64_t blockFactor{0};
    int64_t usedCoreNum{0};
    int64_t rowFactor{1};
    int64_t rowFactorMin{1};
    int64_t rowFactorMaxByUb{1};
    int64_t mUbFactor{1};  // 每次 Process 迭代处理的 quant 行数

    // Attrs
    float epsilon{1e-6f};
    float avgFactor{0.0f};
    int64_t scaleAlg{0};
    int64_t roundMode{4};
    int64_t dstType{0};
    bool needGetCompileInfo{false};
};

// ===================== Tiling Class: Base =====================
class RmsNormSDmqRegbaseTilingBase : virtual public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit RmsNormSDmqRegbaseTilingBase(gert::TilingContext* ctx)
        : Ops::NN::Optiling::TilingBaseClass(ctx) {}
    ~RmsNormSDmqRegbaseTilingBase() override = default;
    void Reset(gert::TilingContext* ctx) override { TilingBaseClass::Reset(ctx); }

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus SetInputParams();
    bool CheckInputDtype();
    bool CheckInputShape();

    RmsNormSDmqRegbaseTilingParams tilingParams;
    const std::string nodeName = "RmsNormSDynamicMxQuant";
};

// ===================== Tiling Class: FullLoad =====================
class RmsNormSDmqRegbaseTilingFullLoad : public RmsNormSDmqRegbaseTilingBase {
public:
    explicit RmsNormSDmqRegbaseTilingFullLoad(gert::TilingContext* ctx)
        : Ops::NN::Optiling::TilingBaseClass(ctx),
          RmsNormSDmqRegbaseTilingBase(ctx) {}
    ~RmsNormSDmqRegbaseTilingFullLoad() override = default;
    void Reset(gert::TilingContext* ctx) override { RmsNormSDmqRegbaseTilingBase::Reset(ctx); }
    void SetTilingData();
    void PrintTilingData();

protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override { return 100; }
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;

private:
    RmsNormSDmqFullLoadTilingData tilingData;
};

}  // namespace optiling

#endif  // OP_IMPL_RMS_NORM_S_DYNAMIC_MX_QUANT_TILING_ARCH35_H_
