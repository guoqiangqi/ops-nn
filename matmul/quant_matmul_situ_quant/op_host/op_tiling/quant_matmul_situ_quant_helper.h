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
 * \file quant_matmul_situ_quant_helper.h
 * \brief Common parser and validator for QuantMatmulSituQuant basic-api tiling strategies.
 */
#ifndef QUANT_MATMUL_SITU_QUANT_HELPER_H
#define QUANT_MATMUL_SITU_QUANT_HELPER_H

#include <cstdint>
#include "matmul/common/op_host/op_tiling/tiling_type_mm.h"
#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "../quant_matmul_situ_quant_host_utils.h"
#include "../../op_kernel/arch35/quant_matmul_situ_quant_tiling_data.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling_base.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"
#include "matmul/quant_matmul_activation_quant/op_host/op_tiling/quant_base_block_calculator.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/quant_matmul_activation_quant_base_block_calculator.h"

namespace optiling {
using namespace QuantMatmulSituQuantTilingConstant;
using Ops::NN::FormatString;

template <typename BaseT>
class QuantMatmulSituQuantHelper : public BaseT {
public:
    explicit QuantMatmulSituQuantHelper(gert::TilingContext* context) : BaseT(context) {}
    ~QuantMatmulSituQuantHelper() override = default;

protected:
    using BaseT::BaseT;

    ge::graphStatus GetShapeAttrsInfo() override;
    bool AnalyzeAttrs() override;
    bool AnalyzeDtype() override;
    bool AnalyzeInputs() override;
    bool CheckDtype() const override;
    const char* GetDefaultOpName() const override;
    bool CalcBasicBlock() override;
    bool IsFp8Dtype(const ge::DataType dtype) const;
    bool IsFp4Dtype(const ge::DataType dtype) const;

    bool IsMxQuant() const;

    bool InitMatmulSize(const gert::Shape& x1Shape, const gert::Shape& x2Shape);
    bool ValidateQuantParams(const gert::Shape& x1Shape, const gert::Shape& x2Shape, const gert::Shape& x1ScaleShape,
                             const gert::Shape& scaleShape);
    uint64_t GetBatchCoreCnt() const override;
    void SetQuantParams(QMSQ::QuantMatmulSituQuantTilingData& tilingData);
    void ResetSituQuantTilingData(QMSQ::QuantMatmulSituQuantTilingData& tilingData);
    void CopyV3BasicApiTilingData(const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& src,
                                  DequantBmm::QuantBatchMatmulV3BasicAPITilingData& dst);
    uint64_t GetBaseNAlignSize(uint64_t innerAlignSize) const override;
    void CalcTailBasicBlockAfullLoad() override;
    uint64_t GetTailSplitState(bool isPreSplitM, bool isPreSplit, uint64_t split, uint64_t splitSize) const override;
    void GetOuterNAxisTailCnt(uint64_t& baseTailSplitCnt, uint64_t& tailMain) override;
    void CalculateCurrentPerf(uint64_t mergeLen, uint64_t nTail, uint64_t& newTailMain, uint64_t& curPerf) override;
    bool IsAligned32(uint64_t value) const;

private:
    // ---- Situ 激活参数（直传 tensor 仓 BlockEpilogueSituMxQuant::Params）----
    // situType 透传 epilogue 选核，当前仅支持 SiTU（SITU）；activateLeft 决定 x2 前一半/后一半谁是门控。
    // beta/invBeta 供 gate 支路：situ_a = beta * tanh(gate/beta) * sigmoid(gate)；
    // linearBeta_/invLinearBeta_ 供 up 支路：linearBeta_ > 0 时 up = linearBeta_ * tanh(up/linearBeta_)，
    // 否则 up 保持恒等（invLinearBeta_ 置 0，kernel 选 HasLinearBeta=false 的 epilogue 实例）。
    QMSQ::SituType situType_ = QMSQ::SituType::SITU;
    bool activateLeft_ = true;
    float beta_ = 1.0f;
    float invBeta_ = 1.0f;
    float linearBeta_ = 0.0f;
    float invLinearBeta_ = 0.0f;
    QMSQ::QuantAlg scaleAlg_ = QMSQ::QuantAlg::OCP;
    QMSQ::MX_QUANT_ROUND_MODE roundMode_ = QMSQ::MX_QUANT_ROUND_MODE::RINT;
    float dstTypeMax_ = 0.0;
    // x2 融合权重全宽 N（= 2 * 输出半宽）：AnalyzeInputs 阶段保持全宽给基类推导
    // shape/scale/batch，CalcBasicBlock 入口切成半宽（= kernel 调度与输出语义）。
    uint64_t nSizeFull_ = 0UL;
    bool halfWidthMode_ = false;

    void SwitchToHalfWidthN();
    uint64_t GetHalfWidth() const;
    uint64_t GetFullWidth() const;
};

} // namespace optiling

#endif
