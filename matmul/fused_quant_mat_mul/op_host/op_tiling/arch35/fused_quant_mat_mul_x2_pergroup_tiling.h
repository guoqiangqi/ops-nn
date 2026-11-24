/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_quant_mat_mul_x2_pergroup_tiling.h
 * \brief FusedQuantMatMul wrapper over the qbmmv3 X2 per-group tiling (1952 / DAV_RESV).
 *
 * Carries the 1952 pergroup + relu (+ optional requant) data flow: the whole tiling
 * computation is the qbmmv3 PR 11609 X2PerGroupTiling; this wrapper adapts the FQMM
 * input layout, requires fused_op_type == "relu" (relu runs in the AIV epilogue, since
 * pergroup FixPipe only sees per-group partial sums) and re-encodes the tiling key in the
 * FusedQuantMatMul argument layout with kernel types 12/13/14 and OPTYPE = RELU.
 */
#pragma once

#include "../fused_quant_matmul_common.h"
#include "fused_quant_matmul_checker.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/quant_batch_matmul_v3_pergroup_tilling.h"

namespace optiling {

constexpr int32_t X2_PERGROUP_FQMM_PRIORITY = 3;

class FusedQuantMatMulX2PerGroupTiling : public X2PerGroupTiling {
public:
    explicit FusedQuantMatMulX2PerGroupTiling(gert::TilingContext* context) : X2PerGroupTiling(context) {}
    ~FusedQuantMatMulX2PerGroupTiling() override = default;

    uint64_t GetTilingKey() const override;

protected:
    // FusedQuantMatMul input order: x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset,
    // x2_offset, y_offset, x2_table, x3.
    uint32_t GetX1Idx() const override { return X1_INDEX_FQMM; }
    uint32_t GetX2Idx() const override { return X2_INDEX_FQMM; }
    uint32_t GetScaleIdx() const override { return X2_SCALE_INDEX_FQMM; }
    uint32_t GetOffsetIdx() const override { return X2_OFFSET_INDEX_FQMM; }
    uint32_t GetBiasIdx() const override { return BIAS_INDEX_FQMM; }
    uint32_t GetPertokenIdx() const override { return X1_SCALE_INDEX_FQMM; }

    // fqmm attrs carry fused_op_type after group_size and no v4-style compute_type skip in
    // the shared parser, so parse them here and gate on "relu".
    bool AnalyzeAttrs() override;
    // x2_scale is optional on the fqmm IR; read via optional APIs like the ASW route.
    bool AnalyzeDtype() override;
    // The shared tiling-util checker assumes the qbmmv3 port layout; dispatch to the fqmm
    // checker, whose per-group branch carries the y_scale/bias FP16/FP32-scale rules.
    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape*>& mandatoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const override;
    // x2_scale is an OPTIONAL port: the base CheckContext/GetScaleShape read it with the
    // mandatory accessors, which return nullptr for optional ports. Override them like the
    // fqmm ASW route does; scale presence is enforced in AnalyzeDtype instead.
    ge::graphStatus CheckContext() override;
    const gert::Shape& GetScaleShape(const size_t index) override;
    // The requant form outputs INT8: admit it in the mode gate (IsX2PerGroupScale) so the
    // per-group strategy is selected; the y/y_scale linkage is enforced by the fqmm checker.
    bool IsX2PerGroupOutputDtype() const override { return inputParams_.cDtype == ge::DT_FLOAT16 ||
                                                           inputParams_.cDtype == ge::DT_INT8; }
};
} // namespace optiling
