/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad_a5_tiling.h
 * \brief GRU 反向 A5 (ascend950) Tiling —— 拷贝自 rnn/gru_grad 基线并做 A5 适配。
 *
 * 与基线的差异：
 *  1. 类名加 A5 后缀（GruGradA5Tiling，与基线 GruGradTiling 无 ODR 冲突）；CompileInfo 复用基线
 *     GruGradCompileInfo（字段完全一致）。IMPL_OP_OPTILING(GruGrad)
 *     全工程唯一注册点在 rnn/gru_grad/op_host/gru_grad_tiling.cpp（host 构建不按 SoC 选源，
 *     a3/a5 两套实现以单 TU 收编，运行时按 Ops::Base::IsRegbaseSocVersion 分派）。
 *  2. 四路 MM tiling GetTiling 后 depthA1/depthB1 钳制为 2（PR357 §3.4：大 H TPipe 槽位超限规避）。
 *  3. GetWorkspaceSize 增加基础 API 路径的扩展段（dGiT/dGhT [TS,3H] 输入 dtype + dhPrevF32 [B,H] /
 *     dwIF32 [3H,I] / dwHF32 [3H,H] / dxF32 [TS,I] fp32），与 kernel InitWorkBuffers 同序。
 *  4. TilingData 用 a3/a5 公用声明 rnn/gru_grad/op_kernel/gru_grad_tiling_data.h
 *     （struct GruGradTilingData / CutBatchTiling）：单注册点 TU 同时收编 a3/a5 两套 tiling，
 *     共享单一 struct，a3 只消费前段字段。
 */
#ifndef _GRU_GRAD_A5_TILING_H_
#define _GRU_GRAD_A5_TILING_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "rnn/gru_grad/op_kernel/gru_grad_tiling_data.h" // a3/a5 公用 TilingData（struct GruGradTilingData）
#include "../a3/gru_grad_tiling.h" // GruGradCompileInfo（单注册点统一 TilingParse 类型）

constexpr uint64_t GRU_GRAD_A5_TILING_KEY = 0;

namespace optiling {

class GruGradA5Tiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit GruGradA5Tiling(gert::TilingContext* context) : TilingBaseClass(context), context_(context) {}
    ~GruGradA5Tiling() override = default;

    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    [[nodiscard]] uint64_t GetTilingKey() const override { return GRU_GRAD_A5_TILING_KEY; }
    ge::graphStatus PostTiling() override;

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    bool CheckParamsShape();
    bool CheckAttr();

    void GetMatmulTiling();
    void GetDgateMMTiling(matmul_tiling::DataType mmDataType);
    void GetDwIhMMTiling(matmul_tiling::DataType mmDataType);
    void GetDwHhMMTiling(matmul_tiling::DataType mmDataType);
    void GetDxMMTiling(matmul_tiling::DataType mmDataType);
    void ClampDepth(AscendC::tiling::TCubeTiling& param);
    void ReduceBlockCalculate();
    void SplitDxhBlockCalculate();
    void ConcatXhBlockCalculate();
    void SetTilingData();

    CutBatchTiling CalculateCutBatchTiling(int64_t ub, int64_t al, int64_t act, int64_t ml, int64_t b);

    bool ValidateInputShape(int idx, const std::vector<int64_t>& e);
    bool ValidateOutputShape(int idx, const std::vector<int64_t>& e);
    void LogShapeCheck(bool isInput, int index, const std::vector<int64_t>& expected, const char* name, bool ok);

private:
    GruGradTilingData tilingData_;
    gert::TilingContext* context_ = nullptr;
    const GruGradCompileInfo* compileInfo_ = nullptr;
    const char* nodeName_ = nullptr;
    int64_t sysAicCoreNum_{0};
    int64_t sysAivCoreNum_{0};
    int64_t alignedPara_{0};
    int64_t inputDSize_{0};

    CutBatchTiling dxhInputParam_;
    CutBatchTiling dxhHiddenParam_;
    CutBatchTiling xhInputParam_;
    CutBatchTiling xhHiddenParam_;
};

} // namespace optiling

#endif // _GRU_GRAD_A5_TILING_H_
