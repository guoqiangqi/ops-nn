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
 * \file gru_grad_tiling_arch35.h
 * \brief GRU 反向 Tiling（ascend950）—— 拷贝自基线实现并适配基础 API 裸路径。
 *
 * 与基线的差异：
 *  1. 类名 GruGradTilingArch35（基线头文件经 include 可见同名基线类，须区分）
 *     GruGradCompileInfo（字段完全一致）。IMPL_OP_OPTILING(GruGrad)
 *     全工程唯一注册点在 rnn/gru_grad/op_host/gru_grad_tiling.cpp（host 构建不按 SoC 选源，
 *     arch22/arch35 目录按 SoC 构建期隔离（本目录仅 ascend950 编译）。
 *  2. 四路 MM tiling GetTiling 后 depthA1/depthB1 钳制为 2（PR357 §3.4：大 H TPipe 槽位超限规避）。
 *  3. GetWorkspaceSize 增加基础 API 路径的扩展段（dGiT/dGhT [TS,3H] 输入 dtype + dhPrevF32 [B,H] /
 *     dwIF32 [3H,I] / dwHF32 [3H,H] / dxF32 [TS,I] fp32），与 kernel InitWorkBuffers 同序。
 *  4. TilingData 用公用声明 rnn/gru_grad/op_kernel/gru_grad_tiling_data.h
 *     （struct GruGradTilingData / CutBatchTiling）：
 *     共享单一 struct，a3 只消费前段字段。
 */
#ifndef _GRU_GRAD_TILING_ARCH35_H_
#define _GRU_GRAD_TILING_ARCH35_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "rnn/gru_grad/op_kernel/gru_grad_tiling_data.h" // 公用 TilingData（struct GruGradTilingData）
#include "../arch22/gru_grad_tiling.h" // GruGradCompileInfo（单注册点统一 TilingParse 类型）

constexpr uint64_t GRU_GRAD_ARCH35_TILING_KEY = 0;

namespace optiling {

class GruGradTilingArch35 : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit GruGradTilingArch35(gert::TilingContext* context) : TilingBaseClass(context), context_(context) {}
    ~GruGradTilingArch35() override = default;

    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    [[nodiscard]] uint64_t GetTilingKey() const override { return GRU_GRAD_ARCH35_TILING_KEY; }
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

#endif // _GRU_GRAD_TILING_ARCH35_H_
