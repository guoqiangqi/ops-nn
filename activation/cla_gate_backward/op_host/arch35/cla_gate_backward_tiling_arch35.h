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
 * \file cla_gate_backward_tiling_arch35.h
 * \brief Host-side tiling declarations for ClaGateBackward (arch35 / Ascend950)
 *
 * 所有 tiling 相关函数与变量封装在 ClaGateBackwardTiling 类中（不继承 TilingBase）。
 */

#ifndef CLA_GATE_BACKWARD_TILING_ARCH35_H
#define CLA_GATE_BACKWARD_TILING_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include <set>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/cla_gate_backward_tiling_data.h"

namespace optiling {

struct ClaGateBackwardCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

// 兼容历史 UT 命名。
using ClaGateBackwardCompileInfoArch35 = ClaGateBackwardCompileInfo;

struct ClaGateBackwardTilingParam {
    int64_t totalCoreNum{0};
    int64_t usedCoreNum{0};
    int64_t ubSize{0};
    int64_t headNum{0};
    int64_t headDim{0};
    int64_t totalHeads{0};
    int64_t baseCoreHeads{0};
    int64_t extraCoreCount{0};
    int64_t coreHeadsMax{0};
    int64_t batch{0};
    int64_t headCoreLoopCount{0};
    int64_t headCoreHeadsPerLoop{0};
    int64_t tailCoreLoopCount{0};
    int64_t tailCoreHeadsPerLoop{0};
    int64_t reduceTmpSize{0};
    int64_t workspaceSize{0};
    int64_t dtypeSize{2};
};

class ClaGateBackwardTiling {
public:
    explicit ClaGateBackwardTiling(gert::TilingContext* context) : context_(context) {}

    // tiling 总入口：平台信息 → 校验 → 核间切分 → 核内切分 → 落盘。
    ge::graphStatus Run();

private:
    // 平台信息
    ge::graphStatus GetPlatformInfo();

    // 入参校验
    ge::graphStatus CheckDtype();
    ge::graphStatus CheckLayout();
    ge::graphStatus ValidateShapeAndGetHeads();

    // 切分
    ge::graphStatus SplitInterCore();
    ge::graphStatus SolveBatch();

    // 结果落盘
    void FillTilingData();
    ge::graphStatus FillAndSetBlockDim();

    // ---- UB 预算模型静态辅助（与 kernel Init 一一对应）----
    static int64_t AlignUp(int64_t value, int64_t align);
    static int64_t MaxI(int64_t a, int64_t b);
    static int64_t CeilDiv(int64_t a, int64_t b);
    static int64_t AlignBytesA(int64_t bytes);
    static int64_t ReduceTmpBytes(int64_t rows, int64_t headDim);
    static int64_t ReduceTmpAllocBytes(int64_t rows, int64_t headDim);
    static int64_t ZHalfBytes(int64_t batch);
    static int64_t Fp32BatchBytes(int64_t batch);
    static int64_t TndUbBytes(int64_t batch, int64_t headDim);
    static int64_t LogitsUbBytes(int64_t batch);
    static int64_t UbBytes(int64_t batch, int64_t headDim);

private:
    // 输入 / 属性索引
    static constexpr int64_t INPUT_GRAD_MERGED = 0;
    static constexpr int64_t INPUT_GLOBAL_ATTN = 1;
    static constexpr int64_t INPUT_LOCAL_ATTN = 2;
    static constexpr int64_t INPUT_GLOBAL_GATE_LOGITS = 3;
    static constexpr int64_t INPUT_LOCAL_GATE_LOGITS = 4;
    static constexpr int64_t ATTR_INPUT_ATTN_LAYOUT = 0;
    static constexpr const char* LAYOUT_TND = "TND";

    static constexpr int64_t MIN_RANK = 2;
    static constexpr int64_t MAX_RANK = 8;

    // 4KB 单次搬入下限（详设第一节）。
    static constexpr int64_t MIN_COPY_BYTES = 4 * 1024;
    // UB 预留（详设按 248KB 预算，对应 UB=256KB 预留 8KB）。
    static constexpr int64_t UB_RESERVED_BYTES = 8 * 1024;
    // 256B（向量寄存器宽度）对齐粒度。
    static constexpr int64_t ALIGN_BYTES = 256;
    // ReduceSum(AR) tmp 最小分配字节数。
    static constexpr int64_t MIN_REDUCE_TMP_BYTES = 32;
    // FP32 lane 数 = 256B / 4B。
    static constexpr int64_t VEC_LANES_FP32 = 64;
    static constexpr int64_t SYSTEM_WORKSPACE = 16 * 1024 * 1024;

    static const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET;

    gert::TilingContext* context_ = nullptr;
    ClaGateBackwardTilingData* data_ = nullptr;
    ClaGateBackwardTilingParam params_;
};

ge::graphStatus TilingForClaGateBackward(gert::TilingContext* context);
ge::graphStatus TilingPrepareForClaGateBackward(gert::TilingParseContext* context);

} // namespace optiling

#endif // CLA_GATE_BACKWARD_TILING_ARCH35_H
