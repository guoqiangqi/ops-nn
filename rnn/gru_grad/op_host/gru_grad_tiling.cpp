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
 * \file gru_grad_tiling.cpp
 * \brief GruGrad Tiling 唯一注册点 —— a3/a5 两套实现收编 + 运行时 SoC 分派。
 *
 * 机制结论（构建系统调查，见本轮重构报告）：
 *  - ops-nn 的 ophost 库对全部 SoC 只构建一次，host 侧没有按 SoC 编译 tiling 源的可靠机制：
 *    add_modules_sources 的 COMPUTE_UNIT/TILING_DIR 参数虽可按 ASCEND_COMPUTE_UNIT 选择
 *    tiling 子目录，但 find_value_by_key 对多 SoC 组合值（如 --soc=ascend910b,ascend950 传入的
 *    "ascend910b;ascend950"）list(FIND) 直接 FATAL，多 SoC 打包构建不可用。
 *  - 因此采用仓内 arch35 适配算子（clipped_swiglu 等）的标准模式：a3/a5 两套 tiling 以单 TU
 *    收编（本文件 #include 两个子目录实现），IMPL_OP_OPTILING(GruGrad) 全工程唯一，
 *    Tiling 入口在运行时按 Ops::Base::IsRegbaseSocVersion（NpuArch ∈ {DAV_3510, DAV_5102}）
 *    分派到 A5 实现或 A2/A3 基线实现。
 *  - 子目录 a3/、a5/ 下的 *_tiling*.cpp 不参与 add_tiling_sources 的顶层 glob（避免双注册），
 *    其实现经由本文件的 #include 进入编译。kernel 侧按 SoC 的编译开关由 def 文件的字面
 *    .AddConfig("<soc>")（check_op_supported 文本扫描）与入口 gru_grad.cpp 的 __NPU_ARCH__
 *    预处理分派共同完成。
 *  - TilingData a3/a5 公用单一声明：op_kernel/gru_grad_tiling_data.h（struct GruGradTilingData），
 *    a3 kernel 只消费前段字段，a5 kernel 全量消费；两套 tiling 实现写同一 struct，无重定义冲突，
 *    TilingParse 统一 GruGradCompileInfo。
 *  - TilingPrepare 统一走 a3 基线实现（GruGradCompileInfo 字段即 a5 所需全集，无 A5 特有字段）。
 */

#include "a3/gru_grad_tiling.cpp"
#include "a5/gru_grad_a5_tiling.cpp"
#include "tiling_base_util.h" // Ops::Base::IsRegbaseSocVersion（opbase，NpuArch ∈ {DAV_3510, DAV_5102}）

namespace optiling {

static ge::graphStatus TilingForGruGrad(gert::TilingContext* ctx)
{
    if (Ops::Base::IsRegbaseSocVersion(ctx)) {
        return TilingFunc4GruGradA5(ctx);
    }
    return TilingFunc4GruGradA3(ctx);
}

IMPL_OP_OPTILING(GruGrad).Tiling(TilingForGruGrad).TilingParse<GruGradCompileInfo>(TilingPrepareForGruGrad);

} // namespace optiling
