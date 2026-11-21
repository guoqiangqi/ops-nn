/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fused_linear_cross_entropy_loss_grad_tpl_bf16.cpp
 * \brief fused_linear_cross_entropy_loss_grad arch35 kernel CPU 仿真 UT——迭代二 TPL 非
 *        主线 KEY 扩展（bf16 × int64 bin：KEY=2 高性能 / KEY=6 省显存）。
 *
 * 本 TU 按 per-bin 宏 DTYPE_INPUT=bfloat16_t / DTYPE_MASKED_TARGET=int64_t 编译（与设备
 * 构建链 asc_opc 按 binary.json 签名下发一致），实例化模板组合：
 *   - KEY=2 = <T_IDX=0, T_IN=1, MODE=0>（highPerf × bf16 × int64，穿刺2 bf16 模板实例化
 *     的 CPU 仿真锚点：bfloat16_t 全局 typedef + VECCALC/内存布局沿用主线模板）；
 *   - KEY=6 = <T_IDX=0, T_IN=1, MODE=1>（memSave × bf16 × int64 全链：fwdGemm FP32 C 面
 *     → 重建链 → U(bf16, CAST_RINT) → 双 GEMM bf16 输出）。
 *
 * golden 舍入：FP32→BF16 用 bfloat16_t 宿主构造（RNE），与 CPU 仿真 CAST_RINT 位级一致
 * （simt_stub HandleRound / kernel_bf16 IsRoundOne 同为 round-half-to-even）。
 *
 * ⚠️ ODR 纪律：本 TU 的 <0,1,0>/<0,1,1> 实例化不得出现在其它 TU；8 组 KEY 由 4 个 TU
 * 互斥瓜分（见 flceg_ut_tpl_common.h 文件头）。
 */

#include "tikicpulib.h"
#include "gtest/gtest.h"
#include "flceg_tiling_def.h"       // GET_TILING_DATA + FusedLinearCrossEntropyLossGradTilingData（本 UT 目录）
#include "flceg_stage_vector.h"
// 主线 kernel 入口（本 TU per-bin 宏：DTYPE_INPUT=bfloat16_t / DTYPE_MASKED_TARGET=int64_t）
#include "fused_linear_cross_entropy_loss_grad.cpp"
#include "flceg_ut_tpl_common.h"

namespace {

// KEY 编码（DESIGN §3.2）：KEY = mode×4 + inDtype×2 + idxDtype
constexpr uint64_t TPL_T_IDX_INT64 = 0;
constexpr uint64_t TPL_T_IN_BF16 = 1;
constexpr uint64_t TPL_MODE_HIGH_PERF = 0;
constexpr uint64_t TPL_MODE_MEM_SAVE = 1;

}  // namespace

class FlcegArch35KernelCpuSimBf16 : public testing::Test {
  protected:
    static void SetUpTestCase()
    {
        std::cout << "FlcegArch35KernelCpuSimBf16 SetUp (ascend950pr_9599 cpu sim, bf16 x int64 bin)"
                  << std::endl;
    }

    static void TearDownTestCase()
    {
        // 3510 CPU 仿真 ConstDefiner 析构路径约束（既有套件同款纪律）
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        std::cout << "FlcegArch35KernelCpuSimBf16 TearDown" << std::endl;
    }
};

// ── KEY=2（highPerf × bf16 × int64）：P 直通 → U 物化（bf16 CAST_RINT）→ 双 GEMM ──
TEST_F(FlcegArch35KernelCpuSimBf16, kernel_entry_highperf_key2_bf16_golden)
{
    auto kernFunc = &fused_linear_cross_entropy_loss_grad<TPL_T_IDX_INT64, TPL_T_IN_BF16,
                                                          TPL_MODE_HIGH_PERF>;
    ASSERT_NO_FATAL_FAILURE(flceg_ut::RunHighPerfFullChain(kernFunc, 8U, 128U, 4U,
        "KEY=2 highPerf bf16 int64"));
}

// ── KEY=6（memSave × bf16 × int64）：省显存全链（fwd FP32 C 面 → 重建链 → U(bf16) → 双 GEMM）──
TEST_F(FlcegArch35KernelCpuSimBf16, kernel_entry_memsave_key6_bf16_golden)
{
    const uint32_t bt = 40;  // 3 stripes（R=16）→ 2 waves（含尾 stripe 8 行）
    auto kernFunc = &fused_linear_cross_entropy_loss_grad<TPL_T_IDX_INT64, TPL_T_IN_BF16,
                                                          TPL_MODE_MEM_SAVE>;
    ASSERT_NO_FATAL_FAILURE(flceg_ut::RunMemSaveFullChain(kernFunc, bt, 128U, 4U, 16U,
        "KEY=6 memSave bf16 int64"));
}
