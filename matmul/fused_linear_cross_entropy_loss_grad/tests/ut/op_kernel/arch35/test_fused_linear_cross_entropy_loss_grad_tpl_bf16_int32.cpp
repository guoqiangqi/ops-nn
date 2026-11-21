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
 * \file test_fused_linear_cross_entropy_loss_grad_tpl_bf16_int32.cpp
 * \brief fused_linear_cross_entropy_loss_grad arch35 kernel CPU 仿真 UT——迭代二 TPL 非
 *        主线 KEY 扩展（bf16 × int32 bin：KEY=3 高性能 / KEY=7 省显存）。
 *
 * 本 TU 按 per-bin 宏 DTYPE_INPUT=bfloat16_t / DTYPE_MASKED_TARGET=int32_t 编译（与设备
 * 构建链 asc_opc 按 binary.json 签名下发一致），实例化模板组合：
 *   - KEY=3 = <T_IDX=1, T_IN=1, MODE=0>（highPerf × bf16 × int32：两维度交叉组合）；
 *   - KEY=7 = <T_IDX=1, T_IN=1, MODE=1>（memSave × bf16 × int32 全链——8 组合矩阵的
 *     最后一格，KEY=7 为 NPU 冒烟第 10 例（BT=160 memSave bf16×int32）的 CPU 仿真对位）。
 *
 * 至此 4 个 TU 覆盖 8/8 TilingKey 的实例化编译 + 运行（KEY=0/4 主线 TU、1/5 fp16-int32、
 * 2/6 bf16-int64、3/7 bf16-int32），满足迭代二 UT 验收的 TPL 全分支 CPU 仿真要求。
 *
 * ⚠️ ODR 纪律：本 TU 的 <1,1,0>/<1,1,1> 实例化不得出现在其它 TU；8 组 KEY 由 4 个 TU
 * 互斥瓜分（见 flceg_ut_tpl_common.h 文件头）。
 */

#include "tikicpulib.h"
#include "gtest/gtest.h"
#include "flceg_tiling_def.h"       // GET_TILING_DATA + FusedLinearCrossEntropyLossGradTilingData（本 UT 目录）
#include "flceg_stage_vector.h"
// 主线 kernel 入口（本 TU per-bin 宏：DTYPE_INPUT=bfloat16_t / DTYPE_MASKED_TARGET=int32_t）
#include "fused_linear_cross_entropy_loss_grad.cpp"
#include "flceg_ut_tpl_common.h"

namespace {

// KEY 编码（DESIGN §3.2）：KEY = mode×4 + inDtype×2 + idxDtype
constexpr uint64_t TPL_T_IDX_INT32 = 1;
constexpr uint64_t TPL_T_IN_BF16 = 1;
constexpr uint64_t TPL_MODE_HIGH_PERF = 0;
constexpr uint64_t TPL_MODE_MEM_SAVE = 1;

}  // namespace

class FlcegArch35KernelCpuSimBf16Int32 : public testing::Test {
  protected:
    static void SetUpTestCase()
    {
        std::cout << "FlcegArch35KernelCpuSimBf16Int32 SetUp (ascend950pr_9599 cpu sim, bf16 x int32 bin)"
                  << std::endl;
    }

    static void TearDownTestCase()
    {
        // 3510 CPU 仿真 ConstDefiner 析构路径约束（既有套件同款纪律）
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        std::cout << "FlcegArch35KernelCpuSimBf16Int32 TearDown" << std::endl;
    }
};

// ── KEY=3（highPerf × bf16 × int32）：P 直通 → U 物化 → 双 GEMM（交叉组合）──
TEST_F(FlcegArch35KernelCpuSimBf16Int32, kernel_entry_highperf_key3_bf16_int32_golden)
{
    auto kernFunc = &fused_linear_cross_entropy_loss_grad<TPL_T_IDX_INT32, TPL_T_IN_BF16,
                                                          TPL_MODE_HIGH_PERF>;
    ASSERT_NO_FATAL_FAILURE(flceg_ut::RunHighPerfFullChain(kernFunc, 8U, 128U, 4U,
        "KEY=3 highPerf bf16 int32"));
}

// ── KEY=7（memSave × bf16 × int32）：省显存全链（8 组合矩阵最后一格）──
TEST_F(FlcegArch35KernelCpuSimBf16Int32, kernel_entry_memsave_key7_bf16_int32_golden)
{
    const uint32_t bt = 40;  // 3 stripes（R=16）→ 2 waves（含尾 stripe 8 行）
    auto kernFunc = &fused_linear_cross_entropy_loss_grad<TPL_T_IDX_INT32, TPL_T_IN_BF16,
                                                          TPL_MODE_MEM_SAVE>;
    ASSERT_NO_FATAL_FAILURE(flceg_ut::RunMemSaveFullChain(kernFunc, bt, 128U, 4U, 16U,
        "KEY=7 memSave bf16 int32"));
}
