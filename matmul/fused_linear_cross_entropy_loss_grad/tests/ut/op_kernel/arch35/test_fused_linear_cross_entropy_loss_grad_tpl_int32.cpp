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
 * \file test_fused_linear_cross_entropy_loss_grad_tpl_int32.cpp
 * \brief fused_linear_cross_entropy_loss_grad arch35 kernel CPU 仿真 UT——迭代二 TPL 非
 *        主线 KEY 扩展（fp16 × int32 bin：KEY=1 高性能 / KEY=5 省显存）。
 *
 * 本 TU 按 per-bin 宏 DTYPE_INPUT=half / DTYPE_MASKED_TARGET=int32_t 编译（与设备构建链
 * asc_opc 按 binary.json 签名下发一致），实例化模板组合：
 *   - KEY=1 = <T_IDX=1, T_IN=0, MODE=0>（highPerf × fp16 × int32，穿刺3 int32 零开销扩展
 *     的 CPU 仿真锚点：kernel 侧统一 LocalTensor<int32_t> 读入 + static_cast<int64_t> 扩展）；
 *   - KEY=5 = <T_IDX=1, T_IN=0, MODE=1>（memSave × fp16 × int32 全链：fwdGemm 分块 →
 *     Subs→Exp→Divs 重建链 → 更新链 → U → 双 GEMM）。
 *
 * ⚠️ ODR 纪律：本 TU 的 <1,0,0>/<1,0,1> 实例化不得出现在其它 TU（per-bin 宏不同会使同名
 * 模板实例定义不一致）；8 组 KEY 由 4 个 TU 互斥瓜分（见 flceg_ut_tpl_common.h 文件头）。
 */

#include "tikicpulib.h"
#include "gtest/gtest.h"
#include "flceg_tiling_def.h"       // GET_TILING_DATA + FusedLinearCrossEntropyLossGradTilingData（本 UT 目录）
#include "flceg_stage_vector.h"
// 主线 kernel 入口（本 TU per-bin 宏：DTYPE_INPUT=half / DTYPE_MASKED_TARGET=int32_t）
#include "fused_linear_cross_entropy_loss_grad.cpp"
#include "flceg_ut_tpl_common.h"

namespace {

// KEY 编码（DESIGN §3.2）：KEY = mode×4 + inDtype×2 + idxDtype
constexpr uint64_t TPL_T_IDX_INT32 = 1;
constexpr uint64_t TPL_T_IN_FP16 = 0;
constexpr uint64_t TPL_MODE_HIGH_PERF = 0;
constexpr uint64_t TPL_MODE_MEM_SAVE = 1;

}  // namespace

class FlcegArch35KernelCpuSimInt32 : public testing::Test {
  protected:
    static void SetUpTestCase()
    {
        std::cout << "FlcegArch35KernelCpuSimInt32 SetUp (ascend950pr_9599 cpu sim, fp16 x int32 bin)"
                  << std::endl;
    }

    static void TearDownTestCase()
    {
        // 3510 CPU 仿真 ConstDefiner 析构路径约束：套件收尾复位 AIV_MODE，
        // 保证退出释放路径与分配路径一致（既有套件同款纪律）
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        std::cout << "FlcegArch35KernelCpuSimInt32 TearDown" << std::endl;
    }
};

// ── KEY=1（highPerf × fp16 × int32）：P 直通 → U 物化（int32 idx 零开销扩展）→ 双 GEMM ──
TEST_F(FlcegArch35KernelCpuSimInt32, kernel_entry_highperf_key1_int32_idx_golden)
{
    auto kernFunc = &fused_linear_cross_entropy_loss_grad<TPL_T_IDX_INT32, TPL_T_IN_FP16,
                                                          TPL_MODE_HIGH_PERF>;
    ASSERT_NO_FATAL_FAILURE(flceg_ut::RunHighPerfFullChain(kernFunc, 8U, 128U, 4U,
        "KEY=1 highPerf fp16 int32"));
}

// ── KEY=5（memSave × fp16 × int32）：省显存全链（wave 双缓冲 + 重建链 + 双 GEMM）──
TEST_F(FlcegArch35KernelCpuSimInt32, kernel_entry_memsave_key5_int32_idx_golden)
{
    const uint32_t bt = 40;  // 3 stripes（R=16）：两整 stripe + 尾 stripe 8 行 → waveCnt=2
    auto kernFunc = &fused_linear_cross_entropy_loss_grad<TPL_T_IDX_INT32, TPL_T_IN_FP16,
                                                          TPL_MODE_MEM_SAVE>;
    ASSERT_NO_FATAL_FAILURE(flceg_ut::RunMemSaveFullChain(kernFunc, bt, 128U, 4U, 16U,
        "KEY=5 memSave fp16 int32"));
}
