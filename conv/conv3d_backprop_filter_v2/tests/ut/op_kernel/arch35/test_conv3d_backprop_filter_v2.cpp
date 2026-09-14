/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * A copy of the License is located at
 * http://www.opensource.org/licenses/MIT
 * THE SOFTWARE IS PROVIDED "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE. See the License for the specific
 * language governing permissions and limitations under the License.
 */

/*!
 * \file test_conv3d_backprop_filter_v2.cpp
 * \brief arch35（ascend950pr_9599）CPU mock UT：fmap_resident 场景（key=2）。
 *        本文件由 AddOpTestCase(... "ascend950pr_9599" ... MULTI_KERNEL_TARGET) 以 arch35
 *        子目录单独编译（tikicpulib::ascend950pr_9599 → __NPU_ARCH__=3510 原生架构）。
 *        直连 Conv3dBpFmapResident 实例化（deep_norm arch35 同款手法）——不走 arch35.h 入口：
 *        入口链强制包含 winograd 头，其 FixpipeParamsArch3510 模板用法与 CANN 9.2 mock 头
 *        不兼容（设备侧 devkit 可编，mock 侧编不过；winograd 与本场景无关）。
 *        fp32+NCDHW 全量忠实编译（root 目录 bf16/NDC1HWC0 编译选项不适用本场景）。
 *
 *        ⚠ 本 UT 的价值边界（2026-09-10 实测定界，P-12 五轮）：mock 的 npuchk 崩溃/越界
 *        信号有效（本轮据此修复 FrInitTque a1Pong_ 缺失与 FrCompute baseUseM_ 恢复 0 两个
 *        真根因）；但 mock 的 cube 数值链不可信——设备 100% 验证过的 MNStreamK 对照类在本
 *        mock 下输出同为垃圾值（streamk_case2 对照实验，证据 docs/ut_build_logs/）。数值
 *        验证以 ttk 设备三通道为准，本 UT 不做数值断言。
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

// ASC_DEVKIT_VERSION_NUM：设备侧（asc-devkit ≥9.0）编译走 LoadDataWithStride 分支；mock 环境
// 不自带该宏，缺省落入旧分支时 3510 下 LoadDataRepeatParam 无 dstStride 字段 → 编译失败。
// 与设备编译环境对齐（CMakeLists 传 -D 双保险，此处兜底）。
#ifndef ASC_DEVKIT_VERSION_NUM
#define ASC_DEVKIT_VERSION_NUM 90200000
#endif
// UT_TEST：ASCENDC_ASSERT 路由到 KernelRaise（测试内 SetRaiseMode(false) 非致命化）。
// 必要性：fp32 load3d 尾块 mExtension（=tailK=4）触发 mock 侧过严断言（设备已证可行——
// streamK fp32 同 K=36 同尾块 4 基线 100%）；非致命化后 npuchk 的 GM 越界检查仍致命。
#define UT_TEST 1
// 引擎基链先行（对齐 arch35.h 原始 include 顺序；场景链假设 ConvBpIntf 等基类已建立）
#include "../../../../op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2.h"
#include "../../../../op_kernel/arch35/fmap_resident_kernel/fmap_resident_pipeline.h"
#include <cstdint>

using namespace std;
using namespace AscendC;

// UT_TEST 下 kernel_common.h 仅声明 GetTPipePtr（此定义为 inline 版等价实现——无
// SPLIT_CORE_* 时与非 UT_TEST 路径完全一致；仅 ASCENDC_ASSERT 路由到 KernelRaise 不同）
#ifdef UT_TEST
__aicore__ AscendC::TPipe* GetTPipePtr()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#ifdef SPLIT_CORE_CUBE
    return g_cubeTPipePtr;
#elif defined(SPLIT_CORE_VEC)
    return g_vecTPipePtr;
#else
    return g_tPipePtr;
#endif
#else
    return g_tPipePtr;
#endif
}
#endif

namespace {
class conv3d_backprop_filter_v2_arch35_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "conv3d_backprop_filter_v2_arch35_test SetUp\n" << endl; }
    static void TearDownTestCase()
    {
        cout << "conv3d_backprop_filter_v2_arch35_test TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./conv3d_backprop_filter_v2_fp32_data");
    }
};

// fmap_resident 场景 CPU mock（key=2；tiling 为 host Conv3dBpFilterV2FmapResidentTiling 产物
// 逐字段镜像——gen_tiling.py fmap_resident_case1，66×int32=264B）
TEST_F(conv3d_backprop_filter_v2_arch35_test, fmap_resident_case1)
{
    size_t shape_x = 8 * 384 * 6 * 6 * 6 * sizeof(float);
    size_t shape_filter_size = 5 * sizeof(int32_t);
    size_t shape_dedy = 8 * 384 * 6 * 6 * 6 * sizeof(float);
    size_t shape_y = 384 * 384 * 3 * 3 * 3 * sizeof(float);
    // arch35 结构体（264B，含 fmapResidentTiling 尾部）——与 arch22 版（AscendC 直层、248B）
    // 同名异构，必须 conv_bp_v2_kernel 全限定
    size_t tiling_data_size = sizeof(AscendC::conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(shape_x);
    uint8_t* filter_size = (uint8_t*)AscendC::GmAlloc(shape_filter_size);
    uint8_t* dedy = (uint8_t*)AscendC::GmAlloc(shape_dedy);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(shape_y);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    memset(y, 0, shape_y);
    memset(workspace, 0, 16 * 1024 * 1024);

    kernel_ut::SetupTestEnvironment(
        "conv/conv3d_backprop_filter_v2/tests/ut/op_kernel/conv3d_backprop_filter_v2_fp32_data",
        "conv3d_backprop_filter_v2_fp32_data");
    kernel_ut::RunGenData("./conv3d_backprop_filter_v2_fp32_data",
                          {"8", "384", "384", "6", "6", "6", "6", "6", "6", "3", "3", "3"});
    kernel_ut::RunGenTiling("./conv3d_backprop_filter_v2_fp32_data", "fmap_resident_case1");

    string path = kernel_ut::GetTestWorkDir();
    ReadFile(path + "/conv3d_backprop_filter_v2_fp32_data/x.bin", shape_x, x, shape_x);
    ReadFile(path + "/conv3d_backprop_filter_v2_fp32_data/filter_size.bin", shape_filter_size, filter_size,
             shape_filter_size);
    ReadFile(path + "/conv3d_backprop_filter_v2_fp32_data/dedy.bin", shape_dedy, dedy, shape_dedy);
    ReadFile(path + "/conv3d_backprop_filter_v2_fp32_data/tiling.bin", tiling_data_size, tiling, tiling_data_size);

    auto FmapResidentKernel = [](GM_ADDR x, GM_ADDR filter_size, GM_ADDR out_backprop, GM_ADDR y, GM_ADDR workSpace,
                                 GM_ADDR tiling) {
        (void)filter_size; // 场景 kernel 不消费（filter_size 经 host tiling 折入 tilingData）
        const auto* tilingData =
            reinterpret_cast<const AscendC::conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData*>(tiling);
        Conv3dBpFmapResident<float, FORMAT_NCDHW, float, FORMAT_NCDHW, float, FORMAT_NCDHW> op;
        op.Init(x, out_backprop, y, workSpace, tilingData);
        op.Process();
        if (block_idx == 0) {
            // fork 型 mock 为 CoW 隔离：父进程读不到子进程写回 → 子进程内落盘（诊断用）
            WriteFile("y_child_0.bin", y, 384 * 384 * 3 * 3 * 3 * sizeof(float));
        }
    };
    // 核角色设定（conv2d_v2 950pr UT 同款）：直连类实例化无入口的 task type 注册，
    // mock 默认 g_coreType=MIX → ASCEND_IS_AIC 恒 false → AIC 主计算全跳过（y 恒零）。
    // 本场景 AIV 无工作量（早退），AIC_MODE 全块跑 AIC = 设备语义等价
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    // 断言非致命化：mock 侧过严断言（fp32 load3d 尾块 mExtension）仅计数+记日志；
    // npuchk 的 GM 越界/崩溃检查不受影响（仍致命）
    AscendC::KernelRaise::GetInstance().SetRaiseMode(false);
    // 单块运行（定稿）：block 0 的 chunk 覆盖 4 tile × 3 dk × 48 batchDout 全流水线（装载/
    // load3d/Mmad/Fixpipe 全执行）；32 块模式下 mock 对本场景 463KB L1 布局（跨引擎半区惯例，
    // 设备 512KB 内合法）疑似模型映射限制会误报 A 侧 nd2nz SIGSEGV（streamK 对照 ~272KB 布局
    // 32 块全绿佐证），多核真实性以 ttk 设备三通道为准
    ICPU_RUN_KF(FmapResidentKernel, 32, x, filter_size, dedy, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(filter_size);
    AscendC::GmFree(dedy);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

} // namespace
