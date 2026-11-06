/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
#define CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H

#include "../../../inc/macro.h"

namespace AscendC {

// =====================================================================================
// MTE2 带宽测试专用裁剪版 small kernel：
//   1. 仅保留一条 GM -> L1 的数据搬运指令（MTE2 管线，目的侧为 L1 的 A1 位置）。
//      当前启用普通 DataCopy 线性搬运（无格式转换）；DN2NZ 搬运方式未删除，以注释
//      形式保留在 Process() 的“搬运方式二”中，两种方式注释互换即可切换；
//   2. 每个 AIC 核只搬运一次，搬运量硬编码为 MTE2_TEST_COPY_BYTES（默认 448KB，
//      arch35(3510) L1 共 512KB，留 64KB 余量）；
//   3. 其余流程（A1/B1 装载、bias/scale 装载、LoadData、Mmad、Fixpipe 搬出等）全部删除。
//
// 普通 DataCopy（方式一，当前启用）参数：blockCount = 1，blockLen = 总量 / 32B = 14336
//   （DataCopyParams 的 blockLen 单位为 32B），srcStride/dstStride = 0，
//   源侧与目的侧均为完全连续的线性搬运。
//
// DN2NZ（方式二，已停用）参数设计（目的侧紧凑排布、源侧完全连续读取）：
//   dnNum = 1，nValue = 128（源侧每次连续读 128 个元素），dValue = 总量 / 128；
//   srcDValue = nValue，即 d 方向步长等于 nValue，源侧 GM 地址完全线性连续；
//   目的侧 NZ 落位为 [k1 = dValue/c0][k0 = c0][n1][n0 = 16] 的紧凑布局，
//   dstNzC0Stride（单位为 C0_size = 32B）= AlignUp16(nValue)，dstNzNStride = 1，无空洞。
//
// 使用注意：
//   - 测试 case 的 out_backprop（dedy）张量必须 >= MTE2_TEST_COPY_BYTES，否则 GM 越界
//     检查会 trap，且存在越界读风险；
//   - 所有 AIC 核都从 dedy GM 偏移 0 搬运同一段数据（L2 命中后测的是 L2 -> L1 的
//     单核 MTE2 实际带宽）；如需测 HBM 聚合带宽，可将 DataCopy 的源偏移改为
//     GetAicBlockIdx() * MTE2_TEST_COPY_BYTES（并保证张量足够大）；
//   - 带宽 = 参与核数 * MTE2_TEST_COPY_BYTES / kernel 耗时（耗时从 profiling 取）。
// =====================================================================================

// 单次搬运总量（字节），硬编码；不得超过 arch35 L1 容量（普通 DataCopy / DN2NZ 两种方式共用）
constexpr uint32_t MTE2_TEST_COPY_BYTES = 448 * 1024;
// arch35(3510) L1 容量 = TOTAL_L1_SIZE = 512KB
constexpr uint32_t MTE2_TEST_L1_SIZE_BYTES = 512 * 1024;
// DN2NZ（方式二）源侧 n 方向连续段长度（元素），需 16 对齐
constexpr uint32_t MTE2_TEST_N_VALUE = 128;
static_assert(MTE2_TEST_COPY_BYTES <= MTE2_TEST_L1_SIZE_BYTES, "mte2 test copy bytes must fit in L1");
static_assert(MTE2_TEST_N_VALUE % 16 == 0, "mte2 test nValue must be 16-aligned");

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
          typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
          uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scale0Type = uint64_t,
          int scale0Format = FORMAT_MAX, typename y1Type = yType, typename scale1Type = scale0Type,
          int scale1Format = scale0Format>
class Conv3dDxSmallKernel {
public:
    __aicore__ inline Conv3dDxSmallKernel() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                const Conv3DBackpropInputArch35TilingData& tilingData, GM_ADDR bias = nullptr,
                                GM_ADDR scale0 = nullptr, GM_ADDR y1 = nullptr, GM_ADDR scale1 = nullptr)
    {
        // 仅保留 dedy（out_backprop）作为 GM -> L1 搬运的数据源，其余输入全部忽略
        (void)filter;
        (void)y;
        (void)workSpace;
        (void)tilingData;
        (void)bias;
        (void)scale0;
        (void)y1;
        (void)scale1;
        dedyGm_.SetGlobalBuffer((__gm__ dedyType*)dedy);
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        // ---- 搬运方式一（当前启用）：普通 DataCopy 线性搬运 GM -> L1（MTE2 管线，无格式转换） ----
        static_assert(MTE2_TEST_COPY_BYTES % ONE_BLK_SIZE == 0, "mte2 test copy bytes must be 32B aligned");
        static_assert(MTE2_TEST_COPY_BYTES / ONE_BLK_SIZE <= 65535,
                      "mte2 test copy bytes exceed DataCopyParams blockLen limit");
        LocalTensor<dedyType> a1(TPosition::A1, 0, MTE2_TEST_COPY_BYTES / sizeof(dedyType));
        DataCopyParams copyParams;
        copyParams.blockCount = 1;                                              // 单块连续搬运
        copyParams.blockLen = static_cast<uint16_t>(MTE2_TEST_COPY_BYTES / ONE_BLK_SIZE); // 14336，单位 32B
        copyParams.srcStride = 0;                                               // 源侧无跨距，完全连续
        copyParams.dstStride = 0;                                               // 目的侧无跨距，紧凑落位
        DataCopy(a1, dedyGm_[0], copyParams);
        // -------------------------------------------------------------------------

        // ---- 搬运方式二（已停用，保留备用）：DN2NZ 搬运 GM -> L1（MTE2 管线，目的侧 NZ 排布） ----
        // 如需切回 DN2NZ：注释掉上面方式一，放开下面代码即可。
        // constexpr uint32_t c0Elems = ONE_BLK_SIZE / sizeof(dedyType);
        // constexpr uint32_t dValue = MTE2_TEST_COPY_BYTES / (MTE2_TEST_N_VALUE * sizeof(dedyType));
        // static_assert(MTE2_TEST_COPY_BYTES % (MTE2_TEST_N_VALUE * sizeof(dedyType)) == 0,
        //               "mte2 test copy bytes must be divisible by nValue * sizeof(dedyType)");
        // static_assert(dValue % c0Elems == 0, "mte2 test dValue must be c0-aligned");
        // static_assert(dValue / c0Elems * MTE2_TEST_N_VALUE * ONE_BLK_SIZE == MTE2_TEST_COPY_BYTES,
        //               "mte2 test dst nz footprint mismatch");
        // LocalTensor<dedyType> a1(TPosition::A1, 0, MTE2_TEST_N_VALUE * dValue);
        // Dn2NzParams params;
        // params.dnNum = 1;                             // 单矩阵
        // params.nValue = MTE2_TEST_N_VALUE;            // n 方向 128 元素（源侧连续段）
        // params.dValue = dValue;                       // d 方向长度（决定总搬运量）
        // params.srcDnMatrixStride = 0;                 // dnNum = 1，不生效
        // params.srcDValue = MTE2_TEST_N_VALUE;         // d 步长 = nValue，源侧完全连续读取
        // params.dstNzC0Stride = MTE2_TEST_N_VALUE;     // 紧凑排布：AlignUp16(nValue)
        // params.dstNzNStride = 1;                      // 紧凑排布
        // params.dstNzMatrixStride = 0;                 // dnNum = 1，不生效
        // DataCopy(a1, dedyGm_[0], params);
        // -------------------------------------------------------------------------

        // 等待 MTE2 搬运完成，确保 kernel 耗时覆盖整次搬运
        PipeBarrier<PIPE_MTE2>();
    }

private:
    GlobalTensor<dedyType> dedyGm_;
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
