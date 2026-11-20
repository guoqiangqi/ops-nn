/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License in details when using this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
 * PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* probe_large_bt_precision — 大 BT 规约精度 + 确定性穿刺（Kernel 直调独立工程）
 *
 * TilingKey(mode=highPerf, dtype=fp16, idx=int64)
 * 穿刺目标（PLAN.md 迭代二穿刺列表 · 穿刺1）：
 *   wgradGemm K=BT（万级）大 K 规约精度 + 同配置确定性（固定切分 + 固定序 FP32 累加 +
 *   单次舍入，双跑输出一致性）
 * 输入规格（spec.yaml boundary_conditions 大 BT 用例）：
 *   BT=8192、V=128、H=4、softmaxOptional=[8192,128]（高性能模式 P 直通）
 *   趋势对照：BT=2048 / BT=4096 中间档
 *
 * 本文件为 host/kernel 共享 tiling 头（plain struct，禁用 BEGIN_TILING_DATA_DEF/TILING_KEY_IS）。
 * TCubeTiling 为 CANN 自有库结构（AscendC::tiling::TCubeTiling，经 kernel_tiling.h 尾部 using
 * 声明提升至全局 ::TCubeTiling），仅消费不自研；host 侧经 optiling 描述符序列化拷入（字节布局兼容）。
 */

#ifndef FLCEG_LARGE_BT_TILING_H
#define FLCEG_LARGE_BT_TILING_H

#include <cstdint>
#include "adv_api/kernel_tiling.h"  // AscendC::tiling::TCubeTiling（文件尾 using 提升至全局 ::TCubeTiling）

struct FlcegLargeBtTiling {
    // ── 全局维度（spec.yaml shape 约束：BT ≥ 0、V ≥ 128、H ≥ 0）──
    int32_t bt;           // 真实样本数（位图仅读前 BT 个 bit）
    int32_t v;            // 本卡词表分片大小（本穿刺 V=128）
    int32_t h;            // 隐藏维（本穿刺 H=4）
    int32_t maskBytes;    // targetMask 字节数 = ceil(bt/8)
    int32_t paddedBt;     // U/input 的 K 维零填充行数 = alignUp(bt, 128)（probe_highperf_bf16 F-4 建议）
    // ── Vector 段（高性能模式更新链 → U 物化，UB 双缓冲）──
    int32_t rb;           // 行方向 tile（16；≤32：DAV_3510 2D strided 搬运 blockCount 隐式上限）
    int32_t cb;           // 列方向 tile（min(v,512)，8 对齐保证 FP32 行 32B 对齐）
    int32_t vecRowCnt;    // ceil(bt / rb)
    int32_t vecRowTail;   // 尾行块行数
    int32_t vecColCnt;    // ceil(v / cb)
    int32_t vecColTail;   // 尾列块列数
    int32_t vecGrid;      // vector kernel gridDim = min(AIV 核数, 总 tile 数)；kernel 内 grid-stride
    // ── 双反向 GEMM 任务映射（blockIdx < dgradBlockCnt 为 dgrad，否则 wgrad；K 维均不跨核切分）──
    int32_t dgradMCnt;    // dgrad M 方向块数（M=bt，A=U 行连续切分）
    int32_t dgradNCnt;    // dgrad N 方向块数（N=h）
    int32_t dgradBlockCnt;
    int32_t wgradMCnt;    // wgrad M 方向块数（M=v；A=U^T，transA 列切片）
    int32_t wgradNCnt;    // wgrad N 方向块数（N=h）
    int32_t wgradBlockCnt;
    int32_t rsv;          // 预留对齐
    // ── GEMM tiling（host 侧 matmul_tiling::MultiCoreMatmulTiling 生成 → 序列化拷入）──
    TCubeTiling dgradT;   // dgrad：M=bt N=h K=v（A=U 非转置，B=weight 非转置）
    TCubeTiling wgradT;   // wgrad：M=v N=h K=bt 大 K（A=U^T isTransposeA=true，B=input 非转置）
};

static_assert(sizeof(FlcegLargeBtTiling) % sizeof(int32_t) == 0,
    "FlcegLargeBtTiling must be int32-field aligned for word copy");

// GM tiling → stack 字拷贝（api-matmul：TilingHeader 严禁经 UB/L1，标量直载；先例同款）
template <typename TilingType>
__aicore__ inline void FlcegCopyTiling(TilingType* tiling, __gm__ uint8_t* tilingGM)
{
    uint32_t* ptr = reinterpret_cast<uint32_t*>(tiling);
    auto tiling32 = reinterpret_cast<__gm__ uint32_t*>(tilingGM);
    for (uint32_t i = 0; i < sizeof(TilingType) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(tiling32 + i);
    }
}

#endif  // FLCEG_LARGE_BT_TILING_H
