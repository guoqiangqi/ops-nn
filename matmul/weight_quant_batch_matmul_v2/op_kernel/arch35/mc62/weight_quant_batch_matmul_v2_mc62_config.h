/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_mc62_config.h
 * \brief WeightQuantBatchMatmulV2 A16W4 pergroup NZ kernel 面向 1952(编译单元 mc62cm12aa) 的硬件常量与 buffer 布局
 *
 * 1952 单核资源: 8 AIC + 8 AIV (1:1 配比), 每核 L1 1MB / UB 256KB(可用 248KB) / L0A/L0B 64KB / L0C 256KB, 1.6GHz
 *
 * 对 host tiling 的约束(不满足则结果错误):
 *  - weight 为 NZ 格式, transA=false, transB=false, pergroup 反量化, antiquant scale 为 fp32(GM 输入),
 *    groupSize 为 64 的倍数且 K % groupSize == 0
 *  - baseN % 16 == 0 且 baseN <= 64 (W4 包 UB 单 buffer 16KB: CeilDiv(baseN,16) * 4KB <= 16KB)
 *  - baseK 取值 {128, 256, 512} (单次 MTE2 包内 K 向长度不超过 ubMte2InnerSize=512)
 *  - baseM % 16 == 0; L0A: baseM*baseK*2B <= 64KB; L0B: baseN*baseK*2B <= 64KB; L0C: baseM*baseN*4B <= 256KB
 *  - L1 预算: 2 * (Align16(baseN)*baseK + Align16(baseM)*baseK) * 2B + 2 * 4KB(bias) <= 1MB
 *  - stepKa = stepKb = 1 (K 窗大小即 baseK, 由 kernel 内逐窗 Iterate 累加)
 */
#pragma once

#include "../tool_arch35.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

// 1952 硬件常量
constexpr uint32_t MC62_CORE_NUM = 8;          // 8 AIC + 8 AIV, 1:1
constexpr uint64_t MC62_L1_SIZE = 1024;        // 每核 L1 1MB, 单位 KB
constexpr uint64_t MC62_UB_SIZE = 256;         // 每核 UB 256KB, 单位 KB
constexpr uint64_t MC62_UB_AVAILABLE_SIZE = 248 * 1024; // UB 可用 248KB, 单位 B
constexpr uint64_t MC62_L0AB_SIZE = 64;        // L0A/L0B 64KB, 单位 KB
constexpr uint64_t MC62_L0C_SIZE = 256;        // L0C 256KB, 单位 KB
constexpr uint64_t MC62_C0_SIZE = 16;          // FP16/BF16 的 C0

// AIV 侧 UB 布局(byte 偏移, 共 208KB, 上限 248KB):
//   [0, 64KB)       W4 低位输入, vecConfig.ubMte2BufferNum(4) 个 ring buffer, 单 buffer 16KB
//   [64KB, 192KB)   W16 反量化输出, 4 个 buffer 以 256B 粒度交错(跳写避免 bank 冲突)
//   [192KB, 200KB)  pergroup scale fp32 暂存(GM 原值), 4 个 ring buffer, 单 buffer 2KB (4 行 x 128 float)
//   [200KB, 204KB)  pergroup scale fp16, 由 fp32 暂存经 Cast 得到(VF 实际读取), 4 个 ring buffer, 单 buffer 1KB
//   [204KB, 208KB)  pergroup offset fp16, 4 个 ring buffer, 单 buffer 1KB
constexpr uint64_t MC62_UB_W4_OFFSET = 0;
constexpr uint64_t MC62_UB_W4_TOTAL_SIZE = 64 * 1024;
constexpr uint64_t MC62_UB_W16_OFFSET = 64 * 1024;
constexpr uint64_t MC62_UB_W16_TOTAL_SIZE = 128 * 1024;
constexpr uint64_t MC62_UB_SCALE_F32_OFFSET = 192 * 1024;
constexpr uint64_t MC62_UB_SCALE_F32_TOTAL_SIZE = 8 * 1024;
constexpr uint64_t MC62_UB_SCALE_OFFSET = 200 * 1024;
constexpr uint64_t MC62_UB_SCALE_TOTAL_SIZE = 4 * 1024;
constexpr uint64_t MC62_UB_OFFSET_OFFSET = 204 * 1024;
constexpr uint64_t MC62_UB_OFFSET_TOTAL_SIZE = 4 * 1024;

// W16 输出 buffer 个数与交错粒度: 4 buffer, 以 VEC_MAX_ELEM_B16(128 half, 256B) 为单位交错
constexpr uint64_t MC62_W16_UB_BUF_NUM = 4;

// VF 标准计算单元 (vfN=64, vfK=256), 与 n_first NZ 非 MX 场景一致
constexpr uint64_t MC62_VF_N_LEN = 64;
constexpr uint64_t MC62_VF_K_LEN = 256;

// bias 单槽 4KB
constexpr uint64_t MC62_BIAS_L1_HALF_NUM = 4 * 1024 / sizeof(uint16_t);

// scale/offset 单行在 UB 中按 VEC_MAX_ELEM_B16(128) 元素对齐存放
constexpr uint64_t MC62_ANTIQUANT_PARAM_ROW_LEN = 128;

// L1 布局(1952 L1 1MB, byte 偏移):
//   [0,                2*wSlot)  W16 双槽 (slot 大小 baseN(align16) x baseK(align16) x 2B)
//   [2*wSlot,          +2*aSlot) A 双槽   (slot 大小 baseM(align16) x baseK(align16) x 2B)
//   [2*wSlot+2*aSlot,  +8KB)     bias 双槽 (单槽 4KB)
struct Mc62L1Layout {
    uint64_t wSlotSize;     // 单个 W16 槽大小, 单位元素(half/bf16)
    uint64_t aSlotSize;     // 单个 A 槽大小, 单位元素
    uint64_t aByteOffset;   // A 区起始 byte 偏移
    uint64_t biasByteOffset; // bias 区起始 byte 偏移
    uint64_t totalBytes;    // L1 总占用
};

__aicore__ inline Mc62L1Layout GetMc62L1Layout(uint64_t baseM, uint64_t baseN, uint64_t baseK)
{
    Mc62L1Layout layout;
    uint64_t baseMAlign = CeilAlign(baseM, static_cast<uint64_t>(MC62_C0_SIZE));
    uint64_t baseNAlign = CeilAlign(baseN, static_cast<uint64_t>(MC62_C0_SIZE));
    uint64_t baseKAlign = CeilAlign(baseK, static_cast<uint64_t>(MC62_C0_SIZE));
    layout.wSlotSize = baseNAlign * baseKAlign;
    layout.aSlotSize = baseMAlign * baseKAlign;
    layout.aByteOffset = DOUBLE_BUFFER_NUM * layout.wSlotSize * sizeof(uint16_t);
    layout.biasByteOffset = layout.aByteOffset + DOUBLE_BUFFER_NUM * layout.aSlotSize * sizeof(uint16_t);
    layout.totalBytes = layout.biasByteOffset + DOUBLE_BUFFER_NUM * MC62_BIAS_L1_HALF_NUM * sizeof(uint16_t);
    return layout;
}
} // namespace WeightQuantBatchMatmulV2::Arch35
