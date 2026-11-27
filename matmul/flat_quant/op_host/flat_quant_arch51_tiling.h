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
 * \file flat_quant_arch51_tiling.h
 * \brief FlatQuant arch51 (DAV_5162) tiling entry, dispatched from flat_quant_tiling.cpp.
 */
#ifndef FLAT_QUANT_ARCH51_TILING_H
#define FLAT_QUANT_ARCH51_TILING_H

#include "flat_quant_tiling.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
// arch51 通用路径 tiling key 7、decode 极简路径 key 8（与 arch35/910B 的 1~5 区分）。
// kernel 入口以 TILING_KEY_IS(7)/(8) 裸数字包裹分支（arch35 同风格）；op 编译器用数值
// 正则扫预处理产物枚举 key，kernel 侧不可用符号常量（扫不到 ⇒ fat bin 缺对应变体）。
constexpr uint32_t FLATQUANT_ARCH51_TILING_KEY = 7;
// decode 极简路径（totalTokens==1 且 n1/n2 ≤ K_CHUNK_BIG，见 flat_quant_decode.h）：
// 同一 tiling 布局，仅 kernel 实现不同；注册 FlatQuant_8 供静态编译按 key 生成 constexpr 实例。
constexpr uint32_t FLATQUANT_ARCH51_DECODE_KEY = 8;

// arch51 的 tiling 布局与 FlatQuantTilingData（arch35/910B，含 TCubeTiling）完全不同，
// 故按 tiling key 单独注册（key 后缀 <OpType>_<key>，先例：quantized_batch_norm 的
// QuantizedBatchNorm_1000）。静态 shape 编译时编译器按 key 查 FlatQuant_7，生成绑定
// arch51 布局的 constexpr 实例（-DFORCE_TILING_CONST_PROPAGATION 折叠由此生效）；
// 动态编译的生成头里裸 GET_TILING_DATA 固定绑定默认类、不按 key 查，kernel 侧必须
// 显式 GET_TILING_DATA_WITH_STRUCT(FlatQuantArch51TilingData, ...)，见 flat_quant.cpp。
BEGIN_TILING_DATA_DEF(FlatQuantArch51TilingData)
// x shape: [totalTokens, n1, n2] (repo convention K/M/N: K=token count, M=n1, N=n2)
TILING_DATA_FIELD_DEF(uint64_t, totalTokens);
TILING_DATA_FIELD_DEF(uint64_t, n1);
TILING_DATA_FIELD_DEF(uint64_t, n2);
TILING_DATA_FIELD_DEF(uint64_t, tokensPerCore);
TILING_DATA_FIELD_DEF(uint64_t, kChunk1);      // round1 (x @ P2) K-chunk, divides n2
TILING_DATA_FIELD_DEF(uint64_t, kChunk2);      // round2 (P1 @ tmp) K-chunk, divides n1
TILING_DATA_FIELD_DEF(float, clipRatio);       // (0, 1]
TILING_DATA_FIELD_DEF(float, dstTypeMax);      // 127.0f (int8)
TILING_DATA_FIELD_DEF(float, typeMaxOverClip); // dstTypeMax / clipRatio, host-precomputed
TILING_DATA_FIELD_DEF(float, clipOverTypeMax); // clipRatio / dstTypeMax, host-precomputed
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FlatQuant_7, FlatQuantArch51TilingData)
REGISTER_TILING_DATA_CLASS(FlatQuant_8, FlatQuantArch51TilingData)

ge::graphStatus RunFlatQuantArch51Tiling(gert::TilingContext* context);
} // namespace optiling

#endif // FLAT_QUANT_ARCH51_TILING_H
