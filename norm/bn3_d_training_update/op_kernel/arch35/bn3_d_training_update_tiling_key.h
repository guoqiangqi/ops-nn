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
 * \file bn3_d_training_update_tiling_key.h
 * \brief BN3DTrainingUpdate arch35 TilingKey。
 *
 * 路由判据**只有** x 的 format(与 C / dtype / attr 的数值无关):
 *   format ∈ {NCHW, NCDHW}  → 通道轴 = 1     → channel-first
 *   format ∈ {NHWC, NDHWC}  → 通道轴 = 末轴  → channel-last
 * 两条路径共用同一套单元网格语义(见 02 设计 §2.2),故 key 只需两个。
 *
 * ★必须是宏,不能是命名空间内的 constexpr 变量★
 * `TILING_KEY_IS(...)` 的实参在 AscendC **预编译期**被解析,只认数字字面量与宏;传
 * `Namespace::constexpr` 时预编译期解析不了,只报一行 per-binary 的 [ERROR] 而**总构建仍返回
 * SUCCESS**,最终产出**空壳 .o**(`.text` 近乎 0、符号不存在 → 运行期 `Kernel register failed`)。
 * 本文件同时被 host tiling 与 kernel 入口 include,故用宏只为两侧共用**同一份**取值
 * (同族 `bn_inference` 的 `BN_INFERENCE_KEY_*` 亦为宏,同一理由)。
 */

#ifndef BN3_D_TRAINING_UPDATE_TILING_KEY_H
#define BN3_D_TRAINING_UPDATE_TILING_KEY_H

// x 的 format 为 NCHW / NCDHW(通道轴 = 1)。
#define BN3D_TRAINING_UPDATE_KEY_CHANNEL_FIRST 2000
// x 的 format 为 NHWC / NDHWC(通道轴 = 末轴)。
#define BN3D_TRAINING_UPDATE_KEY_CHANNEL_LAST 3000

#endif // BN3_D_TRAINING_UPDATE_TILING_KEY_H
