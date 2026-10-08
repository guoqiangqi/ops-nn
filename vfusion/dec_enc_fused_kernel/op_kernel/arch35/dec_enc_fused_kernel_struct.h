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
 * \file dec_enc_fused_kernel_struct.h
 * \brief device 侧的 tiling data 镜像
 *
 * ---------------------------------------------------------------------------
 * 为什么 device 要自己写一份
 * ---------------------------------------------------------------------------
 * host 那份在 op_host/dec_enc_fused_kernel_tiling.h，是 TILING_DATA_FIELD_DEF 宏生成
 * 的类，带 set_* 和序列化，依赖 register/tilingdata_base.h —— 那是 host 的头，device
 * 编译链（ccec）看不到。device 只需要知道那段字节**怎么解释**，所以这里放一份朴素
 * 聚合体，配 REGISTER_TILING_DEFAULT 使用。
 *
 * 这是 arch35/regbase 通路的既有做法，见 vfusion/modulate/op_kernel/arch35/
 * modulate_struct.h。
 *
 * **不要试图改成依赖构建期生成的那份。** 试过：去掉这个头之后真实 device 构建报
 * "use of undeclared identifier 'DecEncFusedKernelTilingData'" —— 生成的声明不会注入
 * 到这个算子的 device 编译里。而 UT 构建那边反而是好的（它靠 tests/ut/op_kernel/
 * dec_enc_fused_kernel_tiling_def.h 被强制包含），所以**只验 UT 会以为没问题**。
 *
 * ---------------------------------------------------------------------------
 * **字段顺序和类型必须和 host 那份逐项一致**
 * ---------------------------------------------------------------------------
 * 对不上不会报任何错 —— kernel 只是从相邻字段读到别的值，然后算出一堆错数。改任何
 * 一边都要同时改另一边，还有 UT 那份也引用这个头，所以三处只有一个定义。
 * 下面的 static_assert 能抓到少字段和换宽度，**抓不到顺序**。
 */

#ifndef DEC_ENC_FUSED_KERNEL_STRUCT_H
#define DEC_ENC_FUSED_KERNEL_STRUCT_H

#include <cstdint>

#pragma pack(push, 1)
struct DecEncFusedKernelTilingData {
    uint32_t rowsPerTile;
    uint32_t colsPerTile;
    uint32_t tilesPerBlock;
    uint32_t tileTotal;
    uint32_t chTileElems;
    uint32_t tilesPerCore;
    uint32_t blockDim;
};
#pragma pack(pop)

static_assert(sizeof(DecEncFusedKernelTilingData) == 7 * sizeof(uint32_t),
              "device 侧 tiling 镜像的大小和 host 那份对不上 —— 两边字段必须逐项一致");

#endif // DEC_ENC_FUSED_KERNEL_STRUCT_H
