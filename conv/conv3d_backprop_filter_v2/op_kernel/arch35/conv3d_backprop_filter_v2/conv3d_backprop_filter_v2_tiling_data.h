/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_filter_v2_tiling_data.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_FILTER_V2_TILING_DATA_H
#define CONV3D_BACKPROP_FILTER_V2_TILING_DATA_H

namespace AscendC {
namespace conv_bp_v2_kernel {
// 字段类型按可证上界收窄，并按 uint32 -> uint16 -> uint8 分组声明以消除对齐洞（sizeof 160，8 字节倍数）。
// 已删除 arch35 无消费者的字段：padBack/padDown（下/后侧 padding 由输入长度 di/hi 作边界，输出尺寸已含其贡献）、
// singleCoreDk/singleCoreGroup/singleCoreBatch（arch22 占位，arch35 恒 1 且 kernel 不读）。
// host/kernel 共用本头，布局须两侧一致：禁用 #pragma pack，新增字段须放入对应类型组并同步调整 rsv。
//   uint32_t : 用户 shape/stride/pad/dilation（host 上界 INT32_MAX-1）、L1 元素数（<= L1 size）、
//              singleCoreN（splitKernelHW 路径 = hk*wk*16 无窄上界）、singleCoreK/Ho 的 ho*wo、splitWo（可等于 wo）
//   uint16_t : group/realGroup（host 校验 <= UINT16_MAX）、baseM/N/K 与 singleCoreM/Cout/Cin（L0/L0C 预算 <= 4096）
//   uint8_t  : C0/分形常量、乒乓数 {1,2}、stepK（<= L1_DEPTH_16=16）、枚举/计数 <= 255（coreNum <= 36）
//   两值标志（hf32Flag/needWWindow）同样用 uint8_t 而非 bool：本结构体跨 host/kernel 序列化边界，
//             uint8_t 对任意字节值读取都有定义（bool 读到非 0/1 字节为 UB），且与同族 conv 算子一致；
//             打印时需转 uint32_t（operator<< 会把 uint8_t 当字符输出）
struct TConv3DDwTiling {
    uint32_t batch = 1;
    uint32_t cin = 1;
    uint32_t cout = 1;
    uint32_t cin1G = 1;
    uint32_t cout1G = 1;
    uint32_t dout = 1;
    uint32_t ho = 1;
    uint32_t wo = 1;
    uint32_t di = 1;
    uint32_t hi = 1;
    uint32_t wi = 1;
    uint32_t dk = 1;
    uint32_t hk = 1;
    uint32_t wk = 1;
    uint32_t strideD = 1;
    uint32_t strideH = 1;
    uint32_t strideW = 1;
    uint32_t padFront = 1;
    uint32_t padUp = 1;
    uint32_t padLeft = 1;
    uint32_t padRight = 1;
    uint32_t dilationD = 1;
    uint32_t dilationH = 1;
    uint32_t dilationW = 1;
    uint32_t bl1Bound = 1;
    uint32_t al1Bound = 1;
    uint32_t singleCoreHo = 1;
    uint32_t splitWo = 128;
    uint32_t singleCoreN = 1;
    uint32_t singleCoreK = 1;
    uint32_t singleCoreBatchDout = 1;
    uint16_t group = 1;
    uint16_t realGroup = 1;
    uint16_t baseM = 1;
    uint16_t baseK = 1;
    uint16_t baseN = 1;
    uint16_t singleCoreCout = 1;
    uint16_t singleCoreM = 1;
    uint16_t singleCoreCin = 1;
    uint8_t channelSize = 1;
    uint8_t al0Pbuffer = 1;
    uint8_t bl0Pbuffer = 1;
    uint8_t cl0Pbuffer = 1;
    uint8_t al1Pbuffer = 1;
    uint8_t bl1Pbuffer = 1;
    uint8_t m0 = 1;
    uint8_t k0 = 1;
    uint8_t n0 = 1;
    uint8_t stepKa = 1;
    uint8_t stepKb = 1;
    uint8_t iterateOrder = 1;
    uint8_t hf32Flag = 0; // 0/1
    uint8_t streamkType = 1;
    uint8_t coreNum = 1;
    uint8_t needWWindow = 0; // 0/1
    uint8_t rsv[4] = {0};    // 补齐到 8 字节倍数（PostTiling 断言 size % 8 == 0）
};

struct Conv3DBackpropFilterV2TilingData {
    TConv3DDwTiling dwTiling;
};
} // namespace conv_bp_v2_kernel
} // namespace AscendC
#endif // CONV3D_BACKPROP_FILTER_V2_TILING_DATA_H
