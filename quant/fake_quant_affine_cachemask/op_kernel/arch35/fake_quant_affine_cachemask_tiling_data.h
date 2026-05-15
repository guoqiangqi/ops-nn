/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_tiling_data.h
 * \brief TilingData 结构体定义（标准 C++ struct，禁止使用 BEGIN_TILING_DATA_DEF 宏）
 *
 * 字段含义：
 *   totalNum        : 拉平后元素总数 (numel)
 *   blockFactor     : per-tensor: 每核处理的元素数；
 *                     transpose-per-channel: 每核处理的「axis 行数」(沿 axisDim)；
 *                     per-channel: 每核处理的「head 行数」(沿 headNum)
 *   blockTailFactor : 最后一个核处理的元素数 / 行数
 *   tileLength      : 单次 UB 处理的元素数（per-tensor: numel 维；
 *                     transpose-per-channel: tail 维；per-channel: tailDim 内层 tile）
 *   quantMin/Max    : 整数下/上界 (来自 attr)
 *   axis            : 量化轴 (per-tensor 路径无意义，固定 -1；transpose-per-channel
 *                     在 host 已 transpose 到 0，kernel 不直接用；per-channel 在
 *                     Tiling 内用于决策路由，kernel 不直接读)
 *
 *   ---- transpose-per-channel 专用（PER_MODE=1） ----
 *   axisDim         : = scale.numel；其他 perMode 置 0 占位
 *   tailNum         : = totalNum / axisDim；其他 perMode 置 0 占位
 *
 *   ---- per-channel 专用（PER_MODE=2） ----
 *   headNum         : = totalNum / tailDim；其他 perMode 置 0 占位
 *   tailDim         : = x.shape[rank-1] (= scale.numel)；其他 perMode 置 0 占位
 *   baseN           : 一次搬运的 head 行数（PER_MODE=2 二维 UB tile 的 N 方向）；
 *                     其他 perMode 置 1 占位
 *   baseLen         : 一次搬运的 tailDim 段长度（PER_MODE=2 二维 UB tile 的 L 方向，
 *                     按 VL_FP32/cacheLine 对齐）；其他 perMode 置 0 占位
 *                     —— 取代旧"完整 tailDim 常驻 UB"假设，scale/zp 按段加载
 *
 *   备注：scale/zp 仍由 GM 搬入；per-tensor 在 kernel 内 Cast 为 fp32 标量；
 *   transpose-per-channel 是 axisDim 长 1-D 向量，外层换标量；
 *   per-channel 走 baseN × baseLen 二维 UB tile（对齐 quantize per-channel），
 *   scale/zp 仅按 baseLen 段加载，跨 baseN 行复用。
 */

#ifndef OPS_FAKE_QUANT_AFFINE_CACHEMASK_OP_KERNEL_ARCH35_TILING_DATA_H_
#define OPS_FAKE_QUANT_AFFINE_CACHEMASK_OP_KERNEL_ARCH35_TILING_DATA_H_

#include <cstdint>

struct FakeQuantAffineCachemaskRegbaseTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t blockTailFactor = 0;
    int64_t tileLength = 0;
    int64_t quantMin = 0;
    int64_t quantMax = 0;
    int64_t axis = -1;
    // ---- transpose-per-channel 专用字段（PER_MODE=1）；PER_MODE=3 复用说明 ----
    // PER_MODE=1: axisDim = scale.numel
    // PER_MODE=3 (PerHead): axisDim = scaleLen = scale.numel（cycling stride，用于 head_idx % axisDim）
    // 其他 perMode 置 0 占位
    int64_t axisDim = 0;
    // PER_MODE=1: tailNum = totalNum / axisDim
    // 其他 perMode 置 0 占位
    int64_t tailNum = 0;
    // ---- per-channel 专用字段（PER_MODE=2）；PER_MODE=3 复用说明 ----
    // PER_MODE=2: headNum = totalNum / tailDim
    // PER_MODE=3 (PerHead): headNum = product(x.shape[0..axis+1])，外部维乘积（含 axis 维）
    // 其他 perMode 置 0 占位
    int64_t headNum = 0;
    // PER_MODE=2: tailDim = x.shape[rank-1] = scale.numel（尾轴长度）
    // PER_MODE=3 (PerHead): tailDim = totalNum / headNum = headDim（每 head 内元素数；语义重定义）
    // 其他 perMode 置 0 占位
    int64_t tailDim = 0;
    // ---- per-channel baseN × baseLen 二维 UB tile（PER_MODE=2 专用） ----
    // baseN：一次搬运的 head 行数；baseLen：tailDim 方向段长度（VL 对齐）。
    // 选择新增字段而非复用 tileLength，避免与 PT/TPC 路径下"单维 tile 元素数"语义冲突。
    int64_t baseN = 1;
    int64_t baseLen = 0;
    // --- 新增字段（对齐 QuantizeTilingData）---
    // dim0/dim1/dim2: MergeInputShape 规约后的三维形状
    //   PT: dim0=1, dim1=totalNum, dim2=0
    //   PC: dim0=product(shape[0..rank-2]), dim1=shape[rank-1](=tailDim), dim2=0
    //   PH: dim0=product(shape[0..axisNorm-1]), dim1=shape[axisNorm](=scaleLen), dim2=product(shape[axisNorm+1..rank-1])
    int64_t dim0 = 1;
    int64_t dim1 = 0;
    int64_t dim2 = 0;
    // blockAxis: 切核维度（0/1/2）
    // ubAxis:    UB tile 切分维度（0/1/2）
    // numCore:   实际使用核数
    // blockUnion:PH 双重切核时每批次并发核数；PT/PC=1
    // scaleLen:  PH 专用：scale cycling stride = scale.numel；PT/PC=0
    int64_t blockAxis = 0;
    int64_t ubAxis = 0;
    int64_t numCore = 0;
    int64_t blockUnion = 1;
    int64_t scaleLen = 0;
};

#endif // OPS_FAKE_QUANT_AFFINE_CACHEMASK_OP_KERNEL_ARCH35_TILING_DATA_H_
