/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_grad.h
 * \brief SwigluGroupGrad kernel — arch35 Ascend950 (RegBase MicroAPI + __simd_vf__, non-scalar DataCopyExt pad32elem)
 *
 * SwiGLU Group Grad 算子 kernel 实现。
 * 前向公式: SwiGLU(x) = (x_gate * sigmoid(x_gate)) * x_up   [其中 x = [x_gate, x_up]]
 * 反向要计算 grad_x_gate 和 grad_x_up，以及可选的 grad_weight。
 * 支持 clamp 裁剪、group_index 分组、weight 加权等可选功能。
 */

#ifndef OPP_SWIGLU_GROUP_GRAD_H
#define OPP_SWIGLU_GROUP_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "../swiglu_group_grad_tiling_key.h"

namespace SwigluGroupGradOps {
using namespace AscendC;
using namespace AscendC::MicroAPI;

// fp32 类型对齐粒度（8 字节）
constexpr int64_t FP32_ALIGN = 8;
// fp32 字节数
constexpr int64_t FP32_BYTES = sizeof(float);
// 一个向量寄存器能放的 fp32 个数
constexpr uint32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float);
// 向量化对齐粒度（= VL_FP32）
constexpr int64_t VEC_ALIGN = static_cast<int64_t>(VL_FP32);
// Guard constants for matching numpy golden on Ascend vector Exp flush-to-zero corner cases.
// When g is a large negative finite value, numpy fp32 exp(g) may still be a tiny non-zero,
// while device Exp may flush it to 0. Keeping a tiny non-zero sigmoid preserves inf*tiny => inf.
// 用于对齐 numpy golden 的极小值，防止 device Exp 下刷为 0 导致 NaN
constexpr float SIGMOID_TINY = 1.0e-30F;
// 绝对值 >= 104 时 device Exp 可能下刷为 0，需要保护
constexpr float SIGMOID_UNDERFLOW_GUARD_ABS = 104.0F;

// BF16/FP16 -> FP32 的 Cast 配置：zero pad、不饱和、zeroing mask
constexpr CastTrait castTraitB162B32 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

// FP32 -> BF16/FP16 的 Cast 配置：不饱和、四舍五入
constexpr CastTrait castTraitB322B16 = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// 模板参数说明：
//   inType - 输入输出数据类型 (float/float16/bfloat16)
//   HC     - 是否启用 clamp 裁剪 (1/0)
//   HTK    - 是否启用 weight 加权 (1/0)
//   HYO    - 是否启用 y_origin (1/0)
//   HAT    - 是否启用 group_index 分组 (1/0)
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
class SwigluGroupGradBase {
public:
    __aicore__ inline SwigluGroupGradBase() {}
    // 初始化：设置 Global Buffer 指针、分配 Local Tensor、配置 Pipe
    __aicore__ inline void Init(
        GM_ADDR grad_y, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
        GM_ADDR grad_weight, GM_ADDR workspace, const SwigluGroupGradTilingData* td);
    // 主入口：按 block 循环处理数据
    __aicore__ inline void Process();

private:
    // 向上对齐到 a 的倍数
    static __aicore__ inline int64_t AlignUp(int64_t n, int64_t a) { return ((n + a - 1) / a) * a; }

    // Block 0 计算真正的有效行数 realBs（考虑 group_index 分组）
    __aicore__ inline int64_t B0_ComputeRealBs();

    // 获取当前行的 mrVal（group_index 范围内的行 mrVal=1，范围外为 0）
    __aicore__ inline float GetMrVal(int64_t rowIdx, int64_t realBs);
    // 不 splitHidden 时的处理流程（一次处理多行）
    __aicore__ inline void ProcessNormal(int64_t effLen, int64_t realBs);
    // splitHidden=1 时的处理流程（一行中按 chunk 切分 H 维）
    __aicore__ inline void ProcessChunk(int64_t effLen, int64_t realBs);

    // 从 GM 拷贝多行数据到 Local Tensor（带 32 字节对齐 pad）
    __aicore__ inline void CopyIn(int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H, int64_t gmOff);
    // 将计算结果的 Local Tensor 写回 GM
    __aicore__ inline void CopyOut(LocalTensor<inType>& dxOutLocal, int64_t rows, int64_t gmOff);
    // splitHidden 路径：从 GM 拷贝一行中的一个 chunk
    __aicore__ inline void CopyInChunk(int64_t r, int64_t chunkOffset, int64_t chunkCount);
    // splitHidden 路径：将一个 chunk 的计算结果写回 GM
    __aicore__ inline void CopyOutChunk(int64_t r, int64_t chunkOffset, int64_t chunkCount);

    // clamp 比较：vG < clampLimit 时 mask 位置 1
    static __simd_callee__ inline void ClampMask(
        MaskReg& cmpMaskOut, RegTensor<float>& vG, float clampLimit, MaskReg& pregMask);

    // 根据 cmpMask 从 vOnes/vZeros 中选择值到 vMaskOut
    static __simd_callee__ inline void SelectMask(
        RegTensor<float>& vMaskOut, MaskReg& cmpMask, RegTensor<float>& vOnes, RegTensor<float>& vZeros,
        MaskReg& pregMask);

    // 生成 vU 的双边裁剪 mask：|vU| < clampLimit => mask 为 1
    static __simd_callee__ inline void ClipMask(
        MaskReg& cmpUleOut, MaskReg& cmpNegUleOut, RegTensor<float>& vNegU, RegTensor<float>& vU, float clampLimit,
        MaskReg& pregMask);

    // 实际执行 clamp 裁剪：vG 上限、vU 上下限
    static __simd_callee__ inline void ClampClip(
        RegTensor<float>& vG, RegTensor<float>& vU, float clampLimit, MaskReg& pregMask);

    // 稳定 Sigmoid 计算，处理 Exp 下刷为 0 的边界情况
    static __simd_callee__ inline void Sigmoid(
        RegTensor<float>& vS, RegTensor<float>& vG, RegTensor<float>& vOnes, MaskReg& pregMask);

    // SiLU 激活: vG = vG * Sigmoid(vG)
    static __simd_callee__ inline void Silu(RegTensor<float>& vG, RegTensor<float>& vS, MaskReg& pregMask);

    // SiLU 导数: vSP = vS + vF - vF*vS
    //   其中 vF = SiLU(vG), vS = Sigmoid(vG)
    static __simd_callee__ inline void SiluPrime(
        RegTensor<float>& vSP, RegTensor<float>& vFS, RegTensor<float>& vS, RegTensor<float>& vF, MaskReg& pregMask);

    // grad_gate 计算: vDg = vDy * vSP * vU * vWt * vMg * mrVal
    static __simd_callee__ inline void Dg(
        RegTensor<float>& vDg, RegTensor<float>& vDy, RegTensor<float>& vSP, RegTensor<float>& vU,
        RegTensor<float>& vWt, RegTensor<float>& vMg, float mrVal, MaskReg& pregMask);

    // grad_up 计算: vDu = vDy * vF * vWt * vMu * mrVal
    static __simd_callee__ inline void Du(
        RegTensor<float>& vDu, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vWt,
        RegTensor<float>& vMu, float mrVal, MaskReg& pregMask);

    // grad_weight 累加（无 y_origin 版本）: vDwAccum += vDy * vF * vU
    static __simd_callee__ inline void DwAccum(
        RegTensor<float>& vDwAccum, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vU,
        MaskReg& pregMask);

    // grad_weight 累加（有 y_origin 版本）: vDwAccum += vDy * vYO
    static __simd_callee__ inline void DwAccumYOrigin(
        RegTensor<float>& vDwAccum, RegTensor<float>& vDy, RegTensor<float>& vYO, MaskReg& pregMask);

    // 核心 SIMD 向量化计算函数：处理一行中 H 维的向量计算
    //   ACCUM_DW = 1 表示需要累积之前 chunk 的 dw 结果
    template <uint64_t ACCUM_DW = 0>
    static __simd_vf__ inline void ProcessRowVf(
        __ubuf__ float* dyRowAddr, // [in]  dy 行地址（fp32）
        __ubuf__ float* gRowAddr,  // [in]  gate 行地址（fp32）
        __ubuf__ float* uRowAddr,  // [in]  up 行地址（fp32）
        __ubuf__ float* tkRowAddr, // [in]  weight 行地址（fp32，可选）
        __ubuf__ float* dgRowAddr, // [out] grad_gate 输出地址
        __ubuf__ float* duRowAddr, // [out] grad_up 输出地址
        __ubuf__ float* dwOutAddr, // [out] grad_weight 输出地址（可选）
        __ubuf__ float* yoRowAddr, // [in]  y_origin 行地址（可选）
        float clampLimit,          // [in]  clamp 裁剪阈值
        float mrVal,               // [in]  当前行的 group mask 值 (0 或 1)
        uint32_t calCount);        // [in]  有效元素个数

    // 将 fp32 的计算结果转回 inType 并写回 grad_x（gate 和 up）
    static __simd_vf__ inline void CastOutRowVf(
        __ubuf__ float* dgRowPtr, __ubuf__ float* duRowPtr, __ubuf__ inType* dxOutGatePtr, __ubuf__ inType* dxOutUpPtr,
        uint32_t rowLen);

    // 将累加好的 dw 结果从 VECCALC 拷贝到 dwOut Local Tensor
    static __aicore__ inline void CopyDwAccumToOutVec(__ubuf__ float* reduceDwAccumAddr, __ubuf__ float* dwOutAddr);

    // === Global Buffer（GM 地址） ===
    GlobalTensor<inType> gradYGm_;        // grad_y [T, H]
    GlobalTensor<inType> xGm_;            // x [T, 2H] = [gate, up]
    GlobalTensor<inType> dxOutGm_;        // grad_x [T, 2H] = [grad_gate, grad_up]
    GlobalTensor<inType> yOriginGm_;      // y_origin [T, H]（可选）
    GlobalTensor<float> weightGm_;        // weight [G]（可选）
    GlobalTensor<float> gradWeightOutGm_; // grad_weight [G]（可选）
    GlobalTensor<int64_t> groupIndexGm_;  // group_index [G]（可选）

    // === Pipe 和 Queue 分配 Local Memory ===
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> dyQ_, xQ_;           // dy 和 x 的输入队列（双 buffer，直接预留 fp32 空间做原地 Cast）
    TQue<QuePosition::VECIN, 1> weightQ_, yOriginQ_; // weight 和 y_origin 输入队列
    TQue<QuePosition::VECOUT, 1> dxOutQ_, dwOutQ_;   // grad_x 和 grad_weight 输出队列
    TBuf<TPosition::VECCALC> dwAccumBuf_;            // splitHidden 路径的 dw 累加用临时 buffer

    // === Tiling 参数 ===
    const SwigluGroupGradTilingData* td_ = nullptr; // tiling 配置
    int64_t H_ = 0;                                 // H（每行有效元素数）
    int64_t dim2H_ = 0;                             // 2*H（x 的列数 = gate + up）
    int64_t HA_ = 0;                                // H 对齐到 VEC_ALIGN
    int64_t dim2HA_ = 0;                            // 2*HA
    int64_t blkHA_ = 0;                             // blkH * HA
    int64_t splitHidden_ = 0;                       // 是否对 H 维做 chunk 拆分（UB 不够时）
    int64_t ubChunkH_ = 0;                          // chunk 大小
    int64_t numChunksPerRow_ = 0;                   // 每行拆成几个 chunk
    float c_ = 0.0f;                                // clamp 阈值
    int64_t bOff_ = 0;                              // 当前 block 的行偏移
    int64_t bLen_ = 0;                              // 当前 block 的有效行数
    int64_t ubF_ = 0;                               // blkH（tiling 算出的每批处理行数）
};

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Init(
    GM_ADDR grad_y, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
    GM_ADDR grad_weight, GM_ADDR workspace, const SwigluGroupGradTilingData* td)
{
    td_ = td;
    // grad_y的H
    H_ = td->H;
    dim2H_ = H_ * 2;              // x 的第二维是 2*H（gate + up）
    c_ = td->clampLimit;          // clamp 裁剪阈值
    HA_ = AlignUp(H_, VEC_ALIGN); // H 对齐到向量长度
    dim2HA_ = HA_ * 2;
    splitHidden_ = td->splitHidden;         // 是否需要对 H 维分 chunk
    ubChunkH_ = td->ubChunkH;               // chunk 大小
    numChunksPerRow_ = td->numChunksPerRow; // 每行 chunk 数

    if (td->totalRows == 0 || td->blkH == 0) {
        bOff_ = 0;
        bLen_ = 0;
        return;
    }

    // 当前 block 在 T 维上的起始行和行数
    int64_t blockFactor = td->blockFactor;
    if (blockFactor <= 0) {
        blockFactor = td->blkH;
    }
    bOff_ = GetBlockIdx() * blockFactor; // 当前 block 起始行
    int64_t rem = td->totalRows - bOff_;
    if (rem <= 0) {
        bLen_ = 0;
        return;
    }
    bLen_ = (rem > blockFactor) ? blockFactor : rem; // 当前 block 实际行数
    ubF_ = td->blkH;                                 // 每批处理行数
    blkHA_ = ubF_;

    // 设置 Global Memory 指针
    gradYGm_.SetGlobalBuffer((__gm__ inType*)grad_y);
    xGm_.SetGlobalBuffer((__gm__ inType*)x);
    dxOutGm_.SetGlobalBuffer((__gm__ inType*)grad_x);
    if constexpr (HTK && HYO) {
        yOriginGm_.SetGlobalBuffer((__gm__ inType*)y_origin);
    }
    if constexpr (HTK) {
        weightGm_.SetGlobalBuffer((__gm__ float*)weight);
        gradWeightOutGm_.SetGlobalBuffer((__gm__ float*)grad_weight);
    }
    if constexpr (HAT) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t*)group_index);
    }

    int64_t dt = sizeof(inType);

    // 根据 splitHidden 分配不同大小的 Local Buffer
    if (splitHidden_ == 0) {
        // 不拆分：一次加载 blkHA_ 行
        int64_t cH = blkHA_ * HA_; // UB内总元素数
        int64_t c2H = blkHA_ * dim2HA_;
        int64_t dyBytes = cH * FP32_BYTES;                  // dy 输入队列（预留 fp32 空间做原地 Cast）
        int64_t xBytes = c2H * FP32_BYTES;                  // x 输入队列（预留 fp32 空间做原地 Cast，存 gate+up）
        int64_t dxBytes = c2H * dt;                         // dx 输出大小
        int64_t wtBytes = AlignUp(blkHA_ * FP32_BYTES, 32); // weight 对齐到 32 字节
        int64_t dwBytes = AlignUp(blkHA_ * FP32_BYTES, 32);

        pipe_.InitBuffer(dyQ_, 2, dyBytes);
        pipe_.InitBuffer(xQ_, 2, xBytes);
        pipe_.InitBuffer(dxOutQ_, 1, dxBytes);
        if constexpr (HTK && HYO) {
            pipe_.InitBuffer(yOriginQ_, 1, cH * FP32_BYTES);
        }
        if constexpr (HTK) {
            pipe_.InitBuffer(weightQ_, 1, wtBytes);
            pipe_.InitBuffer(dwOutQ_, 1, dwBytes);
        }
    } else {
        // 拆分 H 维：每次只处理一个 chunk
        int64_t chunkH = ubChunkH_;
        int64_t chunk2H = 2 * ubChunkH_;
        int64_t dyBytes = chunkH * FP32_BYTES; // 预留 fp32 空间做原地 Cast
        int64_t xBytes = chunk2H * FP32_BYTES; // 预留 fp32 空间做原地 Cast
        int64_t dxBytes = chunk2H * dt;
        // splitHidden 路径：grad_weight 每行只需要累加一个 fp32 标量
        int64_t dwAccumBytes = AlignUp(1, FP32_ALIGN) * FP32_BYTES;
        int64_t wtBytes = AlignUp(1, FP32_ALIGN) * FP32_BYTES;
        int64_t dwBytes = AlignUp(1, FP32_ALIGN) * FP32_BYTES;

        pipe_.InitBuffer(dyQ_, 1, dyBytes);
        pipe_.InitBuffer(xQ_, 1, xBytes);
        pipe_.InitBuffer(dxOutQ_, 1, dxBytes);
        if constexpr (HTK && HYO) {
            pipe_.InitBuffer(yOriginQ_, 1, chunkH * FP32_BYTES);
        }
        pipe_.InitBuffer(dwAccumBuf_, dwAccumBytes); // dw 累加 buffer
        if constexpr (HTK) {
            pipe_.InitBuffer(weightQ_, 1, wtBytes);
            pipe_.InitBuffer(dwOutQ_, 1, dwBytes);
        }
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline int64_t SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::B0_ComputeRealBs()
{
    // 默认 realBs 等于总行数
    int64_t realBs = td_->totalRows;
    if constexpr (HAT) {
        // 启用 group_index 时：遍历每个 group，将各组行数累加得到 realBs
        // 用于支持部分行的掩码计算（范围外的行 grad 置 0）
        realBs = 0;
        for (int64_t g = 0; g < td_->groupIndexG; g++) {
            int64_t cur = groupIndexGm_.GetValue(g);
            realBs += cur;
        }
        if (realBs > td_->totalRows)
            realBs = td_->totalRows;
        if (realBs < 0)
            realBs = 0;
    }
    return realBs;
}

// 获取当前行的 mrVal：group_index 范围内的行返回 1.0，范围外返回 0.0
// 用于屏蔽 group_index 范围外的行的梯度
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline float SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::GetMrVal(int64_t rowIdx, int64_t realBs)
{
    return HAT ? (rowIdx < realBs ? 1.0f : 0.0f) : 1.0f;
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyIn(
    int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H, int64_t gmOff)
{
    // 每行 H_ 个元素，对齐到 32 字节后计算 pad 量
    uint32_t rowBytes = static_cast<uint32_t>(H_ * sizeof(inType));
    uint32_t rowPadBytes = AlignUp(rowBytes, 32) - rowBytes;
    uint8_t rightPad = static_cast<uint8_t>(rowPadBytes / sizeof(inType));
    DataCopyExtParams oneP = {1, rowBytes, 0, 0, 0};
    DataCopyPadExtParams<inType> padP = {true, 0, rightPad, static_cast<inType>(0)};

    LocalTensor<inType> dyD = dyQ_.AllocTensor<inType>();
    LocalTensor<inType> xD = xQ_.AllocTensor<inType>();

    // 逐行从 GM 拷贝到 Local，gate 和 up 分开拷贝，带 32 字节对齐 pad
    for (int64_t r = 0; r < rows; r++) {
        DataCopyPad(dyD[r * HA_], gradYGm_[(gmOff + r) * H_], oneP, padP);
        DataCopyPad(xD[r * dim2HA_], xGm_[(gmOff + r) * dim2H_], oneP, padP);            // gate
        DataCopyPad(xD[r * dim2HA_ + HA_], xGm_[(gmOff + r) * dim2H_ + H_], oneP, padP); // up
    }
    dyQ_.EnQue(dyD);
    xQ_.EnQue(xD);

    if constexpr (HTK && HYO) {
        LocalTensor<inType> yoD = yOriginQ_.AllocTensor<inType>();
        for (int64_t r = 0; r < rows; r++) {
            DataCopyPad(yoD[r * HA_], yOriginGm_[(gmOff + r) * H_], oneP, padP);
        }
        yOriginQ_.EnQue(yoD);
    }

    if constexpr (HTK) {
        // weight 也是逐行拷贝，每行一个 fp32 值
        uint32_t weightBytes = static_cast<uint32_t>(rows * FP32_BYTES);
        uint32_t weightPadBytes = AlignUp(weightBytes, 32) - weightBytes;
        uint8_t weightRightPad = static_cast<uint8_t>(weightPadBytes / FP32_BYTES);
        DataCopyExtParams tkP = {1, weightBytes, 0, 0, 0};
        DataCopyPadExtParams<float> tkPadP = {true, 0, weightRightPad, 0.0f};
        LocalTensor<float> tkD = weightQ_.AllocTensor<float>();
        DataCopyPad(tkD, weightGm_[gmOff], tkP, tkPadP);
        weightQ_.EnQue(tkD);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyOut(
    LocalTensor<inType>& dxOutLocal, int64_t rows, int64_t gmOff)
{
    dxOutLocal = dxOutQ_.DeQue<inType>();
    DataCopyExtParams dxP = {1, static_cast<uint32_t>(H_ * sizeof(inType)), 0, 0, 0};
    for (int64_t r = 0; r < rows; r++) {
        DataCopyPad(dxOutGm_[(gmOff + r) * dim2H_], dxOutLocal[r * dim2HA_], dxP);
        DataCopyPad(dxOutGm_[(gmOff + r) * dim2H_ + H_], dxOutLocal[r * dim2HA_ + HA_], dxP);
    }
    dxOutQ_.FreeTensor(dxOutLocal);

    if constexpr (HTK) {
        LocalTensor<float> dwOutLocal = dwOutQ_.DeQue<float>();
        DataCopyExtParams dwP = {1, static_cast<uint32_t>(rows * FP32_BYTES), 0, 0, 0};
        DataCopyPad(gradWeightOutGm_[gmOff], dwOutLocal, dwP);
        dwOutQ_.FreeTensor(dwOutLocal);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ProcessNormal(int64_t effLen, int64_t realBs)
{
    // 不拆分 H 维的路径：每次处理 ubF_ 行，逐批循环
    int64_t loops = (effLen + ubF_ - 1) / ubF_;
    uint32_t rowLenU32 = static_cast<uint32_t>(H_);

    for (int64_t li = 0; li < loops; li++) {
        int64_t off = li * ubF_;
        int64_t rows = (li == loops - 1) ? (effLen - off) : ubF_;
        int64_t rowsA = AlignUp(rows, FP32_ALIGN);
        int64_t gmOff = bOff_ + off;

        // step1: 从 GM 拷贝原始数据到 Local
        CopyIn(rows, rowsA, rowsA * HA_, rowsA * dim2HA_, gmOff);

        LocalTensor<float> tkF;
        __ubuf__ float* tkAddr = nullptr;
        if constexpr (HTK) {
            tkF = weightQ_.DeQue<float>();
            tkAddr = (__ubuf__ float*)tkF.GetPhyAddr();
        }

        LocalTensor<float> dwOutLocal;
        __ubuf__ float* dwOutAddr = nullptr;
        if constexpr (HTK) {
            dwOutLocal = dwOutQ_.AllocTensor<float>();
            dwOutAddr = (__ubuf__ float*)dwOutLocal.GetPhyAddr();
        }

        LocalTensor<inType> dxOutLocal = dxOutQ_.AllocTensor<inType>();

        if constexpr (IsSameType<inType, float>::value) {
            // 输入是 fp32：无需类型转换，直接取地址运算
            LocalTensor<float> dyD = dyQ_.DeQue<float>();
            LocalTensor<float> xD = xQ_.DeQue<float>();
            LocalTensor<float> yoD;
            __ubuf__ float* yoAddr = nullptr;
            if constexpr (HTK && HYO) {
                yoD = yOriginQ_.DeQue<float>();
                yoAddr = (__ubuf__ float*)yoD.GetPhyAddr();
            }
            __ubuf__ float* dyAddr = (__ubuf__ float*)dyD.GetPhyAddr();
            __ubuf__ float* xAddr = (__ubuf__ float*)xD.GetPhyAddr();
            __ubuf__ float* dxOutAddr = (__ubuf__ float*)dxOutLocal.GetPhyAddr();

            // step2: 逐行调用 SIMD 向量计算核
            PipeBarrier<PIPE_V>();
            for (int64_t r = 0; r < rows; r++) {
                int64_t globalRow = gmOff + r;
                ProcessRowVf<0>(
                    dyAddr + r * HA_, xAddr + r * dim2HA_, xAddr + r * dim2HA_ + HA_, tkAddr ? tkAddr + r : nullptr,
                    dxOutAddr + r * dim2HA_, dxOutAddr + r * dim2HA_ + HA_, dwOutAddr ? dwOutAddr + r : nullptr,
                    yoAddr ? yoAddr + r * HA_ : nullptr, c_, GetMrVal(globalRow, realBs), rowLenU32);
            }
            PipeBarrier<PIPE_V>();
            dyQ_.FreeTensor(dyD);
            xQ_.FreeTensor(xD);
            if constexpr (HTK && HYO) {
                yOriginQ_.FreeTensor(yoD);
            }
        } else {
            // fp16/bf16 路径：输入队列已预留 fp32 空间，原地 Cast 后直接计算
            LocalTensor<inType> dyD = dyQ_.DeQue<inType>();
            LocalTensor<inType> xD = xQ_.DeQue<inType>();

            // dy 原地 Cast：inType → fp32（从末行、逐元素倒序处理，避免重叠写坏源数据）
            {
                LocalTensor<float> dyF = dyD.template ReinterpretCast<float>();
                uint32_t castVL = static_cast<uint32_t>(VL_FP32);
                uint32_t castLoops = (H_ + castVL - 1) / castVL;
                for (int64_t r = rows - 1; r >= 0; r--) {
                    for (uint32_t l = castLoops; l > 0; --l) {
                        uint32_t off = (l - 1) * castVL;
                        uint32_t cnt =
                            ((static_cast<uint32_t>(H_) - off) > castVL) ? castVL : (static_cast<uint32_t>(H_) - off);
                        Cast(dyF[r * HA_ + off], dyD[r * HA_ + off], RoundMode::CAST_NONE, cnt);
                    }
                }
            }
            PipeBarrier<PIPE_V>();

            // x 原地 Cast（先 up 后 gate，从末行往前，避免重叠）
            {
                LocalTensor<float> xF = xD.template ReinterpretCast<float>();
                uint32_t castVL = static_cast<uint32_t>(VL_FP32);
                uint32_t castLoops = (H_ + castVL - 1) / castVL;
                for (int64_t r = rows - 1; r >= 0; r--) {
                    for (uint32_t l = castLoops; l > 0; --l) {
                        uint32_t off = (l - 1) * castVL;
                        uint32_t cnt =
                            ((static_cast<uint32_t>(H_) - off) > castVL) ? castVL : (static_cast<uint32_t>(H_) - off);
                        Cast(xF[r * dim2HA_ + HA_ + off], xD[r * dim2HA_ + HA_ + off], RoundMode::CAST_NONE, cnt);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t l = castLoops; l > 0; --l) {
                        uint32_t off = (l - 1) * castVL;
                        uint32_t cnt =
                            ((static_cast<uint32_t>(H_) - off) > castVL) ? castVL : (static_cast<uint32_t>(H_) - off);
                        Cast(xF[r * dim2HA_ + off], xD[r * dim2HA_ + off], RoundMode::CAST_NONE, cnt);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            PipeBarrier<PIPE_V>();

            LocalTensor<float> dyF = dyD.template ReinterpretCast<float>();
            LocalTensor<float> xF = xD.template ReinterpretCast<float>();

            LocalTensor<float> yoF;
            __ubuf__ float* yoAddr = nullptr;
            if constexpr (HTK && HYO) {
                LocalTensor<inType> yoD = yOriginQ_.DeQue<inType>();
                {
                    LocalTensor<float> yoTemp = yoD.template ReinterpretCast<float>();
                    uint32_t castVL = static_cast<uint32_t>(VL_FP32);
                    uint32_t castLoops = (H_ + castVL - 1) / castVL;
                    for (int64_t r = rows - 1; r >= 0; r--) {
                        for (uint32_t l = castLoops; l > 0; --l) {
                            uint32_t off = (l - 1) * castVL;
                            uint32_t cnt = ((static_cast<uint32_t>(H_) - off) > castVL) ?
                                               castVL :
                                               (static_cast<uint32_t>(H_) - off);
                            Cast(yoTemp[r * HA_ + off], yoD[r * HA_ + off], RoundMode::CAST_NONE, cnt);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                yoF = yoD.template ReinterpretCast<float>();
                yoAddr = (__ubuf__ float*)yoF.GetPhyAddr();
            }

            __ubuf__ float* dyDgAddr = (__ubuf__ float*)dyF.GetPhyAddr();
            __ubuf__ float* xDxOutAddr = (__ubuf__ float*)xF.GetPhyAddr();

            PipeBarrier<PIPE_V>();
            for (int64_t r = 0; r < rows; r++) {
                int64_t globalRow = gmOff + r;
                ProcessRowVf<0>(
                    dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_, xDxOutAddr + r * dim2HA_ + HA_,
                    tkAddr ? tkAddr + r : nullptr, dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_ + HA_,
                    dwOutAddr ? dwOutAddr + r : nullptr, yoAddr ? yoAddr + r * HA_ : nullptr, c_,
                    GetMrVal(globalRow, realBs), rowLenU32);
            }
            PipeBarrier<PIPE_V>();

            // fp32 结果转回 inType→dxOutLocal
            __ubuf__ inType* dxOutAddr = (__ubuf__ inType*)dxOutLocal.GetPhyAddr();
            for (int64_t r = 0; r < rows; r++) {
                CastOutRowVf(
                    dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_ + HA_, dxOutAddr + r * dim2HA_,
                    dxOutAddr + r * dim2HA_ + HA_, rowLenU32);
            }
            PipeBarrier<PIPE_V>();

            dyQ_.FreeTensor(dyD);
            xQ_.FreeTensor(xD);
            if constexpr (HTK && HYO) {
                yOriginQ_.FreeTensor(yoD);
            }
        }

        // step3: 结果入队，等待写回 GM
        dxOutQ_.EnQue(dxOutLocal);
        if constexpr (HTK) {
            dwOutQ_.EnQue(dwOutLocal);
        }
        if constexpr (HTK) {
            weightQ_.FreeTensor(tkF);
        }
        CopyOut(dxOutLocal, rows, gmOff);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ProcessChunk(int64_t effLen, int64_t realBs)
{
    // 对 H 维做 chunk 拆分的路径（UB 空间不够容纳整行时）
    // 每行拆成多个 chunk，逐 chunk 处理，chunk 之间累加 dw 结果
    DataCopyPadExtParams<float> padP = {false, 0, 0, 0.0f};

    for (int64_t r = bOff_; r < bOff_ + effLen; r++) {
        float mrVal = GetMrVal(r, realBs);

        // 加载当前行的 weight 标量
        LocalTensor<float> tkF;
        __ubuf__ float* tkAddr = nullptr;
        if constexpr (HTK) {
            DataCopyExtParams tkP = {1, static_cast<uint32_t>(FP32_BYTES), 0, 0, 0};
            tkF = weightQ_.AllocTensor<float>();
            DataCopyPad(tkF, weightGm_[r], tkP, padP);
            weightQ_.EnQue(tkF);
            tkF = weightQ_.DeQue<float>();
            tkAddr = (__ubuf__ float*)tkF.GetPhyAddr();
        }

        // dw 累加器（所有 chunk 的 dw 累加到这里）
        LocalTensor<float> dwAccumLocal;
        __ubuf__ float* dwAccumAddr = nullptr;
        if constexpr (HTK) {
            dwAccumLocal = dwAccumBuf_.Get<float>();
            dwAccumAddr = (__ubuf__ float*)dwAccumLocal.GetPhyAddr();
        }

        int64_t validChunkCount = 0;
        for (int64_t c = 0; c < numChunksPerRow_; c++) {
            int64_t chunkOffset = c * ubChunkH_;
            if (chunkOffset >= H_) {
                break;
            }
            int64_t remainH = H_ - chunkOffset;
            int64_t chunkCount = (remainH > ubChunkH_) ? ubChunkH_ : remainH;
            uint32_t chunkCountU32 = static_cast<uint32_t>(chunkCount);

            // step1: 拷贝当前 chunk 的 dy、gate、up 到 Local
            CopyInChunk(r, chunkOffset, chunkCount);

            if constexpr (IsSameType<inType, float>::value) {
                LocalTensor<float> dyD = dyQ_.DeQue<float>();
                LocalTensor<float> xD = xQ_.DeQue<float>();
                LocalTensor<float> yoD;
                __ubuf__ float* yoAddr = nullptr;
                if constexpr (HTK && HYO) {
                    yoD = yOriginQ_.DeQue<float>();
                    yoAddr = (__ubuf__ float*)yoD.GetPhyAddr();
                }
                __ubuf__ float* dyAddr = (__ubuf__ float*)dyD.GetPhyAddr();
                __ubuf__ float* xAddr = (__ubuf__ float*)xD.GetPhyAddr();
                LocalTensor<float> dxOutLocal = dxOutQ_.AllocTensor<float>();
                __ubuf__ float* dxOutAddr = (__ubuf__ float*)dxOutLocal.GetPhyAddr();

                // step2: 向量计算
                // 第一个 chunk(validChunkCount==0) 直接写入 dwAccum
                // 后续 chunk 需要累加: ACCUM_DW=1
                PipeBarrier<PIPE_V>();
                if constexpr (HTK) {
                    if (validChunkCount == 0) {
                        ProcessRowVf<0>(
                            dyAddr, xAddr, xAddr + ubChunkH_, tkAddr, dxOutAddr, dxOutAddr + ubChunkH_, dwAccumAddr,
                            yoAddr, c_, mrVal, chunkCountU32);
                    } else {
                        ProcessRowVf<1>(
                            dyAddr, xAddr, xAddr + ubChunkH_, tkAddr, dxOutAddr, dxOutAddr + ubChunkH_, dwAccumAddr,
                            yoAddr, c_, mrVal, chunkCountU32);
                    }
                } else {
                    ProcessRowVf<0>(
                        dyAddr, xAddr, xAddr + ubChunkH_, tkAddr, dxOutAddr, dxOutAddr + ubChunkH_, nullptr, yoAddr, c_,
                        mrVal, chunkCountU32);
                }
                PipeBarrier<PIPE_V>();

                dyQ_.FreeTensor(dyD);
                xQ_.FreeTensor(xD);
                if constexpr (HTK && HYO) {
                    yOriginQ_.FreeTensor(yoD);
                }
                dxOutQ_.EnQue(dxOutLocal);
            } else {
                // fp16/bf16 路径：原地 Cast 输入→fp32
                LocalTensor<inType> dyD = dyQ_.DeQue<inType>();
                LocalTensor<inType> xD = xQ_.DeQue<inType>();

                // dy 原地 Cast
                {
                    LocalTensor<float> dyF = dyD.template ReinterpretCast<float>();
                    uint32_t cn = chunkCountU32;
                    uint32_t cln = (cn + VL_FP32 - 1) / VL_FP32;
                    for (uint32_t l = cln; l > 0; --l) {
                        uint32_t off = (l - 1) * VL_FP32;
                        uint32_t cnt = (cn - off > VL_FP32) ? VL_FP32 : (cn - off);
                        Cast(dyF[off], dyD[off], RoundMode::CAST_NONE, cnt);
                    }
                }
                PipeBarrier<PIPE_V>();

                // x 原地 Cast（先 up 后 gate，倒序避免重叠）
                {
                    LocalTensor<float> xF = xD.template ReinterpretCast<float>();
                    uint32_t cn = chunkCountU32;
                    uint32_t cln = (cn + VL_FP32 - 1) / VL_FP32;
                    for (uint32_t l = cln; l > 0; --l) {
                        uint32_t off = (l - 1) * VL_FP32;
                        uint32_t cnt = (cn - off > VL_FP32) ? VL_FP32 : (cn - off);
                        Cast(xF[ubChunkH_ + off], xD[ubChunkH_ + off], RoundMode::CAST_NONE, cnt);
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t l = cln; l > 0; --l) {
                        uint32_t off = (l - 1) * VL_FP32;
                        uint32_t cnt = (cn - off > VL_FP32) ? VL_FP32 : (cn - off);
                        Cast(xF[off], xD[off], RoundMode::CAST_NONE, cnt);
                    }
                }
                PipeBarrier<PIPE_V>();

                LocalTensor<float> dyF = dyD.template ReinterpretCast<float>();
                LocalTensor<float> xF = xD.template ReinterpretCast<float>();

                LocalTensor<inType> yoD_holder;
                LocalTensor<float> yoF;
                __ubuf__ float* yoAddr = nullptr;
                if constexpr (HTK && HYO) {
                    yoD_holder = yOriginQ_.DeQue<inType>();
                    {
                        LocalTensor<float> yoTemp = yoD_holder.template ReinterpretCast<float>();
                        uint32_t cn = chunkCountU32;
                        uint32_t cln = (cn + VL_FP32 - 1) / VL_FP32;
                        for (uint32_t l = cln; l > 0; --l) {
                            uint32_t off = (l - 1) * VL_FP32;
                            uint32_t cnt = (cn - off > VL_FP32) ? VL_FP32 : (cn - off);
                            Cast(yoTemp[off], yoD_holder[off], RoundMode::CAST_NONE, cnt);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    yoF = yoD_holder.template ReinterpretCast<float>();
                    yoAddr = (__ubuf__ float*)yoF.GetPhyAddr();
                }

                __ubuf__ float* dyFAddr = (__ubuf__ float*)dyF.GetPhyAddr();
                __ubuf__ float* gAddr = (__ubuf__ float*)xF.GetPhyAddr();
                __ubuf__ float* uAddr = (__ubuf__ float*)xF.GetPhyAddr() + ubChunkH_;

                // step2: 向量计算（fp32）
                PipeBarrier<PIPE_V>();
                if constexpr (HTK) {
                    if (validChunkCount == 0) {
                        ProcessRowVf<0>(
                            dyFAddr, gAddr, uAddr, tkAddr, dyFAddr, uAddr, dwAccumAddr, yoAddr, c_, mrVal,
                            chunkCountU32);
                    } else {
                        ProcessRowVf<1>(
                            dyFAddr, gAddr, uAddr, tkAddr, dyFAddr, uAddr, dwAccumAddr, yoAddr, c_, mrVal,
                            chunkCountU32);
                    }
                } else {
                    ProcessRowVf<0>(
                        dyFAddr, gAddr, uAddr, tkAddr, dyFAddr, uAddr, nullptr, yoAddr, c_, mrVal, chunkCountU32);
                }
                PipeBarrier<PIPE_V>();

                // step3: fp32 计算结果转回 inType
                LocalTensor<inType> dxOutLocal = dxOutQ_.AllocTensor<inType>();
                __ubuf__ inType* dxOutAddr = (__ubuf__ inType*)dxOutLocal.GetPhyAddr();
                CastOutRowVf(dyFAddr, uAddr, dxOutAddr, dxOutAddr + ubChunkH_, chunkCountU32);
                PipeBarrier<PIPE_V>();
                dxOutQ_.EnQue(dxOutLocal);

                dyQ_.FreeTensor(dyD);
                xQ_.FreeTensor(xD);
                if constexpr (HTK && HYO) {
                    yOriginQ_.FreeTensor(yoD_holder);
                }
            }

            // step4: 将当前 chunk 的 dx 结果写回 GM
            CopyOutChunk(r, chunkOffset, chunkCount);
            validChunkCount++;
        }

        // 所有 chunk 处理完毕，将累加的 dw 写回 GM
        if constexpr (HTK) {
            weightQ_.FreeTensor(tkF);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* reduceDwAccumAddr = (__ubuf__ float*)dwAccumLocal.GetPhyAddr();
            LocalTensor<float> dwOutLocal = dwOutQ_.AllocTensor<float>();
            __ubuf__ float* dwOutAddr = (__ubuf__ float*)dwOutLocal.GetPhyAddr();

            // 将累加好的 dw 从 VECCALC buffer 拷贝到 dwOut Local Tensor
            CopyDwAccumToOutVec(reduceDwAccumAddr, dwOutAddr);

            dwOutQ_.EnQue(dwOutLocal);
            LocalTensor<float> dwOutFinal = dwOutQ_.DeQue<float>();

            uint32_t dwBytes = static_cast<uint32_t>(FP32_BYTES);
            DataCopyExtParams dwP = {1, dwBytes, 0, 0, 0};

            // UB(LocalTensor) -> GM(GlobalTensor) only has the 3-argument DataCopyPad overload.
            // Padding parameters are only valid for GM -> UB copies.
            DataCopyPad(gradWeightOutGm_[r], dwOutFinal, dwP);
            dwOutQ_.FreeTensor(dwOutFinal);
        }
    }
}

// 主处理函数：根据 block 的行范围执行梯度计算
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Process()
{
    if (bLen_ <= 0) {
        return;
    }

    int64_t realBs = B0_ComputeRealBs();
    int64_t effEnd = (bOff_ + bLen_ < realBs) ? (bOff_ + bLen_) : realBs;
    if (bOff_ >= effEnd) {
        return;
    }

    if (splitHidden_ == 0) {
        ProcessNormal(effEnd - bOff_, realBs);
    } else {
        ProcessChunk(effEnd - bOff_, realBs);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyInChunk(
    int64_t r, int64_t chunkOffset, int64_t chunkCount)
{
    uint32_t chunkBytes = static_cast<uint32_t>(chunkCount * sizeof(inType));
    uint32_t chunkPadBytes = AlignUp(chunkBytes, 32) - chunkBytes;
    uint8_t rightPad = static_cast<uint8_t>(chunkPadBytes / sizeof(inType));
    DataCopyExtParams copyP = {1, chunkBytes, 0, 0, 0};
    DataCopyPadExtParams<inType> padP = {true, 0, rightPad, static_cast<inType>(0)};

    LocalTensor<inType> dyD = dyQ_.AllocTensor<inType>();
    DataCopyPad(dyD, gradYGm_[r * H_ + chunkOffset], copyP, padP);
    dyQ_.EnQue(dyD);

    LocalTensor<inType> xD = xQ_.AllocTensor<inType>();
    DataCopyPad(xD, xGm_[r * dim2H_ + chunkOffset], copyP, padP);
    DataCopyPad(xD[ubChunkH_], xGm_[r * dim2H_ + H_ + chunkOffset], copyP, padP);
    xQ_.EnQue(xD);

    if constexpr (HTK && HYO) {
        LocalTensor<inType> yoD = yOriginQ_.AllocTensor<inType>();
        DataCopyPad(yoD, yOriginGm_[r * H_ + chunkOffset], copyP, padP);
        yOriginQ_.EnQue(yoD);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyOutChunk(
    int64_t r, int64_t chunkOffset, int64_t chunkCount)
{
    DataCopyExtParams copyP = {1, static_cast<uint32_t>(chunkCount * sizeof(inType)), 0, 0, 0};

    LocalTensor<inType> dxOutLocal = dxOutQ_.DeQue<inType>();
    DataCopyPad(dxOutGm_[r * dim2H_ + chunkOffset], dxOutLocal, copyP);
    DataCopyPad(dxOutGm_[r * dim2H_ + H_ + chunkOffset], dxOutLocal[ubChunkH_], copyP);
    dxOutQ_.FreeTensor(dxOutLocal);
}

} // namespace SwigluGroupGradOps
#endif // OPP_SWIGLU_GROUP_GRAD_H
