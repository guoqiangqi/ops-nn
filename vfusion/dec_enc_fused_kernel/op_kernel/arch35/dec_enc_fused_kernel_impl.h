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
 * \file dec_enc_fused_kernel_impl.h
 * \brief 八路融合逐元素算子，AIV only，regbase（MicroAPI）向量通路
 *
 * ---------------------------------------------------------------------------
 * 融合点在哪
 * ---------------------------------------------------------------------------
 * 八路计算共享同一个输入 x。不融合的话 x 要被从 GM 读八遍（8 x 133 MB = 1.06 GB）；
 * 这里一个分块的 x 读进 UB 一次，八路都从这份 UB 数据出发，GM 侧只剩 133 MB 的读。
 *
 * 剩下的 1.06 GB 全是写 y，省不掉 —— 它就是算子的输出。所以这个算子是**纯带宽
 * 瓶颈**：每个输出元素的算术量只有一次乘法（混合路四次乘加），读写合计约 1.2 GB，
 * 能达到的时间基本就是 1.2 GB / HBM 带宽。一切设计取舍都服从这一条：先保证 MTE3
 * 不断流，向量指令数在噪声里。
 *
 * ---------------------------------------------------------------------------
 * 为什么没有 transpose
 * ---------------------------------------------------------------------------
 * 路 4..7 的描述里有 reshape -> transpose -> reshape 的前处理和它的逆后处理。因为
 * 中间那一步是逐像素的，这组搬运在数学上完全抵消，只剩下"每个像素该用哪一组参数"
 * 这一个效果。详见 dec_enc_fused_kernel_shape.h 里"t 是什么"那一节。于是这里一次
 * transpose 都不做，按原始布局读、按原始布局写，只按分块号取参数。
 *
 * ---------------------------------------------------------------------------
 * 四个计算原语，八路复用
 * ---------------------------------------------------------------------------
 * 八路其实只有四种计算，区别只在标量是全局的还是按空间块取的：
 *
 *   VecMuls   y = x * s          路 0（s = channelScale[o]）  路 4（s = tileScale[t][o]）
 *   VecPow    y = x ^ s          路 1（s = globalExponent）   路 5（s = tileExponent[t]）
 *   VecAdds   y = x + s          路 2（s = globalBias）       路 6（s = tileBias[t]）
 *   VecMix    y = sum_i w_i x_i  路 3（w = channelMix[o]）    路 7（w = tileMix[t][o]）
 *
 * ---------------------------------------------------------------------------
 * 输出一次只做一个通道
 * ---------------------------------------------------------------------------
 * 一个分块要出 PATHS * CIN = 32 个输出通道，而它们在 GM 里两两相隔一整张通道平面，
 * 无论如何都是 32 次独立搬出。既然搬出次数固定，攒齐 32 个通道再搬没有任何好处，
 * 只会把 UB 吃掉 8 倍 —— 一个通道算完就搬，V 和 MTE3 之间天然形成 32 级流水，UB
 * 只要两个输出槽。
 */

#ifndef DEC_ENC_FUSED_KERNEL_IMPL_H
#define DEC_ENC_FUSED_KERNEL_IMPL_H

#include "kernel_operator.h"
#include "../dec_enc_fused_kernel_shape.h"

namespace DecEncFusedKernel {
using namespace AscendC;
namespace Shape = DecEncFusedKernelShape;

// fp32 下一个向量寄存器装 64 个元素（VECTOR_REG_WIDTH = 256 字节）。
constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

// 一个通道分块的元素数必须是 VL 的整数倍，否则向量循环会漏掉尾段。
// 当前几何：6 * 960 = 5760 = 90 * 64，正好整除。
//
// **这条断言是有意的**：它把"没有尾段"这个前提钉在编译期。下面的向量循环因此可以
// 用整段的 vfLoop，不必为尾段单独算掩码。几何一旦改成不整除的组合（比如分块宽度
// 不再是 960），这里会直接编译失败，而不是悄悄少算一截。
static_assert(Shape::BLK_W % VL_FP32 == 0, "一个分块的列数必须是向量长度的整数倍，否则向量循环漏尾段");

/*!
 * \brief y = x * s
 */
__aicore__ inline void VecMuls(const LocalTensor<float>& dst, const LocalTensor<float>& src, float scalarValue,
                               uint32_t count)
{
    __ubuf__ float* dstAddr = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* srcAddr = (__ubuf__ float*)src.GetPhyAddr();
    uint32_t sreg = count;
    const uint16_t vfLoop = static_cast<uint16_t>(count / VL_FP32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> xReg;
        MicroAPI::RegTensor<float> yReg;
        MicroAPI::MaskReg preg;
        for (uint16_t i = 0; i < vfLoop; ++i) {
            preg = MicroAPI::UpdateMask<float>(sreg);
            const uint32_t off = i * VL_FP32;
            MicroAPI::Load<float>(xReg, srcAddr + off);
            MicroAPI::Muls(yReg, xReg, scalarValue, preg);
            MicroAPI::StoreAlign<float>(dstAddr + off, yReg, preg);
        }
    }
}

/*!
 * \brief y = x + s
 */
__aicore__ inline void VecAdds(const LocalTensor<float>& dst, const LocalTensor<float>& src, float scalarValue,
                               uint32_t count)
{
    __ubuf__ float* dstAddr = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* srcAddr = (__ubuf__ float*)src.GetPhyAddr();
    uint32_t sreg = count;
    const uint16_t vfLoop = static_cast<uint16_t>(count / VL_FP32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> xReg;
        MicroAPI::RegTensor<float> yReg;
        MicroAPI::MaskReg preg;
        for (uint16_t i = 0; i < vfLoop; ++i) {
            preg = MicroAPI::UpdateMask<float>(sreg);
            const uint32_t off = i * VL_FP32;
            MicroAPI::Load<float>(xReg, srcAddr + off);
            MicroAPI::Adds(yReg, xReg, scalarValue, preg);
            MicroAPI::StoreAlign<float>(dstAddr + off, yReg, preg);
        }
    }
}

/*!
 * \brief y = x ^ s，按 exp(s * ln x) 做，x == 0 处强制出 0
 *
 * 硬件没有 pow，只有 Ln 和 Exp，所以走 exp(s * ln x)。调用方保证 x 落在 [0, 1]，
 * 不会出现负底数，于是 ln 的定义域只差 x == 0 这一个点。
 *
 * x == 0 时 ln 给 -inf，再乘 s、取 exp，结果取决于 s 的符号，而且究竟出 -inf 还是
 * 出一个饱和值要看硬件超越函数单元的实现，**不可依赖**。所以这里显式判一次：
 * x > 0 的位置取 exp(s * ln x)，x == 0 的位置取 0 —— 也就是 s > 0 时的极限值。
 *
 * 代价是每个元素多两条向量指令（一次比较、一次选择）。这条路只占八分之一的输出，
 * 而算子是带宽瓶颈，这个代价量不出来。
 *
 * **已知边界**：x == 0 且 s <= 0 时数学上该出 +inf（s < 0）或 1（s == 0），这里一律
 * 出 0。s 是运行期张量值，tiling 期看不到，拦不住；当前约定的输入域是 x 属于
 * [0, 1] 且 s > 0，超出这个域的组合不保证。
 */
__aicore__ inline void VecPow(const LocalTensor<float>& dst, const LocalTensor<float>& src, float exponent,
                              uint32_t count)
{
    __ubuf__ float* dstAddr = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* srcAddr = (__ubuf__ float*)src.GetPhyAddr();
    uint32_t sreg = count;
    const uint16_t vfLoop = static_cast<uint16_t>(count / VL_FP32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> xReg;
        MicroAPI::RegTensor<float> tReg;
        MicroAPI::RegTensor<float> yReg;
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::MaskReg preg;
        MicroAPI::MaskReg posMask;
        MicroAPI::Duplicate<float>(zeroReg, 0.0f);
        for (uint16_t i = 0; i < vfLoop; ++i) {
            preg = MicroAPI::UpdateMask<float>(sreg);
            const uint32_t off = i * VL_FP32;
            MicroAPI::Load<float>(xReg, srcAddr + off);
            MicroAPI::Ln(tReg, xReg, preg);
            MicroAPI::Muls(tReg, tReg, exponent, preg);
            MicroAPI::Exp(yReg, tReg, preg);
            MicroAPI::Compares<float, CMPMODE::GT>(posMask, xReg, 0.0f, preg);
            MicroAPI::Select<float>(yReg, yReg, zeroReg, posMask);
            MicroAPI::StoreAlign<float>(dstAddr + off, yReg, preg);
        }
    }
}

/*!
 * \brief y = sum_i w[i] * x[i]，i 走 CIN 个输入通道
 *
 * 输入缓冲把 CIN 个通道首尾相接摆在一起，通道 i 的起点是 i * chStride。
 *
 * 累加器就是目的槽对应的寄存器：第一项用 Muls 起头（顺带把累加器初始化掉），
 * 后三项用 Axpy 累加（dst = dst + src * scalar），所以不需要额外的 scratch。
 *
 * **Axpy 的累加语义是这个函数的正确性前提**，而它写错不会报任何错、只会出错数
 * （非累加的话只有最后一项活下来）。kernel UT 里有一条用例专门区分这两种行为：
 * 四个通道给互不相同的值、权重全取 1，累加出的是四者之和，覆盖出的是最后一个。
 */
__aicore__ inline void VecMix(const LocalTensor<float>& dst, const LocalTensor<float>& xAll,
                              const float weight[Shape::CIN], uint32_t count, uint32_t chStride)
{
    __ubuf__ float* dstAddr = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* srcAddr = (__ubuf__ float*)xAll.GetPhyAddr();
    uint32_t sreg = count;
    const uint16_t vfLoop = static_cast<uint16_t>(count / VL_FP32);
    // 标量先落到局部量：__VEC_SCOPE__ 里只做向量事，数组下标留在外面。
    const float w0 = weight[0];
    const float w1 = weight[1];
    const float w2 = weight[2];
    const float w3 = weight[3];
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> xReg;
        MicroAPI::RegTensor<float> accReg;
        MicroAPI::MaskReg preg;
        for (uint16_t i = 0; i < vfLoop; ++i) {
            preg = MicroAPI::UpdateMask<float>(sreg);
            const uint32_t off = i * VL_FP32;
            MicroAPI::Load<float>(xReg, srcAddr + off);
            MicroAPI::Muls(accReg, xReg, w0, preg);
            MicroAPI::Load<float>(xReg, srcAddr + chStride + off);
            MicroAPI::Axpy(accReg, xReg, w1, preg);
            MicroAPI::Load<float>(xReg, srcAddr + 2 * chStride + off);
            MicroAPI::Axpy(accReg, xReg, w2, preg);
            MicroAPI::Load<float>(xReg, srcAddr + 3 * chStride + off);
            MicroAPI::Axpy(accReg, xReg, w3, preg);
            MicroAPI::StoreAlign<float>(dstAddr + off, accReg, preg);
        }
    }
}

/*!
 * \brief kernel 主体要用的几何，由入口从 tiling data 抄进来。
 *
 * **为什么不直接用 tiling data 的结构体。** 那个结构体和 GET_TILING_DATA 宏都是构建期
 * 生成的，而生成出来的声明只在入口那个翻译单元的展开点可见 —— 在这个头里提它的名字,
 * 真实 device 构建会报 "unknown type name"（UT 构建反而不会，因为 UT 的
 * tiling_def.h 是在最前面被强制包含的）。两边行为不一致，很容易只验了一边。
 *
 * 所以 kernel 主体和 tiling 的 ABI 在这里解耦：整个仓里只有入口一处提到 tiling 的
 * 字段名。同仓 fused_conv2d 用 KernelArgs 做的是同一件事。
 */
struct KernelGeom {
    int32_t rowsPerTile;
    int32_t colsPerTile;
    int32_t tilesPerBlock;
    int32_t tileTotal;
    int32_t chTileElems;
    int32_t tilesPerCore;
};

/*!
 * \brief 八路融合算子的主体
 */
class DecEncFusedKernelOp {
public:
    __aicore__ inline explicit DecEncFusedKernelOp(TPipe& pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR channelScale, GM_ADDR globalExponent, GM_ADDR globalBias, GM_ADDR channelMix, GM_ADDR tileScale,
                                GM_ADDR tileExponent, GM_ADDR tileBias, GM_ADDR tileMix, GM_ADDR y,
                                const KernelGeom& geom);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadParams(GM_ADDR channelScale, GM_ADDR globalExponent, GM_ADDR globalBias, GM_ADDR channelMix, GM_ADDR tileScale,
                                      GM_ADDR tileExponent, GM_ADDR tileBias, GM_ADDR tileMix);
    __aicore__ inline void CopyInTile(int32_t tileIdx);
    __aicore__ inline void SelectTileParams(int32_t t);
    __aicore__ inline void EmitPath(int32_t tileIdx, int32_t path, const LocalTensor<float>& xAll);
    __aicore__ inline void CopyOutChannel(int32_t tileIdx, int32_t channel, const LocalTensor<float>& src);

    TPipe& pipe_;

    GlobalTensor<float> xGm_;
    GlobalTensor<float> yGm_;

    // 输入分块：一个槽装 CIN 个通道，双缓冲，用来把下一个分块的搬入压在当前分块的
    // 计算底下。输入只占总访存的八分之一，但这个预取几乎不要钱。
    TQue<QuePosition::VECIN, 2> xQue_;
    // 输出分块：一个槽一个通道，双缓冲，和 MTE3 形成 32 级流水。
    TQue<QuePosition::VECOUT, 2> yQue_;
    // 八段参数拼成一块常驻缓冲，一次搬入，之后只按下标取标量。
    TBuf<TPosition::VECCALC> paramBuf_;
    LocalTensor<float> params_;

    // 当前分块用的标量，按空间块号在 SelectTileParams 里取好。一个分块 44 个标量，
    // 相对一个分块 216 次 MTE 搬运完全不值一提，所以每个分块重取一次就行。
    float channelScale_[Shape::CIN];
    float globalExponent_;
    float globalBias_;
    float channelMix_[Shape::CIN][Shape::CIN];
    float tileScale_[Shape::CIN];
    float tileExponent_;
    float tileBias_;
    float tileMix_[Shape::CIN][Shape::CIN];

    int32_t rowsPerTile_;
    int32_t colsPerTile_;
    int32_t tilesPerBlock_;
    int32_t tileTotal_;
    int32_t chTileElems_;
    int32_t tileLo_;
    int32_t tileHi_;
};

__aicore__ inline void DecEncFusedKernelOp::Init(GM_ADDR x, GM_ADDR channelScale, GM_ADDR globalExponent, GM_ADDR globalBias, GM_ADDR channelMix,
                                                 GM_ADDR tileScale, GM_ADDR tileExponent, GM_ADDR tileBias, GM_ADDR tileMix, GM_ADDR y,
                                                 const KernelGeom& geom)
{
    rowsPerTile_ = geom.rowsPerTile;
    colsPerTile_ = geom.colsPerTile;
    tilesPerBlock_ = geom.tilesPerBlock;
    tileTotal_ = geom.tileTotal;
    chTileElems_ = geom.chTileElems;

    const int32_t tilesPerCore = geom.tilesPerCore;
    const int32_t blockIdx = static_cast<int32_t>(GetBlockIdx());
    tileLo_ = tilesPerCore * blockIdx;
    tileHi_ = tileLo_ + tilesPerCore;
    if (tileHi_ > tileTotal_) {
        tileHi_ = tileTotal_;
    }

    xGm_.SetGlobalBuffer((__gm__ float*)x);
    yGm_.SetGlobalBuffer((__gm__ float*)y);
    // x 被八路复用，但复用发生在 UB 里，不在 L2 里 —— 每个分块只从 GM 读一次，之后
    // 再不回头。写出的 1.06 GB 同样一次性。所以整个算子对 L2 没有任何重用可言,
    // 让它别去挤占 L2。
    xGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    yGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    pipe_.InitBuffer(xQue_, 2, Shape::CIN * chTileElems_ * sizeof(float));
    pipe_.InitBuffer(yQue_, 2, chTileElems_ * sizeof(float));
    pipe_.InitBuffer(paramBuf_, Shape::PARAM_BYTES);
    params_ = paramBuf_.Get<float>();

    LoadParams(channelScale, globalExponent, globalBias, channelMix, tileScale, tileExponent, tileBias, tileMix);
}

/*!
 * \brief 八个参数张量一次性搬进常驻缓冲的各自段位。
 *
 * 搬完必须等 MTE2 落地才能用标量读 —— GetValue 走的是标量通路，和 MTE2 之间没有
 * 隐式依赖，少一个同步就会读到搬入之前的垃圾。
 */
// 注：下面八个目的偏移（Shape::OFF_*）看起来有空隙不是算错 —— 5102 的 DataCopyPad
// 要求目的 UB 地址 32 字节对齐，每段都向上取整到 8 个 fp32。不对齐会让 AI core 直接
// 异常（507015），且错误码不提示是对齐问题。详见 shape.h 里 OFF_* 那段注释。
__aicore__ inline void DecEncFusedKernelOp::LoadParams(GM_ADDR channelScale, GM_ADDR globalExponent, GM_ADDR globalBias, GM_ADDR channelMix,
                                                       GM_ADDR tileScale, GM_ADDR tileExponent, GM_ADDR tileBias, GM_ADDR tileMix)
{
    GlobalTensor<float> src;
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};

    src.SetGlobalBuffer((__gm__ float*)channelScale);
    DataCopyExtParams p1{1, Shape::N_CHANNEL_SCALE * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_CHANNEL_SCALE], src, p1, pad);

    src.SetGlobalBuffer((__gm__ float*)globalExponent);
    DataCopyExtParams p2{1, Shape::N_GLOBAL_EXPONENT * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_GLOBAL_EXPONENT], src, p2, pad);

    src.SetGlobalBuffer((__gm__ float*)globalBias);
    DataCopyExtParams p3{1, Shape::N_GLOBAL_BIAS * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_GLOBAL_BIAS], src, p3, pad);

    src.SetGlobalBuffer((__gm__ float*)channelMix);
    DataCopyExtParams p4{1, Shape::N_CHANNEL_MIX * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_CHANNEL_MIX], src, p4, pad);

    src.SetGlobalBuffer((__gm__ float*)tileScale);
    DataCopyExtParams p5{1, Shape::N_TILE_SCALE * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_TILE_SCALE], src, p5, pad);

    src.SetGlobalBuffer((__gm__ float*)tileExponent);
    DataCopyExtParams p6{1, Shape::N_TILE_EXPONENT * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_TILE_EXPONENT], src, p6, pad);

    src.SetGlobalBuffer((__gm__ float*)tileBias);
    DataCopyExtParams p7{1, Shape::N_TILE_BIAS * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_TILE_BIAS], src, p7, pad);

    src.SetGlobalBuffer((__gm__ float*)tileMix);
    DataCopyExtParams p8{1, Shape::N_TILE_MIX * sizeof(float), 0, 0, 0};
    DataCopyPad(params_[Shape::OFF_TILE_MIX], src, p8, pad);

    // MTE2 -> S：下面 SelectTileParams 用 GetValue 读这块缓冲。
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

/*!
 * \brief 取出空间块 t 要用的 44 个标量。
 *
 * 路 0..3 的标量和 t 无关，路 4..7 的按 t 取。参数张量的下标约定（见 shape.h 的
 * 语义表）：tileScale[t * CIN + o]、tileExponent[t]、tileBias[t]、
 * tileMix[t * CIN * CIN + o * CIN + i]。
 */
__aicore__ inline void DecEncFusedKernelOp::SelectTileParams(int32_t t)
{
    for (int32_t o = 0; o < Shape::CIN; ++o) {
        channelScale_[o] = params_.GetValue(Shape::OFF_CHANNEL_SCALE + o);
        tileScale_[o] = params_.GetValue(Shape::OFF_TILE_SCALE + t * Shape::CIN + o);
        for (int32_t i = 0; i < Shape::CIN; ++i) {
            channelMix_[o][i] = params_.GetValue(Shape::OFF_CHANNEL_MIX + o * Shape::CIN + i);
            tileMix_[o][i] = params_.GetValue(Shape::OFF_TILE_MIX + t * Shape::CIN * Shape::CIN + o * Shape::CIN + i);
        }
    }
    globalExponent_ = params_.GetValue(Shape::OFF_GLOBAL_EXPONENT);
    globalBias_ = params_.GetValue(Shape::OFF_GLOBAL_BIAS);
    tileExponent_ = params_.GetValue(Shape::OFF_TILE_EXPONENT + t);
    tileBias_ = params_.GetValue(Shape::OFF_TILE_BIAS + t);
}

/*!
 * \brief 把一个分块的 CIN 个输入通道搬进 UB，通道首尾相接。
 *
 * 每个通道是 rowsPerTile 段、每段 colsPerTile 个 fp32（3840 字节）、源端相邻两段
 * 相隔整行 WIN。目的端连续摆放，所以 dstStride 为 0。
 */
__aicore__ inline void DecEncFusedKernelOp::CopyInTile(int32_t tileIdx)
{
    const Shape::Geometry geom = Shape::DeriveWithRows(rowsPerTile_);
    const Shape::TilePos pos = Shape::LocateTile(geom, tileIdx);

    LocalTensor<float> dst = xQue_.AllocTensor<float>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(rowsPerTile_),
                                 static_cast<uint32_t>(colsPerTile_ * sizeof(float)),
                                 static_cast<uint32_t>((Shape::WIN - colsPerTile_) * sizeof(float)), 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    for (int32_t c = 0; c < Shape::CIN; ++c) {
        const int64_t srcOff = static_cast<int64_t>(c) * Shape::X_PLANE +
                               static_cast<int64_t>(pos.row0) * Shape::WIN + pos.col0;
        DataCopyPad(dst[c * chTileElems_], xGm_[srcOff], copyParams, pad);
    }
    xQue_.EnQue(dst);
}

/*!
 * \brief 把算好的一个输出通道搬回 GM 上它该去的位置。
 *
 * channel 是 y 里的绝对通道号 = path * CIN + o，这就是"concat 不用 concat 算子"
 * 的全部内容：第 k 路直接写通道段 [4k, 4k+4)。
 */
__aicore__ inline void DecEncFusedKernelOp::CopyOutChannel(int32_t tileIdx, int32_t channel,
                                                           const LocalTensor<float>& src)
{
    const Shape::Geometry geom = Shape::DeriveWithRows(rowsPerTile_);
    const Shape::TilePos pos = Shape::LocateTile(geom, tileIdx);
    const int64_t dstOff = static_cast<int64_t>(channel) * Shape::X_PLANE +
                           static_cast<int64_t>(pos.row0) * Shape::WIN + pos.col0;
    DataCopyExtParams copyParams{static_cast<uint16_t>(rowsPerTile_),
                                 static_cast<uint32_t>(colsPerTile_ * sizeof(float)), 0,
                                 static_cast<uint32_t>((Shape::WIN - colsPerTile_) * sizeof(float)), 0};
    DataCopyPad(yGm_[dstOff], src, copyParams);
}

/*!
 * \brief 算一路的 CIN 个输出通道并逐个搬出。
 *
 * 四种计算原语按路号分派。路 0..3 用全局标量，路 4..7 用当前空间块的标量 —— 两组
 * 在 SelectTileParams 里已经取好，这里只是选用哪一组。
 */
__aicore__ inline void DecEncFusedKernelOp::EmitPath(int32_t tileIdx, int32_t path, const LocalTensor<float>& xAll)
{
    const uint32_t count = static_cast<uint32_t>(chTileElems_);
    const uint32_t chStride = static_cast<uint32_t>(chTileElems_);
    for (int32_t o = 0; o < Shape::CIN; ++o) {
        LocalTensor<float> dst = yQue_.AllocTensor<float>();
        const LocalTensor<float> xCh = xAll[o * chTileElems_];
        switch (path) {
            case 0:
                VecMuls(dst, xCh, channelScale_[o], count);
                break;
            case 1:
                VecPow(dst, xCh, globalExponent_, count);
                break;
            case 2:
                VecAdds(dst, xCh, globalBias_, count);
                break;
            case 3:
                VecMix(dst, xAll, channelMix_[o], count, chStride);
                break;
            case 4:
                VecMuls(dst, xCh, tileScale_[o], count);
                break;
            case 5:
                VecPow(dst, xCh, tileExponent_, count);
                break;
            case 6:
                VecAdds(dst, xCh, tileBias_, count);
                break;
            default:
                VecMix(dst, xAll, tileMix_[o], count, chStride);
                break;
        }
        yQue_.EnQue(dst);
        LocalTensor<float> out = yQue_.DeQue<float>();
        CopyOutChannel(tileIdx, path * Shape::CIN + o, out);
        yQue_.FreeTensor(out);
    }
}

__aicore__ inline void DecEncFusedKernelOp::Process()
{
    if (tileLo_ >= tileHi_) {
        return;
    }
    const Shape::Geometry geom = Shape::DeriveWithRows(rowsPerTile_);

    // 先把第一个分块搬进来，之后每轮在消费当前分块之前先发下一个分块的搬入 ——
    // 两个输入槽于是一个在算、一个在搬。
    CopyInTile(tileLo_);
    for (int32_t tileIdx = tileLo_; tileIdx < tileHi_; ++tileIdx) {
        if (tileIdx + 1 < tileHi_) {
            CopyInTile(tileIdx + 1);
        }
        LocalTensor<float> xAll = xQue_.DeQue<float>();
        SelectTileParams(Shape::LocateTile(geom, tileIdx).t);
        for (int32_t path = 0; path < Shape::PATHS; ++path) {
            EmitPath(tileIdx, path, xAll);
        }
        xQue_.FreeTensor(xAll);
    }
}

} // namespace DecEncFusedKernel

#endif // DEC_ENC_FUSED_KERNEL_IMPL_H
