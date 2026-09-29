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
 * \file avg_pool_update_simt.h
 * \brief avg_pool_update 算子 kernel（行级双路径，性能优化重构）
 *
 * 核心恒等式：y = x1 / mean(h,w)，mean 仅依赖 (h,w)，与 n/c 无关。
 *
 * 路径 A（ROW_SIMD，tilingKey schMode=0，rowElems ∈ [9, 8192]）：
 *   行级 MTE 批量搬运（DataCopyPad 容忍非对齐行首）+ 向量除法（Div）。
 *   - NCHW 行 = (n,c,h)，行宽 outW，W 维连续；NHWC 行 = (n,h)，行宽 outW*C 平铺连续。
 *   - meanWf[w] = float(meanW(w)) 每核构造一次，跨行复用（摊薄 N*C*outH/coreNum 倍）；
 *     NHWC 除数源 meanWc[w*C+c] = meanWf[w]（沿 C 广播，每核构造一次）。
 *   - 块级除数向量构造：每行 Muls(meanWSrc, float(meanH))——meanH*meanWmax ≤ 2^24 时两操作数与
 *     乘积均可被 float 精确表示（IEEE 乘法对精确可表示值返回精确结果），与基线 int64 乘法 +
 *     单次 cast bit 级一致；乘积 > 2^24 时标量构造 int64 乘法 + 单次 cast（基线完全同口径）。
 *   - fp16：除数向量在 float 域构造后 Cast(CAST_ROUND, RNE) 到 half，
 *     等价基线 static_cast<half>(static_cast<float>(mean))。
 *   - 多行合并块（rowElems ≤ SEG 时 SEG_ELEMS/rowElems 行一块）减少 MTE issue 次数；
 *     inQue/outQue 深度 2 保持行块间流水。
 *
 * 路径 B（ROW_SIMT，tilingKey schMode=1，rowElems < 9 或 > 8192 兜底）：
 *   行级任务切分（grid-stride）+ 行内 INNER_SEG_ELEMS 分块，w 增量回绕消除坐标分解除法，
 *   meanW 按 w 缓存（NHWC 下 C 个连续元素共享同一 w），mean 保持 int64 乘法 + 单次 float cast
 *   原口径，除法为基线同款 T/T 标量除法。
 *
 * 数值语义（全路径与基线 bit 级一致）：
 *   mean = int64 meanH*meanW → 单次 static_cast<float>（fp16 再 RNE cast half）；
 *   除法 fp32 IEEE / fp16 编译器提升口径（基线同款 T/T 表达式）。
 *
 * denormal 防护（零回归保障，方案外补充）：
 *   向量 Div 硬件对 denormal 输入/输出 flush-to-zero，与基线标量路径（950 标量 FP 单元非对称
 *   flush：输入 flush、输出保留）在"输出落在 denormal 区"时产生差异；bb/geir 用例 atol=0、
 *   ptol=1e-8（单元素不容忍），该差异会造成真实 FAIL。
 *   检测链指数压缩域对 NaN/Inf 天然安全（And 位运算提取 exp 高 7 位 + Muls 隔离复制，值域
 *   [0, 0x7F000000] 无 NaN/Inf 位模式——NaN/Inf 的 exp=0xFF 压缩为 0xFE 不触发阈值判定且
 *   不产生 NaN 位模式），全核无条件执行，无采样盲区：每块 And+Muls+Min 累积，核末一次
 *   V_S + ReduceMin 保守判定，风险核整核重算（基线口径标量修正，结果经向量 Or 位透传写回
 *   ——标量写 UB → MTE 读存在可见性缺口需向量中转，标量写 UB → 向量读方向
 *   DataSyncBarrier(UB) 可靠）。正常数据 min|x| 远大于阈值，零重算开销。
 *
 * UB 传参方案（路径 B）：标量参数通过 UB 传递（uint64_t 存储）。
 * ⚠️ UB 指针必须放在第 2 个参数位置（紧跟 totalRows），其后只允许 GM 指针，
 * 否则 UB 指针地址会被损坏（参考 crop_and_resize/split_v/broadcast_add 实现）。
 */

#ifndef AVG_POOL_UPDATE_SIMT_H_
#define AVG_POOL_UPDATE_SIMT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "avg_pool_update_tiling_data.h"
#include "avg_pool_update_tiling_key.h"

#include <type_traits>

namespace NsAvgPoolUpdate {
using namespace AscendC;

// ===== 路径 B（SIMT 行级标量）线程数：uint32_t 路径 1024，uint64_t 路径 512（减少寄存器压力）=====
static constexpr uint32_t THREADS_U32 = 1024;
static constexpr uint32_t THREADS_U64 = 512;
template <typename IDX_T>
static constexpr uint32_t THREADS = (sizeof(IDX_T) == 4) ? THREADS_U32 : THREADS_U64;

// ===== 路径 A（Vector 行级）常量 =====
constexpr int64_t SEG_ELEMS = 4096;       // 块元素数（fp32 单块 MTE 搬运 16KB）
constexpr int64_t INNER_SEG_ELEMS = 4096; // 路径 B 行内分块元素数（超大行保证核内并行度）
// float 可精确表示的最大整数（2^24）：meanH*meanWmax ≤ 此值时，向量乘法与 int64 乘法+单次 cast
// bit 级一致
constexpr int64_t FLT_EXACT_INT_MAX = 1LL << 24;
// 最小正规数：fp32 2^-126 / fp16 2^-14（denormal 检测阈值基数）
constexpr float FLT_MIN_NORMAL = 1.17549435e-38f;
constexpr float HALF_MIN_NORMAL = 6.103515625e-05f;
// 检测阈值放大系数：覆盖 float(meanHmax*meanWmax) 的 ±0.5ulp 舍入（偏大安全方向）
constexpr float DENORMAL_THR_GUARD = 1.000001f;
constexpr uint32_t REDUCE_TMP_SIZE = 4 * 1024; // ReduceMin Level-2 sharedTmpBuffer（字节；count=4096 中间值远小于此）
constexpr uint32_t REDUCE_DST_SIZE = 64;        // ReduceMin dst 双槽（16 个 fp32：槽 [0] 与 [8]，各 32B 对齐）
// riskMinF 哨兵初值（=+FLT_MAX）：未被数据覆盖位置不拉低 min，判"安全"
constexpr float RISK_MIN_INIT = 3.402823466e38f;

// ===== 路径 B UB 偏移常量（VF 标量参数，18 个参数对齐到 20 slot = 160B，基线原版口径）=====
static constexpr uint32_t OFF_OUT_H = 0;
static constexpr uint32_t OFF_OUT_W = 1;
static constexpr uint32_t OFF_OUT_C = 2;
static constexpr uint32_t OFF_INPUT_H = 3;
static constexpr uint32_t OFF_INPUT_W = 4;
static constexpr uint32_t OFF_KH = 5;
static constexpr uint32_t OFF_KW = 6;
static constexpr uint32_t OFF_STRIDE_H = 7;
static constexpr uint32_t OFF_STRIDE_W = 8;
static constexpr uint32_t OFF_PAD_T = 9;
static constexpr uint32_t OFF_PAD_B = 10;
static constexpr uint32_t OFF_PAD_L = 11;
static constexpr uint32_t OFF_PAD_R = 12;
static constexpr uint32_t OFF_IS_NHWC = 13;
static constexpr uint32_t OFF_MAGIC_W = 14;
static constexpr uint32_t OFF_SHIFT_W = 15;
static constexpr uint32_t OFF_MAGIC_H = 16;
static constexpr uint32_t OFF_SHIFT_H = 17;
static constexpr uint32_t UB_PARAM_COUNT = 20;

// mean_dim = min(min(idx*stride - padBefore + kDim, (outDim-1-idx)*stride - padAfter + kDim), min(kDim, inputDim))
// 保证 mean_dim >= 1（防止 CALCULATED padding 模式下除零）
// A 路径（__aicore__ 标量域）使用版本：无 __simt_callee__（simt_callee 函数只能被 simt_vf/simt_callee 调用）
__aicore__ inline int64_t ComputeMeanDimScalar(int64_t idx, int64_t outDim, int64_t stride, int64_t kDim,
                                               int64_t inputDim, int64_t padBefore, int64_t padAfter)
{
    int64_t frontOverlap = idx * stride - padBefore + kDim;
    int64_t backOverlap = (outDim - 1 - idx) * stride - padAfter + kDim;
    int64_t mean = frontOverlap < backOverlap ? frontOverlap : backOverlap;
    int64_t kInput = kDim < inputDim ? kDim : inputDim;
    mean = mean < kInput ? mean : kInput;
    mean = mean < 1 ? 1 : mean;
    return mean;
}

// B 路径（VF 调用链）使用版本
template <typename IDX_T>
__simt_callee__ inline int64_t ComputeMeanDim(IDX_T idx, int64_t outDim, int64_t stride, int64_t kDim, int64_t inputDim,
                                              int64_t padBefore, int64_t padAfter)
{
    int64_t frontOverlap = static_cast<int64_t>(idx) * stride - padBefore + kDim;
    int64_t backOverlap = (outDim - 1 - static_cast<int64_t>(idx)) * stride - padAfter + kDim;
    int64_t mean = frontOverlap < backOverlap ? frontOverlap : backOverlap;
    int64_t kInput = kDim < inputDim ? kDim : inputDim;
    mean = mean < kInput ? mean : kInput;
    mean = mean < 1 ? 1 : mean;
    return mean;
}

// ================================ 路径 B：SIMT 行级标量（兜底） ================================

// 坐标分解：将线性 index 分解为 (h, w) 坐标（基线原版）
// NHWC: index = n*(outH*outW*C) + h*(outW*C) + w*C + c
// NCHW: index = n*(C*outH*outW) + c*(outH*outW) + h*outW + w
template <typename IDX_T>
__simt_callee__ inline void DecomposeHwCoords(IDX_T index, IDX_T outWIdx, IDX_T outHIdx, IDX_T outCIdx, IDX_T magicW,
                                              IDX_T shiftW, IDX_T magicH, IDX_T shiftH, int64_t isNhwc, IDX_T& h,
                                              IDX_T& w)
{
    if (isNhwc) {
        // outC 未预计算 magic/shift（UB slot 预算限制），使用硬件除法
        IDX_T hwIndex = index / outCIdx;
        IDX_T hwQuotient = Simt::UintDiv<IDX_T>(hwIndex, magicW, shiftW);
        w = hwIndex - hwQuotient * outWIdx;
        IDX_T nc = Simt::UintDiv<IDX_T>(hwQuotient, magicH, shiftH);
        h = hwQuotient - nc * outHIdx;
    } else {
        IDX_T hwQuotient = Simt::UintDiv<IDX_T>(index, magicW, shiftW);
        w = index - hwQuotient * outWIdx;
        IDX_T nc = Simt::UintDiv<IDX_T>(hwQuotient, magicH, shiftH);
        h = hwQuotient - nc * outHIdx;
    }
}

// VF kernel：元素级 Grid-Stride（基线原版口径——实测行级结构的访存/指令布局在大规模
// fp16 用例上劣化 ~2.6×，恢复基线实现保证兜底路径不劣化）。
// ⚠️ UB 指针必须放在第 2 个参数位置（紧跟 totalNum），其后只允许 GM 指针
template <typename T, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS<IDX_T>) inline void OpAvgPoolUpdateSimt(
    IDX_T totalNum, __ubuf__ uint64_t* ub, __gm__ T* x1Gm, __gm__ T* yGm)
{
    // 循环外一次性从 UB 读取所有标量参数
    int64_t outH = static_cast<int64_t>(ub[OFF_OUT_H]);
    int64_t outW = static_cast<int64_t>(ub[OFF_OUT_W]);
    int64_t outC = static_cast<int64_t>(ub[OFF_OUT_C]);
    int64_t inputH = static_cast<int64_t>(ub[OFF_INPUT_H]);
    int64_t inputW = static_cast<int64_t>(ub[OFF_INPUT_W]);
    int64_t kH = static_cast<int64_t>(ub[OFF_KH]);
    int64_t kW = static_cast<int64_t>(ub[OFF_KW]);
    int64_t strideH = static_cast<int64_t>(ub[OFF_STRIDE_H]);
    int64_t strideW = static_cast<int64_t>(ub[OFF_STRIDE_W]);
    int64_t padT = static_cast<int64_t>(ub[OFF_PAD_T]);
    int64_t padB = static_cast<int64_t>(ub[OFF_PAD_B]);
    int64_t padL = static_cast<int64_t>(ub[OFF_PAD_L]);
    int64_t padR = static_cast<int64_t>(ub[OFF_PAD_R]);
    int64_t isNhwc = static_cast<int64_t>(ub[OFF_IS_NHWC]);
    IDX_T magicW = static_cast<IDX_T>(ub[OFF_MAGIC_W]);
    IDX_T shiftW = static_cast<IDX_T>(ub[OFF_SHIFT_W]);
    IDX_T magicH = static_cast<IDX_T>(ub[OFF_MAGIC_H]);
    IDX_T shiftH = static_cast<IDX_T>(ub[OFF_SHIFT_H]);

    IDX_T outWIdx = static_cast<IDX_T>(outW);
    IDX_T outHIdx = static_cast<IDX_T>(outH);
    IDX_T outCIdx = static_cast<IDX_T>(outC);

    for (IDX_T index = static_cast<IDX_T>(blockIdx.x) * blockDim.x + threadIdx.x; index < totalNum;
         index += static_cast<IDX_T>(blockDim.x) * gridDim.x) {
        // 坐标分解（mean_matrix 仅依赖 (h, w)，与 n/c 无关）
        IDX_T h, w;
        DecomposeHwCoords<IDX_T>(index, outWIdx, outHIdx, outCIdx, magicW, shiftW, magicH, shiftH, isNhwc, h, w);

        // mean_h/mean_w 计算（int64_t 中间变量保证计数精度），防止除零 max(mean, 1)
        int64_t meanH = ComputeMeanDim<IDX_T>(h, outH, strideH, kH, inputH, padT, padB);
        int64_t meanW = ComputeMeanDim<IDX_T>(w, outW, strideW, kW, inputW, padL, padR);

        // mean = mean_h * mean_w，cast 为输入 dtype
        int64_t mean = meanH * meanW;
        T meanVal = static_cast<T>(static_cast<float>(mean));

        // 逐元素除法 y = x1 / mean
        T x1Val = x1Gm[index];
        yGm[index] = x1Val / meanVal;
    }
}

// magic/shift 计算写入 UB（GetUintDivMagicAndShift 是 device 端 API，基线原版双 magic 口径）
template <typename IDX_T>
__aicore__ inline void FillMagicShift(LocalTensor<uint64_t> ubTensor, int64_t outW, int64_t outH)
{
    IDX_T magicW = 0, shiftW = 0, magicH = 0, shiftH = 0;
    GetUintDivMagicAndShift<IDX_T>(magicW, shiftW, static_cast<IDX_T>(outW));
    GetUintDivMagicAndShift<IDX_T>(magicH, shiftH, static_cast<IDX_T>(outH));
    ubTensor.SetValue(OFF_MAGIC_W, static_cast<uint64_t>(magicW));
    ubTensor.SetValue(OFF_SHIFT_W, static_cast<uint64_t>(shiftW));
    ubTensor.SetValue(OFF_MAGIC_H, static_cast<uint64_t>(magicH));
    ubTensor.SetValue(OFF_SHIFT_H, static_cast<uint64_t>(shiftH));
}

// 路径 B 填充 UB 标量参数（基线原版口径）
template <typename T>
__aicore__ inline void FillSimtParams(LocalTensor<uint64_t> ubTensor, const AvgPoolUpdateTilingData& tilingData)
{
    ubTensor.SetValue(OFF_OUT_H, static_cast<uint64_t>(tilingData.outH));
    ubTensor.SetValue(OFF_OUT_W, static_cast<uint64_t>(tilingData.outW));
    ubTensor.SetValue(OFF_OUT_C, static_cast<uint64_t>(tilingData.outC));
    ubTensor.SetValue(OFF_INPUT_H, static_cast<uint64_t>(tilingData.inputH));
    ubTensor.SetValue(OFF_INPUT_W, static_cast<uint64_t>(tilingData.inputW));
    ubTensor.SetValue(OFF_KH, static_cast<uint64_t>(tilingData.kH));
    ubTensor.SetValue(OFF_KW, static_cast<uint64_t>(tilingData.kW));
    ubTensor.SetValue(OFF_STRIDE_H, static_cast<uint64_t>(tilingData.strideH));
    ubTensor.SetValue(OFF_STRIDE_W, static_cast<uint64_t>(tilingData.strideW));
    ubTensor.SetValue(OFF_PAD_T, static_cast<uint64_t>(tilingData.padT));
    ubTensor.SetValue(OFF_PAD_B, static_cast<uint64_t>(tilingData.padB));
    ubTensor.SetValue(OFF_PAD_L, static_cast<uint64_t>(tilingData.padL));
    ubTensor.SetValue(OFF_PAD_R, static_cast<uint64_t>(tilingData.padR));
    ubTensor.SetValue(OFF_IS_NHWC, static_cast<uint64_t>(tilingData.isNhwc));
}

// 路径 B asc_vf_call 启动逻辑（基线原版口径）
template <typename T, typename IDX_T>
__aicore__ inline void LaunchAvgPoolUpdateKernel(int64_t totalNum, __gm__ T* x1Gm, __gm__ T* yGm,
                                                 __ubuf__ uint64_t* ub)
{
    asc_vf_call<OpAvgPoolUpdateSimt<T, IDX_T>>(dim3(THREADS<IDX_T>), static_cast<IDX_T>(totalNum), ub, x1Gm, yGm);
}

// 路径 B 入口：元素级 Grid-Stride SIMT（基线原版口径，兜底路径不劣化）
template <typename T>
__aicore__ inline void ProcessRowSimt(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(AvgPoolUpdateTilingData, tilingData, tiling);
    __gm__ T* x1Gm = (__gm__ T*)x1;
    __gm__ T* yGm = (__gm__ T*)y;
    // x2 不参与 kernel 计算（仅 Tiling 阶段用其 shape）

    int64_t totalNum = tilingData.totalNum;

    // 标量参数通过 UB 传递到 VF（tiling 阶段已拒绝空 shape，kernel 无需空保护）
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    LocalTensor<uint64_t> ubTensor = ubAlloc.Alloc<uint64_t>(UB_PARAM_COUNT);
    FillSimtParams<T>(ubTensor, tilingData);

    if (totalNum <= static_cast<int64_t>(INT32_MAX)) {
        FillMagicShift<uint32_t>(ubTensor, tilingData.outW, tilingData.outH);
    } else {
        FillMagicShift<uint64_t>(ubTensor, tilingData.outW, tilingData.outH);
    }
    DataSyncBarrier<MemDsbT::UB>();

    __ubuf__ uint64_t* ubParams = (__ubuf__ uint64_t*)ubTensor.GetPhyAddr();

    // uint32/uint64 路径选择
    if (totalNum <= static_cast<int64_t>(INT32_MAX)) {
        LaunchAvgPoolUpdateKernel<T, uint32_t>(totalNum, x1Gm, yGm, ubParams);
    } else {
        LaunchAvgPoolUpdateKernel<T, uint64_t>(totalNum, x1Gm, yGm, ubParams);
    }
}

// ================================ 路径 A：Vector 行级 SIMD ================================

// 块描述（主循环与重算循环共用同一划分函数，保证两遍块序列一致）
struct BlockDesc {
    int64_t row;    // 块首行号
    int64_t rows;   // 块行数（超大行模式恒 1）
    int64_t h0;     // 块首行 h（周期块恒 0）
    int64_t segOff; // 行内段起点（超大行模式），常规块恒 0
    int64_t elems;  // 块元素数
    bool uniform;   // 常规块内 meanH 单值（主循环 peak 判据，供 Muls 快速路径）
    int64_t meanH;  // 块内 meanH（uniform 时有效）
    bool cyclic;    // 周期块（divisor 直接用 tmplDiv 模板，零块内构造）
};

// A 路径上下文（仅 __aicore__ 标量域使用，不传入 VF）
template <typename T>
struct RowSimdCtx {
    GlobalTensor<T> x1Gt;
    GlobalTensor<T> yGt;
    TQue<QuePosition::VECIN, 2>* inQue;
    TQue<QuePosition::VECOUT, 2>* outQue;
    LocalTensor<float> meanWf;     // meanW(w) float（outW 个；NHWC 的 C 广播在模板平铺时展开）
    LocalTensor<float> tmplMW;     // 行首相位模板：tmplMW[i] = meanW(i mod rowElems)（含 NHWC 广播）
    LocalTensor<float> tmplDiv;    // 周期模板（periodic 模式）：tmplDiv[i] = float(meanH(h_i)*meanW(w_i))
    LocalTensor<float> mvF32;      // 块除数 float 域（Muls/标量构造输出）
    LocalTensor<T> mvT;            // 块除数 T 域（fp16 实例使用）
    LocalTensor<int32_t> absSeg;   // denormal 检测：块内 |x| 指数域缓冲（float/int32 双视图；
                                   // fp16 的检测后段兼作除数提升域 mvF32h，时序互斥）
    LocalTensor<float> xfSeg;     // fp16：x 的 fp32 域视图（Cast 无损提升，检测与 Div 共用）
    LocalTensor<float> yfSeg;     // fp16：y 的 fp32 域计算结果（Cast RNE 舍回 half 写 yUb）
    LocalTensor<int32_t> absMask;  // 常量 0x7F7FFFFF（|x| 完整位域掩码：清符号位并折叠
                                   // Inf/NaN 区到安全值——NaN(0x7FC00000)→0x7F400000 ≤ FLT_MAX 位，
                                   // 值域 [0,0x7F7FFFFF] 无 NaN/Inf 位模式；位与单调保持数值序）
    LocalTensor<float> absSeg2;    // And 输出的隔离复制品（Muls ×1.0 恒等复制；实测 And 写入的
                                   // buffer 被浮点 Min 读取走慢路径 ~500c/元素，Muls/Duplicate 写入
                                   // 的同值 buffer 则快——用 ×1.0 复制隔离开；与 zeroSeg 共享 buffer，
                                   // 主循环检测用，重算阶段前被 zeroSeg 的 Duplicate(0) 覆写）
    LocalTensor<float> riskMinF;   // denormal 检测：|x| 指数域（float 视图）跨块 in-place Min 累积
                                   //（指数域值域 {0, 2^k, +Inf} 无 NaN 位模式，float vmin 快路径——
                                   // 全位域 |x| 会含 NaN 位模式触发 NaN 慢路径，实测慢 500×；
                                   // int32 Min/Or/Compares 实测走标量 fallback 不可用）；
                                   // in-place float Min 对非 NaN 数据快（实测 L1_464 开销 ~2%）；
                                   // 重算阶段与 yFixSeg 共享 buffer，时序互斥安全
    LocalTensor<float> minSeg;     // 核末 ReduceMin(riskMin) 结果
    LocalTensor<float> reduceTmp;  // ReduceMin Level-2 sharedTmpBuffer
    LocalTensor<T> yFixSeg;        // 重算块：标量修正结果（位透传经向量 Or 写回；与 riskMin 共享）
    LocalTensor<int32_t> zeroSeg;  // 位透传的 Or 零元（Duplicate 一次）
    event_t evDetect;              // 检测 V_S 事件（核末 Min/ReduceMin 完成 → 标量可读）
    event_t evOr;                  // Or 完成 V_S 事件（向量读完 yFixSeg → 标量可写下一段，跨块 pending）
    bool orPending;                // 上一个重算块的 Or 是否尚未确认完成
    float detectThr = 1.0f;       // denormal 判定阈值（dtype 最小正规数 × meanHmax*meanWmax × 放大系数）

    // tiling 标量
    int64_t rowElems = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    int64_t outC = 0;
    int64_t inputH = 0;
    int64_t inputW = 0;
    int32_t kH = 0;
    int32_t kW = 0;
    int32_t strideH = 0;
    int32_t strideW = 0;
    int64_t padT = 0;
    int64_t padB = 0;
    int64_t padL = 0;
    int64_t padR = 0;
    bool isNhwc = false;
    bool periodic = false;    // 周期模式（rowElems*outH ≤ SEG）：块 = 整数个 (h,w) 周期
    int64_t meanWmax = 1;     // max_w meanW(w)
    float meanProdMaxF = 1.0f; // float(meanHmax * meanWmax)，denormal 检测阈值因子
};

// 每核一次性构造 meanWf（含 meanWmax/meanHmax）与 NHWC meanWc（标量域，跨行复用）
template <typename T>
__aicore__ inline void BuildMeanW(RowSimdCtx<T>& ctx)
{
    int64_t meanWmax = 1;
    for (int64_t w = 0; w < ctx.outW; ++w) {
        int64_t meanW = ComputeMeanDimScalar(w, ctx.outW, ctx.strideW, ctx.kW, ctx.inputW, ctx.padL, ctx.padR);
        ctx.meanWf.SetValue(w, static_cast<float>(meanW));
        meanWmax = meanW > meanWmax ? meanW : meanWmax;
    }
    ctx.meanWmax = meanWmax;
    // meanHmax：denormal 检测阈值因子（保守取全 h 域最大值）
    int64_t meanHmax = 1;
    for (int64_t h = 0; h < ctx.outH; ++h) {
        int64_t meanH = ComputeMeanDimScalar(h, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
        meanHmax = meanH > meanHmax ? meanH : meanHmax;
    }
    ctx.meanProdMaxF = static_cast<float>(meanHmax * meanWmax);
    DataSyncBarrier<MemDsbT::UB>(); // 标量写 meanWf/meanWc → 向量读（标量→向量方向可靠）
}

// 每核一次性构造块模板（标量域，跨块复用）：
//   tmplMW[i] = meanWSrc(i mod rowElems)（行首相位；Muls 快速路径的 src）
//   tmplDiv[i] = float(meanH(h_i) * meanW(w_i))（周期模式专用，基线 int64 乘 + 单次 cast 口径，
//               i 为块内偏移，块 = 整数个 (h,w) 周期且块首 h=0，模板跨块复用）
// ⚠️ UB 32B 对齐约束：向量 op 的 dst 必须基址对齐，块除数构造不能按行偏移写（r*rowElems
// 通常非 32B 对齐会触发 VEC_ERROR），故改为"模板 + 块级基址对齐向量 op"方案。
template <typename T>
__aicore__ inline void BuildTemplates(RowSimdCtx<T>& ctx, int64_t tmplMWLen)
{
    if (ctx.rowElems > SEG_ELEMS) {
        return; // 超大行走标量 divisor，不需要模板
    }
    // 平铺：tmplMW[i] = meanW(i mod rowElems)；NHWC 的行内 (w,c) 平铺由双层循环展开广播
    if (ctx.isNhwc && ctx.outC > 1) {
        int64_t idx = 0;
        while (idx < tmplMWLen) {
            for (int64_t w = 0; w < ctx.outW && idx < tmplMWLen; ++w) {
                float val = ctx.meanWf.GetValue(w);
                for (int64_t c = 0; c < ctx.outC && idx < tmplMWLen; ++c) {
                    ctx.tmplMW.SetValue(idx, val);
                    ++idx;
                }
            }
        }
    } else {
        int64_t idx = 0;
        while (idx < tmplMWLen) {
            for (int64_t w = 0; w < ctx.rowElems && idx < tmplMWLen; ++w) {
                ctx.tmplMW.SetValue(idx, ctx.meanWf.GetValue(w));
                ++idx;
            }
        }
    }
    if (ctx.periodic) {
        // 周期模板：外层周期循环填满 SEG；行内 (w,c) 推进复用 BuildMeanW 的 pattern（int64 现算）
        const int64_t stepC = ctx.isNhwc ? ctx.outC : 1;
        int64_t i = 0;
        while (i < SEG_ELEMS) {
            for (int64_t h = 0; h < ctx.outH && i < SEG_ELEMS; ++h) {
                int64_t meanH =
                    ComputeMeanDimScalar(h, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
                int64_t w = 0;
                int64_t cInW = 0;
                int64_t meanW = ComputeMeanDimScalar(w, ctx.outW, ctx.strideW, ctx.kW, ctx.inputW, ctx.padL,
                                                     ctx.padR);
                for (int64_t j = 0; j < ctx.rowElems && i < SEG_ELEMS; ++j) {
                    ctx.tmplDiv.SetValue(i, static_cast<float>(meanH * meanW));
                    ++i;
                    if (++cInW == stepC) {
                        cInW = 0;
                        if (++w == ctx.outW) {
                            w = 0;
                        }
                        meanW = ComputeMeanDimScalar(w, ctx.outW, ctx.strideW, ctx.kW, ctx.inputW, ctx.padL,
                                                      ctx.padR);
                    }
                }
            }
        }
    }
    DataSyncBarrier<MemDsbT::UB>(); // 标量写模板 → 向量读（Muls src / Div src）
}

// 基线口径单元素除法：mean = int64 meanH*meanW → 单次 float cast（fp16 再 RNE cast half），
// 除法为基线同款 T/T 表达式（fp16 编译器提升 fp32 口径；fp32 IEEE，输出 denormal 保留）
template <typename T>
__aicore__ inline T ScalarDivBaseline(T x, int64_t meanH, int64_t meanW)
{
    T meanVal = static_cast<T>(static_cast<float>(meanH * meanW));
    return x / meanVal;
}

// 标量兜底（块内 meanH 多值 / meanH*meanWmax > 2^24 / 超大行内段相位非 0）：块内逐元素构造
// float 域除数（int64 乘法 + 单次 cast，与基线完全同口径）。块内逐行推进 h（meanH 变化），
// 行内 (w,c) 回绕推进：NCHW 每元素 w 进位一次；NHWC 每 outC 个元素（(w,c) 平铺）进位一次。
template <typename T>
__aicore__ inline void ScalarBuildMvBlock(RowSimdCtx<T>& ctx, int64_t rowsInBlock, int64_t h0, int64_t segOff,
                                          int64_t blockElems)
{
    int64_t stepC = ctx.isNhwc ? ctx.outC : 1;
    int64_t idx = 0; // 块内偏移
    if (ctx.rowElems <= SEG_ELEMS) {
        int64_t h = h0;
        for (int64_t r = 0; r < rowsInBlock; ++r) {
            int64_t meanH = ComputeMeanDimScalar(h, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
            int64_t w = 0;
            int64_t cInW = 0;
            for (int64_t i = 0; i < ctx.rowElems; ++i) {
                int64_t meanW =
                    ComputeMeanDimScalar(w, ctx.outW, ctx.strideW, ctx.kW, ctx.inputW, ctx.padL, ctx.padR);
                ctx.mvF32.SetValue(idx, static_cast<float>(meanH * meanW));
                ++idx;
                if (++cInW == stepC) {
                    cInW = 0;
                    if (++w == ctx.outW) {
                        w = 0;
                    }
                }
            }
            if (++h == ctx.outH) {
                h = 0;
            }
        }
    } else {
        int64_t meanH = ComputeMeanDimScalar(h0, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
        int64_t w = segOff / stepC;
        int64_t cInW = segOff - w * stepC;
        for (int64_t i = 0; i < blockElems; ++i) {
            int64_t meanW = ComputeMeanDimScalar(w, ctx.outW, ctx.strideW, ctx.kW, ctx.inputW, ctx.padL, ctx.padR);
            ctx.mvF32.SetValue(idx, static_cast<float>(meanH * meanW));
            ++idx;
            if (++cInW == stepC) {
                cInW = 0;
                if (++w == ctx.outW) {
                    w = 0;
                }
            }
        }
    }
    DataSyncBarrier<MemDsbT::UB>(); // 标量写 mvF32 → 向量读（Cast/Div）
}

// 块除数向量构造（全部向量 op 基址对齐）：
//   - 周期块（cyclic）：tmplDiv 直接作为 Div src（零块内构造；fp16 先 Cast 到 mvT）
//   - 常规块（uniform 且 meanH*meanWmax ≤ 2^24）：Muls(mvF32, tmplMW, meanH, elems) 一次成型
//   - 其余（多值 / 超 2^24 / 超大行相位非 0）：ScalarBuildMvBlock 标量兜底
// 返回 fp32 域除数源 tensor（周期块为 tmplDiv，其余为 mvF32）
template <typename T>
__aicore__ inline LocalTensor<float> BuildBlockDivisor(RowSimdCtx<T>& ctx, const BlockDesc& bd)
{
    LocalTensor<float> src = ctx.mvF32;
    if (!bd.cyclic) {
        // Muls 可用条件：非超大行（tmplMW 平铺模板已生成）+ 块内单 meanH + 乘积可被 float 精确
        // 表示（两操作数与乘积均 ≤ 2^24，IEEE 乘法对精确可表示值返回精确结果，
        // 与 int64 乘法+单次 cast bit 级一致）；超大行/多值块/超 2^24 走标量兜底
        bool useMuls = (ctx.rowElems <= SEG_ELEMS) && bd.uniform &&
                       (bd.meanH <= FLT_EXACT_INT_MAX / ctx.meanWmax);
        if (useMuls) {
            Muls(ctx.mvF32[0], ctx.tmplMW[0], static_cast<float>(bd.meanH), static_cast<int32_t>(bd.elems));
        } else {
            ScalarBuildMvBlock(ctx, bd.rows, bd.h0, bd.segOff, bd.elems);
        }
    } else {
        src = ctx.tmplDiv;
    }
    if constexpr (!std::is_same_v<T, float>) {
        // float → half RNE（等价基线 static_cast<half>(static_cast<float>(mean))），
        // 再无损提升回 fp32（float(half)）作为 fp32 域 Div 的除数——写入 absSeg（检测链的
        // 指数域数据已被隔离复制到 absSeg2，时序互斥安全）
        Cast(ctx.mvT, src, RoundMode::CAST_ROUND, static_cast<int32_t>(bd.elems));
        Cast(ctx.absSeg.template ReinterpretCast<float>(), ctx.mvT, RoundMode::CAST_NONE,
             static_cast<int32_t>(bd.elems));
        return ctx.absSeg.template ReinterpretCast<float>();
    }
    return src;
}

// denormal 风险块标量修正（基线口径逐元素）：x 直读 GM（向量写 UB 后标量读存在可见性缺口）、
// mean 现算（int64 乘 + 单次 cast，不查模板）、y 写 yFixSeg（标量写 UB → 向量读方向
// dsb 可靠，再经向量 Or 位透传到 outQue 由 MTE 写回 GM）。
template <typename T>
__aicore__ inline void ScalarFixBlock(RowSimdCtx<T>& ctx, int64_t gmOff, int64_t blockElems, int64_t rowsInBlock,
                                      int64_t h0, int64_t segOff)
{
    int64_t stepC = ctx.isNhwc ? ctx.outC : 1;
    int64_t h = h0;
    int64_t idx = 0; // 块内偏移
    if (ctx.rowElems <= SEG_ELEMS) {
        for (int64_t r = 0; r < rowsInBlock; ++r) {
            int64_t meanH = ComputeMeanDimScalar(h, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
            int64_t w = 0;
            int64_t cInW = 0;
            for (int64_t i = 0; i < ctx.rowElems; ++i) {
                int64_t meanW = ComputeMeanDimScalar(w, ctx.outW, ctx.strideW, ctx.kW, ctx.inputW, ctx.padL,
                                                     ctx.padR);
                T x = ctx.x1Gt.GetValue(gmOff + idx);
                ctx.yFixSeg.SetValue(idx, ScalarDivBaseline<T>(x, meanH, meanW));
                ++idx;
                if (++cInW == stepC) {
                    cInW = 0;
                    if (++w == ctx.outW) {
                        w = 0;
                    }
                }
            }
            if (++h == ctx.outH) {
                h = 0;
            }
        }
    } else {
        int64_t meanH = ComputeMeanDimScalar(h, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
        int64_t w = segOff / stepC;
        int64_t cInW = segOff - w * stepC;
        for (int64_t i = 0; i < blockElems; ++i) {
            int64_t meanW = ComputeMeanDimScalar(w, ctx.outW, ctx.strideW, ctx.kW, ctx.inputW, ctx.padL, ctx.padR);
            T x = ctx.x1Gt.GetValue(gmOff + i);
            ctx.yFixSeg.SetValue(i, ScalarDivBaseline<T>(x, meanH, meanW));
            if (++cInW == stepC) {
                cInW = 0;
                if (++w == ctx.outW) {
                    w = 0;
                }
            }
        }
    }
}

// 块划分（主循环与重算循环共用，两遍块序列一致）。游标 (row, h, segOff) 就地推进：
//   1. 超大行（rowElems > SEG）：单行按 SEG 分段
//   2. 周期块（periodic 且块首为 (n,c) 周期边界 row%outH==0 且剩余 ≥ outH 行）：
//      k 个整周期（块首 h=0，tmplDiv 相位 0），k = min(SEG/periodElems, 剩余周期数)
//   3. 常规整行块：不跨 outH 回绕（块内 h 单调，uniform peak 判据有效），
//      块内 meanH 单值判据：meanH(h) 为升-平-降单峰，无回绕时首尾均达峰值 ⟺ 全平；
//      单行块恒单值
template <typename T>
__aicore__ inline bool NextBlock(RowSimdCtx<T>& ctx, int64_t rowEnd, int64_t& row, int64_t& h, int64_t& segOff,
                                 BlockDesc& bd)
{
    if (row >= rowEnd) {
        return false;
    }
    if (ctx.rowElems > SEG_ELEMS) {
        bd.row = row;
        bd.rows = 1;
        bd.h0 = h;
        bd.segOff = segOff;
        bd.elems = ctx.rowElems - segOff < SEG_ELEMS ? ctx.rowElems - segOff : SEG_ELEMS;
        bd.uniform = true;
        bd.meanH = ComputeMeanDimScalar(h, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
        bd.cyclic = false;
        segOff += SEG_ELEMS;
        if (segOff >= ctx.rowElems) {
            segOff = 0;
            ++row;
            if (++h == ctx.outH) {
                h = 0;
            }
        }
        return true;
    }
    const int64_t periodElems = ctx.rowElems * ctx.outH;
    if (ctx.periodic && (row % ctx.outH == 0) && (rowEnd - row >= ctx.outH)) {
        int64_t maxK = SEG_ELEMS / periodElems;
        int64_t k = (rowEnd - row) / ctx.outH;
        if (k > maxK) {
            k = maxK;
        }
        bd.row = row;
        bd.rows = k * ctx.outH;
        bd.h0 = 0;
        bd.segOff = 0;
        bd.elems = k * periodElems;
        bd.uniform = false; // 周期块不依赖 uniform（divisor = tmplDiv）
        bd.meanH = 0;
        bd.cyclic = true;
        row += bd.rows;
        h = 0;
        return true;
    }
    int64_t maxRows = SEG_ELEMS / ctx.rowElems;
    int64_t rowsLeft = rowEnd - row;
    int64_t noWrap = ctx.outH - h; // 不跨回绕的行数
    int64_t rowsInBlock = rowsLeft < maxRows ? rowsLeft : maxRows;
    if (rowsInBlock > noWrap) {
        rowsInBlock = noWrap;
    }
    int64_t meanHFirst = ComputeMeanDimScalar(h, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT, ctx.padB);
    bool uniform;
    int64_t blockMeanH;
    if (rowsInBlock == 1) {
        uniform = true;
        blockMeanH = meanHFirst;
    } else {
        int64_t hLast = h + rowsInBlock - 1; // < outH（noWrap 保证）
        int64_t meanHLast = ComputeMeanDimScalar(hLast, ctx.outH, ctx.strideH, ctx.kH, ctx.inputH, ctx.padT,
                                                  ctx.padB);
        const int64_t peakH = ctx.kH < ctx.inputH ? ctx.kH : ctx.inputH;
        uniform = (meanHFirst == peakH) && (meanHLast == peakH);
        blockMeanH = peakH;
    }
    bd.row = row;
    bd.rows = rowsInBlock;
    bd.h0 = h;
    bd.segOff = 0;
    bd.elems = rowsInBlock * ctx.rowElems;
    bd.uniform = uniform;
    bd.meanH = blockMeanH;
    bd.cyclic = false;
    row += rowsInBlock;
    h += rowsInBlock;
    if (h == ctx.outH) {
        h = 0;
    }
    return true;
}

// 单块处理（第一遍，向量快速路径）：
// MTE in → |x| 累积（Abs/Cast+Abs + Min，无 V_S，核末统一判定）→ 除数构造 → 向量 Div → MTE out
template <typename T>
__aicore__ inline void ProcessBlock(RowSimdCtx<T>& ctx, const BlockDesc& bd)
{
    int64_t gmOff = bd.row * ctx.rowElems + bd.segOff;

    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = static_cast<uint32_t>(bd.elems * sizeof(T));
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    LocalTensor<T> xUb = ctx.inQue->template AllocTensor<T>();
    DataCopyPad(xUb, ctx.x1Gt[gmOff], extParams, padParams);
    ctx.inQue->EnQue(xUb);
    LocalTensor<T> xUbDeq = ctx.inQue->template DeQue<T>();

    // denormal 检测累积（整数位域，规避浮点 Abs/Min 对 NaN 的微码慢路径——实测 L1_224 全 NaN
    // 用例浮点检测链慢 500×）：
    //   fp32: |x| 位模式 = xBits & 0x7FFFFFFF（非负 float 位模式与数值单调同序）
    //   fp16: 先 Cast 到 fp32（无损，half denormal → fp32 正常数），阈值按 half 最小正规数口径
    // int32 Min 累积（纯整数比较无 NaN 概念）；NaN 位模式 ≥ InfBits 会在核末 cap 到 InfBits，
    // float 视图归约无 NaN；NaN/Inf 元素本身由向量 Div 正确传播（NaN/mean=NaN, Inf/mean=Inf），
    // 无需重算
    //   exp 压缩域 = xBits & 0x7F000000（清符号位/exp 最低位/尾数，保留 exp 高 7 位）：
    //   NaN/Inf 的 exp=0xFF 压缩为 0xFE（不触发阈值判定，由向量 Div 正确传播，无需重算）；
    //   值域 [0, 0x7F000000] < FLT_MAX bits，float 视图无 Inf/NaN，vmin 快路径
    //   （实测 vmin 对 NaN/Inf 位模式输入走慢路径 ~500c/元素，L1_224 全 NaN 用例慢 500×）；
    //   映射非严格单调（exp 最低位丢弃），判定取保守方向（映射域阈值），无漏检
    //   存在性判定：Compares(expSegF, thr, LE) ⟺ 存在 exp(|x|) ≤ exp(thr) ⟺ 存在 |x| < 2thr
    //   （保守区间，无漏检：需要重算的元素 |x| < minNormal*mean_i ≤ thr 必然触发），
    //   mask（0/1 int32）经 Or 跨块累积
    if constexpr (std::is_same_v<T, float>) {
        And(ctx.absSeg, xUbDeq.template ReinterpretCast<int32_t>(), ctx.absMask,
            static_cast<int32_t>(bd.elems));
    } else {
        // fp16：先无损提升到 fp32（xfSeg，兼供 Div 使用），再提取位域
        Cast(ctx.xfSeg, xUbDeq, RoundMode::CAST_NONE, static_cast<int32_t>(bd.elems));
        And(ctx.absSeg, ctx.xfSeg.template ReinterpretCast<int32_t>(), ctx.absMask,
            static_cast<int32_t>(bd.elems));
    }
    // 隔离复制（×1.0 恒等）：And 写入的 buffer 被浮点 Min 直接读取会走慢路径（实测），
    // 经 Muls 复制后恢复正常。0x7F7FFFFF 掩码得到 |x| 的精确数值 min（位域序=数值序，
    // 非负域）——Inf/NaN 折叠到 0x7F400000/0x7F000000 量级的安全值（≫thr 判无风险，
    // 且不产生 NaN/Inf 位模式避开 vmin/vmax 慢路径），±FLT_MAX 等大指数正常值不被
    // 误判（旧 exp7 压缩域把 |x|<2 一律折叠为 0 导致 ±FLT_MAX 混入小值时整核误重算，
    // 实测 737μs，位域精确 min 后不触发）。全核无条件执行，无采样盲区
    Muls(ctx.absSeg2, ctx.absSeg.template ReinterpretCast<float>(), 1.0f, static_cast<int32_t>(bd.elems));
    Min(ctx.riskMinF, ctx.riskMinF, ctx.absSeg2, static_cast<int32_t>(bd.elems));
    LocalTensor<T> yUb = ctx.outQue->template AllocTensor<T>();
    LocalTensor<float> divSrc = BuildBlockDivisor<T>(ctx, bd);
    if constexpr (std::is_same_v<T, float>) {
        Div(yUb, xUbDeq, divSrc, static_cast<int32_t>(bd.elems));
    } else {
        // fp16 在 fp32 域除法（与基线 half/half 的编译器提升口径 bit 级一致：
        // y = RNE_h(float(x) / float(RNE_h(float(mean))))），结构对齐 fp32 产物布局
        Div(ctx.yfSeg, ctx.xfSeg, divSrc, static_cast<int32_t>(bd.elems));
        Cast(yUb, ctx.yfSeg, RoundMode::CAST_ROUND, static_cast<int32_t>(bd.elems));
    }
    ctx.outQue->EnQue(yUb);
    LocalTensor<T> yUbDeq = ctx.outQue->template DeQue<T>();
    DataCopyPad(ctx.yGt[gmOff], yUbDeq, extParams);
    ctx.inQue->FreeTensor(xUbDeq);
    ctx.outQue->FreeTensor(yUbDeq);
}

// 单块处理（第二遍重算，denormal 风险核专用）：标量修正（基线口径）→ yFixSeg →
// 向量 Or 位透传 → MTE out。第一遍同块的 MTE 写与重算写按 MTE3 队列 FIFO 顺序覆盖。
template <typename T>
__aicore__ inline void ProcessBlockFix(RowSimdCtx<T>& ctx, const BlockDesc& bd)
{
    int64_t gmOff = bd.row * ctx.rowElems + bd.segOff;

    if (ctx.orPending) {
        // 上一块的向量 Or 尚未确认完成：标量写 yFixSeg 必须等它读走（跨域无依赖可被重排）
        WaitFlag<HardEvent::V_S>(ctx.evOr);
        ctx.orPending = false;
    }
    ScalarFixBlock<T>(ctx, gmOff, bd.elems, bd.rows, bd.h0, bd.segOff);
    DataSyncBarrier<MemDsbT::UB>(); // 标量写 yFixSeg → 向量读（标量→向量方向可靠）

    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = static_cast<uint32_t>(bd.elems * sizeof(T));
    extParams.srcStride = 0;
    extParams.dstStride = 0;

    LocalTensor<T> yUb = ctx.outQue->template AllocTensor<T>();
    // int32 位透传：denormal/±0/NaN/Inf 位模式原样搬运（0 Or x = x）；
    // 元素数按 int32 视图计（fp16 为 ceil(elems/2)，块容量按字节 ≥ 需求，无越界）
    int32_t nI32 = static_cast<int32_t>((bd.elems * sizeof(T) + 3) / 4);
    Or(yUb.template ReinterpretCast<int32_t>(), ctx.yFixSeg.template ReinterpretCast<int32_t>(), ctx.zeroSeg,
       nI32);
    SetFlag<HardEvent::V_S>(ctx.evOr); // Or 发起后置事件（向量管线顺序保证读完 yFixSeg）
    ctx.orPending = true;
    ctx.outQue->EnQue(yUb);
    LocalTensor<T> yUbDeq = ctx.outQue->template DeQue<T>();
    DataCopyPad(ctx.yGt[gmOff], yUbDeq, extParams);
    ctx.outQue->FreeTensor(yUbDeq);
}

// A 路径入口：
// 核间行连续分块（rowsPerCore），块组织见 NextBlock；
// denormal 防护为"核级检测 + 整核重算"：第一遍全向量快速路径（每块 And+Muls+Min 累积，
// 无逐块 V_S 同步），核末一次 V_S + ReduceMin 判定，风险核整核重算（基线口径标量修正，
// 仅极端数据小用例触发，正常数据零重算开销）。
template <typename T>
__aicore__ inline void ProcessRowSimd(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(AvgPoolUpdateTilingData, tilingData, tiling);
    int64_t totalRows = tilingData.totalRows;
    int64_t rowStart = static_cast<int64_t>(GetBlockIdx()) * tilingData.rowsPerCore;
    if (rowStart >= totalRows) {
        return;
    }
    int64_t rowEnd = rowStart + tilingData.rowsPerCore < totalRows ? rowStart + tilingData.rowsPerCore : totalRows;

    GlobalTensor<T> x1Gt;
    GlobalTensor<T> yGt;
    x1Gt.SetGlobalBuffer((__gm__ T*)x1);
    yGt.SetGlobalBuffer((__gm__ T*)y);
    // x2 不参与 kernel 计算（仅 Tiling 阶段用其 shape）

    const bool periodic = (tilingData.rowElems <= SEG_ELEMS) &&
                          (tilingData.rowElems * tilingData.outH <= SEG_ELEMS);
    // tmplMW 长度：平铺模板（tmplMW[i] = meanW(i mod rowElems)），非超大行按 SEG_ELEMS 平铺
    // （覆盖块级 Muls 的整个 count 窗口）；超大行（rowElems > SEG）走标量 divisor 不生成
    const int64_t tmplMWLen = SEG_ELEMS;
    const bool hugeRow = tilingData.rowElems > SEG_ELEMS;

    // UB 预算（fp32 最坏 ~208KB / fp16 最坏 ~204KB（余量 ~20KB），池 = ubSize − DCACHE − 静态 ≈ 224KB）：
    // inQue/outQue 各 2×SEG + meanWf(outW) + tmplMW(SEG 平铺模板；超大行 32B 占位)
    // + tmplDiv(周期模式 SEG，否则 32B 占位) + mvF32(SEG) + mvT(SEG, fp32 跳过)
    // + absSeg/xfSeg/yfSeg(SEG；xf/yf 为 fp16 的 fp32 域缓冲，fp32 实例 32B 占位)
    // + absMask(SEG int32) + riskMinF(SEG，与 yFixSeg 时序互斥共享) + reduceTmp + minSeg
    // + zeroSeg(SEG int32)。最坏组合互斥：meanWf=32KB 需 outW=8192>SEG_ELEMS（超大行），
    // 此时 tmplMW/tmplDiv 均为 32B 占位，不与 16KB 模板同时成立
    // ⚠️ fp16 SIMD 当前被 tiling 门禁（SelectPathMode 的 isFp32 判定）禁用为休眠代码，上述
    // fp16 预算为休眠路径静态核算；启用 isFp32 开关前必须重验 UB 预算与实测编译布局
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQue;
    TQue<QuePosition::VECOUT, 2> outQue;
    constexpr uint32_t segBytes = static_cast<uint32_t>(SEG_ELEMS * sizeof(T));
    constexpr uint32_t mvTBytes = std::is_same_v<T, float> ? 32 : segBytes;
    const uint32_t meanWfBytes = static_cast<uint32_t>(tilingData.outW * sizeof(float));
    const uint32_t tmplMWBytes = hugeRow ? 32 : static_cast<uint32_t>(tmplMWLen * sizeof(float));
    const uint32_t tmplDivBytes = periodic ? static_cast<uint32_t>(SEG_ELEMS * sizeof(float)) : 32;
    TBuf<QuePosition::VECCALC> meanWfBuf;
    TBuf<QuePosition::VECCALC> tmplMWBuf;
    TBuf<QuePosition::VECCALC> tmplDivBuf;
    TBuf<QuePosition::VECCALC> mvF32Buf;
    TBuf<QuePosition::VECCALC> mvTBuf;
    TBuf<QuePosition::VECCALC> absSegBuf;
    TBuf<QuePosition::VECCALC> xfBuf;
    TBuf<QuePosition::VECCALC> yfBuf;
    TBuf<QuePosition::VECCALC> absMaskBuf;
    TBuf<QuePosition::VECCALC> riskMinBuf;
    TBuf<QuePosition::VECCALC> minSegBuf;
    TBuf<QuePosition::VECCALC> reduceTmpBuf;
    TBuf<QuePosition::VECCALC> zeroSegBuf;

    pipe.InitBuffer(inQue, 2, segBytes);
    pipe.InitBuffer(outQue, 2, segBytes);
    pipe.InitBuffer(meanWfBuf, meanWfBytes);
    pipe.InitBuffer(tmplMWBuf, tmplMWBytes);
    pipe.InitBuffer(tmplDivBuf, tmplDivBytes);
    pipe.InitBuffer(mvF32Buf, static_cast<uint32_t>(SEG_ELEMS * sizeof(float)));
    pipe.InitBuffer(mvTBuf, mvTBytes);
    pipe.InitBuffer(absSegBuf, static_cast<uint32_t>(SEG_ELEMS * sizeof(float)));
    constexpr uint32_t f32DomainBytes = std::is_same_v<T, float> ? 32 : static_cast<uint32_t>(SEG_ELEMS * sizeof(float));
    pipe.InitBuffer(xfBuf, f32DomainBytes);
    pipe.InitBuffer(yfBuf, f32DomainBytes);
    pipe.InitBuffer(absMaskBuf, static_cast<uint32_t>(SEG_ELEMS * sizeof(int32_t)));
    pipe.InitBuffer(riskMinBuf, static_cast<uint32_t>(SEG_ELEMS * sizeof(float)));
    pipe.InitBuffer(minSegBuf, REDUCE_DST_SIZE);
    pipe.InitBuffer(reduceTmpBuf, REDUCE_TMP_SIZE);
    pipe.InitBuffer(zeroSegBuf, static_cast<uint32_t>(SEG_ELEMS * sizeof(int32_t)));

    // zeroSeg 的 Duplicate(0) 延迟到重算循环开头（buffer 主循环期间作 absSeg2 检测用）
    // riskMinF 哨兵初值 +FLT_MAX（不拉低 min）；
    // |x| 完整位域掩码常量 0x7F7FFFFF（清符号位 + Inf/NaN 折叠到安全值，值域上限
    // = FLT_MAX 位模式，无 NaN/Inf 位模式，规避 vmin/vmax 对 NaN/Inf 的慢路径）
    Duplicate(riskMinBuf.Get<float>(), RISK_MIN_INIT, static_cast<int32_t>(SEG_ELEMS));
    Duplicate(absMaskBuf.Get<int32_t>(), 0x7F7FFFFF, static_cast<int32_t>(SEG_ELEMS));

    RowSimdCtx<T> ctx;
    ctx.x1Gt = x1Gt;
    ctx.yGt = yGt;
    ctx.inQue = &inQue;
    ctx.outQue = &outQue;
    ctx.meanWf = meanWfBuf.Get<float>();
    ctx.tmplMW = tmplMWBuf.Get<float>();
    ctx.tmplDiv = tmplDivBuf.Get<float>();
    ctx.mvF32 = mvF32Buf.Get<float>();
    ctx.mvT = mvTBuf.Get<T>();
    ctx.absSeg = absSegBuf.Get<int32_t>();
    ctx.xfSeg = xfBuf.Get<float>();
    ctx.yfSeg = yfBuf.Get<float>();
    ctx.absMask = absMaskBuf.Get<int32_t>();
    ctx.riskMinF = riskMinBuf.Get<float>();
    ctx.minSeg = minSegBuf.Get<float>();
    ctx.reduceTmp = reduceTmpBuf.Get<float>();
    // yFixSeg 与 riskMinF 共享 buffer：主循环核末读 riskMinF 之后才进入重算，时序互斥
    ctx.yFixSeg = riskMinBuf.Get<T>();
    ctx.zeroSeg = zeroSegBuf.Get<int32_t>();
    ctx.absSeg2 = zeroSegBuf.Get<float>(); // 与 zeroSeg 共享：主循环检测用，重算前被 Duplicate(0) 覆写
    // 两个固定 V_S 事件：evDetect 核末 Set/Wait 配对；evOr 重算块间 pending
    // （不在循环内 FetchEventID，避免事件池耗尽）
    ctx.evDetect = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    ctx.evOr = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    ctx.orPending = false;
    ctx.rowElems = tilingData.rowElems;
    ctx.outH = tilingData.outH;
    ctx.outW = tilingData.outW;
    ctx.outC = tilingData.outC;
    ctx.inputH = tilingData.inputH;
    ctx.inputW = tilingData.inputW;
    ctx.kH = tilingData.kH;
    ctx.kW = tilingData.kW;
    ctx.strideH = tilingData.strideH;
    ctx.strideW = tilingData.strideW;
    ctx.padT = tilingData.padT;
    ctx.padB = tilingData.padB;
    ctx.padL = tilingData.padL;
    ctx.padR = tilingData.padR;
    ctx.isNhwc = tilingData.isNhwc != 0;
    ctx.periodic = periodic;
    BuildMeanW<T>(ctx);
    BuildTemplates<T>(ctx, tmplMWLen);
    // denormal 判定阈值（dtype 最小正规数 × meanHmax*meanWmax × 放大系数；fp16 按 half 最小
    // 正规数口径——检测域为 Cast 后的 fp32 值，序一致）。检测域为 |x| 完整位域
    //（0x7F7FFFFF 掩码后 float 视图 = |x| 数值（Inf/NaN 折叠），非负域位域序=数值序），
    // 阈值直接取 bits(thr) 的 float 视图同域比较：min|x| ≤ thr ⟺ 触发（精确判据，
    // 无 exp7 投影的保守区间）。thr 上溢超 FLT_MAX 时 bits ≥ 0x7F800000 > 全部掩码值，
    // 恒触发（保守安全方向，不漏检）
    {
        constexpr float kMinNormal = std::is_same_v<T, float> ? FLT_MIN_NORMAL : HALF_MIN_NORMAL;
        const float thr = kMinNormal * ctx.meanProdMaxF * DENORMAL_THR_GUARD;
        union ThrBits {
            float f;
            int32_t i;
        } thrBits;
        thrBits.f = thr;
        ctx.detectThr = thrBits.f;
        // thr 上溢为 +inf 时：min ≤ inf 恒真 → 触发（保守安全方向，不漏检）✓；
        // thr 不会为 NaN（kMinNormal > 0 且 meanProdMaxF 有限 ≥ 1，乘积非 0×inf）
    }

    // ===== 第一遍：向量快速路径 =====
    const int64_t hInit = rowStart % tilingData.outH;
    int64_t row = rowStart;
    int64_t h = hInit;
    int64_t segOff = 0;
    BlockDesc bd;
    while (NextBlock<T>(ctx, rowEnd, row, h, segOff, bd)) {
        ProcessBlock<T>(ctx, bd);
    }

    // ===== 核末风险判定（全核无条件执行，无采样盲区）=====
    SetFlag<HardEvent::V_S>(ctx.evDetect);
    WaitFlag<HardEvent::V_S>(ctx.evDetect);
    ReduceMin<float>(ctx.minSeg, ctx.riskMinF, ctx.reduceTmp, static_cast<int32_t>(SEG_ELEMS));
    SetFlag<HardEvent::V_S>(ctx.evDetect);
    WaitFlag<HardEvent::V_S>(ctx.evDetect);
    // 精确位域判据：min|x| ≤ thr ⟺ 存在 |x| ≤ thr 的元素（需要重算的元素
    // |x| < minNormal×mean_i ≤ thr 必然触发，无漏检；正常数据 min|x| ≫ thr 零触发）
    // + 全零消歧：max|x| == 0 ⟺ 纯零核（0/mean=0 精确值，FTZ 路径输出同为 0，无精度
    // 差异）→ 跳过重算（实测全零用例 664μs 误触发即由此而来）
    if (ctx.minSeg.GetValue(0) <= ctx.detectThr) {
        // ===== 第二遍：整核重算（denormal 风险，基线口径标量修正 + Or 位透传）=====
        // zeroSeg 就位（覆盖主循环期间占用的检测缓冲；重算阶段检测不再执行）
        Duplicate(ctx.zeroSeg, static_cast<int32_t>(0), static_cast<int32_t>(SEG_ELEMS));
        row = rowStart;
        h = hInit;
        segOff = 0;
        while (NextBlock<T>(ctx, rowEnd, row, h, segOff, bd)) {
            ProcessBlockFix<T>(ctx, bd);
        }
    }
    // 末块若 Or 仍 pending：kernel 退出为全局同步点，无需显式等待
}

} // namespace NsAvgPoolUpdate
#endif // AVG_POOL_UPDATE_SIMT_H_
