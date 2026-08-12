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
 * \file avg_pool1d_simt.h
 * \brief SIMT kernel implementation for avg_pool1d (MDE §5)
 *
 * Architecture:
 *   Process() — Top-level entry, allocates UB for UintDiv params, launches VF
 *   OpAvgPool1DSimtKernel() — VF kernel, Grid-Stride loop over output elements
 *   ProcessOneElement() — Per-element computation: index decomposition, window
 *                         accumulation (float32), divide by divisor, write output
 */

/* ===========================================================================
 * 【文件整体说明】
 *
 * 本文件实现 avg_pool1d（一维平均池化）算子的 SIMT Kernel 核心计算逻辑。
 *
 * 什么是 SIMT？
 *   SIMT（Single Instruction, Multiple Threads，单指令多线程）是 NPU 上的一种
 *   并行计算模式。与 CPU 的多线程不同，SIMT 模式下：
 *   - 一条指令同时驱动多个线程执行相同的操作（但处理不同的数据）
 *   - 类似于 GPU 的 CUDA 编程模型
 *   在 AscendC 中，SIMT 通过 VF（Vector Function，向量函数）来实现：
 *   用 asc_vf_call 启动一个 VF，VF 内部有大量线程并行执行。
 *
 * 什么是 Grid-Stride？
 *   Grid-Stride（网格步进）是一种经典的数据并行循环模式：
 *   - 数据被分成很多份，由多个线程块（block）处理
 *   - 每个线程处理数据的一个起始位置，然后以"总线程数"为步长循环处理后续数据
 *   - 当数据量远大于线程数时，每个线程会处理多个数据元素
 *   公式：for (idx = 起始; idx < 总数; idx += 总线程数) { 处理 idx }
 *   好处：自动负载均衡——无论数据总量是多少，所有线程的工作量大致相等。
 *
 * 与 Tiling 的关系：
 *   - Tiling（在 tiling.cpp 中实现）：在 CPU 上运行，计算切分参数（核数、UB 大小等），
 *     把参数打包成 TilingData 传给 kernel
 *   - Kernel（本文件）：在 NPU 上运行，接收 TilingData 参数，执行实际计算
 *   简单理解：Tiling 决定"怎么切"，Kernel 执行"怎么算"
 *
 * 本文件的函数调用层次：
 *   Process()                          ← 顶层入口（CPU 侧调用）
 *     ├── 分配 UB、预计算 UintDiv 参数
 *     ├── DataSyncBarrier              ← 同步 UB 写入
 *     └── asc_vf_call(OpAvgPool1DSimtKernel)  ← 启动 VF（多线程并行）
 *           └── OpAvgPool1DSimtKernel()        ← VF kernel（Grid-Stride 循环）
 *                 └── ProcessOneElement()      ← 单元素计算（每个线程调用）
 * ===========================================================================
 */

#ifndef AVG_POOL1D_SIMT_H
#define AVG_POOL1D_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/math_functions.h"
#include "simt_api/asc_fp16.h"
#include "avg_pool1d_tiling_data.h"
#include "avg_pool1d_tiling_key.h"

namespace NsAvgPool1D {
using namespace AscendC;

// VF 线程数，编译期常量（MDE §2.2）
// THREAD_NUM：每个 VF（向量函数）启动的线程数量。
//   1024 个线程同时执行，每个线程独立处理一个或多个输出元素（通过 Grid-Stride 循环）。
//   这个值在编译期固定，不可在运行时修改。
//   线程数越大，并行度越高，但也受硬件资源限制（寄存器、UB 等）。
static constexpr uint32_t THREAD_NUM = 1024;

/*!
 * \brief 单个输出元素的计算逻辑——这是整个算子最核心的函数（MDE §5.2）。
 *
 * 作用：
 *   给定一个输出元素的线性索引 idx，计算该元素的值并写入输出张量 y_gm。
 *   计算流程：索引分解 → 窗口范围计算 → 顺序累加 → 除以 divisor → 写回结果。
 *
 * \tparam T 输入/输出数据类型（float 或 half/float16）
 *
 * \param idx 输出元素的线性索引（0 到 totalOutputElements-1）
 * \param L 输入长度（每个池化序列的长度）
 * \param ksize 池化窗口大小
 * \param strides 池化步长
 * \param pad_left 左侧 padding
 * \param pad_right 右侧 padding
 * \param count_include_pad 除数是否包含 padding（0 或 1）
 * \param lOut 输出长度（每个序列的输出元素数，用于索引分解）
 * \param magic UintDiv 快除法的 magic number（预计算）
 * \param shift UintDiv 快除法的移位值（预计算）
 * \param x_gm 输入张量的全局内存指针
 * \param y_gm 输出张量的全局内存指针
 */
template <typename T>
__simt_callee__ inline void ProcessOneElement(
    uint32_t idx, int64_t L, int32_t ksize, int32_t strides,
    int32_t pad_left, int32_t pad_right, int32_t count_include_pad,
    uint32_t lOut, uint32_t magic, uint32_t shift,
    __gm__ T* x_gm, __gm__ T* y_gm)
{
    /* ── 第 1 步：索引分解 ──
     *
     * 为什么需要把 idx 拆成 (n_c_idx, w)？
     *   输出张量的形状是 (NC, L_out)，但在内存中是按一维线性排列的。
     *   idx 是输出元素在一维内存中的线性索引（0, 1, 2, ...）。
     *   要计算池化，我们需要知道这个元素对应哪个"池化序列"（n_c_idx）
     *   以及该序列中的第几个输出位置（w）。
     *
     *   例如：NC=6, L_out=5，总输出 = 30 个元素
     *   idx=12 → n_c_idx = 12 / 5 = 2（第 2 个序列），w = 12 % 5 = 2（第 2 个输出位置）
     *
     * UintDiv 快除法是什么？
     *   n_c_idx = idx / lOut，这需要一个整数除法。
     *   在 NPU 硬件上，整数除法很慢（需要几十个周期），而乘法+移位很快。
     *   UintDiv 利用预计算的 magic number 和 shift 值，用"乘法 + 移位"替代除法：
     *     商 ≈ (被除数 * magic) >> shift
     *   这样把慢除法变成快乘法，大幅提升性能。
     *   magic 和 shift 是在 Process() 中通过 GetUintDivMagicAndShift 预计算的。
     */
    uint32_t n_c_idx = Simt::UintDiv<uint32_t>(idx, magic, shift);  // idx / lOut（快除法）
    uint32_t w = idx - n_c_idx * lOut;  // idx % lOut（用"减法"替代取模：余数 = 被除数 - 商 * 除数）

    /* ── 第 2 步：计算输入基址 ──
     *
     * 每个池化序列在输入张量中是连续排列的，第 n_c_idx 个序列的起始地址：
     *   input_base = n_c_idx * L
     * 例如：第 2 个序列（n_c_idx=2），L=10，则该序列的数据在 x_gm[20] ~ x_gm[29]
     */
    int64_t input_base = static_cast<int64_t>(n_c_idx) * L;

    /* ── 第 3 步：计算窗口范围 [start, end) ──
     *
     * 窗口范围决定了要从输入中读取哪些元素来计算平均值。
     *
     * 初始计算：
     *   start = strides * w        （窗口起始位置 = 步长 * 输出索引）
     *   end = start + ksize        （窗口结束位置 = 起始 + 窗口大小）
     *
     * 这里的坐标是"虚拟 padding 坐标系"：
     *   假设输入长度 L=10，pad_left=2，pad_right=1
     *   虚拟序列（含 padding）：[0, 0, x0, x1, ..., x9, 0]（共 L+pad_left+pad_right=13 个位置）
     *   虚拟坐标 0,1 对应左 padding，2~11 对应真实数据 x0~x9，12 对应右 padding
     *   start/end 都是在这个虚拟坐标系中计算的
     *
     * count_include_pad 分支的区别：
     *   - count_include_pad != 0（包含 padding）：
     *       除数 = 窗口大小 ksize（窗口内的所有位置，包括 padding 的零）
     *       窗口右边界不能超过"虚拟序列总长度"（L + pad_left + pad_right）
     *       → 只裁剪超出虚拟序列的部分
     *
     *   - count_include_pad == 0（不包含 padding）：
     *       除数 = 窗口中真实数据的个数（不含 padding）
     *       窗口左边界不能小于 pad_left（即不能进入左 padding 区）
     *       窗口右边界不能超过 L + pad_left（即不能进入右 padding 区）
     *       → 裁剪掉窗口内落在 padding 区域的部分，除数 = 裁剪后的窗口宽度
     *
     * divisor 的含义：
     *   除数 = end - start（窗口有效宽度），用于计算平均值 = sum / divisor。
     *   - count_include_pad=true：divisor = 窗口大小（含 padding 零）
     *   - count_include_pad=false：divisor = 窗口中真实数据的个数
     */
    int32_t start = strides * static_cast<int32_t>(w);  // 窗口起始位置（虚拟坐标）
    int32_t end = start + ksize;                        // 窗口结束位置（虚拟坐标）
    if (count_include_pad != 0) {
        // 包含 padding 模式：窗口右边界不超过虚拟序列总长度
        int32_t paddedLen = static_cast<int32_t>(L) + pad_left + pad_right;
        if (end > paddedLen) { end = paddedLen; }
    } else {
        // 不包含 padding 模式：裁剪掉窗口中落在 padding 区域的部分
        // 左边界不能小于 pad_left（即不能进入左 padding 区）
        if (start < pad_left) { start = pad_left; }
        // 右边界不能超过 L + pad_left（即不能进入右 padding 区）
        int32_t validEnd = static_cast<int32_t>(L) + pad_left;
        if (end > validEnd) { end = validEnd; }
    }
    // divisor = 窗口有效宽度（用于计算平均值）
    int32_t divisor = end - start;
    // 为什么 divisor 可能为 0？保护措施是什么？
    //   在极端参数组合下（如 ksize=1 但 start==end），窗口有效宽度可能为 0 甚至负数。
    //   除以 0 会导致硬件异常（除零错误），所以必须保护：divisor <= 0 时设为 1。
    //   此时 sum 通常也是 0（窗口内没有有效数据），结果 0/1 = 0，是合理的。
    if (divisor <= 0) {
        divisor = 1;
    }

    /* ── 第 4 步：窗口内顺序累加（float32 精度，MDE §1.3）──
     *
     * 为什么用 float32 累加？
     *   即使输入/输出是 float16，累加也用 float32。
     *   原因：float16 的精度只有约 3 位有效十进制数字，多次累加会产生严重的
     *   舍入误差（误差累积放大）。float32 有约 7 位有效数字，累加精度更好。
     *   这是一种常见的精度优化策略："低精度存储、高精度计算"。
     *
     * 虚拟 padding 是什么意思？
     *   padding 区域在物理内存中并不存在（不会真正分配内存填零），
     *   而是通过"条件判断"来模拟：如果 real_idx 落在 [0, L) 范围内，
     *   说明是真实数据，读取并累加；否则（落在 padding 区域），相当于加 0，跳过即可。
     *   这样避免了真正分配和填充 padding 内存，节省了内存和时间。
     *
     * 索引转换：
     *   real_idx = i - pad_left
     *   i 是虚拟坐标，减去 pad_left 得到真实数据坐标。
     *   例如 pad_left=2，i=2 → real_idx=0（第一个真实数据）
     *            pad_left=2，i=0 → real_idx=-2（左 padding，跳过）
     */
    float sum = 0.0f;
    for (int32_t i = start; i < end; i++) {
        // 将虚拟坐标转换为真实数据坐标
        int32_t real_idx = i - pad_left;
        // 只累加有效范围内的真实数据（跳过 padding 区域，相当于加 0）
        if (real_idx >= 0 && real_idx < static_cast<int32_t>(L)) {
            if constexpr (std::is_same_v<T, half>) {
                // float16 输入：先转 float32 再累加（保证累加精度）
                sum += __half2float(x_gm[input_base + real_idx]);
            } else {
                // float32 输入：直接累加
                sum += x_gm[input_base + real_idx];
            }
        }
        // 如果 real_idx 落在 padding 区域（< 0 或 >= L），不执行任何操作，
        // 相当于 sum += 0（虚拟 padding 的零值）
    }

    /* ── 第 5 步：除以 divisor 并写回（MDE §5.2）──
     *
     * 计算平均值 = 窗口元素之和 / divisor，然后写入输出张量。
     * 如果输出类型是 float16，需要将 float32 结果转回 float16 再写入。
     */
    float result = sum / static_cast<float>(divisor);
    if constexpr (std::is_same_v<T, half>) {
        // float16 输出：float32 结果转回 float16 再写入
        y_gm[idx] = __float2half(result);
    } else {
        // float32 输出：直接写入
        y_gm[idx] = result;
    }
}

/*!
 * \brief VF kernel for avg_pool1d — Grid-Stride loop (MDE §5.2)
 *        线程独立处理输出元素，无 warp 级协作
 * \tparam T  Input/output type (float or half)
 */
template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM)
inline void OpAvgPool1DSimtKernel(
    int64_t totalOutputElements, int64_t L,
    int32_t ksize, int32_t strides,
    int32_t pad_left, int32_t pad_right,
    int32_t count_include_pad,
    __gm__ T* x_gm, __gm__ T* y_gm,
    __ubuf__ uint32_t* uintDivUB)
{
    /* ── 从 UB 读取 UintDiv 参数 ──
     *
     * magic/shift/lOut 这三个参数是在 Process() 中预计算并写入 UB 的。
     * VF kernel 启动后从 UB 读取它们，传递给 ProcessOneElement 使用。
     * 为什么不直接作为函数参数传递？
     *   因为 SIMT VF 的参数传递有限制——不能传递数组/结构体指针。
     *   而 TilingData 指针不能直接传给 VF，所以通过 UB 中转。
     */
    const uint32_t lOut = uintDivUB[0];   // 输出长度 L_out
    const uint32_t magic = uintDivUB[1];  // UintDiv magic number
    const uint32_t shift = uintDivUB[2];  // UintDiv shift 值

    /* ── Grid-Stride 循环遍历输出元素 ──
     *
     * Grid-Stride 循环的含义：
     *   这是 SIMT 并行计算的经典模式。每个线程从不同的起始位置开始，
     *   以"总线程数"为步长循环处理所有输出元素。
     *
     * blockIdx.x / blockDim.x / threadIdx.x 分别是什么？
     *   - blockIdx.x：当前线程块（block）的索引。线程块是线程的分组，
     *     一个 VF 启动多个 block。例如 block 0, 1, 2, ...
     *   - blockDim.x：每个线程块中的线程数。这里 = THREAD_NUM = 1024
     *   - threadIdx.x：当前线程在所在 block 中的索引。例如 0, 1, 2, ..., 1023
     *
     *   全局线程索引 = blockIdx.x * blockDim.x + threadIdx.x
     *   例如：block 2, thread 5 → 全局索引 = 2 * 1024 + 5 = 2053
     *
     * 循环的步进公式含义：
     *   - 起始：idx = blockIdx.x * blockDim.x + threadIdx.x（每个线程的起始位置不同）
     *   - 条件：idx < totalOutputElements（处理完所有输出元素才停止）
     *   - 步进：idx += blockDim.x * gridDim.x（每次跳过"总线程数"个位置）
     *
     *   blockDim.x * gridDim.x = 总线程数 = block数 * 每block线程数
     *   例如：3 个 block，每 block 1024 线程 → 总线程数 = 3072
     *   线程 0 处理 idx=0, 3072, 6144, ...
     *   线程 1 处理 idx=1, 3073, 6145, ...
     *   ...
     *   所有线程合起来覆盖了所有输出元素，且每个线程的工作量大致相等。
     */
    for (uint32_t idx = static_cast<uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);  // 起始：全局线程索引
         idx < static_cast<uint32_t>(totalOutputElements);                              // 条件：未超出总元素数
         idx += static_cast<uint32_t>(blockDim.x * gridDim.x))                          // 步进：跳过总线程数
    {
        // 调用单元素计算函数，处理 idx 对应的输出元素
        ProcessOneElement<T>(idx, L, ksize, strides, pad_left, pad_right,
            count_include_pad, lOut, magic, shift, x_gm, y_gm);
    }
}

/*!
 * \brief Process — Top-level entry point for avg_pool1d (MDE §5.2)
 *        Allocates UB for UintDiv params, precomputes magic/shift, launches VF
 * \tparam T  Input/output type (DTYPE_X from apt.cpp)
 */
template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y,
                                const AvgPool1dTilingData* tilingData)
{
    // 将 GM_ADDR（通用内存地址）转换为具体类型的指针
    __gm__ T* x_gm = (__gm__ T*)x;
    __gm__ T* y_gm = (__gm__ T*)y;

    // 从 TilingData 读取参数（这些参数由 tiling.cpp 在 CPU 侧计算并传入）
    int64_t totalOutputElements = tilingData->totalOutputElements;
    // 空 tensor 提前返回
    // 如果总输出元素数 <= 0，说明输入为空，直接返回不执行任何计算
    if (totalOutputElements <= 0) { return; }

    // 读取其余 TilingData 参数
    int64_t L = tilingData->L;
    int64_t L_out = tilingData->L_out;
    int32_t ksize = tilingData->ksize;
    int32_t strides = tilingData->strides;
    int32_t pad_left = tilingData->pad_left;
    int32_t pad_right = tilingData->pad_right;
    int32_t count_include_pad = tilingData->count_include_pad;

    /* ── UintDiv 预计算（device scalar 作用域，MDE §4.3）──
     *
     * UB 分配是什么？为什么需要 UB？
     *   UB（Unified Buffer，统一缓冲区）是 NPU 核上的高速缓存，比全局内存（GM）快得多。
     *   在 SIMT 编程中，VF（向量函数）的线程不能直接访问 TilingData 指针
     *   （禁止传递结构体指针给 VF）。所以需要把 VF 需要的参数先写入 UB，
     *   VF 启动后从 UB 读取。
     *
     *   这里分配了 UB 空间来存储 UintDiv 的三个参数（lOut, magic, shift）。
     *
     * UB_ELEMS = 8 的原因：
     *   实际只需要 3 个 uint32_t（lOut, magic, shift）= 12 字节。
     *   但 UB 访问要求 32 字节对齐，所以分配 8 个元素（8 * 4 = 32 字节）满足对齐要求。
     *
     * magic/shift 是什么？
     *   UintDiv（快速整数除法）的原理：
     *   普通整数除法 a/b 在硬件上很慢（需要几十个周期）。
     *   UintDiv 用"乘法 + 移位"替代除法：
     *     商 ≈ (a * magic) >> shift
     *   其中 magic 和 shift 是根据除数 b 预计算的常量：
     *   - magic：一个精心选择的乘数，使得 (a * magic) 的高位包含商的信息
     *   - shift：右移的位数，用来提取商
     *   GetUintDivMagicAndShift 函数根据除数 L_out 计算出 magic 和 shift。
     *   这样在 ProcessOneElement 中，idx / lOut 就变成了快速的"乘法+移位"。
     */
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    constexpr uint32_t UB_ELEMS = 8;  // 3 个 uint32_t 对齐到 32B（8 * 4B = 32B）
    LocalTensor<uint32_t> uintDivUB = ubAlloc.Alloc<uint32_t>(UB_ELEMS);

    // 预计算 UintDiv 的 magic 和 shift（根据除数 L_out）
    uint32_t magic = 0;
    uint32_t shift = 0;
    GetUintDivMagicAndShift<uint32_t>(magic, shift, static_cast<uint32_t>(L_out));
    // 将预计算结果写入 UB
    uintDivUB.SetValue(0, static_cast<uint32_t>(L_out));  // 写入 lOut（除数）
    uintDivUB.SetValue(1, magic);                         // 写入 magic（乘数）
    uintDivUB.SetValue(2, shift);                         // 写入 shift（移位数）

    /* ── Scalar → VF 同步（UB 写可见性）──
     *
     * DataSyncBarrier 为什么要同步？
     *   上面的 SetValue 操作是由 Scalar（标量处理单元）执行的，写入 UB。
     *   接下来 VF（向量函数）要从 UB 读取这些数据。
     *   如果不同步，VF 可能读到旧数据或脏数据（写入还没完成）。
     *
     *   DataSyncBarrier<MemDsbT::UB>() 是一个内存屏障（memory barrier），
     *   确保 Scalar 对 UB 的所有写入操作在 VF 启动前全部完成并可见。
     *   没有这个同步，VF 可能读到未初始化或错误的 magic/shift 值，
     *   导致索引分解出错，计算结果完全错误。
     */
    DataSyncBarrier<MemDsbT::UB>();
    // 获取 UB 的物理地址，转换为 VF 可识别的 __ubuf__ 指针
    __ubuf__ uint32_t* ubPtr = (__ubuf__ uint32_t*)(uintDivUB.GetPhyAddr());

    /* ── 启动 VF ──
     *
     * asc_vf_call 是什么？为什么需要启动 VF？
     *   asc_vf_call 是 AscendC SIMT 编程中启动向量函数（VF）的 API。
     *   类似于 CUDA 中的 kernel<<<blocks, threads>>>() 语法。
     *
     *   为什么需要 VF？
     *   - 普通 kernel 代码在 Scalar 核上执行（单线程，串行）
     *   - VF 在向量核上执行（多线程，并行），可以同时处理大量数据
     *   - avg_pool1d 需要处理大量输出元素，用 VF 并行计算能大幅加速
     *
     * 参数说明：
     *   dim3(THREAD_NUM) — 启动 1024 个线程（一个 block，1024 个线程）
     *   后续参数是传递给 OpAvgPool1DSimtKernel 的参数：
     *     totalOutputElements, L, ksize, strides, pad_left, pad_right,
     *     count_include_pad, x_gm, y_gm, ubPtr（UB 指针）
     */
    asc_vf_call<OpAvgPool1DSimtKernel<T>>(
        dim3(THREAD_NUM), totalOutputElements, L,
        ksize, strides, pad_left, pad_right, count_include_pad,
        x_gm, y_gm, ubPtr);
}

}  // namespace NsAvgPool1D
#endif  // AVG_POOL1D_SIMT_H
