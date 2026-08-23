/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file in_training_reduce_v2_tiling_data.h
 * \brief
 */
#ifndef _IN_TRAINING_REDUCE_V2_TILING_DATA_H_
#define _IN_TRAINING_REDUCE_V2_TILING_DATA_H_

// AR full_reduce（R 全载）主路径 TilingData。
// 裁剪自 instance_norm 的 InstanceNormARFullReduceTilingData：
//   删除 epsilon / avgFactor（本算子输出原始 Σx/Σx²，不除 R、不做 rstd）。
struct INTrainingReduceV2ARFullReduceTilingData {
    uint64_t numN;              // N 轴（a1）
    uint64_t numC;              // C 轴（a0）
    uint64_t numR;              // 规约轴长度 R = H*W（5D: D*H*W）
    uint64_t rAlign;            // R 按 dtype 元素宽度 32B 对齐后的长度
    uint64_t cInner;            // 单 tile 内一次处理的 C 行数（sub-R 分块路径恒为 1）
    uint64_t cOuter;            // C 轴切分的外层块数
    uint64_t cTail;             // C 轴尾块长度
    uint64_t binaryAddQuotient; // 小于 rAlign 的最大 2 的幂（pairwise 折叠点）
    uint64_t perCoreCnt;        // 平均每个核处理的 tile 数
    // ---- sub-R 分块路径（DESIGN §6.3 路 A；R 超单次 UB 容量时启用）----
    uint64_t isSubRTiling; // 0=R 全载路径；1=sub-R 分块路径
    uint64_t rFactor;      // sub-R 分块的块大小（元素数，VL_FP32 整数倍）
    uint64_t numChunks;    // ceil(numR / rFactor)，每行分块数
    uint64_t tailLen;      // numR - (numChunks-1)*rFactor，尾块长度
    // ---- sub-R 分组折叠（解除 R 上限）----
    // 部分和缓存不再随 R 增长：每 chunksPerGroup 个 chunk 折叠一次，结果作为 carry 参与下一组折叠。
    uint64_t chunksPerGroup; // 每组的 chunk 数（numGroups==1 时等于 numChunks，退化为原路径）
    uint64_t numGroups;      // ceil(numChunks / chunksPerGroup)
    uint64_t tailChunks;     // 末组的 chunk 数 = numChunks - (numGroups-1)*chunksPerGroup
};

// ARA reduce（NHWC / NDHWC）路径 TilingData。
// 输入物理布局抽象为 [N, R, C]，按 C 切 tile、沿 R 归约；R 放不下 UB 时按 rFactor 分块，
// sum / square_sum 的 fp32 向量累加器跨分块保留在 UB 中，因此总 UB 占用与 numR 无关。
struct INTrainingReduceV2ARAReduceTilingData {
    uint64_t numN;       // N 轴（A1）
    uint64_t numR;       // 空间规约轴 R = H*W（5D: D*H*W）
    uint64_t numC;       // C 轴（A0，channel-last 的末维）
    uint64_t totalTiles; // numN * cOuter
    uint64_t tilesPerCore;
    uint64_t cOuter;    // ceil(numC / tileCLen)
    uint64_t tileCLen;  // 常规 C tile 长度（fp32 VL 的整数倍）
    uint64_t tileCTail; // 尾 C tile 的有效长度
    uint64_t rFactor;   // 单次搬入 UB 的 R 行数
    uint64_t numChunks; // ceil(numR / rFactor)
};

// DataCopyExtParams::srcStride is a byte stride.  Keep the arithmetic in
// 64 bits: valid arch35 GM strides can exceed UINT32_MAX and are bounded by
// the Host tiling check to less than 2^40 bytes.
#if defined(__CCE_AICORE__)
#define IN_TRAINING_REDUCE_V2_AICORE __aicore__
#else
#define IN_TRAINING_REDUCE_V2_AICORE
#endif
IN_TRAINING_REDUCE_V2_AICORE inline constexpr int64_t CalcINTrainingReduceV2ARASrcStrideBytes(uint64_t numC,
                                                                                              uint64_t currentC,
                                                                                              uint64_t elemSize)
{
    return static_cast<int64_t>(numC - currentC) * static_cast<int64_t>(elemSize);
}

// Clamp the full-load AR tile range without ever evaluating a product or sum
// beyond totalCnt.  The last core can hit this boundary for totalCnt=INT64_MAX:
// 64 * ceil(INT64_MAX / 64) is 2^63 and would overflow signed int64.
IN_TRAINING_REDUCE_V2_AICORE inline constexpr uint64_t CalcINTrainingReduceV2ARStartIndex(uint64_t blockIdx,
                                                                                          uint64_t perCoreCnt,
                                                                                          uint64_t totalCnt)
{
    if (perCoreCnt == 0 || totalCnt == 0 || blockIdx > (totalCnt - 1) / perCoreCnt) {
        return totalCnt;
    }
    return blockIdx * perCoreCnt;
}

IN_TRAINING_REDUCE_V2_AICORE inline constexpr uint64_t CalcINTrainingReduceV2AREndIndex(uint64_t startIndex,
                                                                                        uint64_t perCoreCnt,
                                                                                        uint64_t totalCnt)
{
    if (startIndex >= totalCnt) {
        return totalCnt;
    }
    const uint64_t remaining = totalCnt - startIndex;
    return startIndex + ((perCoreCnt < remaining) ? perCoreCnt : remaining);
}
#undef IN_TRAINING_REDUCE_V2_AICORE

#endif // _IN_TRAINING_REDUCE_V2_TILING_DATA_H_
