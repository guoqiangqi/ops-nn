/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file dynamic_augru_grad_tiling_data.h
 * \brief DynamicAUGRUGrad tiling data struct（ascend950/arch35）
 */

#ifndef __DYNAMIC_AUGRU_GRAD_TILING_DATA_H__
#define __DYNAMIC_AUGRU_GRAD_TILING_DATA_H__

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

/* gate_order取值：zrh(z,r,n)为默认门序，rzh(r,z,n)为备选 */
constexpr int64_t DYNAMIC_AUGRU_GRAD_GATE_ZRH = 0;
constexpr int64_t DYNAMIC_AUGRU_GRAD_GATE_RZH = 1;

struct DynamicAUGRUGradTilingData {
    /* H按16对齐后的值：HPad = Ceil(H,16)*16，workspace中dGi/dGh/hPrev的行距
       分别为3*HPad/3*HPad/HPad，保证matmul的K行距与槽位偏移均16对齐，
       pad列恒写0从而对dw_input/dx/dw_hidden的matmul无贡献 */
    int64_t hPad = 0;
    /* 每时间步 dh_prev = dgate_h[t] @ w_hidden^T：M=B, N=H, K=3H（B转置） */
    TCubeTiling dgateMMParam;
    /* dw_input = x^T @ dgate_x：M=I, N=3H, K=TB（A转置） */
    TCubeTiling dwInputMMParam;
    /* dw_hidden = h_prev^T @ dgate_h：M=H, N=3H, K=TB（A转置） */
    TCubeTiling dwHiddenMMParam;
    /* dx = dgate_x @ w_input^T：M=TB, N=I, K=3H（B转置） */
    TCubeTiling dxMMParam;

    int64_t timeStep = 0;  // T
    int64_t batchSize = 0; // B
    int64_t hiddenSize = 0; // H
    int64_t inputSize = 0;  // I
    int64_t isSeqLength = 0; // 1表示传入seq_length，kernel内融合生成掩码
    int64_t gateOrder = 0;   // 0=zrh 1=rzh

    int64_t bTile = 0;   // 向量阶段单tile行数（batch方向）
    int64_t hTile = 0;   // 向量阶段单tile列数（hidden方向，取值不超过H）
    int64_t ubLength = 0; // 单个fp32 UB缓冲的元素容量

    /* 单tile流水开关：fp32且每核batch行数<=bTile且H<=hTile（单tile）时置1。
       kernel侧BPTT循环改为：dgateMM异步IterateAll -> 本核MTE2预取下一时间步
       9个非递归操作数 -> WaitIterateAll，装载等待移入MM执行窗口。
       模拟器UT不支持异步KFC，UT固定为0走同步路径 */
    int64_t enablePipeline = 0;

    /* db归约内联开关：BPTT循环内把dGi/dGh各槽列和累加进每核UB累加器
       （2×3HPad fp32），收尾仅对各核partial[blockDim,3H]小表做列归约，
       替代重读全量dGi/dGh（h1024量级省37.7MB读与数千次同步对）。
       启用条件：UB余量（扣15缓冲与dw_att行累加后）装得下两个累加器；
       累加顺序变化按容差制验收 */
    int64_t enableDbInline = 0;


    /* db_input/db_hidden按列归约的切分 */
    int64_t nReduceCnt = 0;
    int64_t singleCoreReduceN = 0;
    int64_t singleCoreReduceNTail = 0;
};

#endif // __DYNAMIC_AUGRU_GRAD_TILING_DATA_H__
