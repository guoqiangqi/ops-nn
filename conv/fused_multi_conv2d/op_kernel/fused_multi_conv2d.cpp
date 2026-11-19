/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define K_MAX_SHAPE_DIM 0

#include "arch35/fused_multi_conv2d_impl.h"
#include "arch35/fused_multi_conv2d_overlap.h"

using namespace AscendC;

KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

// 一次解析列表两个索引的地址；list 为 TensorList 描述，index0/index1 为张量索引。
// 头开销：原每索引各读一次表头再读地址（6 次调用 ≈ 12 趟串行 GM 标量往返，
// 全部排在首条 MTE2 指令之前）；现每个列表只读一次表头，两路地址相邻发射，
// 只付一次地址往返。
struct TensorListPair {
    GM_ADDR first;
    GM_ADDR second;
};

__aicore__ inline TensorListPair TensorListAt2(GM_ADDR list, uint32_t index0, uint32_t index1)
{
    TensorListPair result = {nullptr, nullptr};
    if (list == nullptr) {
        return result;
    }
    __gm__ uint64_t* descriptor = reinterpret_cast<__gm__ uint64_t*>(list);
    __gm__ uint64_t* addresses = descriptor + (*descriptor >> 3);
    // 两路地址装载相邻发射，等待合并为一次 GM 往返。
    uint64_t address0 = addresses[index0];
    uint64_t address1 = addresses[index1];
    result.first = reinterpret_cast<GM_ADDR>(address0);
    result.second = reinterpret_cast<GM_ADDR>(address1);
    return result;
}

// 执行融合卷积；x/y 为输入/输出，filters/bias/scale 为两层权重/偏置/定标列表，
// relu_weight 为预留输入，workspace 为系统工作区，tiling 为主机参数。
// tilingData 以 const 引用整链传入执行器（不拷贝为 KernelArgs），配合
// FORCE_TILING_CONST_PROPAGATION 使 tiling 字段可实例化为编译期常量。
extern "C" __global__ __aicore__ void fused_multi_conv2d(GM_ADDR x, GM_ADDR filters, GM_ADDR bias, GM_ADDR scale,
                                                         GM_ADDR relu_weight, GM_ADDR y, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
    (void)relu_weight;
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    const TensorListPair filterAddrs = TensorListAt2(filters, 0, 1);
    GM_ADDR filter1 = filterAddrs.first;
    GM_ADDR filter2 = filterAddrs.second;

    GET_TILING_DATA(tilingData, tiling);

    GM_ADDR bias1 = nullptr;
    GM_ADDR bias2 = nullptr;
    if (tilingData.hasBias1 != 0 || tilingData.hasBias2 != 0) {
        // 只要有任一层偏置就成对解析：表头一次 + 地址一次，比两次单独解析少一趟往返。
        const TensorListPair biasAddrs = TensorListAt2(bias, 0, 1);
        bias1 = (tilingData.hasBias1 != 0) ? biasAddrs.first : nullptr;
        bias2 = (tilingData.hasBias2 != 0) ? biasAddrs.second : nullptr;
    }

    GM_ADDR dequantScale2 = nullptr;
    GM_ADDR quantScale1 = nullptr;
    GM_ADDR quantScale2 = nullptr;
    if constexpr (FusedMultiConv2d::DefaultCfg::NEEDS_Q1_TABLE) {
        const TensorListPair scaleAddrs = TensorListAt2(scale, 0, 1);
        quantScale1 = scaleAddrs.first;
        if constexpr (FusedMultiConv2d::DefaultCfg::NEEDS_DEQ_TABLE) {
            dequantScale2 = scaleAddrs.second;
        } else {
            quantScale2 = scaleAddrs.second;
        }
    }

    // key 固定两层的权重分段、L0C 策略、环形不全载（bit4/5）与共载（bit6，参考
    // conv2d_v2 SmallKernel 的场景模板拆分），K 循环内场景分支编译期折叠。
    // 编码与 host SelectKey 严格一致：key = 1 + profileMask，profileMask 低 4 位为
    // 分段/L0C 双槽，bit4/5 为 WEIGHT1/2_STAGED，bit6 为 CO_LOAD。
#define FC2D_RUN_PROFILE(key, mask, w1staged, w2staged, coload)                                                \
    if (TILING_KEY_IS(key)) {                                                                                  \
        FusedMultiConv2d::KernelExecutor<FusedMultiConv2d::DefaultCfg, mask, coload, w1staged, w2staged,       \
                                         FusedMultiConv2dTilingData>                                           \
            executor(x, filter1, bias1, filter2, bias2, dequantScale2, quantScale1, quantScale2, y,            \
                     tilingData);                                                                              \
        executor.Run();                                                                                        \
    }
#define FC2D_RUN_RING_GROUP(profileBits)                                                                       \
    FC2D_RUN_PROFILE(1 + (profileBits), (profileBits), false, false, false)                                    \
    FC2D_RUN_PROFILE(65 + (profileBits), (profileBits), false, false, true)                                   \
    FC2D_RUN_PROFILE(17 + (profileBits), (profileBits), true, false, false)                                   \
    FC2D_RUN_PROFILE(81 + (profileBits), (profileBits), true, false, true)                                    \
    FC2D_RUN_PROFILE(33 + (profileBits), (profileBits), false, true, false)                                   \
    FC2D_RUN_PROFILE(97 + (profileBits), (profileBits), false, true, true)                                    \
    FC2D_RUN_PROFILE(49 + (profileBits), (profileBits), true, true, false)                                    \
    FC2D_RUN_PROFILE(113 + (profileBits), (profileBits), true, true, true)
    FC2D_RUN_RING_GROUP(0)
    FC2D_RUN_RING_GROUP(1)
    FC2D_RUN_RING_GROUP(2)
    FC2D_RUN_RING_GROUP(3)
    FC2D_RUN_RING_GROUP(4)
    FC2D_RUN_RING_GROUP(5)
    FC2D_RUN_RING_GROUP(6)
    FC2D_RUN_RING_GROUP(7)
    FC2D_RUN_RING_GROUP(8)
    FC2D_RUN_RING_GROUP(9)
    FC2D_RUN_RING_GROUP(10)
    FC2D_RUN_RING_GROUP(11)
    FC2D_RUN_RING_GROUP(12)
    FC2D_RUN_RING_GROUP(13)
    FC2D_RUN_RING_GROUP(14)
    FC2D_RUN_RING_GROUP(15)
#undef FC2D_RUN_RING_GROUP
#undef FC2D_RUN_PROFILE
    if (TILING_KEY_IS(0)) {
        FusedMultiConv2d::KernelExecutor<FusedMultiConv2d::DefaultCfg, -1, false, false, false,
                                         FusedMultiConv2dTilingData>
            executor(x, filter1, bias1, filter2, bias2, dequantScale2, quantScale1, quantScale2, y, tilingData);
        executor.Run();
        return;
    }

    // ==== overlap 路径（计划第 4 点：跨 band 层间重叠）====
    // key 256+mask：mid 区双缓冲可容纳时由 host tiling 选择此路径。
    // conv1 band N+1 与 conv2 band N 并行，band 级 mid ping-pong 消除数据冒险。
    // 仅整宽专用路径（nwseg==1）、landed 权重（无 ring/CO_LOAD）。
#define FC2D_OVERLAP_DISPATCH(key, mask)                                                                     \
    if (TILING_KEY_IS(key)) {                                                                               \
        FusedMultiConv2d::OverlapExecutor<FusedMultiConv2d::DefaultCfg, FusedMultiConv2dTilingData>           \
            executor(x, filter1, bias1, filter2, bias2, dequantScale2, quantScale1, quantScale2, y,           \
                     tilingData);                                                                           \
        executor.Run();                                                                                     \
        return;                                                                                             \
    }
    FC2D_OVERLAP_DISPATCH(256, 0)
#undef FC2D_OVERLAP_DISPATCH
}
