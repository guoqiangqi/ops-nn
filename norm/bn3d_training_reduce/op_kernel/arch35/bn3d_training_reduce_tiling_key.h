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
 * \file bn3d_training_reduce_tiling_key.h
 * \brief BN3DTrainingReduce 的 ASCENDC_TPL 模板参数声明（arch35 / Ascend950）
 *
 * 三条派发路径由模板参数 SCH_MODE 承载，Kernel 入口用 `if constexpr` 编译期分支，
 * 不再出现 TILING_KEY_IS 宏（《ascendc-op-conventions》规则 2）。
 *
 * Host 与 Kernel 都经 GET_TPL_TILING_KEY 得到同一个运行时 TilingKey：
 * 该 key 是 SCH_MODE 取值在 UI_LIST 中的**序号编码**，不是这里的宏数值本身。
 * 因此 Host 侧设置 key 时也必须经过 GET_TPL_TILING_KEY，两处不得各写一套。
 * 模板注册不包含 dtype（规则 1）。
 */

#ifndef OPS_NORM_BN3D_TRAINING_REDUCE_TILING_KEY_H_
#define OPS_NORM_BN3D_TRAINING_REDUCE_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

// 三条路径的 SCH_MODE 取值。数值沿用改造前的 TilingKey 语义，便于与既有文档/用例对照。
#define BN3D_TRAINING_REDUCE_SCH_DENSE_CHANNEL 100000
#define BN3D_TRAINING_REDUCE_SCH_NDC1HWC0_CHANNEL 200000
#define BN3D_TRAINING_REDUCE_SCH_SPLIT_REDUCE 300000

ASCENDC_TPL_ARGS_DECL(BN3DTrainingReduce, ASCENDC_TPL_UINT_DECL(SCH_MODE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                                                                BN3D_TRAINING_REDUCE_SCH_DENSE_CHANNEL,
                                                                BN3D_TRAINING_REDUCE_SCH_NDC1HWC0_CHANNEL,
                                                                BN3D_TRAINING_REDUCE_SCH_SPLIT_REDUCE));

// 三条路径的 Kernel 类型不同：SPLIT_REDUCE 需要跨核归约（MIX_AIV_1_0），
// 另两条是纯向量路线（AIV_ONLY）。由模板选择项声明，替代原先的 KERNEL_TASK_TYPE。
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                         ASCENDC_TPL_UINT_SEL(SCH_MODE, ASCENDC_TPL_UI_LIST, BN3D_TRAINING_REDUCE_SCH_DENSE_CHANNEL)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                         ASCENDC_TPL_UINT_SEL(SCH_MODE, ASCENDC_TPL_UI_LIST,
                                              BN3D_TRAINING_REDUCE_SCH_NDC1HWC0_CHANNEL)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCH_MODE, ASCENDC_TPL_UI_LIST, BN3D_TRAINING_REDUCE_SCH_SPLIT_REDUCE)));

#endif // OPS_NORM_BN3D_TRAINING_REDUCE_TILING_KEY_H_
