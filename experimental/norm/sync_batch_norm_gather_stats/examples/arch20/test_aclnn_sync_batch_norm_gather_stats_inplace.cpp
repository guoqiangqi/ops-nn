/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_aclnn_sync_batch_norm_gather_stats_inplace.cpp
 * \brief 310P(ascend310p) inplace eager example。build.sh 对 ascend310p 仅在 examples/arch20/ 下查找
 *        example，而本算子的 aclnn 调用与 SoC 无关，故此处直接复用顶层规范 example，
 *        不再维护第二份逐字节副本。
 */

#include "../test_aclnn_sync_batch_norm_gather_stats_inplace.cpp"
