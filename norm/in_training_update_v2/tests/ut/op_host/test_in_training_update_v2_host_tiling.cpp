/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_in_training_update_v2_host_tiling.cpp
 * \brief ops-nn UT 框架（nn_op_host_ut）接入垫片：正本位于流程仓
 *        operators/in_training_update_v2/tests/ut/（A2 交付件，独立可执行）。
 *        工作区布局存在时编入同一份用例源；ops-nn 单独检出时本文件为空翻译单元（不破坏构建）。
 *        错误类别断言依赖的 dlog 拦截 TU 不随框架构建编入，相关断言自动降级为仅断言 Host 拒绝。
 */

#if __has_include("../../../../../operators/in_training_update_v2/tests/ut/test_in_training_update_v2_host_tiling.cpp")
#include "../../../../../operators/in_training_update_v2/tests/ut/test_in_training_update_v2_host_tiling.cpp"
#endif
