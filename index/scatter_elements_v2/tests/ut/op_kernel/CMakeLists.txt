# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================


if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # sort_lib 依赖必须写在首次调用上：AddOpTestCase 内的 kernel_src_copy 以
    # ascendc_kernel_ut_src_copy_${opName} 为 target 名做 NOT TARGET 判重，同一算子的
    # 第二次调用会整体跳过拷贝，依赖列表不再生效，导致 build/tbe/ascendc/sort_lib 缺失。
    #
    # 【暂不注册 ascend950pr_9599】cmake/ut.cmake:633 的 tilingFile 路径为
    # ${CMAKE_CURRENT_BINARY_DIR}/${opName}_tiling_data.h——不含 socVersion，却由
    # :642 的 if(NOT EXISTS) 守卫成「先到先得」。910B1 先构建会按 arch22 生成
    # ScatterElementsV2TilingData，950 复用同一路径时不再重新生成，arch35 kernel 需要的
    # ScatterElementsV2AscTilingData 遂全部未定义（apt.cpp / scatter_elements.h /
    # scatter_elements_deterministic.h / scatter_elements_with_sorted.h 约 60 条编译错误）。
    # ut.cmake:636 本可用 ${opName}_tiling_def.h 绕开生成机制，但本目录的手写头文件名为
    # test_scatter_elements_v2_tiling_def.h（多 test_ 前缀），EXISTS 判定不命中。
    #
    # 且当前唯一用例 test_scatter_elements_v2.cpp 硬 include arch22 的 tiling 头、只跑
    # ICPU_SET_TILING_KEY(1)/(2)，对 arch35 的七位 tilingKey(1xxxxxx/2xxxxxx) 零覆盖——
    # 注册 950 只增加一份编译产物，不会执行任何 arch35 用例。待补齐 arch35 专用用例
    # （手写双 soc tiling def + 七位 key 构造 + 精度断言）后再一并恢复。
    AddOpTestCase(scatter_elements_v2 "ascend910B1" "-DDTYPE_VAR=float -DDTYPE_INDICES=int32_t" sort_lib)
endif()
