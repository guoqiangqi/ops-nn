# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# LpNormReduceV2 -- PyPTO-Pro kernel 接入（AscendC 工程方式）
#
# 仅 arch 映射覆盖的 soc 参与 PyPTO 编译（pdist 同款 soc 判断）：
#   1) require_pypto_pro：环境中没有 pypto_pro 时告警并跳过本算子，避免 configure 失败
#   2) enable_pypto_kernel：configure 阶段对 op_kernel/lp_norm_reduce_v2.py 做 codegen，
#      生成 LpNormReduceV2Tiling_tiling.h 与 LpNormReduceV2TilingKey_tilingkey.h，
#      其目录经 pypto_include_tiling_gen() 注入 tiling 目标的 include 路径，
#      由 lp_norm_reduce_v2_tiling.cpp 显式 include；同时把本算子登记为 PyPTO 算子，
#      build 阶段 wrapper 调用 pypto_compile_op 按 (TilingKey, datatype) 组合编出 kernel 二进制。
#   3) 无 arch 映射的 soc（ascend310p、kirin 等）：跳过 codegen 与编译，仅登记
#      ops_config/COMPILED_OPS 保持 --ops 与 CI 变更解析可见（缺登记会误报
#      "not exists"）。本算子其他芯片由 CANN 内置实现承接。
# PyPTO codegen 的 soc->arch 映射仅覆盖 ascend950/910b/910_93/350；CI 会以
# 不同 soc（默认 ascend910b、ascend310p、ascend950 等）重复构建本算子，无映射
# 的 soc（310p、kirin 等）必须跳过 codegen（否则 FATAL）。910b/910_93 虽非
# 本算子注册芯片，仍需 codegen 供 tiling 编译与 UT 使用（生成头与 soc 无关；
# kernel 归属由 COMPUTE_UNIT ascend950 声明，950 之外不产 kernel 产物）。
if("${ASCEND_COMPUTE_UNIT}" MATCHES "^(ascend950|ascend910b|ascend910_93|ascend350)$")
    require_pypto_pro(lp_norm_reduce_v2)
    enable_pypto_kernel(lp_norm_reduce_v2)

    # tiling 源放在 op_host/ 直下（add_example_pypto 同款布局）：tiling 是纯 host
    # 代码，映射覆盖的 soc 下都会被收集——pre-push/CI 的 UT 阶段以默认 soc
    # （ascend910b）configure 时，arch 子目录匹配（find_value_by_key）会漏收
    # arch 子目录 tiling，op_host/ 直下不受影响。
    # TILING_DIR arch35 与 COMPUTE_UNIT 等长声明（二者必须一一对应）。
    add_modules_sources(
        HOSTNAME ${OPHOST_NAME}
        MODE PRIVATE
        DIR ${CMAKE_CURRENT_SOURCE_DIR}
        OPTYPE lp_norm_reduce_v2
        ACLNNTYPE aclnn_exclude
        COMPUTE_UNIT ascend950
        TILING_DIR arch35
    )
else()
    # 非 950：不编译（登记与 add_modules_sources 等价的信息，消费方对未编译算子的
    # 产物均做存在性校验后跳过）。ops_config.txt 是 build.sh --ops 解析与 CI -f
    # 变更算子解析（dependency_parser.py）的数据源，缺登记会误报 "not exists"。
    file(APPEND ${ASCEND_SUB_CONFIG_PATH}
         "OP_CATEGORY;${op_category};OP_NAME;lp_norm_reduce_v2;HOSTNAME;${OPHOST_NAME};MODE;PRIVATE;DIR;${CMAKE_CURRENT_SOURCE_DIR};OPTYPE;lp_norm_reduce_v2;ACLNNTYPE;aclnn_exclude;COMPUTE_UNIT;ascend950;TILING_DIR;arch35\n")
    set(COMPILED_OPS
        ${COMPILED_OPS} lp_norm_reduce_v2
        CACHE STRING "Compiled Ops" FORCE
      )
    get_filename_component(_lpnrv2_op_root ${CMAKE_CURRENT_SOURCE_DIR} DIRECTORY)
    set(COMPILED_OP_DIRS
        ${COMPILED_OP_DIRS} ${_lpnrv2_op_root}
        CACHE STRING "Compiled Ops Dirs" FORCE
      )
    unset(_lpnrv2_op_root)
endif()

# UT 收集：add_modules_sources（op_host 目录模式）不带 UT 收集（add_all_modules_sources
# 才有），这里按 lp_norm_v2 家族同款方式显式收集算子根 tests/ut/op_host 下的用例。
# UT 是纯 host 代码（不依赖 pypto codegen 产物），任何 soc 下都收集。
if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE
                           DIR ${CMAKE_CURRENT_SOURCE_DIR}/../tests/ut/op_host)
    add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE
                           DIR ${CMAKE_CURRENT_SOURCE_DIR}/../tests/ut/op_host)
endif()
