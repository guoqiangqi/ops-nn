# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# LpNormReduceV2 -- PyPTO-Pro kernel 接入（算子根路径直调，对齐本仓新约定：op_host/ 不放 CMakeLists）
#
# 交付仅 ascend950：kernel 归属由 COMPUTE_UNIT ascend950 声明，tiling 位于 op_host/arch35/
# （arch 匹配收集，非 dav_3510 芯片不编译 tiling，也不产 kernel/信息库产物），
# def/infershape 为芯片无关 host 代码、所有目标都编译。
#
# PyPTO 接入两步（须在 add_modules_sources 之前调用）：
#   1) require_pypto_pro：环境中没有 pypto_pro 时告警并跳过本算子剩余部分
#   2) enable_pypto_kernel：configure 阶段对 op_kernel/lp_norm_reduce_v2.py 做 codegen
#
# 重要：build.sh 先以默认 soc（ascend910b）跑 prepare pass 生成 ops_config.txt（依赖解析用），
# 再以目标 soc 跑主构建。因此 add_modules_sources 必须无条件执行（注册不能被 soc 门控拦截），
# 仅 PyPTO 启用按 soc 门控；soc->arch 映射仅覆盖 950/910b/910_93/350，其余 soc 必须跳过
# codegen（否则 FATAL）。
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend350")
    # 等价 require_pypto_pro 的导入检查，但缺失时 FATAL 而非静默跳过：
    # require_pypto_pro 缺失时 return() 会终止本文件剩余语句（含 add_modules_sources），
    # 主构建 pass（soc=950）上静默跳过 = 产出缺失本算子的空包，运行时报找不到算子。
    # prepare pass 以默认 soc（910b）configure，不进入本分支，注册不受影响。
    get_property(_lprv2_pypto_checked GLOBAL PROPERTY PYPTO_PRO_CHECKED)
    if(NOT _lprv2_pypto_checked)
        execute_process(
            COMMAND ${ASCEND_PYTHON_EXECUTABLE} -c
                    "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pypto_pro') else 1)"
            RESULT_VARIABLE _lprv2_pypto_result
            OUTPUT_QUIET ERROR_QUIET)
        if(_lprv2_pypto_result EQUAL 0)
            set_property(GLOBAL PROPERTY PYPTO_PRO_AVAILABLE TRUE)
        else()
            set_property(GLOBAL PROPERTY PYPTO_PRO_AVAILABLE FALSE)
        endif()
        set_property(GLOBAL PROPERTY PYPTO_PRO_CHECKED TRUE)
    endif()
    get_property(_lprv2_pypto_ok GLOBAL PROPERTY PYPTO_PRO_AVAILABLE)
    if(NOT _lprv2_pypto_ok)
        message(FATAL_ERROR
            "LpNormReduceV2: ascend950 build requires pypto_pro, but it is not importable by "
            "${ASCEND_PYTHON_EXECUTABLE}. Source <toolkit>/set_env.sh (PYTHONPATH) or install "
            "pypto_pro in the build environment. Refusing to build a package missing this op "
            "(silent skip would ship an empty op and fail at runtime).")
    endif()
    enable_pypto_kernel(lp_norm_reduce_v2)
endif()

add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE lp_norm_reduce_v2
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ascend950
    TILING_DIR arch35
)
