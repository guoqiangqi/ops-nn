# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(qmmaq_compat_define ASCEND_OP_COMPATIBILITY_MODE=1)

set(qmmaq_build_920x FALSE)
foreach(qmmaq_soc IN LISTS ASCEND_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${qmmaq_soc}" qmmaq_arch)
    if(NOT qmmaq_arch)
        string(TOLOWER "${qmmaq_soc}" qmmaq_arch)
    endif()
    if(qmmaq_arch STREQUAL "dav_9201" OR qmmaq_arch STREQUAL "dav_9202")
        set(qmmaq_build_920x TRUE)
    endif()
endforeach()

# TARGET_DIRECTORY is required to scope the definition to this operator's sources.
if(qmmaq_build_920x AND CMAKE_VERSION VERSION_LESS 3.18)
    message(FATAL_ERROR "QuantMatmulActivationQuant 920x build requires CMake 3.18 or newer")
endif()

add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
    DEPENDENCIES quant_batch_matmul_v3
)

if(qmmaq_build_920x)
    file(GLOB qmmaq_opapi_sources "${CMAKE_CURRENT_SOURCE_DIR}/op_api/*.cpp")
    file(GLOB_RECURSE qmmaq_tiling_sources "${CMAKE_CURRENT_SOURCE_DIR}/op_host/op_tiling/*.cpp")
    file(GLOB qmmaq_infershape_sources "${CMAKE_CURRENT_SOURCE_DIR}/op_host/*_infershape*.cpp")
    set_property(SOURCE ${qmmaq_opapi_sources}
        TARGET_DIRECTORY ${OPHOST_NAME}_opapi_obj
        APPEND PROPERTY COMPILE_DEFINITIONS ${qmmaq_compat_define}
    )
    set_property(SOURCE ${qmmaq_tiling_sources}
        TARGET_DIRECTORY ${OPHOST_NAME}_tiling_obj
        APPEND PROPERTY COMPILE_DEFINITIONS ${qmmaq_compat_define}
    )
    set_property(SOURCE ${qmmaq_infershape_sources}
        TARGET_DIRECTORY ${OPHOST_NAME}_infer_obj
        APPEND PROPERTY COMPILE_DEFINITIONS ${qmmaq_compat_define}
    )
endif()

add_kernel_sources(
    KERNEL_SRC arch35/quant_matmul_activation_quant.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush" "-Werror"
)

add_kernel_sources(
    KERNEL_SRC arch35/quant_matmul_activation_quant.cpp
    COMPUTE_UNITS ascend960dt ascend960pr
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush" "-D${qmmaq_compat_define}"
)

add_kernel_sources(
    KERNEL_SRC arch35/quant_matmul_activation_quant.cpp
    COMPUTE_UNITS ascend350
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush"
)

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # The 960 CPU simulators reuse this source, so every SoC gets its own test objects.
    set(qmmaq_kernel_ut_socs ascend950pr_9599 ascend960dt ascend960pr)
    AddOpTestCase(
        "${qmmaq_kernel_ut_socs}"
        ""
        quant_batch_matmul_v3
        SOC_SPECIFIC_KERNEL_TARGETS
    )

    set(qmmaq_tensor_ut_dir "${OPTENSOR_SOURCE_PATH}/tests/ut/op_kernel")
    foreach(qmmaq_soc IN LISTS qmmaq_kernel_ut_socs)
        set(qmmaq_kernel_ut opkernel_test_quant_matmul_activation_quant_${qmmaq_soc})
        if(NOT TARGET ${qmmaq_kernel_ut})
            continue()
        endif()
        # Prefer ops-tensor's full Blaze CPU-debug definitions over the minimal
        # NN stub. The operator stub supplies a real GM-to-L1 copy adapter.
        target_include_directories(${qmmaq_kernel_ut} BEFORE PRIVATE "${qmmaq_tensor_ut_dir}")

        # Retain AddOpTestCase's include paths, simulator flags, links and source
        # copy dependencies when compiling the same test for the other dtype/layout variants.
        # The 960 CSVs only hold QMMAQ_E4M3 rows, so registering the other dtypes there would
        # create CSV suites without fixtures. E5M2/E4M3_WEIGHT_NZ/FP4 rows are still missing.
        set(qmmaq_variants "")
        if(NOT qmmaq_soc MATCHES "^ascend960")
            set(qmmaq_variants E5M2 E5M2_GELU E4M3_WEIGHT_NZ FP4 FP4_WEIGHT_NZ)
        endif()
        foreach(qmmaq_variant IN LISTS qmmaq_variants)
            set(qmmaq_variant_target "${qmmaq_kernel_ut}_${qmmaq_variant}")
            add_library(${qmmaq_variant_target} OBJECT
                tests/ut/op_kernel/arch35/test_quant_matmul_activation_quant.cpp)
            foreach(qmmaq_property COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES LINK_LIBRARIES)
                get_target_property(qmmaq_value ${qmmaq_kernel_ut} ${qmmaq_property})
                if(qmmaq_value)
                    set_property(TARGET ${qmmaq_variant_target} PROPERTY ${qmmaq_property} "${qmmaq_value}")
                endif()
            endforeach()
            get_target_property(qmmaq_dependencies ${qmmaq_kernel_ut} MANUALLY_ADDED_DEPENDENCIES)
            if(qmmaq_dependencies)
                add_dependencies(${qmmaq_variant_target} ${qmmaq_dependencies})
            endif()
            target_compile_definitions(${qmmaq_variant_target} PRIVATE "QMMAQ_UT_${qmmaq_variant}=1")
            set_property(GLOBAL APPEND PROPERTY OPKERNEL_OBJECT_LIBS_${qmmaq_soc} ${qmmaq_variant_target})
        endforeach()

        # The dtype/layout objects share one set of simulator PV symbols.
        target_sources(${qmmaq_kernel_ut} PRIVATE "${qmmaq_tensor_ut_dir}/k3_pvwrap.cpp")
    endforeach()
endif()
