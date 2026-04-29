cmake_minimum_required(VERSION 3.16)
message(STATUS "=== MaskedScatter op_kernel CMakeLists ===")

# ============================================================================
# SOC Version configuration for CANN 8.5.0 bisheng compiler
# ============================================================================
set(ASCEND_COMPUTE_UNIT "Ascend910B" CACHE STRING "Ascend compute unit")

# ============================================================================
# CCE Compiler flags (AscendC kernel compiler)
# ============================================================================
set(CCE_FLAGS
    --cce-aicore-lang
    --cce-aicore-only
    -std=c++17
    -D_GLIBCXX_USE_CXX11_ABI=0
    -D__CCE_KT__
    -D__ASCENDC__
    -DASCENDC_RUN_ON_TBE_MODE
    -DASCEND_VERSION=850
    -D__AICORE__
    -D__DAV_C220__=1
    -D__Ascend910B__=1
)

set(CCE_SOC_FLAGS "--npu-soc=Ascend910B3")

# ============================================================================
# CCE Include Paths
# ============================================================================
set(CCE_INCLUDE_PATHS_ABS
    ${CMAKE_SOURCE_DIR}/op_kernel
    ${CANN_HOME}/aarch64-linux/asc
    ${CANN_HOME}/aarch64-linux/asc/include
    ${CANN_HOME}/aarch64-linux/ascendc
    ${CANN_HOME}/aarch64-linux/ascendc/include
    ${CANN_HOME}/aarch64-linux/ascendc/include/basic_api
    ${CANN_HOME}/aarch64-linux/ascendc/include/basic_api/impl
    ${CANN_HOME}/aarch64-linux/ascendc/include/basic_api/interface
    ${CANN_HOME}/aarch64-linux/ascendc/include/basic_api/op_frame
    ${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api
    ${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api/impl
    ${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api/kernel_tiling
    ${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api/tiling
    ${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api/lib
    ${CANN_HOME}/aarch64-linux/ascendc/include/highlevel_api/utils
    ${CANN_HOME}/aarch64-linux/ascendc/include/aicpu_api
    ${CANN_HOME}/aarch64-linux/include
    ${CANN_HOME}/aarch64-linux/include/graph
)

# ============================================================================
# Helper: Build a kernel .o file
# ============================================================================
function(build_kernel_object src_file out_obj_var)
    get_filename_component(src_name ${src_file} NAME)
    set(out_dir ${CMAKE_CURRENT_BINARY_DIR}/kernels/${CU_SHORT})
    file(MAKE_DIRECTORY ${out_dir})
    set(obj_file ${out_dir}/${src_name}.o)

    set(inc_cmd "")
    foreach(P ${CCE_INCLUDE_PATHS_ABS})
        if(EXISTS "${P}")
            list(APPEND inc_cmd "-I${P}")
        endif()
    endforeach()

    add_custom_command(
        OUTPUT ${obj_file}
        COMMAND ${CCE_CC} ${CCE_FLAGS}
                ${CCE_SOC_FLAGS}
                ${inc_cmd}
                ${src_file}
                -o ${obj_file}
        DEPENDS ${src_file}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "CCE compile: ${src_name} -> ${CU_SHORT}"
        VERBATIM
    )
    set(${out_obj_var} ${obj_file} PARENT_SCOPE)
endfunction()

# ============================================================================
# Build kernel objects
# ============================================================================
set(ALL_KERNEL_OBJS)
foreach(src ${KERNEL_SRCS})
    build_kernel_object(${CMAKE_SOURCE_DIR}/op_kernel/${src} obj_out)
    list(APPEND ALL_KERNEL_OBJS ${obj_out})
endforeach()

# ============================================================================
# 【终极方案】：不链接了，直接用 ar 打包成 .so (NPU 算子框架通常能识别这种静态库伪装的 .so)
# ============================================================================
set(KERNEL_SO ${CMAKE_CURRENT_BINARY_DIR}/libkernel_${CU_SHORT}.so)

add_custom_command(
    OUTPUT ${KERNEL_SO}
    COMMAND rm -f ${KERNEL_SO}
    # 使用 CMAKE_AR 打包，不经过 cce 链接器
    COMMAND ${CMAKE_AR} qcs ${KERNEL_SO} ${ALL_KERNEL_OBJS}
    DEPENDS ${ALL_KERNEL_OBJS}
    COMMENT "Packing: libkernel_${CU_SHORT}.so (ar archive)"
    VERBATIM
)

add_custom_target(kernel_build ALL DEPENDS ${KERNEL_SO})

# Install kernel .so
install(FILES ${KERNEL_SO} DESTINATION lib/op_kernel/${CU_SHORT})

# ============================================================================
# Copy tiling JSON config
# ============================================================================
set(TILING_JSON_SRC ${CMAKE_SOURCE_DIR}/op_host/${CU_SHORT}/masked_scatter_binary.json)
if(EXISTS ${TILING_JSON_SRC})
    set(TILING_JSON_OUT ${CMAKE_CURRENT_BINARY_DIR}/masked_scatter_binary.json)
    add_custom_command(
        OUTPUT ${TILING_JSON_OUT}
        COMMAND ${CMAKE_COMMAND} -E copy
                ${TILING_JSON_SRC} ${TILING_JSON_OUT}
        DEPENDS ${TILING_JSON_SRC}
    )
    add_custom_target(tiling_json ALL DEPENDS ${TILING_JSON_OUT})
    add_dependencies(kernel_build tiling_json)
endif()

message(STATUS "  KERNEL_SRCS: ${KERNEL_SRCS}")
message(STATUS "  KERNEL_SO:   ${KERNEL_SO}")
