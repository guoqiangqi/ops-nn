# ----------------------------------------------------------------------------------------------------------
# op_kernel standalone build。
# kernel 入口文件固定 gemma_rms_norm_v2.cpp（KERNEL_FILE 不可 glob，须单一入口）；其内 #include arch35/... 由 SRC_BASE 解析。
# OP_TYPE 必须 == OpDef 的 OP_ADD(GemmaRmsNormV2) 与 binary 配置 op_type。
# __global__ 入口函数名须 == snake(GemmaRmsNormV2)（见 README / op_host def）。
# ----------------------------------------------------------------------------------------------------------

if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    npu_op_kernel_sources(ascendc_kernels
        OP_TYPE GemmaRmsNormV2
        KERNEL_DIR .
        KERNEL_FILE gemma_rms_norm_v2.cpp
    )
else()
    npu_op_kernel_sources(ascendc_kernels
        OP_TYPE GemmaRmsNormV2
        KERNEL_DIR .
        KERNEL_FILE gemma_rms_norm_v2_arch22.cpp
    )
endif()

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name} LIBRARY ascendc_kernels)
