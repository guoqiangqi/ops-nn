# ----------------------------------------------------------------------------------------------------------
# op_kernel standalone build。
# kernel 入口文件固定 ada_layer_norm_v3.cpp（KERNEL_FILE 不可 glob，须单一入口）；其内 #include arch35/... 由 SRC_BASE 解析。
# OP_TYPE 必须 == OpDef 的 OP_ADD(AdaLayerNormV3) 与 binary 配置 op_type。
# __global__ 入口函数名须 == snake(AdaLayerNormV3)（见 README / op_host def）。
# ----------------------------------------------------------------------------------------------------------

if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    npu_op_kernel_sources(ascendc_kernels
        OP_TYPE AdaLayerNormV3
        KERNEL_DIR .
        KERNEL_FILE ada_layer_norm_v3.cpp
    )
else()
    npu_op_kernel_sources(ascendc_kernels
        OP_TYPE AdaLayerNormV3
        KERNEL_DIR .
        KERNEL_FILE ada_layer_norm_v3_arch22.cpp
    )
endif()

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name} LIBRARY ascendc_kernels)
