add_ops_compile_options(
        OP_NAME AmpUpdateScale
        OPTIONS --cce-auto-sync=on
                -Wno-deprecated-declarations
                -Werror
)

target_sources(op_host_aclnn PRIVATE
op_host/amp_update_scale.cpp
)

target_sources(optiling PRIVATE
        op_host/amp_update_scale.cpp
)

target_include_directories(optiling PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

target_sources(opsproto PRIVATE
         op_host/amp_update_scale.cpp
)

install(FILES op_kernel/amp_update_scale.cpp
        DESTINATION ${ASCEND_IMPL_OUT_DIR}/dynamic)