# Explicit testkit source selection; usable with cmake -P without Torch/CANN.
# No globbing or cached source lists: changing backend cannot retain old sources.
function(npu_vf_select_sources backend testkit_root operator_root)
    set(host_sources "")
    set(host_includes "")
    set(direct_sources "")
    set(direct_includes "")
    set(csrc "${testkit_root}/csrc")

    if(backend STREQUAL "aclnn")
        # Host-only C ABI bridge. Production L0, tiling and device code are built
        # in the candidate ACLNN/OPP artifacts, NOT compiled into this extension.
        set(host_sources
            "${csrc}/bindings/lstm_aclnn_register.cpp"
            "${csrc}/adapters/lstm_aclnn.cpp")
    elseif(backend STREQUAL "l0op" OR backend STREQUAL "raw_diagnostic")
        set(diag "${csrc}/diagnostics")
        get_filename_component(grad_root "${operator_root}/../single_layer_lstm_grad" ABSOLUTE)
        if(NOT EXISTS "${grad_root}/op_kernel/arch35/single_layer_lstm_grad_regbase_small.h")
            message(FATAL_ERROR "No SingleLayerLstmGrad regbase kernel under ${grad_root}")
        endif()
        set(host_sources
            "${diag}/lstm_diagnostic.cpp"
            "${diag}/tiling/lstm_tiling.cpp"
            "${diag}/tiling/lstm_grad_tiling.cpp")
        # Both diagnostic backends use raw backward; l0op is FORWARD only.
        set(direct_sources "${diag}/direct_launch/lstm_grad_launch.cpp")
        if(backend STREQUAL "l0op")
            list(APPEND host_sources
                "${diag}/lstm_l0.cpp"
                "${operator_root}/op_api/single_layer_lstm.cpp")
        else()
            list(APPEND direct_sources
                "${diag}/direct_launch/lstm_launch_fp32.cpp"
                "${diag}/direct_launch/lstm_launch_fp16.cpp"
                "${diag}/direct_launch/lstm_launch_bf16.cpp")
        endif()
        set(host_includes
            "${operator_root}/op_kernel/arch35"
            "${operator_root}/op_host/arch35"
            "${grad_root}/op_kernel/arch35"
            "${diag}/tiling"
            "${diag}/direct_launch")
        set(direct_includes
            "${operator_root}/op_kernel/arch35"
            "${operator_root}/op_host/arch35"
            "${grad_root}/op_kernel/arch35"
            "${grad_root}/op_kernel"
            "${diag}/direct_launch")
    else()
        message(FATAL_ERROR "Unknown NPU_VF_FORWARD_BACKEND=${backend}")
    endif()

    set(TESTKIT_HOST_SRCS "${host_sources}" PARENT_SCOPE)
    set(TESTKIT_HOST_INCLUDE_DIRS "${host_includes}" PARENT_SCOPE)
    set(TESTKIT_DIRECT_LAUNCH_SRCS "${direct_sources}" PARENT_SCOPE)
    set(TESTKIT_DIRECT_LAUNCH_INCLUDE_DIRS "${direct_includes}" PARENT_SCOPE)
endfunction()
