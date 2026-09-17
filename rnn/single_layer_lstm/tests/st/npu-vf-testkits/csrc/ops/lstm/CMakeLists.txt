# ----------------------------------------------------------------------------------------------------------
# lstm -- torch.ops.npu_vf_testkits.lstm
#
# The kernel is NOT copied here. It is compiled straight out of the operator directory this testkit
# lives under, so the two can never drift apart; a stale copy would report a green run for code
# nobody ships. SLL_ROOT is set by the top-level CMakeLists.
# ----------------------------------------------------------------------------------------------------------

if(NOT EXISTS ${SLL_ROOT}/op_kernel/arch35/single_layer_lstm.cpp)
    message(FATAL_ERROR "No SingleLayerLstm kernel under ${SLL_ROOT} -- has the testkit been moved?")
endif()

if(NPU_VF_FORWARD_BACKEND STREQUAL "aclnn")
    # Only the C public ABI crosses from Torch's C++ ABI into CANN. Compiling
    # opdev/l0op into the Torch extension is not valid when their libstdc++ ABIs
    # differ. The candidate ACLNN DSO is built independently against CANN.
    set(ALL_PLUGIN_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/lstm_aclnn.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/lstm_aclnn_register.cpp
        CACHE INTERNAL "All plugin source files" FORCE)
    return()
endif()

# bisheng: only our launchers. Each #includes the operator's kernel after defining DTYPE_W, the
# renamed entry symbol and the two tiling macros the ops build would otherwise generate -- see the
# comment at the top of op_kernel/lstm_launch.inc. ONE TRANSLATION UNIT PER ELEMENT WIDTH, because
# the kernel is compiled once per DTYPE_W exactly as the ops packaging does it.
# Listing single_layer_lstm.cpp here as well would compile it a fourth time, with no DTYPE_W at all.
set(LSTM_KERNEL_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lstm_grad_launch.cpp
)
if(NOT NPU_VF_FORWARD_L0)
    list(APPEND LSTM_KERNEL_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lstm_launch_fp32.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lstm_launch_fp16.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lstm_launch_bf16.cpp)
endif()

# g++: host-side tiling (gert-free, see op_host/lstm_tiling.cpp) and the torch binding.
set(LSTM_PLUGIN_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/lstm_tiling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/lstm_grad_tiling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/lstm_plugin.cpp
)
if(NPU_VF_FORWARD_L0)
    list(APPEND LSTM_PLUGIN_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/lstm_l0.cpp
        ${SLL_ROOT}/op_api/single_layer_lstm.cpp)
endif()
if(NPU_VF_FORWARD_BACKEND STREQUAL "aclnn")
    list(APPEND LSTM_PLUGIN_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/lstm_aclnn.cpp)
endif()

register_direct_launch_op(
    "${LSTM_KERNEL_SRCS}"
    op_kernel
    "${LSTM_PLUGIN_SRCS}"
    op_kernel
)

# Both trees also need the operator's own headers. Everything we reuse --
# single_layer_lstm_budget.h, _tiling_data.h, _layout.h -- includes nothing but <cstdint>, which is
# why the host side pulls in no CANN ops headers at all.
# The backward operator is a sibling directory, not under SLL_ROOT: SingleLayerLstmGrad already
# existed upstream, we only drive it.
get_filename_component(SLL_GRAD_ROOT ${SLL_ROOT}/../single_layer_lstm_grad ABSOLUTE)
if(NOT EXISTS ${SLL_GRAD_ROOT}/op_kernel/arch35/single_layer_lstm_grad_regbase_small.h)
    message(FATAL_ERROR "No SingleLayerLstmGrad regbase kernel under ${SLL_GRAD_ROOT}")
endif()

set(_TEMP_KERNEL_INC ${ALL_KERNEL_INCLUDE_DIRS})
list(APPEND _TEMP_KERNEL_INC ${SLL_ROOT}/op_kernel/arch35 ${SLL_ROOT}/op_host/arch35
                             ${SLL_GRAD_ROOT}/op_kernel/arch35 ${SLL_GRAD_ROOT}/op_kernel)
set(ALL_KERNEL_INCLUDE_DIRS ${_TEMP_KERNEL_INC} CACHE INTERNAL "All kernel include directories")

set(_TEMP_PLUGIN_INC ${ALL_PLUGIN_INCLUDE_DIRS})
list(APPEND _TEMP_PLUGIN_INC ${SLL_ROOT}/op_kernel/arch35 ${SLL_ROOT}/op_host/arch35
                             ${SLL_GRAD_ROOT}/op_kernel/arch35 ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(ALL_PLUGIN_INCLUDE_DIRS ${_TEMP_PLUGIN_INC} CACHE INTERNAL "All plugin include directories")
