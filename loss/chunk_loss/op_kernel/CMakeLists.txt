# CATLASS: external headers under repo catlass/include.
# add_kernel_sources(OPTIONS "-I/abs/path") is NOT usable — gen_ops_compile_ini
# joins option_list with '/', so the include path is truncated to "options=-I".
# Follow matmul_emu_split_weight: keep catlass under this op_kernel tree so
# opc/src_copy sees #include "catlass/..." via the ascendc/chunk_loss include root.
get_filename_component(CATLASS_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../catlass/include" REALPATH)
if(NOT EXISTS "${CATLASS_INCLUDE_DIR}/catlass/catlass.hpp")
    message(FATAL_ERROR "CATLASS not found at ${CATLASS_INCLUDE_DIR}/catlass")
endif()

# Absolute symlink in source; src_copy (cp -r) preserves it for local opc builds.
file(CREATE_LINK "${CATLASS_INCLUDE_DIR}/catlass" "${CMAKE_CURRENT_SOURCE_DIR}/catlass" SYMBOLIC)

# custom_compile_options.ini preserves '/' (unlike kernel-options OPTIONS).
# Leave COMPUTE_UNIT empty → __ALLSOC__ (short-soc map has no ascend910_93/ascend950 keys).
# CATLASS_ARCH selects atlasa2 vs ascend950 ScaleGranularity headers (required by CATLASS).
if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    set(_CHUNK_LOSS_CATLASS_ARCH 3510)
else()
    set(_CHUNK_LOSS_CATLASS_ARCH 2201)
endif()
add_ops_compile_options(ChunkLoss
    OPTIONS "-I${CATLASS_INCLUDE_DIR}" "-DCATLASS_ARCH=${_CHUNK_LOSS_CATLASS_ARCH}")

add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93 ascend950
)
