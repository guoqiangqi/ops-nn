# Root tests/CMakeLists.txt template. Adapt variable names to the current repo.

# Add extra tiling sources only if current repo requires them.
# set(_<Op>_TilingSourcesExt
#     ${<REPO_ROOT_VAR>}/<op_root>/op_host/<actual_tiling_source>.cpp
# )

# Append non-default arch only after confirming current repo arch mapping.
# list(APPEND ARCH_DIRECTORY <arch>)

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()
