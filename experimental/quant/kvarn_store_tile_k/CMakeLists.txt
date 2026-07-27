# Operator-level CMake entry point.
add_subdirectory(op_host)
add_subdirectory(op_kernel)
if (ENABLE_TEST)
    add_subdirectory(tests)
endif()
