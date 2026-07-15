#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ST (System Test): real NPU end-to-end test
#
# Principle:
#   ST tests are Python scripts executed by the ATK framework on a real NPU.
#   No C++ code is compiled here. This CMake file only installs test files
#   into the target test directory.
#
#   Key files:
#     - executor_*.py: CPU golden implementation and NPU executor
#     - atk_*.json:   test case configuration, including shape, dtype, and attributes
#
#   Run:
#     atk run -c atk_aclnnQuantMatmulActivationQuant.json
#

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
        DESTINATION tests/st/aclnnQuantMatmulActivationQuant
        FILES_MATCHING
        PATTERN "*.py"
        PATTERN "*.json")