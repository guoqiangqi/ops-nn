# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if(UT_TEST_ALL OR OP_GRAPH_UT)
    add_modules_ut_sources(HOSTNAME ${OP_GRAPH_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})

    # This operator has no graph pass object. Resolve optional plugins at generation
    # time so a real plugin target added by a later operator directory is retained.
    set(_rms_graph_plugin "${GRAPH_PLUGIN_NAME}_obj")
    set(_rms_optional_plugin "$<$<TARGET_EXISTS:${_rms_graph_plugin}>:${_rms_graph_plugin}>")
    foreach(_rms_link_property IN ITEMS LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
        get_target_property(_rms_links ${OP_GRAPH_MODULE_NAME}_static_lib ${_rms_link_property})
        if(NOT _rms_links)
            continue()
        endif()
        set(_rms_updated_links)
        foreach(_rms_link IN LISTS _rms_links)
            if("${_rms_link}" STREQUAL "${_rms_graph_plugin}")
                list(APPEND _rms_updated_links "${_rms_optional_plugin}")
            elseif("${_rms_link}" STREQUAL "$<LINK_ONLY:${_rms_graph_plugin}>")
                list(APPEND _rms_updated_links "$<LINK_ONLY:${_rms_optional_plugin}>")
            else()
                list(APPEND _rms_updated_links "${_rms_link}")
            endif()
        endforeach()
        set_property(TARGET ${OP_GRAPH_MODULE_NAME}_static_lib PROPERTY ${_rms_link_property} "${_rms_updated_links}")
    endforeach()
endif()
