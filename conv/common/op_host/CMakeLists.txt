#
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#/

if(TARGET ${OPHOST_NAME}_infer_obj)
    message(STATUS "Required target ${OPHOST_NAME}_infer_obj found!")
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/op_host/cube_util.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/op_host/log_util.cpp
    )
endif()
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE common ACLNNTYPE aclnn_exclude)
