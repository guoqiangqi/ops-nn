# This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
#
# Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
# All Rights Reserved.
#
# Authors (accounts):
# - Zhang Taining <@Ja_Morant__>
# - Su Tonghua <@sutonghua>
# - Li Xing <@li-xingHIT>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# @file CMakeLists.txt

if((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(sigmoid_grad_v2_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/sigmoid_grad_v2_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/sigmoid_grad_v2_infershape.cpp)
    AddOpTestCase(sigmoid_grad_v2 "ascend910B1" "" "${sigmoid_grad_v2_tiling_files}")
endif()
