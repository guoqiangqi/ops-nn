/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file sigmoid_grad_v2.h
 */
#ifndef OP_API_INC_LEVEL0_SIGMOID_GRAD_V2_H_
#define OP_API_INC_LEVEL0_SIGMOID_GRAD_V2_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* SigmoidGradV2(const aclTensor* y, const aclTensor* dy, aclOpExecutor* executor);
}  // namespace l0op

#endif  // OP_API_INC_LEVEL0_SIGMOID_GRAD_V2_H_
