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
 * @file sigmoid_grad_v2_tiling_key.h
 */
#ifndef SIGMOID_GRAD_V2_TILING_KEY_H_
#define SIGMOID_GRAD_V2_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define SIGMOID_GRAD_V2_TPL_FLOAT 0
#define SIGMOID_GRAD_V2_TPL_FLOAT16 1
#define SIGMOID_GRAD_V2_TPL_BF16 2

ASCENDC_TPL_ARGS_DECL(SigmoidGradV2,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
        SIGMOID_GRAD_V2_TPL_FLOAT,
        SIGMOID_GRAD_V2_TPL_FLOAT16,
        SIGMOID_GRAD_V2_TPL_BF16));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
            SIGMOID_GRAD_V2_TPL_FLOAT,
            SIGMOID_GRAD_V2_TPL_FLOAT16,
            SIGMOID_GRAD_V2_TPL_BF16)));

#endif  // SIGMOID_GRAD_V2_TILING_KEY_H_
