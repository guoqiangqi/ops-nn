/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
 
#include "conv3d_tuning_tiling.h"
 
namespace tuningtiling {
DECLARE_STRUCT_RELATE_WITH_OP_V2(Conv3D, Conv3DInputArgs, aDtype, bDtype, cDtype, biasDtype, aShapeN, aShapeD,
                              aShapeH, aShapeW, bShapeN, bShapeC, bShapeD, bShapeH, bShapeW, cShapeD,
                              cShapeH, cShapeW, aFormat, bFormat, cFormat, groups, strideD,
                              strideH, strideW, dilationD, dilationH, dilationW, padHead, padTail, padTop,
                              padBottom, padLeft, padRight, biasFlag);
 
REGISTER_TUNING_TILING_CLASS(Conv3D, Conv3DTunnerTiling);
}  // namespace tuningtiling