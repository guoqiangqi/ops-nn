/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_resize_bilinear_v2_grad_proto.h
 * \brief SyncResizeBilinearV2Grad算子原型（GEIR）
 */

#ifndef OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_GRAD_H_
#define OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_GRAD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**

*@brief Backwards calculation of SyncResizeBilinearV2 (the Sync variant of ResizeBilinearV2, used by the
* Huawei TF adapter for dynamic-shape / width-cropped training graphs).

*@par Inputs:
*@li grads: A 4D float32 Tensor, represents the gradient of output of SyncResizeBilinearV2. Format must be
*     NCHW or NHWC.
*@li original_image: A 4D float Tensor, represents the image before resizing (it only carries the output
*     shape and is never dereferenced by the kernel). Format must be the same as grads. The N, C dimension
*     must be the same as grads.

*@par Outputs:
*@li y: A 4D float32 Tensor, represents the gradient of original_image. Format and shape must be the same
* as original_image.

*@par Attributes:
*@li size: An optional listInt which has two elements [H1, W1], the spatial dims of grads. In dynamic-shape
*     scenes the value is synchronized at runtime. Defaults to [].
*@li ori_image_size: An optional listInt which has two elements [H0, W0], the spatial dims of
*     original_image/y. In dynamic-shape scenes the value is synchronized at runtime. Defaults to [].
*@li src_start_w: An optional int, the source width crop offset, used to restore global coordinates after
*     parallel width-sliced resizing of a large image. Defaults to 0.
*@li dst_start_w: An optional int, the destination width crop offset, used to restore global coordinates
*     after parallel width-sliced resizing of a large image. Defaults to 0.
*@li align_corners: An optional bool. If true, the centers of the 4 corner pixels of the input and output
*     tensors are aligned, preserving the values at the corner pixels. Defaults to false.
*@li half_pixel_centers: An optional bool. If true, the center of pixels locate in [0.5, 0.5]. Defaults to
*     false. Mutually exclusive with align_corners.

*@par Third-party framework compatibility
*Semantic counterpart of tensorflow ResizeBilinearGrad (Sync attributes are a Huawei extension for
* dynamic-shape training scenes). The kernel is deterministic (per-output gather, no atomic add).
*/
REG_OP(SyncResizeBilinearV2Grad)
    .INPUT(grads, TensorType({DT_FLOAT}))
    .INPUT(original_image, TensorType::FloatingDataType())
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(size, ListInt, {})
    .ATTR(ori_image_size, ListInt, {})
    .ATTR(src_start_w, Int, 0)
    .ATTR(dst_start_w, Int, 0)
    .ATTR(align_corners, Bool, false)
    .ATTR(half_pixel_centers, Bool, false)
    .OP_END_FACTORY_REG(SyncResizeBilinearV2Grad)
} // namespace ge

#endif // OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_GRAD_H_
