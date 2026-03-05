/**
 	  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 	  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 	  * CANN Open Software License Agreement Version 2.0 (the "License").
 	  * Please refer to the License for details. You may not use this file except in compliance with the License.
 	  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 	  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 	  * See LICENSE in the root of the software repository for the full text of the License.
 	  */
 	 #ifndef OP_API_INC_DEFORMABLE_CONV2D_BACKWARD_CHECKER_H_
 	 #define OP_API_INC_DEFORMABLE_CONV2D_BACKWARD_CHECKER_H_
 	 
 	 #include "aclnn_convolution_backward.h"
 	 
 	 #include "matmul/common/op_host/op_api/matmul_util.h"
 	 #include "aclnn/aclnn_base.h"
 	 #include "aclnn_kernels/cast.h"
 	 #include "aclnn_kernels/common/op_error_check.h"
 	 #include "aclnn_kernels/contiguous.h"
 	 #include "aclnn_kernels/reshape.h"
 	 #include "aclnn_kernels/transpose.h"
 	 #include "aclnn_kernels/transdata.h"
 	 #include "../../common/op_host/op_api/conv_cube_util.h"
 	 #include "opdev/common_types.h"
 	 #include "opdev/data_type_utils.h"
 	 #include "opdev/format_utils.h"
 	 #include "opdev/op_dfx.h"
 	 #include "opdev/op_executor.h"
 	 #include "opdev/op_log.h"
 	 #include "opdev/platform.h"
 	 #include "opdev/shape_utils.h"
 	 #include "opdev/tensor_view_utils.h"
 	 #include "runtime/context.h"
 	 
 	 namespace Ops {
 	 namespace NN {
 	 namespace Conv {
 	 struct DeformableConv2dBackwardInputTensor{
 	   const aclTensor *gradOutput;
 	   const aclTensor *input;
 	   const aclTensor *weight;
 	   const aclTensor *offset_out_ori;
 	 };
 	 
 	 struct ConvolutionBackwardOutput {
 	   aclTensor *gradInput;
 	   aclTensor *gradWeight;
 	   aclTensor *gradBias;
 	   aclTensor *gradOffset;
 	 };
 	 
 	 struct ConvolutionBackwardResult {
 	   const aclTensor *gradInput;
 	   const aclTensor *gradWeight;
 	   const aclTensor *gradBias;
 	   const aclTensor *gradOffset;
 	 };
 	 
 	 struct DeformableConv2dBackwardParams {
 	   const aclIntArray *stride;
 	   const aclIntArray *padding;
 	   const aclIntArray *dilation;
 	   const bool transposed;
 	   const bool modulated;
 	   const int64_t groups;
 	   const int64_t deformable_groups;
 	   const aclIntArray *kernelSize;
 	 };
 	 
 	 const int kHDimNC1HWC0Idx = 2;
 	 const int kWDimNC1HWC0Idx = 3;
 	 const int kHDimNCHWIdx = 2;
 	 const int kWDimNCHWIdx = 3;
 	 const int kDILATIONHIdx = 0;
 	 const int kDILATIONWIdx = 1;
 	 const int kSTRIDEHIdx = 0;
 	 const int kSTRIDEWIdx = 1;
 	 const int kPADDINGUPIdx = 0;
 	 const int kPADDINGLEFTIdx = 1;
 	 const int kPadding4UpIdx = 0;
 	 const int kPadding4DownIdx = 1;
 	 const int kPadding4LeftIdx = 2;
 	 const int kPadding4RightIdx = 3;
 	 const int kPADDINGDIM = 4;
 	 const int kDILATIONSDIM = 5;
 	 const int kCONV2DDXHWDIM = 2;
 	 const int CONV1DINPUTDIM = 3;
 	 const int CONV2DINPUTDIM = 4;
 	 const int CONV3DINPUTDIM = 5;
 	 
 	 } // namespace Conv
      } // namespace NN
 	 }// namespace Ops
 	 #endif // OP_API_INC_DEFORMABLE_CONV2D_BACKWARD_CHECKER_H_