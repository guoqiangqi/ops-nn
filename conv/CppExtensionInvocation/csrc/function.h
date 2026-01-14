/**
 * @file function.h
 *
 * Copyright (C) 2024-2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#ifndef FUNCTION_H
#define FUNCTION_H

#include <ATen/ATen.h>

at::Tensor conv3d_custom_autograd(const torch::Tensor &input, const torch::Tensor &weight,
                                  const c10::IntArrayRef &strides, const c10::IntArrayRef &pads,
                                  const c10::IntArrayRef &dilations, int64_t oriCout,
                                  const c10::optional<torch::Tensor> &bias, bool enableHF32);

#endif  //  FUNCTION_H
