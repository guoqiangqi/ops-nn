#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import sys
import os
import numpy as np
import torch

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list

def sigmoid_cross_entropy_with_logits_grad_v2_golden(predict, target, gradOutput, weightOptional, posWeightOptional, gradient, reduction = "mean"):
    predict.requires_grad_(True)
    if reduction == "none":
        loss = torch.nn.BCEWithLogitsLoss(reduction=reduction, pos_weight=posWeightOptional, weight=weightOptional)
        output_data = loss(predict, target)
        output_data.backward(gradOutput)
        output_data = predict.grad
    else:
        loss = torch.nn.BCEWithLogitsLoss(reduction=reduction, pos_weight=posWeightOptional, weight=weightOptional)
        output_data = loss(predict, target)
        if reduction == "mean":
            grad_output = gradOutput.mean()
        else:
            grad_output = gradOutput.sum()
        output_data.backward(grad_output)
        output_data = predict.grad
    
    return output_data

def gen_data_and_golden(predict_shape_str, target_shape_str, gradOutput_shape_str, weightOptional_shape_str, posWeightOptional_shape_str, gradient_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    predict_shape, _ = parse_str_to_shape_list(predict_shape_str)
    target_shape, _ = parse_str_to_shape_list(target_shape_str)
    gradOutput_shape, _ = parse_str_to_shape_list(gradOutput_shape_str)
    weightOptional_shape, _ = parse_str_to_shape_list(weightOptional_shape_str)
    posWeightOptional_shape, _ = parse_str_to_shape_list(posWeightOptional_shape_str)
    gradient_shape, _ = parse_str_to_shape_list(gradient_shape_str)
    
    size = np.prod(predict_shape)
    size1 = np.prod(gradOutput_shape)
    predict_input = np.random.uniform(0, 1, size).reshape(predict_shape).astype(np_type)
    target_input = np.random.uniform(0, 1, size).reshape(target_shape).astype(np_type)
    gradOutput_input = np.random.uniform(0, 1, size1).reshape(gradOutput_shape).astype(np_type)
    weightOptional_input = np.random.uniform(0, 1, size).reshape(weightOptional_shape).astype(np_type)
    posWeightOptional_input = np.random.uniform(0, 1, size).reshape(posWeightOptional_shape).astype(np_type)
    gradient_input = np.random.uniform(0, 1, size).reshape(gradient_shape).astype(np_type)
    
    predict_tensor = torch.from_numpy(predict_input.astype(np.float32))
    target_tensor = torch.from_numpy(target_input.astype(np.float32))
    gradOutput_tensor = torch.from_numpy(gradOutput_input.astype(np.float32))
    weightOptional_tensor = torch.from_numpy(weightOptional_input.astype(np.float32))
    posWeightOptional_tensor = torch.from_numpy(posWeightOptional_input.astype(np.float32))
    gradient_tensor = torch.from_numpy(gradient_input.astype(np.float32))
    
    y_golden = sigmoid_cross_entropy_with_logits_grad_v2_golden(grads_tensor, features_tensor).numpy()
    tmp_golden = y_golden.astype(np_type)
    
    predict_input.astype(np_type).tofile(f"{d_type}_predict_input.bin")
    target_input.astype(np_type).tofile(f"{d_type}_target_input.bin")
    gradOutput_input.astype(np_type).tofile(f"{d_type}_gradOutput_input.bin")
    weightOptional_input.astype(np_type).tofile(f"{d_type}_weightOptional_input.bin")
    posWeightOptional_input.astype(np_type).tofile(f"{d_type}_posWeightOptional_input.bin")
    gradient_input.astype(np_type).tofile(f"{d_type}_gradient_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7])