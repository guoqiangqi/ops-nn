#!/usr/bin/python3
# -*- coding:utf-8 -*-
# Copyright 2022-2023 Huawei Technologies Co., Ltd
import numpy as np
import os


def mish_grad_golden(grad, x, tanhx=None, x_grad=None):
    """
    Calculate mish gradient golden reference
    
    Parameters
    ----------
    grad : np.ndarray
        gradient input
    x : np.ndarray
        input data
    tanhx : np.ndarray, optional
        tanh(softplus(x)) = tanh(ln(1+exp(x)))
    
    Returns
    -------
    output_grad : np.ndarray
        gradient output
    """
    dtype = x.dtype
    #print("dtype:\n",dtype)
    haveTanhx = 0 if tanhx == None else 1
    compute_dtype = np.float32 if dtype != np.float32 else dtype
    grad_compute = grad.astype(compute_dtype)
    x_compute = x.astype(compute_dtype)
    exp_x = np.exp(x_compute)
    if haveTanhx == 0:
        y1 = 1.0 / ((1.0 + exp_x) ** 2 + 1.0)
        golden = (grad_compute * ((4 * x_compute * exp_x * (exp_x + 1.0)) * (y1 ** 2) - (2.0 * y1) + 1.0))
    else:
        #
        tanhx_compute = tanhx.astype(compute_dtype)
        golden = (grad_compute * (tanhx_compute - x_compute * exp_x * (tanhx_compute ** 2 - 1.0) / (1.0 + exp_x)))
    x_grad = golden.astype(dtype)
    return [x_grad,]



def mish_grad_golden_tanhx(grad, x, tanhx=None, x_grad=None):
    """
    Calculate mish gradient golden reference
    
    Parameters
    ----------
    grad : np.ndarray
        gradient input
    x : np.ndarray
        input data
    tanhx : np.ndarray, optional
        tanh(softplus(x)) = tanh(ln(1+exp(x)))
    
    Returns
    -------
    output_grad : np.ndarray
        gradient output
    """
    dtype = x.dtype
    haveTanhx = 0 if tanhx.all() == None else 1
    compute_dtype = np.float32 if dtype != np.float32 else dtype
    grad_compute = grad.astype(compute_dtype)
    x_compute = x.astype(compute_dtype)
    exp_x = np.exp(x_compute)
    if haveTanhx == 0:
        y1 = 1.0 / ((1.0 + exp_x) ** 2 + 1.0)
        golden = (grad_compute * ((4 * x_compute * exp_x * (exp_x + 1.0)) * (y1 ** 2) - (2.0 * y1) + 1.0))
    else:
        #
        tanhx_compute = tanhx.astype(compute_dtype)
        golden = (grad_compute * (tanhx_compute - x_compute * exp_x * (tanhx_compute ** 2 - 1.0) / (1.0 + exp_x)))
    x_grad = golden.astype(dtype)
    return [x_grad,]








def mish_grad_msopst(grad, x, tanhx=None, x_grad=None):
    """
    Calculate mish gradient golden reference
    
    Parameters
    ----------
    grad : np.ndarray
        gradient input
    x : np.ndarray
        input data
    tanhx : np.ndarray, optional
        tanh(softplus(x)) = tanh(ln(1+exp(x)))
    
    Returns
    -------
    output_grad : np.ndarray
        gradient output
    """
    input_x = x["value"]
    input_grad = grad["value"]
    haveTanhx = 0 if tanhx == None else 1
    input_tanhx = tanhx["value"] if haveTanhx == 1 else 0
    dtype = input_x.dtype

    compute_dtype = np.float32 if dtype != np.float32 else dtype
    grad_compute = input_grad.astype(compute_dtype)
    x_compute = input_x.astype(compute_dtype)
    exp_x = np.exp(x_compute)
    if haveTanhx == 0:
        y1 = 1.0 / ((1.0 + exp_x) ** 2 + 1.0)
        golden = (grad_compute * ((4 * x_compute * exp_x * (exp_x + 1.0)) * (y1 ** 2) - (2.0 * y1) + 1.0))
    else:
        #
        tanhx_compute = input_tanhx.astype(compute_dtype)
        golden = (grad_compute * (tanhx_compute - x_compute * exp_x * (tanhx_compute ** 2 - 1.0) / (1.0 + exp_x)))
    x_grad = golden.astype(dtype)
    return [x_grad,]
