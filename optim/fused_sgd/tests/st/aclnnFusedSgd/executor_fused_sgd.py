# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import torch
from dataclasses import dataclass
import numpy as np
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@dataclass
class SgdParams:
    param: any
    grad: any
    momentum_buffer: any
    lr: float
    momentum: float
    dampening: float
    weight_decay: float
    nesterov: bool
    maximize: bool
    is_first_step: bool


def single_tensor_sgd(sgd_params: SgdParams):
    param, grad, momentum_buffer, lr, momentum, dampening, weight_decay, nesterov, maximize, is_first_step = \
        sgd_params.param, sgd_params.grad, sgd_params.momentum_buffer, sgd_params.lr, sgd_params.momentum, \
        sgd_params.dampening, sgd_params.weight_decay, sgd_params.nesterov, sgd_params.maximize, \
        sgd_params.is_first_step

    lr = np.float32(lr)
    momentum = np.float32(momentum)
    dampening = np.float32(dampening)
    weight_decay = np.float32(weight_decay)

    if maximize:
        grad = -grad

    if weight_decay != 0.0:
        grad = grad + param * weight_decay

    if momentum != 0.0:
        if is_first_step:
            buf = grad.clone()
        else:
            buf = momentum_buffer * momentum + grad * (1.0 - dampening)

        momentum_buffer_new = buf.clone()

        if nesterov:
            grad = grad + buf * momentum
        else:
            grad = buf
    else:
        momentum_buffer_new = momentum_buffer

    param = param - lr * grad

    return param, grad, momentum_buffer_new


@register("function_aclnnFusedSgd")
class aclnnFusedSgdExecutor(BaseApi):

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        params_list = input_data.kwargs["params"]
        grads_list = input_data.kwargs["grads"]
        momentum_list = input_data.kwargs["momentumBufferList"]

        weight_decay = input_data.kwargs["weightDecay"]
        momentum = input_data.kwargs["momentum"]
        lr = input_data.kwargs["lr"]
        dampening = input_data.kwargs["dampening"]
        nesterov = input_data.kwargs["nesterov"]
        maximize = input_data.kwargs["maximize"]
        is_first_step = input_data.kwargs["isFirstStep"]

        grad_scale = input_data.kwargs.get("gradScale", None)
        found_inf = input_data.kwargs.get("foundInf", None)

        out_params_list = []
        out_grads_list = []
        out_momentum_list = []

        for i in range(len(params_list)):
            param = params_list[i]
            grad = grads_list[i]
            momentum_buf = momentum_list[i]

            if grad_scale is not None and grad_scale.numel() > 0 and torch.abs(grad_scale - 1.0).item() > 1e-8:
                grad = grad / grad_scale.to(grad.dtype)

            if maximize:
                grad = -grad

            sgd_params = SgdParams(
                param=param,
                grad=grad,
                momentum_buffer=momentum_buf,
                lr=lr,
                momentum=momentum,
                dampening=dampening,
                weight_decay=weight_decay,
                nesterov=nesterov,
                maximize=False,
                is_first_step=is_first_step,
            )

            out_p, out_g, out_m = single_tensor_sgd(sgd_params)
            out_params_list.append(out_p)
            out_grads_list.append(out_g)
            out_momentum_list.append(out_m)

        if len(out_params_list) == 1:
            return [out_params_list[0], out_grads_list[0], out_momentum_list[0]]
        return [out_params_list, out_grads_list, out_momentum_list]


@register("aclnnfunction_aclnnFusedSgd")
class aclnnfunctionExecutor(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        self.task_result.output_info_list = [self.task_result.output_info_list]
        return super().init_by_input_data(input_data)
