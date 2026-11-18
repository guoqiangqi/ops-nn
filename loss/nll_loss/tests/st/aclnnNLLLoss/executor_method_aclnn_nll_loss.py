# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import torch
import torch.nn.functional as F
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


torch.use_deterministic_algorithms(True)


@register("ascend_method_torch_nn_nllloss")
class MethodTorchNnNLLLoss(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        self_dtype = input_data.kwargs["self"].dtype
        input_data.kwargs["self"] = F.log_softmax(
            input_data.kwargs["self"].to(torch.float32), dim=-1
        ).to(self_dtype)
        input_data.kwargs["target"] = input_data.kwargs["target"].to(torch.int64)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["self"]
        target = input_data.kwargs["target"]
        weight = input_data.kwargs["weight"]
        reduction = input_data.kwargs["reduction"]
        ignore_index = input_data.kwargs["ignore_index"]

        ori_grad_dtype = x.dtype
        not_fp32 = ori_grad_dtype != torch.float32

        if self.device == "cpu" and not_fp32:
            x = x.to(torch.float32)
            weight = weight.to(torch.float32)
        loss, totalWeight = torch.ops.aten.nll_loss_forward(
            x, target, weight, reduction, ignore_index
        )
        if reduction == 0:
            totalWeight = torch.tensor(0.0, dtype=loss.dtype)
        output = (loss, totalWeight)
        if self.device == "cpu" and not_fp32:
            output = (loss.to(ori_grad_dtype), totalWeight.to(ori_grad_dtype))
        return output
