#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


def heaviside_reference(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.ones_like(x), torch.where(x < 0, torch.zeros_like(x), values))


@register("aclnn_heaviside")
class TorchHeaviside(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        return heaviside_reference(input_data.kwargs["x"], input_data.kwargs["values"])
