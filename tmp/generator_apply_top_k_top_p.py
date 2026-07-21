import random
import torch
from typing import Union, List

from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import InputCaseConfig, CaseConfig
from functools import reduce
import math


@GENERATOR_REGISTRY.register("gen_apply_top_k_top_p")
class AclnnApplyTopKTopPGenerator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)
        self.tensor_dim = 0
        self.range_is_null = False

    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        x_shape = case_config.inputs[0].shape
        print(x_shape)
        if len(x_shape) < 2 or x_shape[1] < 1:
            x_shape = [1, 1]
        batch_size = min(x_shape[0], 32768)
        vocab_size = min(x_shape[1], 126000)
        x_shape = [batch_size, vocab_size]
        case_config.inputs[0].shape = x_shape
        case_config.inputs[1].shape = [batch_size]
        case_config.inputs[2].shape = [batch_size]

        x_dtype = case_config.inputs[0].dtype
        case_config.inputs[1].dtype = x_dtype

        case_config.inputs[0].range_values = [-5, 5]
        case_config.inputs[1].range_values = [0, 1]
        case_config.inputs[2].range_values = [1, max(1, vocab_size - 1)]
        print(case_config)

        return case_config
