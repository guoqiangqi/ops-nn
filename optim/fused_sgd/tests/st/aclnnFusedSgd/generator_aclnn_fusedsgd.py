# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import random
from typing import Union, List

from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import InputCaseConfig, CaseConfig


@GENERATOR_REGISTRY.register("ascend_generate_aclnn_fusedsgd")
class DefaultGenerator(CaseGenerator):

    def __init__(self, config):
        super().__init__(config)
        self.tensors_shape = []
        self.dtype = None
        self.tuple_numbers = 0

    def after_input_config(
            self,
            index: int,
            input_case: Union[InputCaseConfig, List[InputCaseConfig]]
    ) -> Union[InputCaseConfig, List[InputCaseConfig]]:
        if index == 0:
            self.tensors_shape = []
            self.dtype = input_case[0].dtype
            self.tuple_numbers = len(input_case)
            for case in input_case:
                case.dtype = self.dtype
                self.tensors_shape.append(case.shape)

        if isinstance(input_case, list) and input_case[0].type == 'tensors' and 0 < index <= 3:
            tensors_numbers = len(input_case)
            if tensors_numbers >= self.tuple_numbers:
                input_case = input_case[:self.tuple_numbers]
            else:
                random_case = self.gens[index]. \
                    get_scalar_by_number(self.tuple_numbers - tensors_numbers)
                input_case.extend(random_case)
            for i, case in enumerate(input_case):
                case.shape = self.tensors_shape[i]
                case.dtype = self.dtype

        if isinstance(input_case, list) and input_case[0].type == 'scalar' and index > 3:
            input_case.dtype = self.dtype

        return input_case
