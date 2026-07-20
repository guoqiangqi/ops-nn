import random
from typing import Union, List

from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import InputCaseConfig, CaseConfig
from functools import reduce


@GENERATOR_REGISTRY.register("ascend_aclnn_unique_consecutive")
class UniqueConsecutiveGenerator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)
        self.dtype = int
        self.shape = []

    def after_input_config(
            self,
            index: int,
            input_case: Union[InputCaseConfig, List[InputCaseConfig]]
    ) -> Union[InputCaseConfig, List[InputCaseConfig]]:
        if index == 0:
            self.shape = input_case.shape
            self.dtype = input_case.dtype
        if index == 3:
            if len(self.shape) != 0:
                input_case.range_values = random.randint(-len(self.shape), len(self.shape) - 1)
            else:
                input_case.range_values = 0

        return input_case

    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        return case_config