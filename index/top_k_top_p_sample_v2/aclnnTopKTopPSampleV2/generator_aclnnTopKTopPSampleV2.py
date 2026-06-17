# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
import random
from typing import Union, List

from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import InputCaseConfig, CaseConfig


@GENERATOR_REGISTRY.register("ascend_aclnn_top_k_top_p_sample_v2")
class AclnnTopKTopPSampleV2Generator(CaseGenerator):

    def __init__(self, config):
        super().__init__(config)

    def after_input_config(
                self,
                index: int,
                input_case: Union[InputCaseConfig, List[InputCaseConfig]]
        ) -> Union[InputCaseConfig, List[InputCaseConfig]]:

        if index == 0:
            self.logits_dtype = input_case.dtype
        if index == 2:
            input_case.dtype = self.logits_dtype
        if index == 4:
            input_case.dtype = self.logits_dtype

        return input_case

    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        inputs = case_config.inputs

        logits_input = None
        top_k_input = None
        top_p_input = None
        q_input = None
        min_ps_input = None

        for inp in inputs:
            if inp.name == "logits":
                logits_input = inp
            elif inp.name == "top_k":
                top_k_input = inp
            elif inp.name == "top_p":
                top_p_input = inp
            elif inp.name == "q":
                q_input = inp
            elif inp.name == "min_ps":
                min_ps_input = inp

        if logits_input is not None and logits_input.shape is not None:
            batch_size = logits_input.shape[0]

            if top_k_input is not None:
                top_k_input.shape = [batch_size]

            if top_p_input is not None:
                top_p_input.shape = [batch_size]

            if min_ps_input is not None and min_ps_input.shape is not None:
                min_ps_input.shape = [batch_size]

            if q_input is not None and q_input.shape is not None:
                q_input.shape = logits_input.shape

        is_need_sample_result_input = None
        for inp in inputs:
            if inp.name == "is_need_sample_result":
                is_need_sample_result_input = inp
                break

        if is_need_sample_result_input is not None:
            is_need_sample_result = is_need_sample_result_input.range_values
            if isinstance(is_need_sample_result, bool) and is_need_sample_result:
                for inp in inputs:
                    if inp.name == "q":
                        inp.shape = None
                        inp.range_values = None

        return case_config