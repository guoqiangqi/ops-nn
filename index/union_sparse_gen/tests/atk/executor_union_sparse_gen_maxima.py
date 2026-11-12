"""Python binding accuracy and exception-type checks, reported separately."""
import json
import os
from pathlib import Path
import torch
import torch_npu  # noqa: F401
import cann_ops_nn as ops
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from executor_union_sparse_gen_generalization import make_inputs, reference

_SPECS = None


@register("executor_union_sparse_gen_maxima")
class FunctionApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        del input_data, with_output
        global _SPECS
        if _SPECS is None:
            _SPECS = json.loads(Path(os.environ["USG_MAXIMA_SPECS"]).read_text())
        s = _SPECS[str(self.task_result.case_config.id)]
        inputs, qo, eq, ek = make_inputs(s)
        if self.device == "cpu":
            if s["expected_exception"]:
                return torch.tensor([s["expected_exception"]], dtype=torch.int32)
            return reference(s, inputs, qo, eq, ek)
        if self.device not in {"npu", "pyaclnn"}:
            raise RuntimeError("unsupported device "+self.device)
        actual, error = 0, ""
        try:
            out = ops.union_sparse_gen(inputs[0].npu(), inputs[1].npu(), *inputs[2:],
                                      block_x=1, block_y=s["block_y"], union_size=8,
                                      is_causal=True, layout_sparse_pattern=4,
                                      residual_block_mode=s["residual_block_mode"],
                                      is_input_idx_sorted=s["is_input_idx_sorted"], **s["maxima_kwargs"])
            torch.npu.synchronize()
        except (TypeError, RuntimeError) as e:
            actual = 1 if isinstance(e, TypeError) else 2
            error = str(e)
            if not s["expected_exception"]:
                raise
        with open(os.environ["USG_MAXIMA_TRACE"], "a") as f:
            f.write(json.dumps({"id":s["id"], "exception_code":actual, "error":error,
                                "mode":s["max_mode"], "suite":s["suite"]})+"\n")
        if s["expected_exception"]:
            return torch.tensor([actual], dtype=torch.int32, device="npu:0")
        return out
