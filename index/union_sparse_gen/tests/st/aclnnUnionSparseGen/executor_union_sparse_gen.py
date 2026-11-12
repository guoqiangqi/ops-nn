# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""ATK CPU exact reference and NPU DUT / pure-small-op baseline.

Input construction and H2D copies run in init_by_input_data, outside timing.
The NPU baseline contains no calls to Union or CPU reference code.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
import torch
import torch_npu  # noqa: F401
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gen_atk_union_sparse_gen import spec_at
from union_sparse_gen_data import build_inputs, geometry
from npu_small_ops import SmallOps
from golden import build_union_sparse_gen, build_union_sparse_gen_fast


def reference(s, x, fast=True):
    fn = build_union_sparse_gen_fast if fast else build_union_sparse_gen
    r = fn(
        x["sparse_block_idx"],
        x["sparse_block_count"],
        x["cu_sqlen_q"],
        x["cu_sqlen_kv"],
        seq_used_q=x["seq_used_q"],
        seq_used_kv=x["seq_used_kv"],
        block_shape=s["block_shape"],
        mask_type=s.get("mask_type", 0),
        union_size=s["union_size"],
        is_input_idx_sorted=s["is_input_idx_sorted"],
        residual_block_mode=s["residual_block_mode"],
    )
    return r.union_sparse_idx, r.union_sparse_count, r.exact_mask


def fused(s, x):
    g, logical_blocks, _ = geometry(s)
    return torch.ops.cann_ops_nn.union_sparse_gen_launch(
        x["sparse_block_idx"],
        x["sparse_block_count"],
        x["cu_sqlen_q"],
        x["cu_sqlen_kv"],
        x["seq_used_q"],
        x["seq_used_kv"],
        s["block_shape"],
        s["union_size"],
        s.get("mask_type", 0),
        -1,
        -1,
        4,
        s["is_input_idx_sorted"],
        s["residual_block_mode"],
        g,
        logical_blocks,
    )


def digest(ts):
    z = hashlib.sha256()
    for t in ts:
        if t is not None:
            z.update(str(tuple(t.shape)).encode())
            z.update(t.cpu().numpy().tobytes())
    return z.hexdigest()


@register("executor_union_sparse_gen")
class FunctionApi(BaseApi):
    def init_by_input_data(self, input_data):
        # ATK can reorder generated cases and replace the report id.
        # The explicit case_id attribute remains attached to the generated shape.
        spec_id = int(input_data.kwargs["case_id"])
        self.spec = spec_at(spec_id)
        device = next(
            v.device for v in input_data.kwargs.values() if isinstance(v, torch.Tensor)
        )
        cpu = build_inputs(self.spec)
        for name, value in cpu.items():
            supplied = input_data.kwargs.get(name)
            if value is not None and isinstance(supplied, torch.Tensor):
                if supplied.shape != value.shape or supplied.dtype != torch.int32:
                    raise ValueError(
                        f"ATK {name} shape/dtype does not match case_id={spec_id}"
                    )
        for name in (
            "block_shape",
            "union_size",
            "mask_type",
            "is_input_idx_sorted",
            "residual_block_mode",
        ):
            if input_data.kwargs[name] != self.spec[name]:
                raise ValueError(f"ATK {name} does not match case_id={spec_id}")
        self.inputs = {
            n: v.to(device) if v is not None else None for n, v in cpu.items()
        }
        # Report real inputs, including intentionally omitted metadata; no marker tensor.
        input_data.kwargs.update(self.inputs)
        if self.device == "cpu":
            self.result = reference(self.spec, cpu)
        else:
            # Registers the production native launcher.
            import cann_ops_nn_custom  # noqa: F401

            self.runner = (
                SmallOps(
                    self.spec,
                    self.inputs,
                    os.environ["USG_ARCH"],
                    os.environ.get("USG_SMALL_ALGORITHM", "sort"),
                )
                if self.name == "small_ops"
                else None
            )
        if os.environ.get("USG_IDENTITY_DIR"):
            d = Path(os.environ["USG_IDENTITY_DIR"])
            d.mkdir(parents=True, exist_ok=True)
            (
                d / f"{self.device}_{self.name}_{self.task_result.case_config.id}.json"
            ).write_text(
                json.dumps(
                    dict(
                        spec=self.spec,
                        spec_id=spec_id,
                        report_id=int(self.task_result.case_config.id),
                        input_sha256=digest(cpu.values()),
                        geometry=geometry(self.spec),
                    )
                )
            )

    def __call__(self, input_data: InputDataset, with_output=False):
        if not hasattr(self, "inputs"):
            self.init_by_input_data(input_data)
        if self.device == "cpu":
            return self.result
        return (
            self.runner() if self.runner is not None else fused(self.spec, self.inputs)
        )
