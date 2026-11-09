# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""ATK executor for UnionSparseGen integer metadata outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch_npu  # noqa: F401

try:
    import cann_ops_nn as ops

    if not hasattr(ops, "union_sparse_gen"):
        raise ImportError
except ImportError:
    import cann_ops_nn_custom as ops

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden import build_union_sparse_gen  # noqa: E402


OP_NAME = "union_sparse_gen"
SPEC_PATH = Path(__file__).with_name("atk_union_sparse_gen_specs.json")


def _to_python(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _find_case_spec(value: Any) -> dict[str, Any] | None:
    value = _to_python(value)
    if isinstance(value, str) and "q_storage_lengths" in value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    if isinstance(value, dict):
        if "q_storage_lengths" in value:
            return value
        for item in value.values():
            found = _find_case_spec(item)
            if found is not None:
                return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _find_case_spec(item)
            if found is not None:
                return found
    return None


def _case_spec(input_data: InputDataset) -> dict[str, Any]:
    spec = _find_case_spec(input_data.kwargs) or _find_case_spec(input_data.args)
    if spec is None:
        raise TypeError(
            f"case_spec not found; kwargs={input_data.kwargs!r} args={input_data.args!r}"
        )
    spec.setdefault("op", OP_NAME)
    return spec


def _marker_device(input_data: InputDataset) -> torch.device:
    for value in input_data.kwargs.values():
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cpu")


def _build_inputs(spec: dict[str, Any], device: torch.device) -> dict[str, Any]:
    heads = int(spec["heads"])
    top_k = int(spec["top_k"])
    q_storage = [int(value) for value in spec["q_storage_lengths"]]
    kv_storage = [int(value) for value in spec["kv_storage_lengths"]]
    seq_q = spec.get("seq_used_q")
    seq_kv = spec.get("seq_used_kv")
    effective_q = q_storage if seq_q is None else [int(value) for value in seq_q]
    effective_kv = kv_storage if seq_kv is None else [int(value) for value in seq_kv]
    seed = int(spec.get("seed", 20261021))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    total_q = sum(q_storage)
    sparse_idx = torch.full((heads, total_q, top_k), -1, dtype=torch.int32)
    sparse_count = torch.zeros((heads, total_q), dtype=torch.int32)
    q_offsets = [0]
    kv_offsets = [0]
    for length in q_storage:
        q_offsets.append(q_offsets[-1] + length)
    for length in kv_storage:
        kv_offsets.append(kv_offsets[-1] + length)

    row = 0
    for request, q_len in enumerate(q_storage):
        block_y = int(spec.get("block_y", 8))
        request_blocks = (effective_kv[request] + block_y - 1) // block_y
        active_q = min(q_len, effective_q[request])
        for local in range(q_len):
            if local >= active_q:
                # Non-zero padding proves effective Q length excludes storage padding.
                sparse_count[:, row] = min(top_k, max(1, request_blocks))
                if request_blocks:
                    sparse_idx[:, row, 0] = 0
                row += 1
                continue
            if int(spec.get("residual_block_mode", 0)) == 1:
                visible = effective_kv[request] - effective_q[request] + local + 1
                request_blocks = max(0, visible // block_y)
            pattern = (local + request) % 5
            desired = (0, min(1, top_k), min(3, top_k), top_k // 2, top_k)[pattern]
            count = min(desired, request_blocks)
            sparse_count[:, row] = count
            if count:
                for head in range(heads):
                    if spec.get("duplicates", False):
                        values = (
                            torch.randint(
                                0,
                                request_blocks,
                                (count,),
                                generator=generator,
                            )
                            .sort()
                            .values
                        )
                    else:
                        values = (
                            torch.randperm(request_blocks, generator=generator)[:count]
                            .sort()
                            .values
                        )
                    if not spec.get("is_input_idx_sorted", True):
                        values = values[torch.randperm(count, generator=generator)]
                    sparse_idx[head, row, :count] = values
            row += 1

    return {
        "sparse_idx": sparse_idx.to(device),
        "sparse_count": sparse_count.to(device),
        "cu_sqlen_q": torch.tensor(q_offsets, dtype=torch.int32),
        "cu_sqlen_kv": None
        if spec.get("omit_cu_kv", False)
        else torch.tensor(kv_offsets, dtype=torch.int32),
        "seq_used_q": None if seq_q is None else torch.tensor(seq_q, dtype=torch.int32),
        "seq_used_kv": None
        if seq_kv is None
        else torch.tensor(seq_kv, dtype=torch.int32),
        "block_x": int(spec.get("block_x", 1)),
        "block_y": int(spec.get("block_y", 8)),
        "union_size": int(spec.get("union_size", 8)),
        "is_causal": bool(spec.get("is_causal", True)),
        "max_q_seqlen": int(spec.get("max_q_seqlen", -1)),
        "max_kv_seqlen": int(spec.get("max_kv_seqlen", -1)),
        "layout_sparse_pattern": int(spec.get("layout_sparse_pattern", 4)),
        "is_input_idx_sorted": bool(spec.get("is_input_idx_sorted", True)),
        "residual_block_mode": int(spec.get("residual_block_mode", 0)),
    }


def run_cpu(spec: dict[str, Any]):
    inputs = _build_inputs(spec, torch.device("cpu"))
    result = build_union_sparse_gen(
        inputs["sparse_idx"],
        inputs["sparse_count"],
        inputs["cu_sqlen_q"],
        inputs["cu_sqlen_kv"],
        seq_used_q=inputs["seq_used_q"],
        seq_used_kv=inputs["seq_used_kv"],
        block_y=inputs["block_y"],
        union_size=inputs["union_size"],
        is_causal=inputs["is_causal"],
        residual_block_mode=inputs["residual_block_mode"],
        is_input_idx_sorted=inputs["is_input_idx_sorted"],
        layout_sparse_pattern=inputs["layout_sparse_pattern"],
        max_kv_seqlen=inputs["max_kv_seqlen"],
        max_q_seqlen=inputs["max_q_seqlen"],
    )
    return (
        result.union_sparse_idx,
        result.union_sparse_count,
        result.exact_mask,
    )


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    inputs = _build_inputs(spec, _marker_device(input_data))
    return ops.union_sparse_gen(
        inputs["sparse_idx"],
        inputs["sparse_count"],
        inputs["cu_sqlen_q"],
        inputs["cu_sqlen_kv"],
        inputs["seq_used_q"],
        inputs["seq_used_kv"],
        block_x=inputs["block_x"],
        block_y=inputs["block_y"],
        union_size=inputs["union_size"],
        is_causal=inputs["is_causal"],
        residual_block_mode=inputs["residual_block_mode"],
        is_input_idx_sorted=inputs["is_input_idx_sorted"],
        layout_sparse_pattern=inputs["layout_sparse_pattern"],
        max_kv_seqlen=inputs["max_kv_seqlen"],
        max_q_seqlen=inputs["max_q_seqlen"],
    )


@register("executor_union_sparse_gen")
class FunctionApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionApi, self).__init__(task_result)
        self.task_result = task_result

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        del with_output
        try:
            spec = _case_spec(input_data)
        except TypeError:
            specs = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
            spec = specs[str(self.task_result.case_config.id)]
        if self.device in {"npu", "pyaclnn"}:
            return run_npu(spec, input_data)
        if self.device == "cpu":
            return run_cpu(spec)
        raise RuntimeError(f"unsupported ATK device: {self.device!r}")
