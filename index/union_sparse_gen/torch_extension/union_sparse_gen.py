# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from typing import Optional, Tuple
import torch
import torch_npu  # noqa: F401
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library


def _capacity(k, width, logical, residual):
    torch._check(
        width == 8
        and residual == 0
        and 0 < k <= 9223372036854775807 // width - residual
        and 0 < logical <= 2147483647,
        lambda: "invalid width, residual mode, input capacity, or logical block bound",
    )
    return min(width * (k + residual), logical)


class UnionSparseGenOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("union_sparse_gen_launch")

    def sources(self):
        return ["csrc/union_sparse_gen.cpp"]

    def schema(self):
        return (
            "union_sparse_gen_launch(Tensor sparse_block_idx, Tensor sparse_block_count, Tensor? cu_sqlen_q=None, "
            "Tensor? cu_sqlen_kv=None, Tensor? seq_used_q=None, Tensor? seq_used_kv=None, "
            "int[] block_shape=[1,128], int union_size=8, int mask_type=0, "
            "int max_q_seqlen=-1, int max_kv_seqlen=-1, int layout_sparse_pattern=4, "
            "bool is_input_idx_sorted=True, int residual_block_mode=0, "
            "int totalq_union_num=0, int max_logical_blocks=1) -> (Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def meta(
            sparse_block_idx,
            sparse_block_count,
            cu_sqlen_q=None,
            cu_sqlen_kv=None,
            seq_used_q=None,
            seq_used_kv=None,
            block_shape=(1, 128),
            union_size=8,
            mask_type=0,
            max_q_seqlen=-1,
            max_kv_seqlen=-1,
            layout_sparse_pattern=4,
            is_input_idx_sorted=True,
            residual_block_mode=0,
            totalq_union_num=0,
            max_logical_blocks=1,
        ):
            torch._check(
                isinstance(block_shape, (list, tuple))
                and tuple(block_shape) == (1, 128)
                and union_size == 8
                and mask_type in (0, 1)
                and is_input_idx_sorted
                and residual_block_mode == 0,
                lambda: "unsupported block/mask_type attributes",
            )
            torch._check(
                layout_sparse_pattern == 4,
                lambda: "unsupported layout",
            )
            torch._check(
                cu_sqlen_kv is not None or seq_used_kv is not None,
                lambda: "KV lengths required",
            )
            torch._check(
                sparse_block_idx.dim() == 3 and totalq_union_num >= 0,
                lambda: "invalid input/groups",
            )
            torch._check(
                sparse_block_idx.numel() <= 9223372036854775807 // 4,
                lambda: "input byte size overflow",
            )
            torch._check(
                sparse_block_idx.shape[0] > 0
                and sparse_block_count.shape == sparse_block_idx.shape[:2]
                and sparse_block_idx.dtype == torch.int32
                and sparse_block_count.dtype == torch.int32,
                lambda: "sparse tensors must be int32 [H,T,K] and [H,T], with H > 0",
            )
            if cu_sqlen_q is None:
                torch._check(
                    seq_used_q is not None and seq_used_kv is not None,
                    lambda: "fixed slots require seq_used_q and seq_used_kv",
                )
                torch._check(
                    seq_used_q.dim() == 1 and seq_used_q.dtype == torch.int32,
                    lambda: "seq_used_q must be int32 [B]",
                )
                batch = seq_used_q.numel()
                torch._check(
                    sparse_block_idx.shape[1] == 0
                    if batch == 0
                    else sparse_block_idx.shape[1] % batch == 0,
                    lambda: "fixed slots require T divisible by B (T=0 when B=0)",
                )
            else:
                torch._check(
                    cu_sqlen_q.dim() == 1
                    and cu_sqlen_q.numel() >= 1
                    and cu_sqlen_q.dtype == torch.int32,
                    lambda: "cu_sqlen_q must be int32 [B+1]",
                )
                batch = cu_sqlen_q.numel() - 1
            for length, size in (
                (cu_sqlen_kv, batch + 1),
                (seq_used_q, batch),
                (seq_used_kv, batch),
            ):
                if length is not None:
                    torch._check(
                        length.dim() == 1
                        and length.numel() == size
                        and length.dtype == torch.int32,
                        lambda: "length tensors must have matching int32 batch geometry",
                    )
            torch._check(
                batch != 0 or totalq_union_num == 0, lambda: "B=0 requires G=0"
            )
            capacity = _capacity(
                sparse_block_idx.shape[2],
                union_size,
                max_logical_blocks,
                residual_block_mode,
            )
            torch._check(
                sparse_block_idx.shape[0] * totalq_union_num * capacity * block_shape[1]
                <= 9223372036854775807 // 4,
                lambda: "output byte size overflow",
            )
            options = dict(dtype=torch.int32, device="meta")
            return (
                torch.empty(
                    (sparse_block_idx.shape[0], totalq_union_num, capacity), **options
                ),
                torch.empty((sparse_block_idx.shape[0], totalq_union_num), **options),
                torch.empty(
                    (
                        sparse_block_idx.shape[0],
                        totalq_union_num,
                        capacity * block_shape[1],
                    ),
                    **options,
                ),
            )


union_sparse_gen_builder = UnionSparseGenOpBuilder()
union_sparse_gen_builder._ensure_initialized()


# This loader remains available until the module registers its native backend.
# The dedicated Meta implementation handles Fake calls without loading C++.
@impl(get_as_library(), union_sparse_gen_builder.name, "CompositeExplicitAutograd")
def union_sparse_gen_launch(
    sparse_block_idx,
    sparse_block_count,
    cu_sqlen_q=None,
    cu_sqlen_kv=None,
    seq_used_q=None,
    seq_used_kv=None,
    block_shape=(1, 128),
    union_size=8,
    mask_type=0,
    max_q_seqlen=-1,
    max_kv_seqlen=-1,
    layout_sparse_pattern=4,
    is_input_idx_sorted=True,
    residual_block_mode=0,
    totalq_union_num=0,
    max_logical_blocks=1,
):
    torch._check(
        sparse_block_idx.device.type in ("npu", "privateuseone"),
        lambda: "sparse_block_idx must be an NPU tensor",
    )
    torch._check(
        isinstance(block_shape, (list, tuple))
        and tuple(block_shape) == (1, 128)
        and union_size == 8
        and mask_type in (0, 1)
        and layout_sparse_pattern == 4
        and is_input_idx_sorted
        and residual_block_mode == 0,
        lambda: "supported spec: block_shape=[1,128]/W8/mask0/1/layout4/sorted=true/residual0",
    )
    return union_sparse_gen_builder.load().union_sparse_gen_launch(
        sparse_block_idx,
        sparse_block_count,
        cu_sqlen_q,
        cu_sqlen_kv,
        seq_used_q,
        seq_used_kv,
        block_shape,
        union_size,
        mask_type,
        max_q_seqlen,
        max_kv_seqlen,
        layout_sparse_pattern,
        is_input_idx_sorted,
        residual_block_mode,
        totalq_union_num,
        max_logical_blocks,
    )


def _cpu_lengths(name: str, tensor: torch.Tensor) -> list[int]:
    torch._check(
        tensor.device.type == "cpu",
        lambda: f"{name} must be CPU-visible metadata",
    )
    torch._check(
        tensor.dtype in (torch.int32, torch.int64),
        lambda: f"{name} must be int32 or int64",
    )
    torch._check(tensor.dim() == 1, lambda: f"{name} must be rank 1")
    values = [int(v) for v in tensor.tolist()]
    torch._check(
        all(0 <= value <= 2147483647 for value in values),
        lambda: f"{name} values must fit nonnegative int32 metadata",
    )
    return values


def _cpu_geometry_lengths(total_q, cu_q, cu_kv, used_q, used_kv):
    if cu_q is None:
        torch._check(
            used_q is not None and used_kv is not None,
            lambda: "fixed slots require seq_used_q and seq_used_kv",
        )
        q_lens, kv_lens = (
            _cpu_lengths("seq_used_q", used_q),
            _cpu_lengths("seq_used_kv", used_kv),
        )
        batch = len(q_lens)
        torch._check(len(kv_lens) == batch, lambda: "seq_used_kv batch mismatch")
        torch._check(
            total_q == 0 if batch == 0 else total_q % batch == 0,
            lambda: "fixed slots require T divisible by B (T=0 when B=0)",
        )
        slot = total_q // batch if batch else 0
        torch._check(
            all(n <= slot for n in q_lens),
            lambda: "seq_used_q exceeds fixed slot capacity",
        )
        if cu_kv is not None:
            torch._check(
                cu_kv.device.type == "cpu"
                and cu_kv.dtype in (torch.int32, torch.int64)
                and cu_kv.dim() == 1
                and cu_kv.numel() == batch + 1,
                lambda: "cu_sqlen_kv must have matching CPU batch geometry",
            )
        return q_lens, kv_lens, batch
    q_offsets = _cpu_lengths("cu_sqlen_q", cu_q)
    torch._check(
        len(q_offsets) >= 1 and q_offsets[0] == 0 and q_offsets[-1] == total_q,
        lambda: "cu_sqlen_q must start at 0 and cover T",
    )
    q_capacity = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
    torch._check(
        all(n >= 0 for n in q_capacity), lambda: "cu_sqlen_q must be nondecreasing"
    )
    batch = len(q_capacity)
    q_lens = q_capacity if used_q is None else _cpu_lengths("seq_used_q", used_q)
    torch._check(
        len(q_lens) == batch and all(n <= c for n, c in zip(q_lens, q_capacity)),
        lambda: "seq_used_q must be within cu_sqlen_q capacity",
    )
    if cu_kv is None:
        torch._check(used_kv is not None, lambda: "KV lengths required")
        kv_lens = _cpu_lengths("seq_used_kv", used_kv)
        torch._check(len(kv_lens) == batch, lambda: "seq_used_kv batch mismatch")
    else:
        kv_offsets = _cpu_lengths("cu_sqlen_kv", cu_kv)
        torch._check(
            len(kv_offsets) == batch + 1 and kv_offsets[0] == 0,
            lambda: "cu_sqlen_kv must start at 0 and match Q batch",
        )
        kv_capacity = [b - a for a, b in zip(kv_offsets, kv_offsets[1:])]
        torch._check(
            all(n >= 0 for n in kv_capacity),
            lambda: "cu_sqlen_kv must be nondecreasing",
        )
        kv_lens = (
            kv_capacity if used_kv is None else _cpu_lengths("seq_used_kv", used_kv)
        )
        torch._check(
            len(kv_lens) == batch and all(n <= c for n, c in zip(kv_lens, kv_capacity)),
            lambda: "seq_used_kv must be within cu_sqlen_kv capacity",
        )
    return q_lens, kv_lens, batch


def union_sparse_gen(
    sparse_block_idx: torch.Tensor,
    sparse_block_count: torch.Tensor,
    cu_sqlen_q: Optional[torch.Tensor] = None,
    cu_sqlen_kv: Optional[torch.Tensor] = None,
    seq_used_q: Optional[torch.Tensor] = None,
    seq_used_kv: Optional[torch.Tensor] = None,
    *,
    block_shape: Tuple[int, int] = (1, 128),
    union_size: int = 8,
    mask_type: int = 0,
    max_q_seqlen: int = -1,
    max_kv_seqlen: int = -1,
    layout_sparse_pattern: int = 4,
    is_input_idx_sorted: bool = True,
    residual_block_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the logical union and token-wise query bitmask metadata."""
    torch._check(
        sparse_block_idx.device.type == "npu",
        lambda: "sparse_block_idx must be an NPU tensor",
    )
    torch._check(
        sparse_block_count.device == sparse_block_idx.device,
        lambda: "sparse_block_count device mismatch",
    )
    torch._check(
        sparse_block_idx.dtype == torch.int32
        and sparse_block_count.dtype == torch.int32,
        lambda: "sparse_block_idx and sparse_block_count must be int32",
    )
    torch._check(
        sparse_block_idx.dim() == 3, lambda: "sparse_block_idx must be [H,T,K]"
    )
    torch._check(
        sparse_block_idx.numel() <= 9223372036854775807 // 4,
        lambda: "input byte size overflow",
    )
    torch._check(
        sparse_block_count.shape == sparse_block_idx.shape[:2],
        lambda: "sparse_block_count must be [H,T]",
    )
    # Validate scalar attributes together: separate symbolic checks add measurable
    # eager-call overhead for short kernels. Fake/host validation stays independent.
    torch._check(
        isinstance(block_shape, (list, tuple))
        and tuple(block_shape) == (1, 128)
        and union_size == 8
        and mask_type in (0, 1)
        and is_input_idx_sorted
        and layout_sparse_pattern == 4
        and residual_block_mode == 0,
        lambda: (
            f"unsupported attributes: block_shape={block_shape}, union_size={union_size}, "
            f"mask_type={mask_type}, layout_sparse_pattern={layout_sparse_pattern}, "
            f"residual_block_mode={residual_block_mode}, max_q_seqlen={max_q_seqlen}, max_kv_seqlen={max_kv_seqlen}"
        ),
    )
    q_lens, kv_lens, batch = _cpu_geometry_lengths(
        sparse_block_idx.shape[1], cu_sqlen_q, cu_sqlen_kv, seq_used_q, seq_used_kv
    )
    num_groups = sum((length + union_size - 1) // union_size for length in q_lens)
    max_logical_blocks = max(
        1,
        max(
            ((length + block_shape[1] - 1) // block_shape[1] for length in kv_lens),
            default=0,
        ),
    )
    capacity = _capacity(
        sparse_block_idx.shape[2], union_size, max_logical_blocks, residual_block_mode
    )
    torch._check(
        sparse_block_idx.shape[0] * num_groups * capacity * block_shape[1]
        <= 9223372036854775807 // 4,
        lambda: "output byte size overflow",
    )

    def to_npu(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=sparse_block_idx.device, dtype=torch.int32).contiguous()

    npu_cu_q = to_npu(cu_sqlen_q) if cu_sqlen_q is not None else None
    npu_cu_kv = (
        to_npu(cu_sqlen_kv)
        if cu_sqlen_q is not None and cu_sqlen_kv is not None
        else None
    )
    npu_seq_q = to_npu(seq_used_q) if seq_used_q is not None else None
    npu_seq_kv = to_npu(seq_used_kv) if seq_used_kv is not None else None
    torch._check(len(q_lens) == batch, lambda: "unreachable batch mismatch")
    return torch.ops.cann_ops_nn.union_sparse_gen_launch(
        sparse_block_idx,
        sparse_block_count,
        npu_cu_q,
        npu_cu_kv,
        npu_seq_q,
        npu_seq_kv,
        block_shape,
        union_size,
        mask_type,
        max_q_seqlen,
        max_kv_seqlen,
        layout_sparse_pattern,
        is_input_idx_sorted,
        residual_block_mode,
        num_groups,
        max_logical_blocks,
    )
