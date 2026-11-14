# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""ASC SFA pytest golden calculation, without its input generator.

Source: ops-transformer attention/sparse_flash_attention/tests/pytest/sparse_flash_attention_golden.py. The calculation functions are copied verbatim.
"""

import math

import torch

SFA_S2_BASE_SIZE = 128


SFA_S2_TAIL_MIN_ORIGIN = 64


NEGATIVE_MIN_VALUE_FP32 = -torch.finfo(torch.float32).max


def gatherKV(
    k_tensor,
    v_tensor,
    sparse_indices_Indices,
    sparse_blocksize,
    sparse_blockcount,
    batch,
    n2Idx,
    s1Idx,
    curr_actualSeq,
    curr_actualSeq_q,
    sparse_mode,
):
    s2_sparse = list()
    if sparse_mode == 0:
        threshold = curr_actualSeq
    elif sparse_mode == 3:
        delta_s = curr_actualSeq - curr_actualSeq_q
        threshold = delta_s + s1Idx + 1
    validCount = min(sparse_blockcount, math.ceil(threshold / sparse_blocksize))
    for i in range(validCount):
        sparseIndicesId = sparse_indices_Indices[i]

        if sparseIndicesId == -1:
            break
        begin_Idx = sparseIndicesId * sparse_blocksize
        end_Idx = (
            begin_Idx + sparse_blocksize
            if begin_Idx + sparse_blocksize <= curr_actualSeq
            else curr_actualSeq
        )
        if begin_Idx >= threshold:
            continue
        if end_Idx <= threshold:
            s2_sparse.extend(range(begin_Idx, end_Idx))
        else:
            s2_sparse.extend(range(begin_Idx, threshold))

    emptyFlag = False
    if len(s2_sparse) == 0:
        k_sparse, v_sparse = [], []
        emptyFlag = True
    else:
        k_sparse, v_sparse = (
            k_tensor[batch, n2Idx, s2_sparse, :],
            v_tensor[batch, n2Idx, s2_sparse, :],
        )

    return emptyFlag, k_sparse, v_sparse


def online_softmax_bmm2(scale_res, v_sparse, sinks, q_dtype, quantize_exp):
    rows, kv_len = scale_res.shape
    dim = v_sparse.shape[1]
    if sinks is not None:
        running_max = sinks.float().reshape(rows).clone()
        running_sum = torch.ones_like(running_max)
    else:
        running_max = torch.full((rows,), float("-inf"), dtype=torch.float32)
        running_sum = torch.zeros(rows, dtype=torch.float32)
    acc = torch.zeros((rows, dim), dtype=torch.float32)

    for start in range(0, kv_len, SFA_S2_BASE_SIZE):
        chunk = scale_res[:, start : start + SFA_S2_BASE_SIZE]
        v_chunk = v_sparse[start : start + SFA_S2_BASE_SIZE].float()
        size = chunk.shape[1]
        if SFA_S2_TAIL_MIN_ORIGIN < size < SFA_S2_BASE_SIZE:
            # 尾块用 -FLT_MAX 补满 128 并参与 max/sum 归约，v 侧补 0
            pad = SFA_S2_BASE_SIZE - size
            chunk = torch.cat(
                (
                    chunk,
                    torch.full(
                        (rows, pad),
                        NEGATIVE_MIN_VALUE_FP32,
                        dtype=chunk.dtype,
                        device=chunk.device,
                    ),
                ),
                dim=-1,
            )
            v_chunk = torch.cat(
                (
                    v_chunk,
                    torch.zeros((pad, dim), dtype=v_chunk.dtype, device=v_chunk.device),
                ),
                dim=0,
            )

        new_max = torch.maximum(running_max, chunk.max(dim=-1).values)
        exp_chunk = torch.exp(chunk - new_max[:, None])
        rescale = torch.exp(running_max - new_max)

        exp_quantized = exp_chunk
        if quantize_exp:
            if q_dtype == "float16":
                exp_quantized = exp_chunk.to(torch.float16).float()
            elif q_dtype == "bfloat16":
                exp_quantized = exp_chunk.to(torch.bfloat16).float()

        # sum 用未量化的 fp32 exp（kernel 在 CastStoreExp128 之前完成归约）
        running_sum = running_sum * rescale + exp_chunk.sum(dim=-1)
        acc = acc * rescale[:, None] + torch.matmul(exp_quantized, v_chunk)
        running_max = new_max

    bmm2_res = acc / running_sum[:, None]
    return bmm2_res, running_max[:, None], running_sum[:, None]


def bmm1(q_curr, k_sparse, calc_dtype):
    # 极值输入（如 key_rope=BF16 上界）下 bmm1 真值可能超出 fp32 表示范围，
    # 此时采用 NPU matmul 结果
    # 其他场景保持 CPU matmul
    cpu_matmul = torch.matmul(q_curr.float(), k_sparse.float().T)
    if calc_dtype is not torch.bfloat16:
        return cpu_matmul
    try:
        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            return cpu_matmul
        device = torch.device("npu")
        q_dev = q_curr.to(device=device, dtype=torch.bfloat16)
        k_dev = k_sparse.to(device=device, dtype=torch.bfloat16)
        npu_matmul = torch.matmul(q_dev, k_dev.T).float().cpu()
        keep = torch.isfinite(npu_matmul) & torch.isfinite(cpu_matmul)
        return torch.where(keep, cpu_matmul, npu_matmul)
    except Exception:
        return cpu_matmul


def _t_increattention_bnsd(fa_param, quantize_exp=True):
    batch_size = fa_param["b"]
    numheads = fa_param["numHeads"]
    numKeyValueHeads = fa_param["numKeyValueHeads"]
    actualSeqLengths_q = fa_param["actualSeqLengths_q"]
    actualSeqLengths_kv = fa_param["actualSeqLengths_kv"]
    scaleValue = fa_param["scaleValue"]
    sparse_blocksize = fa_param["sparse_blocksize"]
    sparse_blockcount = fa_param["sparse_blockcount"]
    sparseIndicesIndices = fa_param["sparse_indices_bnsd_tensor"]
    out_shape_bnsd = fa_param["q_bnsd_shape"]
    out_shape_bnsd[-1] = fa_param["v_bnsd_shape"][-1]
    sparse_mode = fa_param["sparse_mode"]
    g = numheads // numKeyValueHeads
    sinks_tensor = fa_param.get("sinks_tensor")
    if sinks_tensor is not None:
        sinks_tensor = sinks_tensor.cpu().float()

    q_bnsd_tensor = fa_param["q_bnsd_tensor"].float()
    k_bnsd_tensor = fa_param["k_bnsd_tensor"].float()
    v_bnsd_tensor = k_bnsd_tensor[..., :512].clone()

    matmul_dtype = torch.float32
    y = torch.zeros(out_shape_bnsd, dtype=torch.float32)
    softmax_max = torch.zeros(fa_param["softmax_max_shape"], dtype=torch.float32)
    softmax_sum = torch.zeros(fa_param["softmax_sum_shape"], dtype=torch.float32)

    def set_softmax_lse(
        batch_idx, n2_idx, s1_idx, q_last_prefill, max_value, sum_value
    ):
        if not fa_param["return_softmax_lse"]:
            return
        if fa_param["layout_query"] == "BSND":
            softmax_max[batch_idx, n2_idx, s1_idx, :] = max_value
            softmax_sum[batch_idx, n2_idx, s1_idx, :] = sum_value
        else:
            softmax_max[n2_idx, q_last_prefill + s1_idx, :] = max_value
            softmax_sum[n2_idx, q_last_prefill + s1_idx, :] = sum_value

    for batch in range(batch_size):
        curr_actualSeq_q = actualSeqLengths_q[batch]
        curr_actualSeq = actualSeqLengths_kv[batch]
        qLastPrefill = 0 if batch == 0 else sum(actualSeqLengths_q[0:batch])
        for n2Idx in range(numKeyValueHeads):
            for s1Idx in range(curr_actualSeq_q):
                if s1Idx < curr_actualSeq_q - curr_actualSeq and sparse_mode != 0:
                    y[batch, n2Idx * g : (n2Idx + 1) * g, s1Idx, :] = torch.zeros(
                        [g, out_shape_bnsd[-1]], dtype=torch.float32
                    )
                    continue
                q_curr = q_bnsd_tensor[batch, n2Idx * g : (n2Idx + 1) * g, s1Idx, :]
                sparse_indices_Indices = sparseIndicesIndices[batch, n2Idx, s1Idx, :]

                emptyFlag, k_sparse, v_sparse = gatherKV(
                    k_bnsd_tensor,
                    v_bnsd_tensor,
                    sparse_indices_Indices,
                    sparse_blocksize,
                    sparse_blockcount,
                    batch,
                    n2Idx,
                    s1Idx,
                    curr_actualSeq,
                    curr_actualSeq_q,
                    sparse_mode,
                )
                cur_sinks = None
                if sinks_tensor is not None:
                    cur_sinks = sinks_tensor[n2Idx * g : (n2Idx + 1) * g]
                if emptyFlag:
                    if cur_sinks is not None:
                        set_softmax_lse(
                            batch,
                            n2Idx,
                            s1Idx,
                            qLastPrefill,
                            cur_sinks,
                            torch.ones_like(cur_sinks),
                        )
                    continue
                bmm1Res = bmm1(
                    q_curr,
                    k_sparse,
                    torch.bfloat16
                    if fa_param["q_dtype"] == "bfloat16"
                    else torch.float16,
                )
                scaleRes = bmm1Res * scaleValue

                # 与算子 arch35 的分块在线 softmax 对齐：s2 方向按 SFA_S2_BASE_SIZE
                bmm2Res, x_max, x_sum = online_softmax_bmm2(
                    scaleRes,
                    v_sparse,
                    cur_sinks,
                    fa_param["q_dtype"],
                    quantize_exp,
                )
                y[batch, n2Idx * g : (n2Idx + 1) * g, s1Idx, :] = bmm2Res
                set_softmax_lse(
                    batch, n2Idx, s1Idx, qLastPrefill, x_max[:, 0], x_sum[:, 0]
                )
    return y, softmax_max, softmax_sum
