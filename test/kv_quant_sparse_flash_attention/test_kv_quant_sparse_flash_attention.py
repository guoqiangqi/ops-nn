# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Self-contained QSFA precision tests: cases, inputs, ASC golden and compare.

The 100 in-file cases cover N64/N96/N128, dtype/layout, sparse indices, mask,
actual lengths, page/stride, routing and partition boundaries. The final case
includes eager execution and ACLGraph capture with three replays.

ASC CPU arithmetic and check_result are copied from the original QSFA tests.
Golden source SHA256: 22403450aa5bdfa0140ec4fc3eeaec0f7255593454f7aed1509fe1adb8c2a26a
Compare source SHA256: 3cfc42ce1529b2be035825fef3790ccba431c7ba2f75bb0e859f5205ee994536
Keep arithmetic and comparison thresholds intact when editing this module.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
import datetime
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pytest
import torch

# Match the other attention tests: import the sample module directly.
ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "samples/kv_quant_sparse_flash_attention"
sys.path.insert(0, str(SOURCE_DIR))


def cal_relative_diff_np_isclose(real_data, expect_data, type_str="fp16"):
    diff = abs(float(real_data) - float(expect_data))
    result = diff / (np.abs(expect_data) + 10e-10)
    return result


def display_output_np_isclose(
    real_data, expect_data, start, end, expect_fp32_data=None
):
    def display_inner(idx):
        j = idx + start
        diff_rate = cal_relative_diff_np_isclose(real_data[j], expect_data[j])

        if "inf" in str(expect_data[j]) or "nan" in str(expect_data[j]):
            diff_abs = "inf" if "inf" in str(expect_data[j]) else "nan"
            if expect_fp32_data is not None:
                print_log(
                    "%08d \t %-7s \t %-7s \t %-7s \t %-7s \t %-7s"
                    % (
                        start + idx + 1,
                        expect_fp32_data[j],
                        expect_data[j],
                        real_data[j],
                        diff_abs,
                        diff_rate,
                    )
                )
            else:
                print_log(
                    "%08d \t %-7s \t %-7s \t %-7s \t %-7s"
                    % (
                        start + idx + 1,
                        expect_data[j],
                        real_data[j],
                        diff_abs,
                        diff_rate,
                    )
                )
        else:
            diff_abs = abs(np.float64(expect_data[j]) - np.float64(real_data[j]))
            if expect_fp32_data is not None:
                print_log(
                    "%08d \t %0.7f \t %0.7f \t %0.7f \t %0.7f \t %0.7f"
                    % (
                        start + idx + 1,
                        expect_fp32_data[j],
                        expect_data[j],
                        real_data[j],
                        diff_abs,
                        diff_rate,
                    )
                )
            else:
                print_log(
                    "%08d \t %0.7f \t %0.7f \t %0.7f \t %0.7f"
                    % (
                        start + idx + 1,
                        expect_data[j],
                        real_data[j],
                        diff_abs,
                        diff_rate,
                    )
                )

    print_log(
        "---------------------------------------------------------------------------------------"
    )
    if expect_fp32_data is not None:
        print_log(
            "Loop \t ExpFP32Out \t ExpFP16Out \t NPUOut \tFpDiff(min) \t RateDiff"
        )
    else:
        print_log("Loop \t ExpectOut \t RealOut \t FpDiff \t RateDiff")
    print_log(
        "---------------------------------------------------------------------------------------"
    )
    split_count = int(end - start)
    if split_count <= 20:
        for i in range(split_count + 1):
            display_inner(i)
    else:
        for i in range(10):
            display_inner(i)
        print_log("...   \t   ...   \t   ...   \t   ...    \t   ...")
        for i in range(split_count - 10 + 1, split_count + 1):
            display_inner(i)


def print_log(data=None, level="INFO"):
    print(
        "[%s] [%s]-%s:%s - %s"
        % (
            datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S"),
            level,
            os.path.basename(sys._getframe().f_back.f_code.co_filename),
            str(sys._getframe().f_back.f_lineno).zfill(4),
            data,
        )
    )


def display_error_output(real_data, expect_data, err_idx, relative_diff):
    print_log(
        "Error Line-----------------------------------------------------------------------------"
    )
    print_log("Loop \t ExpectOut \t RealOut \t FpDiff \t RateDiff")
    print_log(
        "---------------------------------------------------------------------------------------"
    )
    count = 0
    len_err = len(err_idx)
    for i in err_idx:
        count += 1
        if count < 10 or (90 < count < 100):
            print_log(
                "%08d \t %.7f \t %.7f \t %.7f \t %.7f"
                % (
                    i,
                    expect_data[i],
                    real_data[i],
                    abs(np.float64(expect_data[i]) - np.float64(real_data[i])),
                    relative_diff[count - 1],
                )
            )
        elif count == 10 or (count == 100 and len_err > 100):
            dot_3 = "..."
            print_log(
                "%08s \t %07s \t %07s \t %07s \t %07s"
                % (dot_3, dot_3, dot_3, dot_3, dot_3)
            )
        elif count > 100:
            break

    print_log(
        "Max-RE line:---------------------------------------------------------------------------"
    )
    max_error = max(relative_diff)
    m_idx_list = err_idx[np.where(relative_diff == max_error)]
    m_count = 0
    for m_idx in m_idx_list:
        m_count += 1
        if m_count < 4:
            print_log(
                "%08d \t %.7f \t %.7f \t %.7f \t %.7f"
                % (
                    m_idx,
                    expect_data[m_idx],
                    real_data[m_idx],
                    abs(np.float64(expect_data[m_idx]) - np.float64(real_data[m_idx])),
                    max_error,
                )
            )
        else:
            break
    print_log(
        "---------------------------------------------------------------------------------------"
    )


def check_result(expect, npu_result):
    diff_thd = 0.005
    pct_thd = 0.005
    max_diff_hd = 10
    rtol = 0.005
    atol = 0.000025
    max_error_idx = 10000000

    real_data = npu_result.cpu().to(torch.float).numpy()
    data_compe = expect.cpu().to(torch.float).numpy()
    real_data = real_data.flatten()
    data_compe = data_compe.flatten()
    if real_data.size == 0 and real_data.size == data_compe.size:
        print_log(
            'The npu_output is [],and it is same as bm_output, the result of data_compare is "Pass"'
        )
        return "Pass", 100.0, 0
    start = 0
    end = real_data.size - 1
    if end < start:
        end = start
    max_error = 0
    result = "Failed"

    if real_data.size != data_compe.size:
        print_log(
            "Error,the size of npu output[%s] and benchmark[%s] is not equal."
            % (real_data.size, data_compe.size)
        )
        return result, 0.0, max_error
    overflows_count = (
        data_compe[np.isinf(data_compe)].size + data_compe[np.isnan(data_compe)].size
    )

    if overflows_count > 0:
        print_log(
            "Overflow,size:%s,benchmark_output:%s, %s"
            % (
                overflows_count,
                data_compe[np.isinf(data_compe)][0:10],
                data_compe[np.isnan(data_compe)][0:10],
            )
        )

    split_count = int(end - start + 1) if end != start else 1
    print_log("split_count:%s; max_diff_hd:%s;" % (float(split_count), max_diff_hd))

    has_nan_inf = False  # noqa: F841
    if (
        "nan" in str(real_data)
        or "inf" in str(real_data)
        or "nan" in str(data_compe)
        or "inf" in str(data_compe)
    ):
        has_nan_inf = True  # noqa: F841

    if npu_result.dtype == torch.bfloat16:
        rtol = 0.0078125
        atol = 0.0001
        diff_result = np.isclose(
            real_data.astype(np.float32),
            data_compe.astype(np.float32),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
    elif npu_result.dtype == "float8_e4m3fn":
        nan_mask = np.isnan(real_data)
        real_data[nan_mask] = 0
        arr_string = real_data.tobytes()
        real_data = np.frombuffer(arr_string, dtype="uint8")
        nan_mask = np.isnan(data_compe)
        data_compe[nan_mask] = 0
        arr_string = data_compe.tobytes()
        data_compe = np.frombuffer(arr_string, dtype="uint8")
        diff_result = np.isclose(
            real_data, data_compe, rtol=rtol, atol=atol, equal_nan=True
        )
    elif npu_result.dtype == "float8_e5m2":
        nan_mask = np.isnan(real_data)
        real_data[nan_mask] = 0
        nan_pos_inf = np.isposinf(real_data)
        real_data[nan_pos_inf] = 57344
        nan_neg_inf = np.isneginf(real_data)
        real_data[nan_neg_inf] = -57344

        arr_string = real_data.tobytes()
        real_data = np.frombuffer(arr_string, dtype="uint8")
        nan_mask = np.isnan(data_compe)
        data_compe[nan_mask] = 0
        nan_pos_inf = np.isposinf(data_compe)
        data_compe[nan_pos_inf] = 57344
        nan_neg_inf = np.isneginf(data_compe)
        data_compe[nan_neg_inf] = -57344

        arr_string = data_compe.tobytes()
        data_compe = np.frombuffer(arr_string, dtype="uint8")
        diff_result = np.isclose(
            real_data, data_compe, rtol=rtol, atol=atol, equal_nan=True
        )
    else:
        diff_result = np.isclose(
            real_data, data_compe, rtol=rtol, atol=atol, equal_nan=True
        )
    err_idx = np.where(diff_result != np.array((True,)))[0]

    if str(data_compe.dtype) == "bool":
        data_compe = data_compe.astype(np.int8)
        real_data = real_data.astype(np.int8)
    diff_abs = abs(data_compe - real_data)
    b1 = np.maximum(np.abs(real_data), (np.abs(data_compe)))
    b2 = float((1.0 / (1 << 14)) / diff_thd)
    b = np.add(np.maximum(b1, b2), 10e-10)
    eps = 10e-10
    err_diff = diff_abs / (b + eps)
    err_diff = err_diff[err_idx]

    fulfill_percent = float(split_count - err_idx.size) / float(split_count) * 100.0

    display_output_np_isclose(real_data, data_compe, start, end)
    pct_thd = (1 - pct_thd) * 100.0
    result = "Pass" if (fulfill_percent >= pct_thd) else "Failed"
    if len(err_diff) > 0:
        max_error = max(err_diff[0:max_error_idx])
        if max_error >= max_diff_hd:
            result = "Failed"
    print_log(
        "---------------------------------------------------------------------------------------"
    )
    print_log("Rtol   \t Atol   \t PctThd   \t PctRlt   \t Result")
    print_log(
        "---------------------------------------------------------------------------------------"
    )
    print_log(
        "%.4f    \t %.6f  \t %.2f%%   \t %.6f%%   \t %s"
        % (rtol, atol, pct_thd, fulfill_percent, result)
    )
    if len(err_diff) > 0:
        print_log(
            "Max-RelativeError is: %s. Threshold is: %s." % (max_error, max_diff_hd)
        )
    if result == "Failed":
        display_error_output(real_data, data_compe, err_idx, err_diff[0:max_error_idx])

    return result, fulfill_percent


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


def softmax(x, sinks=None):
    x = x.float()
    if sinks is not None:
        sinks = sinks.float().unsqueeze(1)
        x_max = torch.max(torch.cat([x, sinks], dim=-1), dim=-1, keepdim=True).values
    else:
        x_max = x.max(dim=-1, keepdim=True).values
    x_sub = x - x_max
    y = torch.exp(x_sub)
    x_sum = y.sum(dim=-1, keepdim=True)
    if sinks is not None:
        x_sum = x_sum + torch.exp(sinks - x_max)
    ans = y / x_sum
    return ans, x_max, x_sum


def _t_increattention_bnsd(fa_param):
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
    if sinks_tensor is None:
        sinks_tensor = torch.zeros(numheads, dtype=torch.float32)
    else:
        sinks_tensor = sinks_tensor.cpu().float()

    q_bnsd_tensor = fa_param["q_bnsd_tensor"]
    k_bnsd_tensor = fa_param["k_bnsd_tensor"].float()
    k_dequant_scale_bnsd_tensor = fa_param["k_dequant_scale_bnsd_tensor"].float()
    v_bnsd_tensor = fa_param["v_bnsd_tensor"].float()
    v_dequant_scale_bnsd_tensor = fa_param["v_dequant_scale_bnsd_tensor"].float()  # noqa: F841
    tile_size = 128
    if fa_param["q_dtype"] == "float16":
        k_bnsd_tensor[..., :512] = (
            k_bnsd_tensor[..., :512]
            * torch.repeat_interleave(k_dequant_scale_bnsd_tensor, tile_size, dim=-1)
        ).to(torch.float16)
    elif fa_param["q_dtype"] == "bfloat16":
        k_bnsd_tensor[..., :512] = (
            k_bnsd_tensor[..., :512]
            * torch.repeat_interleave(k_dequant_scale_bnsd_tensor, tile_size, dim=-1)
        ).to(torch.bfloat16)
    elif fa_param["q_dtype"] == "float32":
        k_bnsd_tensor[..., :512] = (
            k_bnsd_tensor[..., :512]
            * torch.repeat_interleave(k_dequant_scale_bnsd_tensor, tile_size, dim=-1)
        ).to(torch.float32)
    v_bnsd_tensor = k_bnsd_tensor[..., :512].clone()
    matmul_dtype = torch.float32  # noqa: F841
    y = torch.zeros(out_shape_bnsd, dtype=torch.float32)

    q_bnsd_tensor = fa_param["q_bnsd_tensor"].float()

    layout_query = fa_param["layout_query"]
    if layout_query == "BSND":
        lse_shape = [batch_size, numKeyValueHeads, out_shape_bnsd[2], g]
    else:
        total_t1 = sum(actualSeqLengths_q)
        lse_shape = [numKeyValueHeads, total_t1, g]
    softmax_max_all = torch.full(lse_shape, float("-inf"), dtype=torch.float32)
    softmax_sum_all = torch.zeros(lse_shape, dtype=torch.float32)

    t_offset = 0
    for batch in range(batch_size):
        curr_actualSeq_q = actualSeqLengths_q[batch]
        curr_actualSeq = actualSeqLengths_kv[batch]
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
                    continue
                k_dim = q_curr.shape[-1]
                rope_dim = 64
                nope_dim = k_dim - rope_dim
                nope_sum = torch.matmul(
                    q_curr[..., :nope_dim].to(torch.float64),
                    k_sparse[..., :nope_dim].to(torch.float64).T,
                )
                nope_quant = nope_sum
                acc = nope_quant.float()
                q_rope_f64 = q_curr[..., nope_dim:].to(torch.float64)
                k_rope_f64 = k_sparse[..., nope_dim:].to(torch.float64)
                for chunk_start in range(0, rope_dim, 16):
                    chunk_sum = torch.matmul(
                        q_rope_f64[..., chunk_start : chunk_start + 16],
                        k_rope_f64[..., chunk_start : chunk_start + 16].T,
                    )
                    acc = (acc.double() + chunk_sum).float()
                bmm1Res = acc
                scaleRes = bmm1Res * scaleValue
                softmax_res, x_max, x_sum = softmax(scaleRes, cur_sinks)
                exp_unnorm = torch.exp(scaleRes - x_max)
                if fa_param["q_dtype"] == "float16":
                    exp_quantized = exp_unnorm.to(torch.float16).float()
                elif fa_param["q_dtype"] == "bfloat16":
                    exp_quantized = exp_unnorm.to(torch.bfloat16).float()
                else:
                    exp_quantized = exp_unnorm
                bmm2Res = (
                    torch.matmul(
                        exp_quantized.to(torch.float64), v_sparse.to(torch.float64)
                    ).float()
                    / x_sum
                )
                y[batch, n2Idx * g : (n2Idx + 1) * g, s1Idx, :] = bmm2Res

                if layout_query == "BSND":
                    softmax_max_all[batch, n2Idx, s1Idx, :] = x_max.squeeze(-1)
                    softmax_sum_all[batch, n2Idx, s1Idx, :] = x_sum.squeeze(-1)
                else:
                    softmax_max_all[n2Idx, t_offset + s1Idx, :] = x_max.squeeze(-1)
                    softmax_sum_all[n2Idx, t_offset + s1Idx, :] = x_sum.squeeze(-1)
        t_offset += curr_actualSeq_q

    return y, softmax_max_all, softmax_sum_all


D, V, ROPE, ROW_BYTES = 576, 512, 64, 656


SCALE = 1.0 / 24.0


Q_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


KV_DTYPES = {"float8_e4m3fn": torch.float8_e4m3fn, "int8": torch.int8}


@dataclass(frozen=True)
class GeneralizationSpec:
    name: str
    layout_q: str = "TND"
    q_dtype: str = "bfloat16"
    kv_dtype: str = "float8_e4m3fn"
    q_lengths: tuple[int, ...] = (3, 1)
    kv_lengths: tuple[int, ...] = (37, 19)
    storage_s1: int = 4
    omit_actual_q: bool = False
    n_heads: int = 64
    k: int = 17
    block_size: int = 128
    sparse_mode: int = 3
    sinks_kind: str = "none"
    return_stats: bool = True
    prefix_lengths: tuple[int, ...] | None = None
    page_gaps: bool = False
    seed: int = 20261102


def _prefix(values):
    result = [0]
    for value in values:
        result.append(result[-1] + value)
    return result


def make_generalization_case(spec):
    """Pack 512 quant bytes + 64 Q_T rope values + four FP32 scales.

    INT8 is symmetric: there is no zero point or offset in an ASC QSFA row.
    The returned public KV is a bitwise view, never a numeric cast of bytes.
    """
    if len(spec.q_lengths) != len(spec.kv_lengths):
        raise ValueError("actual Q/KV batch counts differ")
    if spec.layout_q not in ("TND", "BSND"):
        raise ValueError("layout_q must be TND or BSND")
    if spec.omit_actual_q and spec.layout_q != "BSND":
        raise ValueError("TND requires cumulative actual Q ends")
    if spec.layout_q == "BSND" and max(spec.q_lengths) > spec.storage_s1:
        raise ValueError("actual Q exceeds BSND storage")
    if spec.omit_actual_q and any(x != spec.storage_s1 for x in spec.q_lengths):
        raise ValueError("omitted BSND actual Q means every storage row is valid")
    gen = torch.Generator().manual_seed(spec.seed)
    q_dtype, kv_dtype = Q_DTYPES[spec.q_dtype], KV_DTYPES[spec.kv_dtype]
    batches = len(spec.q_lengths)
    pages = math.ceil(max(1, max(spec.kv_lengths)) / spec.block_size)
    kv_storage = pages * spec.block_size
    shape = (batches, kv_storage, V)
    if kv_dtype == torch.int8:
        raw = torch.randint(-8, 9, shape, generator=gen, dtype=torch.int8)
        # Signed extrema on both sides of all four group128 boundaries.
        raw[..., (0, 128, 256, 384)] = -128
        raw[..., (127, 255, 383, 511)] = 127
    else:
        raw = (torch.randn(shape, generator=gen) * 2).to(kv_dtype)
    scales = 0.125 + torch.rand((batches, kv_storage, 4), generator=gen) * 0.375
    rope = (torch.randn((batches, kv_storage, ROPE), generator=gen) * 0.5).to(q_dtype)
    nope = (raw.float() * scales.repeat_interleave(128, dim=-1)).to(q_dtype)
    logical_k = torch.cat((nope, rope), dim=-1)
    packed = torch.cat(
        (raw.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)),
        dim=-1,
    )
    assert packed.shape[-1] == ROW_BYTES
    table = torch.randperm(batches * pages, generator=gen).reshape(batches, pages).int()
    physical = torch.empty(
        (batches * pages, spec.block_size, 1, ROW_BYTES), dtype=torch.uint8
    )
    physical[table.long().flatten()] = packed.reshape_as(physical)
    rows = sum(spec.q_lengths) if spec.layout_q == "TND" else batches * spec.storage_s1
    q_flat = (torch.randn((rows, spec.n_heads, D), generator=gen) * 0.25).to(q_dtype)
    q = (
        q_flat
        if spec.layout_q == "TND"
        else q_flat.reshape(batches, spec.storage_s1, spec.n_heads, D)
    )
    indices = torch.full((rows, spec.k), -1, dtype=torch.int32)
    counts = torch.zeros(rows, dtype=torch.int32)
    row_batch, row_local, valid_q = [], [], []
    for b, q_len in enumerate(spec.q_lengths):
        storage = q_len if spec.layout_q == "TND" else spec.storage_s1
        for local in range(storage):
            row = len(row_batch)
            row_batch.append(b)
            row_local.append(local)
            valid_q.append(local < q_len)
            if local >= q_len:
                # Poison padded rows: kernel must suppress them using actualQ,
                # independently of their nonzero Q and nonempty sparse indices.
                indices[row] = 0
                continue
            visible = spec.kv_lengths[b]
            if spec.sparse_mode == 3:
                visible = visible - q_len + local + 1
            wanted = (
                spec.k
                if spec.prefix_lengths is None
                else spec.prefix_lengths[row % len(spec.prefix_lengths)]
            )
            count = max(0, min(spec.k, visible, spec.kv_lengths[b], wanted))
            counts[row] = count
            if count:
                indices[row, :count] = torch.randint(
                    visible, (count,), generator=gen, dtype=torch.int32
                )
    indices = (
        indices.reshape(rows, 1, spec.k)
        if spec.layout_q == "TND"
        else indices.reshape(batches, spec.storage_s1, 1, spec.k)
    )
    sinks = None
    if spec.sinks_kind == "zero":
        sinks = torch.zeros(spec.n_heads, dtype=torch.float32)
    elif spec.sinks_kind == "finite":
        sinks = torch.randn(spec.n_heads, generator=gen)
    elif spec.sinks_kind != "none":
        raise ValueError("unknown sinks_kind")
    actual_q = (
        None
        if spec.omit_actual_q
        else torch.tensor(
            _prefix(spec.q_lengths)[1:] if spec.layout_q == "TND" else spec.q_lengths,
            dtype=torch.int32,
        )
    )
    return dict(
        spec=spec,
        q=q,
        indices=indices,
        sinks=sinks,
        actual_q=actual_q,
        actual_kv=torch.tensor(spec.kv_lengths, dtype=torch.int32),
        raw=raw,
        scales=scales,
        rope=rope,
        logical_k=logical_k,
        packed=packed,
        physical=physical,
        table=table,
        counts=counts,
        row_batch=row_batch,
        row_local=row_local,
        valid_q=torch.tensor(valid_q, dtype=torch.bool),
    )


def reference_generalization_asc(case):
    """Adapt DSL-generated tensors to the unmodified ASC BNSD CPU core.

    Only CPU reference views are padded. Kernel inputs, page tables, packed KV,
    strides and actual lengths are unchanged. Raw quantized K is passed to ASC
    so that dequantization and Q-dtype rounding happen exactly once in its core.
    Neither output nor statistics are rounded after the ASC computation.
    """
    spec = case["spec"]
    batches, n = len(spec.q_lengths), spec.n_heads
    if spec.layout_q == "BSND":
        q_bnsd = case["q"].permute(0, 2, 1, 3)
        indices = case["indices"].permute(0, 2, 1, 3)
    else:
        q_bnsd = torch.zeros(
            (batches, n, max(spec.q_lengths), D), dtype=case["q"].dtype
        )
        indices = torch.full(
            (batches, 1, max(spec.q_lengths), spec.k), -1, dtype=torch.int32
        )
        offset = 0
        for batch, length in enumerate(spec.q_lengths):
            q_bnsd[batch, :, :length] = case["q"][offset : offset + length].transpose(
                0, 1
            )
            indices[batch, 0, :length] = case["indices"][offset : offset + length, 0]
            offset += length
    k_bnsd = torch.cat((case["raw"].float(), case["rope"].float()), dim=-1).unsqueeze(1)
    scales = case["scales"].unsqueeze(1)
    params = dict(
        b=batches,
        numHeads=n,
        numKeyValueHeads=1,
        actualSeqLengths_q=list(spec.q_lengths),
        actualSeqLengths_kv=case["actual_kv"].tolist(),
        scaleValue=SCALE,
        sparse_blocksize=1,
        sparse_blockcount=spec.k,
        sparse_indices_bnsd_tensor=indices,
        q_bnsd_shape=list(q_bnsd.shape),
        v_bnsd_shape=list(k_bnsd[..., :V].shape),
        sparse_mode=spec.sparse_mode,
        sinks_tensor=case["sinks"],
        q_bnsd_tensor=q_bnsd,
        k_bnsd_tensor=k_bnsd,
        k_dequant_scale_bnsd_tensor=scales,
        v_bnsd_tensor=k_bnsd[..., :V],
        v_dequant_scale_bnsd_tensor=scales,
        q_dtype=spec.q_dtype,
        layout_query=spec.layout_q,
    )
    out, maximum, total = _t_increattention_bnsd(params)
    if spec.layout_q == "BSND":
        return out.permute(0, 2, 1, 3), maximum, total
    out_tnd = torch.cat(
        [
            out[batch, :, :length].transpose(0, 1)
            for batch, length in enumerate(spec.q_lengths)
        ],
        dim=0,
    )
    return out_tnd, maximum, total


def _assert_packing(case):
    packed, spec = case["packed"], case["spec"]
    assert torch.equal(
        packed[..., :V].view(KV_DTYPES[spec.kv_dtype]).float(), case["raw"].float()
    )
    assert torch.equal(
        packed[..., V : V + ROPE * 2].contiguous().view(Q_DTYPES[spec.q_dtype]),
        case["rope"],
    )
    assert torch.equal(
        packed[..., V + ROPE * 2 :].contiguous().view(torch.float32), case["scales"]
    )
    recovered = case["physical"][case["table"].long().flatten()].reshape_as(packed)
    assert torch.equal(recovered, packed)


def check_public_contract(function):
    signature = inspect.signature(function)
    required = (
        "query",
        "key",
        "value",
        "sparse_indices",
        "scale_value",
        "key_quant_mode",
        "value_quant_mode",
    )
    defaults = dict(
        key_dequant_scale=None,
        value_dequant_scale=None,
        block_table=None,
        actual_seq_lengths_query=None,
        actual_seq_lengths_kv=None,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv="BSND",
        sparse_mode=3,
        pre_tokens=(1 << 63) - 1,
        next_tokens=(1 << 63) - 1,
        attention_mode=0,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        key_dtype=None,
        value_dtype=None,
        sinks=None,
        return_softmax_lse=False,
    )
    assert tuple(signature.parameters) == required + tuple(defaults), str(signature)
    for name in required:
        parameter = signature.parameters[name]
        assert parameter.default is inspect.Parameter.empty, name
        assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD, name
    for name, value in defaults.items():
        parameter = signature.parameters[name]
        assert parameter.default == value, (name, parameter.default, value)
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, name
    return dict(pass_=True, signature=str(signature), source="ASC Torch public wrapper")


def _configure_kernel_timeout():
    """Opt-in debug control; absent environment leaves ACL configuration alone."""
    requested = os.environ.get("QSFA_KERNEL_TIMEOUT_SECONDS")
    if requested is None:
        return None
    try:
        seconds = int(requested)
    except ValueError as error:
        raise ValueError("QSFA_KERNEL_TIMEOUT_SECONDS must be an integer") from error
    if not 1 <= seconds <= 0xFFFFFFFF:
        raise ValueError("QSFA_KERNEL_TIMEOUT_SECONDS must be in 1..4294967295")
    runtime = ctypes.CDLL("libascendcl.so")
    set_timeout = runtime.aclrtSetOpExecuteTimeOut
    set_timeout.argtypes = [ctypes.c_uint32]
    set_timeout.restype = ctypes.c_int
    status = set_timeout(seconds)
    if status != 0:
        raise RuntimeError(f"aclrtSetOpExecuteTimeOut({seconds}) returned {status}")
    return seconds


@dataclass(frozen=True)
class WhiteboxCase:
    spec: GeneralizationSpec
    category: str
    coverage: tuple[str, ...]
    addr_mode: str = "auto"
    expected_addr: str | None = None
    gap_bytes: int = 0
    index_pattern: str = "random"


def whitebox_cases(cores=28):
    cases = []

    def add(
        category, tags, *, mode="auto", expected=None, gap=0, pattern="random", **kwargs
    ):
        name = f"wb{len(cases) + 1:03d}_{category}_n{kwargs.get('n_heads', 64)}"
        spec = GeneralizationSpec(name, seed=2026110300 + len(cases), **kwargs)
        cases.append(
            WhiteboxCase(spec, category, tuple(tags), mode, expected, gap, pattern)
        )

    for n in (64, 96, 128):
        for layout in ("TND", "BSND"):
            for q_type in ("bfloat16", "float16"):
                for kv_type in ("float8_e4m3fn", "int8"):
                    pos = len(cases)
                    add(
                        "dtype_layout",
                        (
                            "q-layout",
                            "q-dtype",
                            "kv-dequant-group128",
                            "mask",
                            "sink-lse",
                        ),
                        n_heads=n,
                        layout_q=layout,
                        q_dtype=q_type,
                        kv_dtype=kv_type,
                        q_lengths=(3, 1),
                        kv_lengths=(37, 19),
                        storage_s1=4,
                        sparse_mode=0 if (pos // 2 + pos % 2 + pos // 8) % 2 else 3,
                        sinks_kind=("none", "zero", "finite")[pos % 3],
                        return_stats=bool((pos // 2 + pos // 4 + pos // 8) % 2),
                        expected="local",
                    )
    for n in (64, 96, 128):
        for k in (1, 127, 128, 129, 640, 2048):
            add(
                "k_tile",
                ("tile128-tail", "zero-prefix", "paired-dma", "sentinel-prefix"),
                n_heads=n,
                k=k,
                q_lengths=(4,),
                kv_lengths=(2051,),
                prefix_lengths=(0, 1, max(1, k - 1), k),
                sinks_kind="finite",
                sparse_mode=0,
                expected="local",
                pattern="sequential",
            )
    for n in (64, 96, 128):
        for page in (1, 48, 64, 128, 256, 1024):
            gap = 32 if page == 128 else 0
            add(
                "page_stride",
                (
                    "page-tail",
                    "physical-page-shuffle",
                    "stride0-non-row-multiple" if gap else "page-size",
                ),
                n_heads=n,
                block_size=page,
                q_lengths=(3, 2),
                kv_lengths=(2 * page + 1, page + 3),
                k=129,
                prefix_lengths=(0, 1, 127, 128, 129),
                sparse_mode=0,
                gap=gap,
                expected="local" if page in (64, 256) else "off",
                sinks_kind="finite",
            )
    for n in (64, 96, 128):
        for rows in (128, 129):
            add(
                "route_rows",
                ("local-pipe-row-boundary", "prepass-group-tail"),
                n_heads=n,
                q_lengths=(rows,),
                kv_lengths=(257,),
                k=129,
                prefix_lengths=(0, 1, 128, 129),
                sparse_mode=0,
                expected="local" if rows == 128 else "pipe",
                return_stats=False,
            )
        if n != 64:
            add(
                "route_force_off",
                ("scalar-gather",),
                n_heads=n,
                q_lengths=(5,),
                kv_lengths=(2051,),
                k=129,
                mode="off",
                expected="off",
                sparse_mode=0,
            )
        add(
            "route_force_local",
            ("local-vector-k2048",),
            n_heads=n,
            q_lengths=(5,),
            kv_lengths=(2051,),
            k=2048,
            prefix_lengths=(1, 128, 129, 2047, 2048),
            mode="local",
            expected="local",
            sinks_kind="finite",
        )
        add(
            "route_force_pipe",
            ("pipe-ring-reuse", "cross-query-pipeline"),
            n_heads=n,
            q_lengths=(42 * (cores // (2 if n > 64 else 1)),),
            kv_lengths=(257,),
            k=129,
            prefix_lengths=(0, 1, 128, 129),
            sparse_mode=0,
            mode="pipe",
            expected="pipe",
            return_stats=False,
        )
        add(
            "route_k2049",
            ("vector-capacity-fallback",),
            n_heads=n,
            q_lengths=(3,),
            kv_lengths=(2051,),
            k=2049,
            prefix_lengths=(1, 129, 2049),
            expected="off",
            sinks_kind="finite",
            return_stats=False,
        )
    for n in (64, 96, 128):
        add(
            "actual_tnd_empty",
            ("tnd-raw-ends", "empty-batch", "mask-leading-empty", "zero-kv"),
            n_heads=n,
            q_lengths=(0, 5, 0, 2),
            kv_lengths=(0, 2, 0, 0),
            k=17,
            sinks_kind="finite",
            expected="local",
        )
        add(
            "actual_bsnd",
            ("bsnd-independent-lengths", "invalid-q-zero", "causal-mask"),
            n_heads=n,
            layout_q="BSND",
            q_lengths=(2, 0, 3),
            storage_s1=4,
            kv_lengths=(129, 0, 5),
            k=129,
            sinks_kind="none",
            expected="local",
        )
        add(
            "actual_bsnd_none",
            ("bsnd-actual-none", "sink-none", "lse-disabled"),
            n_heads=n,
            layout_q="BSND",
            q_lengths=(3, 3),
            storage_s1=3,
            omit_actual_q=True,
            kv_lengths=(129, 129),
            k=17,
            sparse_mode=0,
            return_stats=False,
            expected="local",
        )
        add(
            "actual_all_kv_zero",
            ("all-empty-kv", "empty-lse-disabled"),
            n_heads=n,
            q_lengths=(2, 1),
            kv_lengths=(0, 0),
            k=17,
            sparse_mode=0,
            sinks_kind="finite",
            return_stats=False,
            expected="local",
        )
    for n in (64, 96, 128):
        logical = cores // (2 if n > 64 else 1)
        for rows in (logical, logical + 1):
            add(
                "partition",
                (
                    "ceil-partition-boundary",
                    "head-group-1" if n == 64 else "head-group-2",
                ),
                n_heads=n,
                q_lengths=(1, rows - 1),
                kv_lengths=(129, 129),
                k=129,
                sinks_kind="finite",
                expected="local",
            )
    for tag, n, q_lengths, layout in (
        ("below", 64, (1,) * 199, "TND"),
        ("batch_above", 96, (1,) * 200, "TND"),
        ("bsnd_above", 128, (1,) * 200, "BSND"),
        ("longest_reject", 64, (2, 0) + (1,) * 198, "TND"),
    ):
        add(
            "cache_" + tag,
            (
                "cache-256MiB-shape-upperbound",
                "cache-q-span-gate",
                "multibatch-sentinel-prefix",
            ),
            n_heads=n,
            q_lengths=q_lengths,
            kv_lengths=(2048,) * len(q_lengths),
            k=2048,
            layout_q=layout,
            storage_s1=1,
            omit_actual_q=layout == "BSND",
            prefix_lengths=(1,),
            sparse_mode=0,
            sinks_kind="finite",
            return_stats=False,
            expected="pipe",
        )
    add(
        "requested_decode",
        (
            "requested-performance-shape",
            "n96-48-heads-per-cube",
            "aclgraph-counterpart",
        ),
        n_heads=96,
        q_lengths=(8,),
        kv_lengths=(102912,),
        k=2048,
        block_size=128,
        sparse_mode=3,
        sinks_kind="finite",
        return_stats=False,
        expected="local",
    )
    assert len(cases) == 100 and len({x.spec.name for x in cases}) == 100
    return cases


def manifest(cores=28):
    return [
        dict(
            **asdict(c),
            storage_rows=(
                sum(c.spec.q_lengths)
                if c.spec.layout_q == "TND"
                else len(c.spec.q_lengths) * c.spec.storage_s1
            ),
        )
        for c in whitebox_cases(cores)
    ]


def _check_result(expected, actual):
    # Preserve actual dtype: ASC selects BF16/FP16/stat tolerances from it.
    value = check_result(expected, actual)
    return dict(
        pass_=str(value[0]).lower() in ("pass", "passed", "true"),
        raw_ASC_result=list(value),
        expected_dtype=str(expected.dtype),
        actual_dtype=str(actual.dtype),
        elements=actual.numel(),
    )


@contextmanager
def _mode(value):
    key = "CANNBOTDSL_QSFA_ADDR_VEC_MODE"
    before = os.environ.get(key)
    os.environ[key] = value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = before


def _inputs(c, device):
    s = c.spec
    case = make_generalization_case(s)
    if c.index_pattern == "sequential":
        flat = case["indices"].reshape(-1, s.k)
        for row, b in enumerate(case["row_batch"]):
            count = int(case["counts"][row])
            if count:
                flat[row, :count] = (
                    torch.arange(count, dtype=torch.int32) % s.kv_lengths[b]
                )
    _assert_packing(case)
    expected = reference_generalization_asc(case)
    raw = case["physical"].to(device)
    if c.gap_bytes:
        page_bytes = s.block_size * ROW_BYTES
        storage = torch.full(
            (raw.shape[0] * (page_bytes + c.gap_bytes),),
            0xA5,
            dtype=torch.uint8,
            device=device,
        )
        padded = torch.as_strided(
            storage,
            raw.shape,
            (page_bytes + c.gap_bytes, ROW_BYTES, ROW_BYTES, 1),
        )
        padded.copy_(raw)
        raw = padded
    kv = raw.view(KV_DTYPES[s.kv_dtype])
    kwargs = dict(
        query=case["q"].to(device),
        key=kv,
        value=kv,
        sparse_indices=case["indices"].to(device),
        block_table=case["table"].to(device),
        actual_seq_lengths_query=None
        if case["actual_q"] is None
        else case["actual_q"].to(device),
        actual_seq_lengths_kv=case["actual_kv"].to(device),
        scale_value=SCALE,
        key_quant_mode=2,
        value_quant_mode=2,
        sparse_block_size=1,
        layout_query=s.layout_q,
        layout_kv="PA_BSND",
        sparse_mode=s.sparse_mode,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        sinks=None if case["sinks"] is None else case["sinks"].to(device),
        return_softmax_lse=s.return_stats,
    )
    return case, expected, kwargs


def _validate(c, case, expected, actual):
    s = c.spec
    actual = tuple(x.cpu() for x in actual)
    checks = {}
    for i, (name, want, got) in enumerate(zip(("out", "max", "sum"), expected, actual)):
        assert got.dtype == (Q_DTYPES[s.q_dtype] if i == 0 else torch.float32)
        if i and not s.return_stats:
            assert got.numel() == 0
            checks[name] = dict(pass_=True, empty=True)
            continue
        assert got.shape == want.shape, (name, got.shape, want.shape)
        checks[name] = _check_result(want, got)
    empty = (case["counts"] == 0) | ~case["valid_q"]
    assert torch.isfinite(actual[0]).all()
    assert torch.count_nonzero(actual[0].reshape(-1, s.n_heads, 512)[empty]) == 0
    if s.return_stats:
        assert torch.isneginf(actual[1].reshape(-1, s.n_heads)[empty]).all()
        assert torch.count_nonzero(actual[2].reshape(-1, s.n_heads)[empty]) == 0
    return checks


def run_case(c, device="npu:0", graph=False):
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    _configure_kernel_timeout()
    torch.set_num_threads(4)
    import kv_quant_sparse_flash_attention as op

    start = time.monotonic()
    case, expected, kwargs = _inputs(c, device)
    if c.category == "requested_decode":
        assert (
            case["counts"].tolist() == [2048] * 8 and int(case["counts"].sum()) == 16384
        )
    check_public_contract(op.kv_quant_sparse_flash_attention)
    with _mode(c.addr_mode):
        eager = op.kv_quant_sparse_flash_attention(**kwargs)
        torch.npu.synchronize()
        checks = _validate(c, case, expected, eager)
        actual_route = op._LAST_ADDR_MODE
        assert actual_route == c.expected_addr, (actual_route, c.expected_addr)
        replays = []
        if graph:
            assert c.category == "requested_decode"
            # Compile/warmup outside capture; input/output allocations stay alive.
            op.kv_quant_sparse_flash_attention(**kwargs)
            torch.npu.synchronize()
            input_addresses = {
                name: value.data_ptr()
                for name, value in kwargs.items()
                if isinstance(value, torch.Tensor)
            }
            captured_graph = torch.npu.NPUGraph()
            with torch.npu.graph(captured_graph):
                captured = op.kv_quant_sparse_flash_attention(**kwargs)
            torch.npu.synchronize()
            output_addresses = [x.data_ptr() for x in captured]
            for replay in range(3):
                captured_graph.replay()
                torch.npu.synchronize()
                assert input_addresses == {
                    name: value.data_ptr()
                    for name, value in kwargs.items()
                    if isinstance(value, torch.Tensor)
                }
                assert output_addresses == [x.data_ptr() for x in captured]
                replay_checks = _validate(c, case, expected, captured)
                replays.append(
                    dict(
                        replay=replay + 1,
                        checks=replay_checks,
                        pass_=all(x["pass_"] for x in replay_checks.values()),
                    )
                )
    upper = (
        min(
            kwargs["sparse_indices"].numel(),
            kwargs["key"].shape[0] * kwargs["key"].shape[1],
        )
        * 656
    )
    rows = case["q"].numel() // (c.spec.n_heads * 576)
    predicted_cache = (
        4
        if upper >= 256 * 1024 * 1024
        and (
            rows <= 1 or (rows <= len(c.spec.q_lengths) and max(c.spec.q_lengths) <= 1)
        )
        else 0
    )
    if c.category.startswith("cache_"):
        assert predicted_cache == (
            4 if c.category in ("cache_bsnd_above", "cache_batch_above") else 0
        )
    return dict(
        name=c.spec.name,
        execution="eager+aclgraph" if graph else "eager",
        spec=asdict(c.spec),
        category=c.category,
        coverage=c.coverage,
        actual_route=actual_route,
        expected_route=c.expected_addr,
        q_shape=list(case["q"].shape),
        kv_stride=list(kwargs["key"].stride()),
        actual_q=None if case["actual_q"] is None else case["actual_q"].tolist(),
        valid_counts=case["counts"].tolist(),
        selected_kv_upperbound_bytes=upper,
        source_predicted_cachemode=predicted_cache,
        checks=checks,
        replays=replays,
        pass_=all(x["pass_"] for x in checks.values())
        and all(x["pass_"] for x in replays),
        seconds=time.monotonic() - start,
        all_output_elements_checked=True,
        compare_thresholds_modified=False,
    )


@pytest.mark.parametrize("case", whitebox_cases(), ids=lambda case: case.spec.name)
def test_qsfa_precision(case):
    import torch_npu  # noqa: F401

    cores = int(torch.npu.get_device_properties("npu:0").cube_core_num)
    selected = next(c for c in whitebox_cases(cores) if c.spec.name == case.spec.name)
    result = run_case(selected, graph=selected.category == "requested_decode")
    print(json.dumps(result), flush=True)
    assert result["pass_"], json.dumps(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--case", help="comma-separated 1-based indexes; default all100"
    )
    parser.add_argument("--aclgraph", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.list:
        args.output.write_text(json.dumps(manifest(), indent=2))
        return
    import torch_npu  # noqa: F401

    cores = int(torch.npu.get_device_properties("npu:0").cube_core_num)
    cases = whitebox_cases(cores)
    selected = (
        [cases[int(i) - 1] for i in args.case.split(",")]
        if args.case
        else (cases[-1:] if args.aclgraph else cases)
    )
    results = []
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest(cores), indent=2)
    )
    for c in selected:
        try:
            result = run_case(
                c, graph=args.aclgraph or c.category == "requested_decode"
            )
        except Exception as exc:
            result = dict(
                name=c.spec.name,
                pass_=False,
                error=str(exc),
                traceback=traceback.format_exc(),
            )
        results.append(result)
        print(json.dumps(result), flush=True)
        args.output.write_text(
            json.dumps(
                dict(
                    terminal=False,
                    cores=cores,
                    completed=len(results),
                    passed=sum(bool(r["pass_"]) for r in results),
                    results=results,
                ),
                indent=2,
            )
        )
    summary = dict(
        terminal=True,
        cores=cores,
        completed=len(results),
        passed=sum(bool(r["pass_"]) for r in results),
        pass_=all(r["pass_"] for r in results),
        results=results,
    )
    args.output.write_text(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["pass_"] else 1)


if __name__ == "__main__":
    main()
