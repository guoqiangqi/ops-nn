#!/usr/bin/env python3
# coding: utf-8
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import sys
import numpy as np
import torch


def get_mm_tiling_dtype():
    return np.dtype(
        [
            ("usedCoreNum", np.int32),
            ("M", np.int32),
            ("N", np.int32),
            ("Ka", np.int32),
            ("Kb", np.int32),
            ("singleCoreM", np.int32),
            ("singleCoreN", np.int32),
            ("singleCoreK", np.int32),
            ("baseM", np.int32),
            ("baseN", np.int32),
            ("baseK", np.int32),
            ("depthA1", np.int32),
            ("depthB1", np.int32),
            ("stepM", np.int32),
            ("stepN", np.int32),
            ("isBias", np.int32),
            ("transLength", np.int32),
            ("iterateOrder", np.int32),
            ("shareMode", np.int32),
            ("shareL1Size", np.int32),
            ("shareL0CSize", np.int32),
            ("shareUbSize", np.int32),
            ("batchM", np.int32),
            ("batchN", np.int32),
            ("singleBatchM", np.int32),
            ("singleBatchN", np.int32),
            ("stepKa", np.int32),
            ("stepKb", np.int32),
            ("depthAL1CacheUB", np.int32),
            ("depthBL1CacheUB", np.int32),
            ("dbL0A", np.int32),
            ("dbL0B", np.int32),
            ("dbL0C", np.int32),
            ("ALayoutInfoB", np.int32),
            ("ALayoutInfoS", np.int32),
            ("ALayoutInfoN", np.int32),
            ("ALayoutInfoG", np.int32),
            ("ALayoutInfoD", np.int32),
            ("BLayoutInfoB", np.int32),
            ("BLayoutInfoS", np.int32),
            ("BLayoutInfoN", np.int32),
            ("BLayoutInfoG", np.int32),
            ("BLayoutInfoD", np.int32),
            ("CLayoutInfoB", np.int32),
            ("CLayoutInfoS1", np.int32),
            ("CLayoutInfoN", np.int32),
            ("CLayoutInfoG", np.int32),
            ("CLayoutInfoS2", np.int32),
            ("BatchNum", np.int32),
            ("mxTypePara", np.int32),
        ],
        align=True,
    )


def get_tiling_dtype():
    mm_tiling_dtype = get_mm_tiling_dtype()
    return np.dtype(
        [
            ("m", np.uint64),
            ("k", np.uint64),
            ("n", np.uint64),
            ("bufSize", np.uint64),
            ("cubeCoreNum", np.uint64),
            ("vecCoreNum", np.uint64),
            ("batchTaksPerVecCore", np.uint64),
            ("batchTaksTailVecCore", np.uint64),
            ("targetTasksPerLoop", np.uint64),
            ("vocabStartIndex", np.float32),
            ("vocabEndIndex", np.float32),
            ("initWorkspaceLength", np.uint64),
            ("cubeCoreNumAligned", np.uint64),
            ("matmulInputEmptyFlag", np.uint64),
            ("mmTiling", mm_tiling_dtype),
        ],
        align=True,
    )


def write_bin(tensor, filename):
    tensor = tensor.contiguous().cpu()
    if tensor.dtype == torch.bfloat16:
        tensor.view(torch.int16).numpy().tofile(filename)
    else:
        tensor.numpy().tofile(filename)


def gen_ascend950_test_data(
    bt, h, v, fp_dtype_str, int_dtype_str, vocab_start, vocab_end, flag
):
    if fp_dtype_str == "fp16":
        torch_fp_dtype = torch.float16
    elif fp_dtype_str == "bf16":
        torch_fp_dtype = torch.bfloat16
    else:
        torch_fp_dtype = torch.float32

    if int_dtype_str == "int64":
        torch_int_dtype = torch.int64
    else:
        torch_int_dtype = torch.int32

    input_t = torch.randn(bt, h, dtype=torch.float32).to(torch_fp_dtype)
    weight_t = torch.randn(v, h, dtype=torch.float32).to(torch_fp_dtype)
    target_t = torch.randint(0, v, (bt,), dtype=torch_int_dtype)

    write_bin(input_t, "./input.bin")
    write_bin(weight_t, "./weight.bin")
    write_bin(target_t, "./target.bin")

    vocab_parallel_logits_fp64 = torch.matmul(
        input_t.to(torch.float64), weight_t.t().to(torch.float64)
    )
    vocab_parallel_logits = vocab_parallel_logits_fp64.to(torch.float32)

    logits_max_local = torch.max(vocab_parallel_logits, dim=-1)[0]
    logits_sub = vocab_parallel_logits - logits_max_local.unsqueeze(dim=-1)

    target_mask = (target_t < vocab_start) | (target_t >= vocab_end)
    masked_target = target_t.clone() - vocab_start
    masked_target[target_mask] = 0

    pad_num = (target_mask.shape[0] + 7) // 8 * 8 - target_mask.shape[0]
    if pad_num > 0:
        target_pad = torch.nn.functional.pad(target_t, (0, pad_num), "constant", 0)
        target_mask_pad = (target_pad < vocab_start) | (target_pad >= vocab_end)
    else:
        target_mask_pad = target_mask.clone()
    target_mask_uint8 = target_mask_pad.to(torch.uint8).cpu().numpy().reshape([-1, 8])
    target_mask_uint8_flip = np.flip(target_mask_uint8, axis=1)
    target_mask_out_np = np.packbits(target_mask_uint8_flip, axis=1).reshape(-1)

    partition_vocab_size = vocab_parallel_logits.size()[-1]
    logits_2d = logits_sub.view(-1, partition_vocab_size)
    masked_target_1d = masked_target.view(-1)
    arange_1d = torch.arange(start=0, end=logits_2d.size()[0])
    predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
    predicted_logits_1d = predicted_logits_1d.clone().contiguous()
    predicted_logits = predicted_logits_1d.view_as(target_t)
    predicted_logits[target_mask] = 0.0
    predicted_logits_local = predicted_logits.clone()

    logits_exp = torch.exp(logits_sub)
    sum_exp_logits_local = torch.sum(logits_exp, dim=-1)

    write_bin(logits_max_local, "./logits_max_local_golden.bin")
    write_bin(sum_exp_logits_local, "./sum_exp_logits_local_golden.bin")
    write_bin(predicted_logits_local, "./predicted_logits_local_golden.bin")
    target_mask_out_np.tofile("./target_mask_golden.bin")
    write_bin(masked_target, "./masked_target_golden.bin")

    if flag == 1:
        vocab_parallel_logits_out = vocab_parallel_logits.to(torch_fp_dtype)
        write_bin(vocab_parallel_logits_out, "./vocab_parallel_logits_out_golden.bin")

    tiling_dtype = get_tiling_dtype()
    tiling_arr = np.zeros(1, dtype=tiling_dtype)

    batch_tasks = (bt + 7) // 8
    vec_core_num = 2

    tiling_arr["m"] = bt
    tiling_arr["k"] = h
    tiling_arr["n"] = v
    tiling_arr["bufSize"] = 188000
    tiling_arr["cubeCoreNum"] = 1
    tiling_arr["vecCoreNum"] = vec_core_num
    tiling_arr["batchTaksPerVecCore"] = batch_tasks // vec_core_num
    tiling_arr["batchTaksTailVecCore"] = batch_tasks % vec_core_num
    tiling_arr["targetTasksPerLoop"] = 980
    tiling_arr["vocabStartIndex"] = float(vocab_start)
    tiling_arr["vocabEndIndex"] = float(vocab_end)
    tiling_arr["initWorkspaceLength"] = 64
    tiling_arr["cubeCoreNumAligned"] = 8
    tiling_arr["matmulInputEmptyFlag"] = 0 if h > 0 else 1

    mm = tiling_arr["mmTiling"][0]
    mm["usedCoreNum"] = 0
    mm["M"] = bt
    mm["N"] = v
    mm["Ka"] = h
    mm["Kb"] = h
    mm["singleCoreM"] = bt
    mm["singleCoreN"] = v
    mm["singleCoreK"] = h
    mm["baseM"] = 128
    mm["baseN"] = 256
    mm["baseK"] = 64
    mm["depthA1"] = 1
    mm["depthB1"] = 1
    mm["depthAL1CacheUB"] = 0
    mm["depthBL1CacheUB"] = 0
    mm["stepM"] = 1
    mm["stepN"] = 1
    mm["isBias"] = 0
    mm["transLength"] = 0
    mm["iterateOrder"] = 0
    mm["shareMode"] = 0
    mm["shareL1Size"] = 327680
    mm["shareL0CSize"] = 131072
    mm["shareUbSize"] = 0
    mm["batchM"] = 1
    mm["batchN"] = 1
    mm["singleBatchM"] = 1
    mm["singleBatchN"] = 1
    mm["stepKa"] = 1
    mm["stepKb"] = 1

    tiling_arr.tofile("./tiling.bin")


if __name__ == "__main__":
    gen_ascend950_test_data(
        int(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]),
        sys.argv[4],
        sys.argv[5],
        int(sys.argv[6]),
        int(sys.argv[7]),
        int(sys.argv[8]),
    )
