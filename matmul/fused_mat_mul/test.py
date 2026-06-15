import os
import sys
import time
import torch
import torch_npu
import numpy as np

# ============================================================
# FusedMatMul + Add/Mul MenKan Test Cases (merged)
# ============================================================

def make_tensor(shape, dtype, range_vals):
    if not shape:
        return None
    low, high = range_vals
    if dtype == torch.float16:
        t = torch.rand(shape, dtype=torch.float32) * (high - low) + low
        return t.half()
    elif dtype == torch.bfloat16:
        t = torch.rand(shape, dtype=torch.float32) * (high - low) + low
        return t.bfloat16()
    else:
        return torch.rand(shape, dtype=dtype) * (high - low) + low

def verify_result(output, golden, tol=1e-3):
    output = output.reshape(-1).float()
    golden = golden.reshape(-1).float()
    different_element_results = torch.isclose(output, golden, rtol=tol, atol=tol, equal_nan=True)
    different_element_indexes = torch.where(different_element_results == False)[0]
    for index in range(min(len(different_element_indexes), 10)):
        real_index = different_element_indexes[index]
        golden_data = golden[real_index].detach().numpy()
        output_data = output[real_index].detach().numpy()
        abs_err = abs(output_data - golden_data)
        rel_err = abs_err / (abs(golden_data) + 1e-9)
        print("  data index %06d, expected: %-.9f, actual: %-.9f, abs_err: %.6f, rel_err: %.6f"
            % (real_index.item(), golden_data, output_data, abs_err, rel_err))
    error_ratio = float(different_element_indexes.size(0)) / float(golden.size(0))
    pass_rate = 1.0 - error_ratio
    print(f"  error_ratio: {error_ratio:.6f}, pass_rate: {pass_rate*100:.4f}%, tolerance: {tol}")
    return error_ratio <= 1e-5


def compute_golden(x1, x2, bias, x3, op_type, out_dtype, precision='high'):
    """在 NPU 上计算真值。

    precision='low'：保持原有逻辑，用原 dtype 调用 NPU 的 @ / + / * / relu，
                     与被测算子精度路径一致，仅做"是否一致"级别的对照。
    precision='high'：把输入 cast 到 fp32 后在 NPU 上用 einsum + 基础算子拼接，
                     最后 cast 回原 dtype，作为高精度参考。
    """
    x1_n = x1.npu()
    x2_n = x2.npu()
    bias_n = bias.npu() if bias is not None else None
    x3_n = x3.npu() if x3 is not None else None

    if precision == 'low':
        if bias is not None:
            matmul_result = x1_n @ x2_n + bias_n
        else:
            matmul_result = x1_n @ x2_n
        
        if op_type == 'add':
            golden = matmul_result + x3_n
        elif op_type == 'mul':
            golden = matmul_result * x3_n
        elif op_type == 'relu':
            golden = torch.clamp.relu(matmul_result)

    # high
    x1_fp32 = x1_n.float()
    x2_fp32 = x2_n.float()
    out = x1_fp32 @ x2_fp32
    if bias_n is not None:
        out = out + bias_n.float()
    
    if op_type == 'add':
        out = out + x3_n.float()
    elif op_type == 'mul':
        out = out * x3_n.float()
    return out.to(out_dtype).cpu()

# Each test case: (x1_shape, x2_shape, bias_shape, x3_shape, x1_range, x2_range, bias_range, x3_range, mode, transpose_x1, transpose_x2, cubemathtype, op_type, desc)
test_cases = [
    # ========================= 问题 cases  =========================
    # ([2, 4711], [4711, 4], [], [2, 4], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', False, False, 0, 'relu', 'noalign'),
    ([2, 4711], [4711, 4], [], [2, 4], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', False, False, 0, 'add', 'noalign'),
    # ========================= xlsx 失败用例 (79 cases) =========================
    ([6, 231716], [6, 22], [], [231716, 22], [-3.35, 0.2], [-3.35, 0.2], [-3.35, 0.2], [-3.35, 0.2], "bf16", True, False, 0, "add", "BL1Full | noalign"),
    ([104868, 438], [438, 32], [], [104868, 32], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, False, 0, "add", "BL1Full | noalign"),
    ([1, 237349], [1, 28], [], [237349, 28], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, False, 0, "add", "BL1Full | noalign"),
    ([134704, 1216], [1216, 32], [], [134704, 32], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "add", "BL1Full | align"),
    ([170695, 10], [19, 10], [], [170695, 19], [-3.35, 0.2], [-3.35, 0.2], [-3.35, 0.2], [-3.35, 0.2], "bf16", False, True, 0, "mul", "BL1Full | noalign"),
    ([359, 2778], [2, 2778], [], [359, 2], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], "hf32", False, True, 3, "add", "StreamK | noalign"),
    ([5953, 13], [1, 5953], [], [13, 1], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, True, 0, "add", "StreamK | noalign"),
    ([3854, 7], [22, 3854], [], [7, 22], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, True, 0, "add", "StreamK | noalign"),
    ([830, 9479], [4, 9479], [], [830, 4], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], "fp16", False, True, 0, "add", "StreamK | noalign"),
    ([4, 7309], [7309, 9], [], [4, 9], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, False, 0, "add", "StreamK | noalign"),
    ([6396, 57], [14, 6396], [], [57, 14], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, True, 3, "add", "StreamK | noalign"),
    ([10, 154141], [154141, 15], [], [10, 15], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, False, 0, "add", "StreamK | noalign"),
    ([120, 8117], [29, 8117], [], [120, 29], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", False, True, 0, "add", "StreamK | noalign"),
    ([1585, 54832], [54832, 43], [], [1585, 43], [-0.001, 0.001], [-0.001, 0.001], [-0.001, 0.001], [-0.001, 0.001], "bf16", False, False, 0, "add", "StreamK | noalign"),
    ([4078, 32], [13, 4078], [], [32, 13], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, True, 0, "add", "StreamK | noalign"),
    ([2125, 132], [2125, 9], [], [132, 9], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, False, 3, "add", "StreamK | noalign"),
    ([13091, 92], [5, 13091], [], [92, 5], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, True, 0, "add", "StreamK | noalign"),
    ([801, 222197], [222197, 3], [], [801, 3], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, False, 0, "add", "StreamK | noalign"),
    ([31123, 1967], [37, 31123], [], [1967, 37], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], "bf16", True, True, 0, "add", "StreamK | noalign"),
    ([12144, 1], [12144, 575], [], [1, 575], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, False, 0, "add", "StreamK | noalign"),
    ([371, 125464], [22, 125464], [], [371, 22], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", False, True, 3, "add", "StreamK | noalign"),
    ([13915, 288], [13915, 13], [], [288, 13], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], "bf16", True, False, 0, "add", "StreamK | noalign"),
    ([2, 3990], [3990, 46], [], [2, 46], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], "fp16", False, False, 0, "add", "StreamK | noalign"),
    ([53285, 173], [53285, 11], [], [173, 11], [1, 1], [1, 1], [1, 1], [1, 1], "fp16", True, False, 0, "add", "StreamK | noalign"),
    ([188, 73995], [12, 73995], [], [188, 12], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", False, True, 3, "add", "StreamK | noalign"),
    ([7771, 239], [7771, 11], [], [239, 11], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, False, 3, "add", "StreamK | noalign"),
    ([240129, 227], [1, 240129], [], [227, 1], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], "hf32", True, True, 3, "add", "StreamK | noalign"),
    ([11393, 29], [11393, 29], [], [29, 29], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, False, 0, "add", "StreamK | noalign"),
    ([40, 7171], [13, 7171], [], [40, 13], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", False, True, 0, "add", "StreamK | noalign"),
    ([18135, 40], [18135, 11], [], [40, 11], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, False, 3, "add", "StreamK | noalign"),
    ([25, 127140], [127140, 4], [], [25, 4], [-0.001, 0.001], [-0.001, 0.001], [-0.001, 0.001], [-0.001, 0.001], "bf16", False, False, 0, "add", "StreamK | noalign"),
    ([13, 6394], [43, 6394], [], [13, 43], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], "fp16", False, True, 0, "add", "StreamK | noalign"),
    ([6333, 387], [6333, 22], [], [387, 22], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, False, 0, "add", "StreamK | noalign"),
    ([31098, 119], [1, 31098], [], [119, 1], [-0.01, -0.001], [-0.01, -0.001], [-0.01, -0.001], [-0.01, -0.001], "bf16", True, True, 0, "add", "StreamK | noalign"),
    ([89, 13004], [2, 13004], [], [89, 2], [0.01, 0.1], [0.01, 0.1], [0.01, 0.1], [0.01, 0.1], "hf32", False, True, 3, "add", "StreamK | noalign"),
    ([10151, 52], [10151, 13], [], [52, 13], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, False, 0, "add", "StreamK | noalign"),
    ([192, 12239], [12239, 47], [], [192, 47], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", False, False, 0, "add", "StreamK | noalign"),
    ([5, 53466], [2, 53466], [], [5, 2], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, True, 0, "add", "StreamK | noalign"),
    ([9162, 10], [1, 9162], [], [10, 1], [0, 0.001], [0, 0.001], [0, 0.001], [0, 0.001], "fp16", True, True, 0, "add", "StreamK | noalign"),
    ([182243, 7], [182243, 13], [], [7, 13], [1, 1], [1, 1], [1, 1], [1, 1], "bf16", True, False, 0, "add", "StreamK | noalign"),
    ([10287, 379], [10287, 60], [], [379, 60], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, False, 0, "add", "StreamK | noalign"),
    ([1, 13993], [217, 13993], [], [1, 217], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, True, 0, "add", "StreamK | noalign"),
    ([256291, 2], [7, 256291], [], [2, 7], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, True, 3, "add", "StreamK | noalign"),
    ([2, 9096], [20, 9096], [], [2, 20], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", False, True, 0, "mul", "StreamK | noalign"),
    ([185, 129688], [129688, 14], [], [185, 14], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, False, 0, "mul", "StreamK | noalign"),
    ([176, 11414], [11414, 14], [], [176, 14], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], "fp16", False, False, 0, "mul", "StreamK | noalign"),
    ([255252, 868], [2, 255252], [], [868, 2], [1, 1], [1, 1], [1, 1], [1, 1], "fp16", True, True, 0, "mul", "StreamK | noalign"),
    ([14191, 93], [35, 14191], [], [93, 35], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, True, 0, "mul", "StreamK | noalign"),
    ([1630, 21169], [13, 21169], [], [1630, 13], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, True, 0, "mul", "StreamK | noalign"),
    ([32, 80057], [2, 80057], [], [32, 2], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, True, 0, "mul", "StreamK | noalign"),
    ([205048, 37], [45, 205048], [], [37, 45], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, True, 0, "mul", "StreamK | noalign"),
    ([67, 91191], [91191, 1], [], [67, 1], [0.01, 0.1], [0.01, 0.1], [0.01, 0.1], [0.01, 0.1], "hf32", False, False, 3, "mul", "StreamK | noalign"),
    ([114082, 13], [114082, 25], [], [13, 25], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, False, 0, "mul", "StreamK | noalign"),
    ([7298, 1747], [6, 7298], [], [1747, 6], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], "bf16", True, True, 0, "mul", "StreamK | noalign"),
    ([809, 241410], [6, 241410], [], [809, 6], [-0.1, -0.01], [-0.1, -0.01], [-0.1, -0.01], [-0.1, -0.01], "bf16", False, True, 0, "mul", "StreamK | noalign"),
    ([1684, 12777], [2, 12777], [], [1684, 2], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], "bf16", False, True, 0, "mul", "StreamK | noalign"),
    ([2294, 9417], [12, 9417], [], [2294, 12], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, True, 0, "mul", "StreamK | noalign"),
    ([235938, 32], [235938, 21], [], [32, 21], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, False, 0, "mul", "StreamK | noalign"),
    ([7795, 2560], [1, 7795], [], [2560, 1], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, True, 0, "mul", "StreamK | noalign"),
    ([219, 9475], [11, 9475], [], [219, 11], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", False, True, 0, "mul", "StreamK | noalign"),
    ([15196, 30], [15196, 47], [], [30, 47], [0, 0.001], [0, 0.001], [0, 0.001], [0, 0.001], "bf16", True, False, 0, "mul", "StreamK | noalign"),
    ([15275, 2], [13, 15275], [], [2, 13], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, True, 3, "mul", "StreamK | noalign"),
    ([2, 4563], [4563, 285], [], [2, 285], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", False, False, 0, "mul", "StreamK | noalign"),
    ([191, 55250], [12, 55250], [], [191, 12], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", False, True, 3, "mul", "StreamK | noalign"),
    ([34438, 12], [19, 34438], [], [12, 19], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, True, 0, "mul", "StreamK | noalign"),
    ([139, 4419], [4419, 27], [], [139, 27], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], "hf32", False, False, 3, "mul", "StreamK | noalign"),
    ([1397, 43391], [14, 43391], [], [1397, 14], [-3.75, 3.25], [-3.75, 3.25], [-3.75, 3.25], [-3.75, 3.25], "bf16", False, True, 0, "mul", "StreamK | noalign"),
    ([8789, 43], [8789, 19], [], [43, 19], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, False, 3, "mul", "StreamK | noalign"),
    ([7503, 36], [17, 7503], [], [36, 17], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "fp16", True, True, 0, "mul", "StreamK | noalign"),
    ([9294, 2270], [14, 9294], [], [2270, 14], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, True, 0, "mul", "StreamK | noalign"),
    ([183075, 940], [183075, 4], [], [940, 4], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, False, 0, "mul", "StreamK | noalign"),
    ([1, 88608], [88608, 114], [], [1, 114], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, False, 0, "mul", "StreamK | noalign"),
    ([24, 183101], [15, 183101], [], [24, 15], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], "fp16", False, True, 0, "mul", "StreamK | noalign"),
    ([49728, 12], [49728, 6], [], [12, 6], [-3.75, 3.25], [-3.75, 3.25], [-3.75, 3.25], [-3.75, 3.25], "fp16", True, False, 0, "mul", "StreamK | noalign"),
    ([3797, 161437], [2, 161437], [], [3797, 2], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, True, 0, "mul", "StreamK | noalign"),
    ([4505, 2786], [4505, 22], [], [2786, 22], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], "bf16", True, False, 0, "mul", "StreamK | noalign"),
    ([12102, 20], [14, 12102], [], [20, 14], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", True, True, 0, "mul", "StreamK | noalign"),
    ([43, 46586], [46586, 8], [], [43, 8], [-1, 1], [-1, 1], [-1, 1], [-1, 1], "bf16", False, False, 0, "mul", "StreamK | noalign"),
    ([5641, 23], [9, 5641], [], [23, 9], [0, 1], [0, 1], [0, 1], [0, 1], "hf32", True, True, 3, "mul", "StreamK | noalign"),
    # ========================= ttk 问题 cases (10 cases) =========================
    ([100000, 33], [33, 17], [], [100000, 17], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "add", "ttk | noalign"),
    ([1, 500000], [500000, 1], [], [1, 1], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "add", "ttk | boundary"),
    ([3, 5], [5, 7], [], [3, 7], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "add", "ttk | smallMKN"),
    ([1025, 100001], [100001, 33], [], [1025, 33], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "add", "ttk | xlarge"),
    ([255, 127], [127, 255], [], [255, 255], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "mul", "ttk | noalign"),
    ([1, 500000], [500000, 1], [], [1, 1], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "mul", "ttk | boundary"),
    ([10001, 1025], [1025, 513], [], [10001, 513], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "mul", "ttk | xlarge"),
    ([1025, 100001], [100001, 33], [], [1025, 33], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "mul", "ttk | xlarge"),
    ([129, 257], [257, 65], [], [129, 65], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "mul", "ttk | noalign"),
    ([100000, 33], [33, 17], [], [100000, 17], [0, 1], [0, 1], [0, 1], [0, 1], "fp16", False, False, 0, "mul", "ttk | noalign"),
    # # ===================== ADD cases (from testGolden_add.py) =====================
    # ([256, 128], [128, 256], [256], [256, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'hf32', False, False, 0, 'add', 'align'),
    # ([256, 128], [128, 256], [], [256, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'hf32', False, False, 0, 'add', 'align'),
    # ([0, 1792], [0, 256], [], [1792, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', True, False, 0, 'add', 'STREAM_K | align'),
    # ([15458, 0], [0, 18], [], [15458, 18], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp32', False, False, 0, 'add', 'STREAM_K | align'),
    # ([0, 768], [0, 768], [], [768, 768], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], 'fp16', True, False, 0, 'add', 'STREAM_K | align'),
    # ([12928, 0], [16, 0], [], [12928, 16], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, True, 0, 'mul', 'B_FULL_LOAD | align'),
    # ([0, 12064], [16, 0], [], [12064, 16], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', True, True, 0, 'mul', 'B_FULL_LOAD | align'),
    # ([6, 0], [0, 14296], [], [6, 14296], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, False, 0, 'mul', 'A_FULL_LOAD | noalign'),
    # ([15458, 1], [1, 18], [18], [15458, 18], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp32', False, False, 0, 'add', 'STREAM_K | align'),
    # ([33984, 1792], [33984, 256], [], [1792, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', True, False, 0, 'add', 'STREAM_K | align'),
    # ([15968, 768], [15968, 768], [], [768, 768], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], 'fp16', True, False, 0, 'add', 'STREAM_K | align'),
    # ([1536, 14736], [256, 14736], [], [1536, 256], [-0.1, -0.01], [-0.1, -0.01], [-0.1, -0.01], [-0.1, -0.01], 'bf16', False, True, 0, 'add', 'STREAM_K | align'),
    # ([512, 7728], [7728, 256], [256], [512, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', False, False, 0, 'add', 'STREAM_K | align'),
    # ([256, 16080], [16080, 512], [], [256, 512], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], 'fp16', False, False, 0, 'add', 'STREAM_K | align'),
    # ([5968, 512], [512, 5968], [], [512, 512], [1, 1], [1, 1], [1, 1], [1, 1], 'fp16', True, True, 0, 'add', 'STREAM_K | align'),
    # ([768, 105344], [768, 105344], [], [768, 768], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', False, True, 0, 'add', 'STREAM_K | align'),
    # ([13120, 256], [256, 13120], [256], [256, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', True, True, 0, 'add', 'STREAM_K | align'),
    # ([45, 2809], [45, 25372], [], [2809, 25372], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', True, False, 3, 'add', 'FIXPIPE | noalign'),
    # ([80, 2752], [15392, 80], [], [2752, 15392], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], 'fp16', True, True, 0, 'add', 'FIXPIPE | align'),
    # ([31, 11649], [1508, 31], [], [11649, 1508], [0.001, 0.01], [0.001, 0.01], [0.001, 0.01], [0.001, 0.01], 'bf16', True, True, 0, 'add', 'FIXPIPE | noalign'),
    # ([120277, 2], [12989, 2], [12989], [120277, 12989], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', False, True, 3, 'add', 'FIXPIPE | noalign'),
    # ([81414, 1], [1, 2248], [], [81414, 2248], [1, 1], [1, 1], [1, 1], [1, 1], 'fp16', False, False, 0, 'add', 'FIXPIPE | noalign'),
    # ([32, 2528], [224976, 32], [], [2528, 224976], [0.001, 0.01], [0.001, 0.01], [0.001, 0.01], [0.001, 0.01], 'hf32', True, True, 3, 'add', 'FIXPIPE | align'),
    # ([10, 3503], [23081, 10], [23081], [3503, 23081], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', True, True, 0, 'add', 'FIXPIPE | noalign'),
    # ([178, 405], [178, 45612], [], [405, 45612], [-3.35, 0.2], [-3.35, 0.2], [-3.35, 0.2], [-3.35, 0.2], 'bf16', True, False, 0, 'add', 'FIXPIPE | noalign'),
    # ([45075, 18], [3115, 18], [], [45075, 3115], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', False, True, 0, 'add', 'FIXPIPE | noalign'),
    # ([7911, 5], [125661, 5], [], [7911, 125661], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, True, 0, 'add', 'FIXPIPE | noalign'),
    # ([3488, 48], [48, 4464], [], [3488, 4464], [1, 1], [1, 1], [1, 1], [1, 1], 'fp32', False, False, 0, 'add', 'FIXPIPE | align'),
    # ([12111, 223], [223, 13884], [13884], [12111, 13884], [0.01, 0.1], [0.01, 0.1], [0.01, 0.1], [0.01, 0.1], 'hf32', False, False, 3, 'add', 'FIXPIPE | noalign'),
    # ([3467, 88326], [3467, 1], [], [88326, 1], [1, 1], [1, 1], [1, 1], [1, 1], 'fp32', True, False, 0, 'add', 'B_FULL_LOAD | noalign'),
    # ([84388, 9102], [2, 9102], [], [84388, 2], [-3.35, -0.2], [-3.35, -0.2], [-3.35, -0.2], [-3.35, -0.2], 'fp16', False, True, 0, 'add', 'B_FULL_LOAD | noalign'),
    # ([10861, 659], [659, 57], [], [10861, 57], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', False, False, 0, 'add', 'B_FULL_LOAD | noalign'),
    # ([15744, 2656], [16, 2656], [16], [15744, 16], [1, 1], [1, 1], [1, 1], [1, 1], 'hf32', False, True, 3, 'add', 'B_FULL_LOAD | align'),
    # ([34, 11409], [24, 34], [], [11409, 24], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', True, True, 3, 'add', 'B_FULL_LOAD | noalign'),
    # ([21, 1], [21, 245852], [245852], [1, 245852], [0, 0.001], [0, 0.001], [0, 0.001], [0, 0.001], 'bf16', True, False, 0, 'add', 'A_FULL_LOAD | noalign'),
    # ([7614, 5], [7614, 31668], [], [5, 31668], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], [-3.75, -3.25], 'fp16', True, False, 0, 'add', 'A_FULL_LOAD | noalign'),
    # ([1, 85], [100785, 1], [], [85, 100785], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', True, True, 3, 'add', 'A_FULL_LOAD | noalign'),
    # ([2432, 98240], [2432, 32], [32], [98240, 32], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], 'bf16', True, False, 0, 'add', 'B_FULL_LOAD | align'),
    # ([3600, 16], [46160, 3600], [], [16, 46160], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', True, True, 0, 'add', 'A_FULL_LOAD | align'),
    # ([32, 16], [18896, 16], [], [32, 18896], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', False, True, 0, 'add', 'A_FULL_LOAD | align'),
    # ([15458, 1], [1, 18], [18], [15458, 18], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, False, 0, 'add', 'B_FULL_LOAD | noalign'),
    # ([26, 3], [3, 176848], [], [26, 176848], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', False, False, 3, 'add', 'A_FULL_LOAD | noalign'),
    # ([810, 211753], [13, 810], [], [211753, 13], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], 'bf16', True, True, 0, 'add', 'B_FULL_LOAD | noalign'),
    # ([18, 14], [14, 185820], [], [18, 185820], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', False, False, 0, 'add', 'A_FULL_LOAD | noalign'),
    # ([16, 16], [29456, 16], [], [16, 29456], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], [3.35, 3.75], 'hf32', False, True, 3, 'add', 'A_FULL_LOAD | align'),

    # # ===================== MUL cases (from testGolden_mul.py) =====================
    # ([8928, 256], [8928, 512], [], [256, 512], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', True, False, 0, 'mul', 'STREAM_K | align'),
    # ([10144, 512], [10144, 1024], [], [512, 1024], [-3.75, 3.25], [-3.75, 3.25], [-3.75, 3.25], [-3.75, 3.25], 'bf16', True, False, 0, 'mul', 'STREAM_K | align'),
    # ([768, 108192], [768, 108192], [], [768, 768], [-0.01, -0.001], [-0.01, -0.001], [-0.01, -0.001], [-0.01, -0.001], 'fp16', False, True, 0, 'mul', 'STREAM_K | align'),
    # ([49264, 256], [1280, 49264], [], [256, 1280], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', True, True, 0, 'mul', 'STREAM_K | align'),
    # ([13200, 1792], [256, 13200], [], [1792, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', True, True, 0, 'mul', 'STREAM_K | align'),
    # ([768, 7040], [7040, 256], [], [768, 256], [-0.001, 0], [-0.001, 0], [-0.001, 0], [-0.001, 0], 'fp16', False, False, 0, 'mul', 'STREAM_K | align'),
    # ([256, 150880], [150880, 256], [], [256, 256], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', False, False, 0, 'mul', 'STREAM_K | align'),
    # ([248, 50333], [248, 9635], [], [50333, 9635], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], [0.2, 3.35], 'fp32', True, False, 0, 'mul', 'FIXPIPE | noalign'),
    # ([977, 7], [16030, 7], [16030], [977, 16030], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', False, True, 0, 'mul', 'FIXPIPE | noalign'),
    # ([240, 65121], [240, 13691], [], [65121, 13691], [-0.001, 0], [-0.001, 0], [-0.001, 0], [-0.001, 0], 'bf16', True, False, 0, 'mul', 'FIXPIPE | noalign'),
    # ([4304, 48], [183792, 48], [183792], [4304, 183792], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, True, 0, 'mul', 'FIXPIPE | align'),
    # ([3600, 16], [16, 2928], [], [3600, 2928], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', False, False, 0, 'mul', 'FIXPIPE | align'),
    # ([405, 29], [29, 10051], [], [405, 10051], [-3.35, -0.2], [-3.35, -0.2], [-3.35, -0.2], [-3.35, -0.2], 'fp16', False, False, 0, 'mul', 'FIXPIPE | noalign'),
    # ([101, 2601], [6906, 101], [6906], [2601, 6906], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', True, True, 0, 'mul', 'FIXPIPE | noalign'),
    # ([3325, 164], [164, 2029], [], [3325, 2029], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, False, 0, 'mul', 'FIXPIPE | noalign'),
    # ([35, 7843], [15537, 35], [15537], [7843, 15537], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', True, True, 3, 'mul', 'FIXPIPE | noalign'),
    # ([51184, 32], [12304, 32], [], [51184, 12304], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, True, 0, 'mul', 'FIXPIPE | align'),
    # ([16, 145552], [16, 16], [], [145552, 16], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', True, True, 0, 'mul', 'B_FULL_LOAD | align'),
    # ([6, 44], [6, 89921], [], [44, 89921], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', True, False, 3, 'mul', 'A_FULL_LOAD | noalign'),
    # ([74976, 16], [16, 48], [], [74976, 48], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', False, False, 0, 'mul', 'B_FULL_LOAD | align'),
    # ([80, 8592], [80, 32], [], [8592, 32], [1, 1], [1, 1], [1, 1], [1, 1], 'bf16', True, False, 0, 'mul', 'B_FULL_LOAD | align'),
    # ([144, 32], [32, 224688], [], [144, 224688], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', False, False, 0, 'mul', 'A_FULL_LOAD | align'),
    # ([8, 259289], [8, 1], [], [259289, 1], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', True, False, 0, 'mul', 'B_FULL_LOAD | noalign'),
    # ([32, 128], [147472, 32], [], [128, 147472], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', True, True, 0, 'mul', 'A_FULL_LOAD | align'),
    # ([1, 398], [15584, 398], [], [1, 15584], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, True, 0, 'mul', 'A_FULL_LOAD | noalign'),
    # ([11120, 16], [16, 16], [], [11120, 16], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', False, True, 3, 'mul', 'B_FULL_LOAD | align'),
    # ([1, 8], [38689, 1], [], [8, 38689], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', True, True, 0, 'mul', 'A_FULL_LOAD | noalign'),
    # ([12, 26], [79865, 26], [], [12, 79865], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'bf16', False, True, 0, 'mul', 'A_FULL_LOAD | noalign'),
    # ([196816, 2432], [2432, 16], [], [196816, 16], [0, 1], [0, 1], [0, 1], [0, 1], 'hf32', False, False, 3, 'mul', 'B_FULL_LOAD | align'),
    # ([12928, 16], [16, 16], [], [12928, 16], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, True, 0, 'mul', 'B_FULL_LOAD | align'),
    # ([240, 12064], [16, 240], [], [12064, 16], [-1, 1], [-1, 1], [-1, 1], [-1, 1], 'fp16', True, True, 0, 'mul', 'B_FULL_LOAD | align'),
    # ([6, 557], [557, 14296], [], [6, 14296], [0, 1], [0, 1], [0, 1], [0, 1], 'fp32', False, False, 0, 'mul', 'A_FULL_LOAD | noalign'),
]

LOOP_COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 1
GOLDEN_PRECISION = sys.argv[2] if len(sys.argv) > 2 else 'high'  # 'low': 原 NPU 路径; 'high': fp32 高精度
assert GOLDEN_PRECISION in ('low', 'high'), f"GOLDEN_PRECISION must be 'low' or 'high', got {GOLDEN_PRECISION!r}"

print("=" * 80)
print(f"FusedMatMul + Add/Mul MenKan Test Cases")
print(f"Total: {len(test_cases)} cases (add: {sum(1 for t in test_cases if t[12]=='add')}, mul: {sum(1 for t in test_cases if t[12]=='mul')})")
print(f"Loop count per case: {LOOP_COUNT}")
print(f"Golden precision: {GOLDEN_PRECISION}")
print("=" * 80)

passed = 0
failed = 0

for i, (x1_shape, x2_shape, bias_shape, x3_shape, x1_range, x2_range, bias_range, x3_range, mode, transpose_x1, transpose_x2, cubemathtype, op_type, desc) in enumerate(test_cases):
    print("\n" + "─" * 80)

    if mode == 'fp16':
        torch_dtype = torch.float16
    elif mode == 'bf16':
        torch_dtype = torch.bfloat16
    elif mode in ('fp32', 'hf32'):
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.float16

    case_pass = 0
    case_fail = 0
    for loop in range(LOOP_COUNT):
        loop_label = f" loop {loop+1}/{LOOP_COUNT}" if LOOP_COUNT > 1 else ""
        print(f"[{i+1}/{len(test_cases)}{loop_label}] op_type={op_type} | mode={mode} | transpose_x1={transpose_x1}, transpose_x2={transpose_x2} | {desc}")

        if mode == 'hf32' or mode == 'fp32':
            torch.npu.matmul.allow_hf32 = True
        
        x1 = make_tensor(x1_shape, torch_dtype, x1_range)
        x2 = make_tensor(x2_shape, torch_dtype, x2_range)
        bias = make_tensor(bias_shape, torch_dtype, bias_range) if bias_shape else None
        x3 = make_tensor(x3_shape, torch_dtype, x3_range)
        if transpose_x1:
            x1 = x1.t()
        if transpose_x2:
            x2 = x2.t()

        print(f"  x1={list(x1.shape)}, x2={list(x2.shape)}, bias={bias_shape}, x3={x3_shape}")

        x1_npu = x1.npu()
        x2_npu = x2.npu()
        bias_npu = bias.npu() if bias is not None else None
        if op_type == 'add' or op_type == 'mul':
            x3_npu = x3.npu()
        else:
            x3_npu = None

        golden = compute_golden(x1, x2, bias, x3, op_type, torch_dtype, precision=GOLDEN_PRECISION)

        y = torch_npu.npu_fused_matmul(x1_npu, x2_npu, bias=bias_npu, x3=x3_npu,
                                        fused_op_type=op_type)

        torch.npu.synchronize()
        sys.stdout.flush()
        sys.stderr.flush()
        time.sleep(0.3)

        y_cpu = y.cpu()
        golden_cpu = golden.cpu()

        result = verify_result(y_cpu, golden_cpu)

        if mode == 'hf32' or mode == 'fp32':
            torch.npu.matmul.allow_hf32 = False
        
        if result:
            print("  => PASS")
            case_pass += 1
        else:
            print("  => FAIL")
            case_fail += 1

    passed += case_pass
    failed += case_fail
    if LOOP_COUNT > 1:
        print(f"  Case {i+1} summary: {case_pass} passed, {case_fail} failed out of {LOOP_COUNT} loops")
    print("─" * 80)

print("\n\n" + "=" * 80)
total_runs = passed + failed
print(f"Results: {passed} passed, {failed} failed, {total_runs} total ({len(test_cases)} cases x {LOOP_COUNT} loops)")
if failed == 0:
    print("ALL PASSED")
else:
    print("SOME TESTS FAILED")
print("=" * 80)
