import os
import sys
import time
import torch
import torch_npu
import numpy as np

# ============================================================
# FusedMatMul + Add 多路径验证脚本
# 芯片: 32 AIC, 64 AIV
# 用法: python /home/x30082170/opsnn/testGolden_multi_path.py
# bias 可选: 设置 USE_BIAS = True/False 切换
# ============================================================

# 改为 True 启用 bias
USE_BIAS = False
# USE_BIAS = True

# Each test case: (M, K, N, mode, description)
# mode: "fp16" | "hf32"
#
# Path selection logic for ADD fusion:
# - FP16: GetL0C2Out returns ND_FIXPIPE_1_1 -> downgraded to ON_THE_FLY by FusedMatMul
# - HF32: aclnn promotes FP16 input to FP32 internally (args.aType=DT_FLOAT, cType=DT_FLOAT)
#          GetL0C2Out returns ND_FIXPIPE_1_2 (not downgraded!) when:
#            k<=256, m>=256, mCnt*nCnt>=2*aicNum(64), N unaligned (n*4%128!=0 => n%32!=0, n*4>256 => n>64)
#
# FIXPIPE_1V2 trigger conditions (HF32, cDtypeSize=4):
#   - k <= 256
#   - m >= 256
#   - mCnt * nCnt >= 64 (2 * aicNum=32)
#   - n % 32 != 0 AND n > 64
#
# B_FULL_LOAD additionally: K*N*4 <= 384KB (i.e. K*N <= 98304), tiles > 32

test_cases = [
    # ===================== FP16 Tests (ON_THE_FLY paths) =====================
    # === BASIC | NO_FULL_LOAD | ON_THE_FLY ===
    (128, 256, 8192, "fp16", "BASIC | NO_FULL_LOAD | ON_THE_FLY, large N"),
    (1024, 512, 1024, "fp16", "BASIC | NO_FULL_LOAD | ON_THE_FLY, square-ish"),
    (2048, 256, 2048, "fp16", "BASIC | NO_FULL_LOAD | ON_THE_FLY, large M*N"),
    # === BASIC | A_FULL_LOAD | ON_THE_FLY ===
    (512, 256, 16384, "fp16", "BASIC | A_FULL_LOAD | ON_THE_FLY, A=256KB"),
    (256, 512, 16384, "fp16", "BASIC | A_FULL_LOAD | ON_THE_FLY, A=256KB"),
    # === BASIC | B_FULL_LOAD | ON_THE_FLY ===
    (16384, 256, 256, "fp16", "BASIC | B_FULL_LOAD | ON_THE_FLY, B=128KB"),
    (16384, 256, 512, "fp16", "BASIC | B_FULL_LOAD | ON_THE_FLY, B=256KB"),
    # === STREAM_K | ON_THE_FLY ===
    (128, 8192, 128, "fp16", "STREAM_K | ON_THE_FLY, 1x1 tiles, K=8192"),
    (128, 16384, 64, "fp16", "STREAM_K | ON_THE_FLY, 1 tile, K=16384"),
    (256, 4096, 128, "fp16", "STREAM_K | ON_THE_FLY, 2x1 tiles, K=4096"),
    (128, 8192, 256, "fp16", "STREAM_K | ON_THE_FLY, 1x1 tiles, K=8192, N=256"),
    (256, 4096, 256, "fp16", "STREAM_K | ON_THE_FLY, 2x1 tiles, K=4096, N=256"),

    # ===================== HF32 / FIXPIPE_1V2 Tests =====================
    # From test results:
    # - BASIC path: HF32 still has args.aType=DT_FLOAT16 at tiling layer,
    #   so GetL0C2OutDav3510 returns ND_FIXPIPE_1_1 -> downgraded to ON_THE_FLY.
    #   BASIC FIXPIPE_1V2 is NOT reachable for ADD.
    # - StreamK DPSK path: GetL0C2OutFlagDav3510 checks N>64 && N%16!=0 directly,
    #   no dtype check -> returns ND_FIXPIPE_1_2 -> FIXPIPE_1V2 is reachable!
    #
    # StreamK FIXPIPE_1V2 conditions (GetL0C2OutFlagDav3510):
    #   N > 64, N % 16 != 0, M > 2, M*N >= 256
    #   Plus StreamK DPSK conditions: few tiles, large K
    #
    # === STREAM_K | FIXPIPE_1V2 (HF32, N unaligned) ===
    (256, 8192, 65, "hf32", "STREAM_K | FIXPIPE_1V2, HF32, K=8192, N=65"),
    (256, 8192, 100, "hf32", "STREAM_K | FIXPIPE_1V2, HF32, K=8192, N=100"),
    (128, 8192, 65, "hf32", "STREAM_K | FIXPIPE_1V2, HF32, M=128, K=8192, N=65"),
    (128, 16384, 100, "hf32", "STREAM_K | FIXPIPE_1V2, HF32, M=128, K=16384, N=100"),
    (256, 4096, 65, "hf32", "STREAM_K | FIXPIPE_1V2, HF32, K=4096, N=65"),
    # === STREAM_K | FIXPIPE_1V2 (FP16, N unaligned) ===
    # FP16 should also trigger via StreamK DPSK path (no dtype check there)
    (256, 8192, 65, "fp16", "STREAM_K | FIXPIPE_1V2, FP16, K=8192, N=65"),
    (256, 8192, 100, "fp16", "STREAM_K | FIXPIPE_1V2, FP16, K=8192, N=100"),
    (128, 8192, 65, "fp16", "STREAM_K | FIXPIPE_1V2, FP16, M=128, K=8192, N=65"),
    (128, 16384, 100, "fp16", "STREAM_K | FIXPIPE_1V2, FP16, M=128, K=16384, N=100"),
    # === BASIC | NO_FULL_LOAD | FIXPIPE_1V2 ===
    # Conditions (HF32/FP32 input, cDtypeSize=4):
    #   k <= 256, m >= 256, mCnt*nCnt >= 64, N%32!=0, N>64
    #   Must NOT satisfy B_FULL_LOAD: K*N*4 > 384KB => K*N > 98304
    #   So need N large enough: K=256, N>384 (256*384=98304)
    (16384, 256, 385, "hf32", "BASIC | NO_FULL_LOAD | FIXPIPE_1V2, N=385, K*N>384KB"),
    (16384, 256, 500, "hf32", "BASIC | NO_FULL_LOAD | FIXPIPE_1V2, N=500, K*N>384KB"),
    (16384, 128, 769, "hf32", "BASIC | NO_FULL_LOAD | FIXPIPE_1V2, N=769, K=128"),
    # === BASIC | B_FULL_LOAD | ON_THE_FLY (HF32 precision test) ===
    # N=256/512 are aligned, so FIXPIPE_1V2 cannot trigger. These test B_FULL_LOAD + ON_THE_FLY with HF32.
    (16384, 256, 65, "hf32", "BASIC | B_FULL_LOAD | FIXPIPE_1V2, HF32, B=128KB"),
    (16384, 256, 100, "hf32", "BASIC | B_FULL_LOAD | FIXPIPE_1V2, HF32, B=256KB"),
    (16798, 90, 255, "hf32", "BASIC | B_FULL_LOAD | FIXPIPE_1V2, HF32, B=256KB"),
]

fused_op_type = "add"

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
        print(
            "  data index %06d, expected: %-.9f, actual: %-.9f, abs_err: %.6f, rel_err: %.6f"
            % (real_index.item(), golden_data, output_data, abs_err, rel_err))

    error_ratio = float(different_element_indexes.size(0)) / float(golden.size(0))
    pass_rate = 1.0 - error_ratio
    print(f"  error_ratio: {error_ratio:.6f}, pass_rate: {pass_rate*100:.4f}%, tolerance: {tol}")
    return error_ratio <= 1e-4  # 99.99% pass rate

print("=" * 80)
print(f"FusedMatMul+Add Multi-Path Verification")
print(f"Chip: 32 AIC, 64 AIV | bias={'ON' if USE_BIAS else 'OFF'}")
print("=" * 80)

passed = 0
failed = 0

for i, (M, K, N, mode, desc) in enumerate(test_cases):
    print(f"\n{'─' * 80}")

    # Always use FP16 tensors; HF32 is a compute mode, not a storage dtype
    if(mode == "hf32"):
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.float16

    x1 = torch.randn((M, K), dtype=torch_dtype)
    x2 = torch.randn((K, N), dtype=torch_dtype)
    x3 = torch.randn((M, N), dtype=torch_dtype)
    bias = torch.randn((N,), dtype=torch_dtype) if USE_BIAS else None

    # fused op and golden should use the same precision mode
    bias_npu = bias.npu() if bias is not None else None
    if (mode == "hf32" or mode == "fp32"):
        # Enable HF32 for both golden and fused op
        torch.npu.matmul.allow_hf32 = True

    # golden
    golden = x1.npu() @ x2.npu()
    if bias is not None:
        golden = golden + bias.npu()
    golden = golden + x3.npu()

    # fused op
    y = torch_npu.npu_fused_matmul(x1.npu(), x2.npu(), bias=bias_npu, x3=x3.npu(),
                                    fused_op_type=fused_op_type)

    if (mode == "hf32" or mode == "fp32"):
        torch.npu.matmul.allow_hf32 = False

    # 同步等待算子执行完毕，等待kernel printf刷出
    torch.npu.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    time.sleep(0.3)

    y_cpu = y.cpu()
    golden_cpu = golden.cpu()

    print(f"[{i+1}/{len(test_cases)}] M={M}, K={K}, N={N}, mode={mode} | {desc}")
    result = verify_result(y_cpu, golden_cpu)
    if result:
        print(f"  => PASS")
        passed += 1
    else:
        print(f"  => FAIL")
        failed += 1
    print(f"{'─' * 80}")

print(f"\n\n{'=' * 80}")
print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")
if failed == 0:
    print("ALL PASSED")
else:
    print("SOME TESTS FAILED")
print("=" * 80)
