#!/usr/bin/env python3
"""
BF16 Cast Probe - 结果验证脚本
NPU bf16 输出转 fp32 后，与 fp32 golden 比对（标杆为 PyTorch CPU FP32）
精度标准: bf16 atol=0.004, rtol=0.004
"""

import numpy as np
import sys
import os

# BF16 precision requirements (from data-flow.md)
rtol = 0.004
atol = 0.004

def bf16_bytes_to_fp32(filepath, count):
    """Read bf16 binary file and convert to fp32 numpy array"""
    with open(filepath, "rb") as f:
        bf16_data = f.read()

    if len(bf16_data) != count * 2:
        print(f"File size mismatch: expected {count*2} bytes, got {len(bf16_data)}")
        return None

    fp32_bytes = bytearray()
    for i in range(count):
        fp32_bytes.extend(b'\x00\x00')
        fp32_bytes.extend(bf16_data[i*2:i*2+2])
    return np.frombuffer(bytes(fp32_bytes), dtype=np.float32)

def verify_result(output_path, golden_fp32_path):
    """Verify NPU bf16 output against fp32 golden"""
    output_size = os.path.getsize(output_path)
    count = output_size // 2  # bf16 = 2 bytes per element

    # NPU output: bf16 -> fp32
    output = bf16_bytes_to_fp32(output_path, count)
    # Golden: already fp32
    golden = np.fromfile(golden_fp32_path, dtype=np.float32)

    if output is None:
        return False
    if len(output) != len(golden):
        print(f"Element count mismatch: output {len(output)} vs golden {len(golden)}")
        return False

    if np.allclose(output, golden, rtol=rtol, atol=atol):
        max_diff = np.max(np.abs(output - golden))
        print(f"Verification PASSED! Elements: {count}")
        print(f"  Max abs diff: {max_diff:.6e}")
        print(f"  Mean abs diff: {np.mean(np.abs(output - golden)):.6e}")
        print(f"  atol={atol}, rtol={rtol}")
        return True
    else:
        diff = np.abs(output - golden)
        mismatches = np.where(diff > atol + rtol * np.abs(golden))[0]
        print(f"Verification FAILED!")
        print(f"  Max abs diff: {np.max(diff):.6e}, Mean abs diff: {np.mean(diff):.6e}")
        print(f"  Mismatch count: {len(mismatches)} / {count}")
        print(f"  atol={atol}, rtol={rtol}")
        for idx in mismatches[:5]:
            print(f"  idx={idx}: output={output[idx]:.6f}, golden={golden[idx]:.6f}, diff={diff[idx]:.6e}")
        return False

if __name__ == "__main__":
    output_path = sys.argv[1] if len(sys.argv) > 1 else "output/output.bin"
    golden_path = sys.argv[2] if len(sys.argv) > 2 else "output/golden_fp32.bin"
    success = verify_result(output_path, golden_path)
    sys.exit(0 if success else 1)
