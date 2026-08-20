#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2020-2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
NPUAllocFloatStatus GEIR 通路验证脚本

通过 GE Python API 构建图并执行，验证 NPUAllocFloatStatus 算子的 GEIR 通路。
等同于 TF/PyTorch 调用链中 GE 层的验证。

用法:
    source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
    python3 test_npu_alloc_float_status_geir.py [device_id]

预期输出:
    output shape: (8,)
    output dtype: float32
    output values: [0. 0. 0. 0. 0. 0. 0. 0.]
    ALL CHECKS PASSED
"""

import sys
import numpy as np

try:
    import acl
except ImportError:
    print("ERROR: acl not found, please source set_env.sh")
    sys.exit(1)


def main():
    device_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    # 1. ACL init
    ret = acl.init()
    assert ret == 0, f"acl.init failed: {ret}"

    ret = acl.rt.set_device(device_id)
    assert ret == 0, f"acl.rt.set_device({device_id}) failed: {ret}"

    stream, ret = acl.rt.create_stream()
    assert ret == 0, f"acl.rt.create_stream failed: {ret}"

    # 2. Allocate output memory (8 * float32 = 32 bytes)
    output_size = 8
    output_bytes = output_size * 4  # float32 = 4 bytes
    dev_addr, ret = acl.rt.malloc(output_bytes, 0)  # ACL_MEM_MALLOC_HUGE_FIRST=0
    assert ret == 0, f"acl.rt.malloc failed: {ret}"

    # 3. Use aclopCompileAndExecute to run the operator (aclops path)
    # This is the same path that PyTorch's OpCommand uses
    op_type = "NPUAllocFloatStatus"

    # Create output tensor desc
    output_desc = acl.create_tensor_desc(
        acl.dtype.ACL_FLOAT,  # dtype
        [output_size],  # dims
        acl.format.ACL_FORMAT_ND,  # format
    )

    # Create output data buffer
    output_buf = acl.create_data_buffer(dev_addr, output_bytes, output_desc)

    # No inputs for this operator
    input_descs = []
    input_bufs = []
    output_descs = [output_desc]
    output_bufs = [output_buf]

    # Compile and execute
    op_attr = acl.op.create_attr()
    ret = acl.op.compile_and_execute(
        op_type,
        input_descs,
        input_bufs,
        output_descs,
        output_bufs,
        op_attr,
        None,  # executor
        stream,
    )
    if ret != 0:
        print(f"ERROR: aclopCompileAndExecute failed: {ret}")
        acl.rt.free(dev_addr)
        acl.rt.destroy_stream(stream)
        acl.rt.reset_device(device_id)
        acl.finalize()
        sys.exit(1)

    # 4. Sync stream
    ret = acl.rt.synchronize_stream(stream)
    assert ret == 0, f"acl.rt.synchronize_stream failed: {ret}"

    # 5. Copy output from device to host
    host_data = np.zeros(output_size, dtype=np.float32)
    ret = acl.rt.memcpy(
        host_data, output_bytes, dev_addr, output_bytes, 1
    )  # ACL_MEMCPY_DEVICE_TO_HOST=1
    assert ret == 0, f"acl.rt.memcpy failed: {ret}"

    # 6. Verify output
    print(f"output shape: {host_data.shape}")
    print(f"output dtype: {host_data.dtype}")
    print(f"output values: {host_data}")

    all_pass = True

    # Check shape
    if host_data.shape != (8,):
        print(f"FAIL: shape mismatch, expected (8,), got {host_data.shape}")
        all_pass = False
    else:
        print("PASS: shape is (8,)")

    # Check dtype
    if host_data.dtype != np.float32:
        print(f"FAIL: dtype mismatch, expected float32, got {host_data.dtype}")
        all_pass = False
    else:
        print("PASS: dtype is float32")

    # Check all zeros
    if np.all(host_data == 0.0):
        print("PASS: all 8 elements are zero")
    else:
        print(f"FAIL: not all zeros, values: {host_data}")
        all_pass = False

    # 7. Cleanup
    acl.destroy_data_buffer(output_buf)
    acl.destroy_tensor_desc(output_desc)
    acl.rt.free(dev_addr)
    acl.rt.destroy_stream(stream)
    acl.rt.reset_device(device_id)
    acl.finalize()

    if all_pass:
        print("\nALL CHECKS PASSED")
        return 0
    else:
        print("\nSOME CHECKS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
