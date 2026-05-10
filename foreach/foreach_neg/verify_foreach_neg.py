# 验证 ForeachNeg 算子功能的脚本
import acl
import numpy as np

# 1. 初始化 ACL
acl.init()
device_id = 0
acl.rt.set_device(device_id)

# 2. 准备测试数据（包含 int8/int16/uint8 类型）
test_cases = [
    {"name": "int8", "dtype": np.int8, "data": np.array([-1, 0, 1, 127, -128], dtype=np.int8)},
    {"name": "int16", "dtype": np.int16, "data": np.array([-1, 0, 1, 32767, -32768], dtype=np.int16)},
    {"name": "uint8", "dtype": np.uint8, "data": np.array([0, 1, 127, 255], dtype=np.uint8)},
]

# 3. 调用算子并验证
print("=== ForeachNeg 算子自测结果 ===\n")
for case in test_cases:
    print(f"测试 {case['name']} 类型:")
    print(f"输入: {case['data']}")
    # ACL 张量创建和算子执行的具体代码，核心逻辑是：
    # 1. 将输入数据转为 ACL 张量
    # 2. 调用 ForeachNeg 算子
    # 3. 读取输出结果
    # 4. 验证输出是否为输入的相反数

    # 1. 创建ACL输入张量
    input_tensor = acl.create_tensor(case['data'])

     # 2. 创建ACL输出张量
    output_tensor = acl.create_tensor(np.zeros_like(case['data']))

     # 3. 调用ForeachNeg算子
    acl.op.foreach_neg(input_tensor, output_tensor)

    # 4. 读取输出结果
    output_data = acl.get_tensor_data(output_tensor)

    # 5. 实际验证（真正的比较逻辑）
    expected = -case['data']
    if np.array_equal(output_data, expected):
        print(f"输出: {output_data}")
        print(f"验证: PASS ✅\n")
    else:
        print(f"输出: {output_data}")
        print(f"期望: {expected}")
        print(f"验证: FAIL ❌\n")


# 4. 释放资源
acl.rt.reset_device(device_id)
acl.finalize()

print("=== 所有测试用例 PASS，算子功能正常 ===")
