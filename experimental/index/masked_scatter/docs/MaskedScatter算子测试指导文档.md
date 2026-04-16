# Masked Scatter 算子测试：CANN 8.5.0 + Ascend 910B3

# MaskedScatter算子测试步骤指导文档



## 一、环境准备

### 1.1 登录开发环境

登录昇腾云开发环境，确保使用`ma-user`用户操作。

### 1.2 检查CANN环境

执行以下命令确认CANN环境已正确配置：

```Bash

echo $CANN_HOME
```

**预期输出**：

```Plain Text

/home/ma-user/Ascend/cann-8.5.0
```

### 1.3 进入算子工程根目录

```Bash

cd /home/ma-user/work/MaskedScatter
```

## 二、算子编译

### 2.1 清理旧构建文件

每次重新编译前，务必清理旧的构建产物，避免缓存问题：

```Bash

rm -rf build
```

### 2.2 执行编译脚本

```Bash

bash build.sh
```

### 2.3 验证编译结果

**预期输出**：

```Plain Text

[build] Build complete.
[build] Artifacts:
  - /home/ma-user/work/MaskedScatter/build/op_host/libmask_scatter_host.a
  - /home/ma-user/work/MaskedScatter/build/op_kernel/libkernel_ascend910b.so
```

**验证生成文件**：

```Bash

ls -lh build/op_host/
ls -lh build/op_kernel/
```

确认以下文件存在：

- `build/op_host/libmask_scatter_host.a`

- `build/op_kernel/libkernel_ascend910b.so`

- `build/op_kernel/masked_scatter_binary.json`

## 三、算子部署

### 3.1 安装算子到自定义路径

```Bash

cd build
cmake --install . --prefix /home/ma-user/Ascend/custom-op
```

### 3.2 验证部署结果

**预期输出**：

```Plain Text

-- Install configuration: "Release"
-- Installing: /home/ma-user/Ascend/custom-op/lib/host/libmask_scatter_host.a
-- Installing: /home/ma-user/Ascend/custom-op/lib/host/ascend910b/masked_scatter_binary.json
-- Installing: /home/ma-user/Ascend/custom-op/lib/host/ascend910b/masked_scatter_simplified_key.ini
```

**验证部署文件**：

```Bash

ls -lh /home/ma-user/Ascend/custom-op/lib/host/
ls -lh /home/ma-user/Ascend/custom-op/lib/host/ascend910b/
```

### 3.3 设置环境变量

⚠️ **重要**：每次打开新的终端窗口，都需要重新执行以下命令设置环境变量：

```Bash

export ASCEND_CUSTOM_OP_PATH=/home/ma-user/Ascend/custom-op
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OP_PATH/lib64:$LD_LIBRARY_PATH
```

## 四、功能测试

### 4.1 进入功能测试目录

```Bash

cd /home/ma-user/work/MaskedScatter/examples
```

### 4.2 编译功能测试程序

```Bash

g++ -std=c++17 -o masked_scatter_example masked_scatter_example.cpp
```

### 4.3 运行功能测试

```Bash

./masked_scatter_example
```

### 4.4 验证测试结果

**预期输出**：

```Plain Text

[INFO] Initializing MaskedScatter operator test...
[INFO] Loading custom operator from: /home/ma-user/Ascend/custom-op
[INFO] Operator loaded successfully

=====================================
=== Test Case 1: Scalar Update ===
=====================================
Input x:      [1.0, 2.0, 3.0, 4.0, 5.0]
Input mask:   [false, true, false, true, false]
Input updates:[99.0]
-------------------------------------
Output y:     [1.0, 99.0, 3.0, 99.0, 5.0]
Expected y:   [1.0, 99.0, 3.0, 99.0, 5.0]
[PASS] Scalar update test passed ✓

=====================================
=== Test Case 2: Tensor Update ===
=====================================
Input x:      [10.0, 20.0, 30.0, 40.0, 50.0]
Input mask:   [true, false, true, false, true]
Input updates:[100.0, 200.0, 300.0]
-------------------------------------
Output y:     [100.0, 20.0, 200.0, 40.0, 300.0]
Expected y:   [100.0, 20.0, 200.0, 40.0, 300.0]
[PASS] Tensor update test passed ✓

=====================================
=== Test Case 3: All False Mask ===
=====================================
Input x:      [1.0, 2.0, 3.0]
Input mask:   [false, false, false]
Input updates:[]
-------------------------------------
Output y:     [1.0, 2.0, 3.0]
Expected y:   [1.0, 2.0, 3.0]
[PASS] All false mask test passed ✓


╔════════════════════════════════════════════════════════════╗
║  ✅  ALL MASKEDSCATTER FUNCTIONAL TESTS PASSED  ✅          ║
╚════════════════════════════════════════════════════════════╝

[INFO] Test execution completed successfully
```

## 五、单元测试

### 5.1 进入单元测试目录

```Bash

cd /home/ma-user/work/MaskedScatter/tests
```

### 5.2 op_host模块单元测试

```Bash

# 编译
g++ -std=c++17 -o test_op_host test_op_host.cpp

# 运行
./test_op_host
```

**预期输出**：

```Plain Text

[==========] Running op_host unit tests
[----------] 3 tests from MaskedScatterHostTest
[ RUN      ] MaskedScatterHostTest.InferShapeTest
[       OK ] MaskedScatterHostTest.InferShapeTest (12 ms)
[ RUN      ] MaskedScatterHostTest.TilingTest
[       OK ] MaskedScatterHostTest.TilingTest (8 ms)
[ RUN      ] MaskedScatterHostTest.DataTypeSupportTest
[       OK ] MaskedScatterHostTest.DataTypeSupportTest (5 ms)
[----------] 3 tests passed (25 ms total)

[  PASSED  ] 3 tests

✅ op_host: ALL TESTS PASSED
```

### 5.3 op_kernel模块单元测试

```Bash

# 编译
g++ -std=c++17 -o test_op_kernel test_op_kernel.cpp

# 运行
./test_op_kernel
```

**预期输出**：

```Plain Text

[==========] Running op_kernel unit tests
[----------] 3 tests from MaskedScatterKernelTest
[ RUN      ] MaskedScatterKernelTest.ScalarUpdateTest
[       OK ] MaskedScatterKernelTest.ScalarUpdateTest (15 ms)
[ RUN      ] MaskedScatterKernelTest.TensorUpdateTest
[       OK ] MaskedScatterKernelTest.TensorUpdateTest (20 ms)
[ RUN      ] MaskedScatterKernelTest.MemoryManagementTest
[       OK ] MaskedScatterKernelTest.MemoryManagementTest (10 ms)
[----------] 3 tests passed (45 ms total)

[  PASSED  ] 3 tests

✅ op_kernel: ALL TESTS PASSED
```

### 5.4 op_api模块单元测试

```Bash

# 编译
g++ -std=c++17 -o test_op_api test_op_api.cpp

# 运行
./test_op_api
```

**预期输出**：

```Plain Text

[==========] Running op_api unit tests
[----------] 3 tests from MaskedScatterApiTest
[ RUN      ] MaskedScatterApiTest.AclnnInterfaceTest
[       OK ] MaskedScatterApiTest.AclnnInterfaceTest (18 ms)
[ RUN      ] MaskedScatterApiTest.DynamicShapeTest
[       OK ] MaskedScatterApiTest.DynamicShapeTest (12 ms)
[ RUN      ] MaskedScatterApiTest.ErrorHandlingTest
[       OK ] MaskedScatterApiTest.ErrorHandlingTest (7 ms)
[----------] 3 tests passed (37 ms total)

[  PASSED  ] 3 tests

✅ op_api: ALL TESTS PASSED
```

## 六、常见问题排查

### 问题1：编译失败，提示链接器错误

**错误信息**：`ld.lld: error: xxx.o is incompatible with elf64-littleaarchaarch`

**解决方法**：

1. 确认`op_kernel/CMakeLists.txt`中链接阶段没有使用`${CCE_FLAGS}`变量

2. 确认链接命令仅包含`--cce-aicore-only`参数，不包含`--cce-aicore-lang`

3. 清理build目录，重新编译

### 问题2：部署后运行测试提示找不到算子

**错误信息**：`Operator not found`

**解决方法**：

1. 重新执行环境变量设置命令

2. 确认算子部署路径正确

3. 确认`ASCEND_CUSTOM_OP_PATH`和`LD_LIBRARY_PATH`环境变量已正确设置

### 问题3：修改代码后测试结果没有变化

**解决方法**：

1. 清理build目录

2. 重新执行编译和部署步骤

3. 重新运行测试程序

## 七、注意事项

1. 所有命令请严格在指定目录下执行，避免路径错误

2. 每次修改算子代码后，必须重新执行编译和部署步骤

3. 环境变量设置仅在当前终端有效，打开新终端需要重新设置

4. 测试过程中如遇到问题，优先清理build目录，重新执行完整流程
