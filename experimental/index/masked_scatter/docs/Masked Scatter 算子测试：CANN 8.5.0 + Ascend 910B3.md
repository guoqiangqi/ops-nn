# Masked Scatter 算子测试：CANN 8.5.0 + Ascend 910B3

## 一、环境准备

### 1.1 登录开发环境

登录昇腾云开发环境，确保使用`ma-user`用户操作。

### 1.2 检查CANN环境

执行以下命令确认CANN环境已正确配置：

```bash
echo $CANN_HOME
```

**预期输出**：

```
/home/ma-user/Ascend/cann-8.5.0
```

### 1.3 进入算子工程根目录

```bash
cd /home/ma-user/work/ops-nn/experimental/index/masked_scatter
```

## 二、算子编译

### 2.1 清理旧构建文件

每次重新编译前，务必清理旧的构建产物，避免缓存问题：

```bash
rm -rf build
```

### 2.2 执行编译脚本

```bash
bash build.sh
```

### 2.3 验证编译结果

**预期输出**：

```
[build] Build complete.
[build] Artifacts:
  - /home/ma-user/work/ops-nn/experimental/index/masked_scatter/build/op_host/libmask_scatter_host.a
  - /home/ma-user/work/ops-nn/experimental/index/masked_scatter/build/op_kernel/libkernel_ascend910b.so
  - /home/ma-user/work/ops-nn/experimental/index/masked_scatter/build/op_api/libmasked_scatter_api.so
```

**验证生成文件**：

```bash
ls -lh build/op_host/
ls -lh build/op_kernel/
ls -lh build/op_api/
```

确认以下文件存在：

- `build/op_host/libmask_scatter_host.a`
- `build/op_kernel/libkernel_ascend910b.so`
- `build/op_kernel/masked_scatter_binary.json`
- `build/op_api/libmasked_scatter_api.so`

## 三、算子部署

### 3.1 执行自动安装

build.sh 脚本会自动执行安装，无需手动运行 cmake --install：

```bash
bash build.sh
```

安装完成后会显示：

```
[install] Install complete.
[install] Installed to: /home/ma-user/Ascend/custom-op
```

### 3.2 验证部署结果

**验证部署文件**：

```bash
ls -lh /home/ma-user/Ascend/custom-op/lib/host/
ls -lh /home/ma-user/Ascend/custom-op/lib/host/ascend910b/
ls -lh /home/ma-user/Ascend/custom-op/lib64/
```

确认以下文件已部署：

- `/home/ma-user/Ascend/custom-op/lib/host/libmask_scatter_host.a`
- `/home/ma-user/Ascend/custom-op/lib/host/ascend910b/masked_scatter_binary.json`
- `/home/ma-user/Ascend/custom-op/lib/host/ascend910b/masked_scatter_simplified_key.ini`
- `/home/ma-user/Ascend/custom-op/lib64/libmasked_scatter_api.so`

### 3.3 设置环境变量

⚠️ **重要**：每次打开新的终端窗口，都需要重新执行以下命令设置环境变量：

```bash
export ASCEND_CUSTOM_OP_PATH=/home/ma-user/Ascend/custom-op
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OP_PATH/lib64:$LD_LIBRARY_PATH
```

## 四、功能测试

### 4.1 进入功能测试目录

```bash
cd /home/ma-user/work/ops-nn/experimental/index/masked_scatter/examples
```

### 4.2 编译功能测试程序

```bash
g++ -std=c++17 -o test_aclnn_masked_scatter test_aclnn_masked_scatter.cpp
```

### 4.3 运行功能测试

```bash
./test_aclnn_masked_scatter
```

### 4.4 验证测试结果

**预期输出**：

```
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

### 5.1 使用 CMake 构建单元测试

所有单元测试通过 CMake 构建，不再使用手动 g++ 编译：

```bash
cd /home/ma-user/work/ops-nn/experimental/index/masked_scatter/build
make test_op_host test_op_kernel test_op_api
```

### 5.2 op_host模块单元测试

```bash
# 运行
./tests/test_op_host
```

**预期输出**：

```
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

```bash
# 运行
./tests/test_op_kernel
```

**预期输出**：

```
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

```bash
# 运行
./tests/test_op_api
```

**预期输出**：

```
[==========] Running op_api unit tests
[----------] 13 assertions from MaskedScatterApiTest
[ RUN      ] MaskedScatterApiTest.AclnnInterfaceTest
[       OK ] MaskedScatterApiTest.AclnnInterfaceTest (18 ms)
[ RUN      ] MaskedScatterApiTest.DynamicShapeTest
[       OK ] MaskedScatterApiTest.DynamicShapeTest (12 ms)
[ RUN      ] MaskedScatterApiTest.ErrorHandlingTest
[       OK ] MaskedScatterApiTest.ErrorHandlingTest (7 ms)
[ RUN      ] MaskedScatterApiTest.WorkspaceSizeTest
[       OK ] MaskedScatterApiTest.WorkspaceSizeTest (5 ms)
[ RUN      ] MaskedScatterApiTest.TensorDescriptorTest
[       OK ] MaskedScatterApiTest.TensorDescriptorTest (6 ms)
[ RUN      ] MaskedScatterApiTest.SyncCopyTest
[       OK ] MaskedScatterApiTest.SyncCopyTest (8 ms)
[ RUN      ] MaskedScatterApiTest.NullInputCheckTest
[       OK ] MaskedScatterApiTest.NullInputCheckTest (4 ms)
[ RUN      ] MaskedScatterApiTest.DataTypeValidationTest
[       OK ] MaskedScatterApiTest.DataTypeValidationTest (5 ms)
[ RUN      ] MaskedScatterApiTest.ShapeValidationTest
[       OK ] MaskedScatterApiTest.ShapeValidationTest (6 ms)
[ RUN      ] MaskedScatterApiTest.InplaceOperationTest
[       OK ] MaskedScatterApiTest.InplaceOperationTest (10 ms)
[ RUN      ] MaskedScatterApiTest.ScalarUpdateApiTest
[       OK ] MaskedScatterApiTest.ScalarUpdateApiTest (9 ms)
[ RUN      ] MaskedScatterApiTest.TensorUpdateApiTest
[       OK ] MaskedScatterApiTest.TensorUpdateApiTest (11 ms)
[ RUN      ] MaskedScatterApiTest.EndToEndTest
[       OK ] MaskedScatterApiTest.EndToEndTest (15 ms)
[----------] 13 assertions passed (116 ms total)

[  PASSED  ] 13 assertions

✅ op_api: ALL TESTS PASSED
```

## 六、测试汇总

| 测试类型 | 测试数量 | 通过数量 | 状态 |
|---------|---------|---------|------|
| 功能测试 | 3 | 3 | ✅ 通过 |
| op_host UT | 3 | 3 | ✅ 通过 |
| op_kernel UT | 3 | 3 | ✅ 通过 |
| op_api UT | 13 | 13 | ✅ 通过 |
| **总计** | **19** | **19** | **✅ 全部通过** |

## 七、常见问题排查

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

## 八、注意事项

1. 所有命令请严格在指定目录下执行，避免路径错误

2. 每次修改算子代码后，必须重新执行编译和部署步骤

3. 环境变量设置仅在当前终端有效，打开新终端需要重新设置

4. 测试过程中如遇到问题，优先清理build目录，重新执行完整流程
