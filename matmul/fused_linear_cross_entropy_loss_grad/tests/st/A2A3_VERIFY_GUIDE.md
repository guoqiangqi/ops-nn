# A2/A3 ST 验证指南

## 目的

在 A2/A3 环境上验证 ST 测试 golden 的正确性。分支 `verify-st-a2a3` 中算子代码为原始版本（未做 A5 适配），仅包含 ST 测试文件。

## 前置环境依赖

```bash
# CentOS 需要安装 C++ 编译器
yum install -y gcc-c++

# Python wheel 包（编译 es_math 需要）
pip3 install wheel -i https://mirrors.aliyun.com/pypi/simple/
```

## 步骤

### 1. 拉取分支

```bash
git clone -b verify-st-a2a3 https://gitcode.com/zihan0007/ops-nn.git
cd ops-nn
```

### 2. 设置 CANN 环境

```bash
# 替换为你环境中的 CANN 路径
source /home/developer/Ascend/cann-9.2.0/set_env.sh
```

### 3. 编译并安装算子包

```bash
# 编译打包（soc 根据你的设备选择：ascend910b 或 ascend910_93）
bash build.sh --pkg --ops=fused_linear_cross_entropy_loss_grad --soc=ascend910b

# 安装
./build_out/cann-ops-nn-custom_linux-x86_64.run --quiet --install-for-all
```

安装后算子头文件和库位于：
- 头文件：`$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/include/`
- 库文件：`$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so`

### 4. 编译 ST 测试

```bash
cd matmul/fused_linear_cross_entropy_loss_grad/tests/st
rm -rf build-real && mkdir build-real && cd build-real

# 指定算子头文件路径（CMakeLists 搜索路径中 opp 前缀可能不匹配）
cmake .. -DCUSTOM_OP_INCLUDE_DIR=$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/include
make -j$(nproc)
```

### 5. 运行 ST 测试

```bash
# 设置库路径
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}

# 运行
./test_aclnn_fused_linear_cross_entropy_loss_grad
```

## 期望结果

37 条用例**全 PASS**。

- 如果全 PASS：说明 ST 测试 golden 正确，A5 上的 9 个失败是 A5 特有问题
- 如果有 FAIL：说明 ST 测试 golden 计算有 bug，需要修复测试后再回到 A5 验证

## 常见问题

### Q: cmake 报 "Operator include directory not found"

算子包未安装或路径不匹配。确认头文件位置：
```bash
find $ASCEND_HOME_PATH -name "aclnn_fused_linear_cross_entropy_loss_grad.h" 2>/dev/null
```
然后用 `-DCUSTOM_OP_INCLUDE_DIR=` 指定实际路径。

### Q: 编译报 "invalid command 'bdist_wheel'"

缺少 Python wheel 包：
```bash
pip3 install wheel -i https://mirrors.aliyun.com/pypi/simple/
```

### Q: 编译报 "No CMAKE_CXX_COMPILER could be found"

缺少 C++ 编译器：
```bash
yum install -y gcc-c++
```

### Q: 编译拉入了其他 matmul 算子导致很慢

分支已去掉 `DEPENDENCIES mat_mul_v3`，确保使用最新代码：
```bash
git pull origin verify-st-a2a3
```

## 分支信息

- 分支名：`verify-st-a2a3`
- 仓库：`https://gitcode.com/zihan0007/ops-nn.git`
- 算子代码：原始版本（HEAD），无 A5 适配改动
- ST 测试文件：新增，位于 `tests/st/`
- 已去掉 `DEPENDENCIES mat_mul_v3`（不影响功能，仅加速编译）
