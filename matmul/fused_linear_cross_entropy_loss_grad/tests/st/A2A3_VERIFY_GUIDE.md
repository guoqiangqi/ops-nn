# A2/A3 ST 验证指南

## 目的

在 A2/A3 环境上验证 ST 测试 golden 的正确性。分支 `verify-st-a2a3` 中算子代码为原始版本（未做 A5 适配），仅包含 ST 测试文件。

## 步骤

### 1. 拉取分支

```bash
git clone -b verify-st-a2a3 https://gitcode.com/zihan0007/ops-nn.git
cd ops-nn
```

### 2. 安装算子包（原始代码，支持 A2/A3）

```bash
# 设置 CANN 环境（替换为你的 CANN 路径）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 编译打包（soc 根据你的设备选择）
bash build.sh --pkg --ops=fused_linear_cross_entropy_loss_grad --soc=ascend910b

# 安装
./build_out/cann-ops-nn-custom_linux-x86_64.run --quiet --install-for-all
```

### 3. 编译并运行 ST 测试

```bash
cd matmul/fused_linear_cross_entropy_loss_grad/tests/st
mkdir -p build-real && cd build-real
cmake ..
make -j$(nproc)

# 运行（LD_PRELOAD 确保加载自定义算子而非内置）
export LD_PRELOAD=$(find $ASCEND_HOME_PATH/opp/vendors/ -name "libcust_opapi.so" | head -1)
./test_aclnn_fused_linear_cross_entropy_loss_grad
```

### 4. 如果不想编译算子包（直接用 CANN 内置算子）

```bash
cd matmul/fused_linear_cross_entropy_loss_grad/tests/st
mkdir -p build-real && cd build-real
cmake ..
make -j$(nproc)
./test_aclnn_fused_linear_cross_entropy_loss_grad
```

## 期望结果

37 条用例**全 PASS**。

- 如果全 PASS：说明 ST 测试 golden 正确，A5 上的 9 个失败是 A5 特有问题
- 如果有 FAIL：说明 ST 测试 golden 计算有 bug，需要修复测试后再回到 A5 验证

## 分支信息

- 分支名：`verify-st-a2a3`
- 仓库：`https://gitcode.com/zihan0007/ops-nn.git`
- 算子代码：原始版本（HEAD），无 A5 适配改动
- ST 测试文件：新增，位于 `tests/st/`
