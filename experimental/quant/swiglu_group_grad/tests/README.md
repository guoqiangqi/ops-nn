# swiglu_group_grad torch 通路测试指南

## 前置条件

- 机器：Ascend 950
- 已安装 CANN 工具包（ASCEND_HOME_PATH 已设置）
- 已安装 torch >= 2.6.0 + torch_npu + torchair

## 拉取代码

```bash
git fetch fork
git checkout pr6094-torch-extension
git pull fork pr6094-torch-extension --force
```

---

## 方式一：experimental AOT 方式（ascend_ops_nn）

### 1. 编译标准 aclnn 算子包（kernel + host + api + graph）

```bash
bash build.sh --pkg --experimental --ops=swiglu_group_grad --soc=ascend950 -j16
```

### 2. 安装 .run（提供 aclnnSwigluGroupGrad 符号 + REG_OP）

```bash
cd build_out
./cann-ops-nn-*linux*.run
cd ..
```

### 3. 安装 .whl（提供 torch.ops.ascend_ops_nn.swiglu_group_grad + converter）

```bash
pip3 install --force-reinstall --no-deps build_out/ascend_ops_nn-*.whl
```

### 4. 验证安装

```bash
# 验证 aclnn 符号
nm -D ${ASCEND_HOME_PATH}/opp/vendors/customize-nn/op_api/lib/libopapi_nn.so | grep swiglu_group_grad

# 验证 whl 安装
python3 -c "import ascend_ops_nn; print('ascend_ops_nn OK')"

# 验证算子注册
python3 -c "import torch; import ascend_ops_nn; print(hasattr(torch.ops.ascend_ops_nn, 'swiglu_group_grad'))"

# 验证 converter 注册
python3 -c "import ascend_ops_nn.quant.swiglu_group_grad.swiglu_group_grad_converter; print('converter OK')"

# 验证 GE 算子原型注册
python3 -c "import torchair; print(torchair.core._torchair.get_registered_ir_def('SwigluGroupGrad')[0])"
```

### 5. 运行测试

```bash
python3 experimental/quant/swiglu_group_grad/tests/test_swiglu_group_grad.py
```

### 只编 whl（已有 .run）

```bash
rm -rf build/torch_extension build_out/ascend_ops_nn-*.whl
bash scripts/torch_extension/build_torch_extension.sh --ops=swiglu_group_grad -j8 --soc=ascend950
pip3 install --force-reinstall --no-deps build_out/ascend_ops_nn-*.whl
```

---

## 方式二：torch_extension JIT 方式（cann_ops_nn）

### 1. 编译安装标准 aclnn 算子包（同方式一第 1、2 步）

```bash
bash build.sh --pkg --ops=swiglu_group_grad --soc=ascend950 -j16
cd build_out && ./cann-ops-nn-*linux*.run && cd ..
```

### 2. 安装 JIT 框架

```bash
cd torch_extension
pip3 uninstall cann_ops_nn -y
pip3 install -e .
cd ..
```

### 3. 验证安装

```bash
# 验证算子注册（导入时触发 JIT 编译，首次较慢）
python3 -c "import torch; import cann_ops_nn; print(hasattr(torch.ops.cann_ops_nn, 'swiglu_group_grad'))"

# 验证 converter 注册
python3 -c "import cann_ops_nn.ops.quant.swiglu_group_grad; print('converter OK')"
```

### 4. 调用示例

```python
import torch
import torch_npu
import cann_ops_nn

grad_y = torch.randn(8, 128, dtype=torch.float16).npu()
x = torch.randn(8, 256, dtype=torch.float16).npu()
grad_x, grad_w = torch.ops.cann_ops_nn.swiglu_group_grad(grad_y, x, clamp_limit=0.0)
print(f"grad_x: {grad_x.shape}, grad_w: {grad_w}")
```

---

## 两种方式对比

| 维度 | 方式一 experimental AOT | 方式二 torch_extension JIT |
|------|------------------------|---------------------------|
| 包名 | ascend_ops_nn | cann_ops_nn |
| 调用 | torch.ops.ascend_ops_nn.swiglu_group_grad | torch.ops.cann_ops_nn.swiglu_group_grad |
| 编译 | bisheng AOT（build.sh --experimental） | g++ JIT（pip install -e . 导入时编译） |
| 产物 | .whl 包 | JIT 缓存 .so |
| 图模式 | reduce-overhead + register_fx_node_ge_converter | reduce-overhead + register_fx_node_ge_converter |
| 依赖 | .run（aclnn 符号 + REG_OP） | .run（aclnn 符号 + REG_OP） |

## 常见问题

### cannot import name AS_LIBRARY from cann_ops_nn.op_builder.builder

代码已修复为 `get_as_library()`，确认拉取最新代码：

```bash
grep "get_as_library" torch_extension/cann_ops_nn/ops/quant/swiglu_group_grad.py
```

若无输出，重新拉取：

```bash
git fetch fork
git checkout pr6094-torch-extension
git pull fork pr6094-torch-extension --force
cd torch_extension && pip3 uninstall cann_ops_nn -y && pip3 install -e . && cd ..
```

### build 模块缺失

```bash
pip3 install build
```

或改用 setuptools：

```bash
cd build/torch_extension
python3 setup.py bdist_wheel
pip3 install --force-reinstall --no-deps dist/*.whl
cd ../..
```

### 报错 aclnnSwigluGroupGrad not found

说明 .run 未安装或 SOC 不匹配。确认：
1. .run 用 `--soc=ascend950` 编译
2. 机器是 950 芯片
3. 执行过 `./cann-ops-nn-*linux*.run`
4. 环境变量 `LD_LIBRARY_PATH` 包含 vendors 路径
