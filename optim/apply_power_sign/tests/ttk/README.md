# ApplyPowerSign TTK 测试

本目录包含 ApplyPowerSign 算子的 TTK (ops-test-kit) 测试脚本和用例。

## 目录结构

```
tests/ttk/
├── README.md                           # 本文件
├── run_ttk_test.sh                     # 主测试脚本（一键执行）
├── golden/
│   └── apply_power_sign.py             # Golden 参考实现
├── testcases/
│   └── apply_power_sign.csv            # TTK 测试用例 (24 条)
└── results/                            # 测试结果输出（自动生成）
```

## 快速开始

### 前置条件

1. **安装 ops-test-kit**：
   ```bash
   git clone https://gitcode.com/cann/ops-test-kit /workspace/ops-test-kit
   cd /workspace/ops-test-kit
   pip install -r requirements.txt
   ```

2. **编译并部署算子**：
   ```bash
   cd /home/n00510161/code/ops-nn
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   bash build.sh --soc=ascend950 --pkg --ops=apply_power_sign -j16
   ./build_out/cann-ops-nn-custom_linux-x86_64.run
   ```

3. **确认 NPU 设备可用**：
   ```bash
   npu-smi info
   ```

### 执行测试

```bash
cd /home/n00510161/code/ops-nn/optim/apply_power_sign/tests/ttk
bash run_ttk_test.sh
```

脚本会自动完成：
- 环境检查（TTK、CANN、NPU）
- 环境变量设置（PYTHONPATH、TTK_DISABLE_BUILTIN）
- Golden 函数安装与注册
- TTK kernel 测试执行
- 结果汇总

### 手动执行

如需更细粒度的控制，可手动执行：

```bash
# 1. 设置环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_impl/ai_core/tbe:\
$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe:\
$ASCEND_HOME_PATH/python/site-packages:$PYTHONPATH
export TTK_DISABLE_BUILTIN=0

# 2. 安装 Golden
cp golden/apply_power_sign.py /workspace/ops-test-kit/ttk/user_defined_modules/op/golden_funcs/
echo "from . import apply_power_sign" >> /workspace/ops-test-kit/ttk/user_defined_modules/op/golden_funcs/__init__.py

# 3. 执行测试
cd /workspace/ops-test-kit
python3 -m ttk kernel -i /path/to/apply_power_sign.csv -o result.csv --dump-on-fail
```

## 测试用例说明

### 用例分级

| 级别 | 数量 | 覆盖内容 |
|------|------|---------|
| **L0** | 10 | 基础功能：FP32/FP16/BF16 × 1D/2D/3D/标量 |
| **L1** | 14 | 边界条件 + 不同 shape + 极端输入 + 确定性 |
| **合计** | **24** | |

### L0 基础功能用例

| 用例 | dtype | shape | 说明 |
|------|-------|-------|------|
| L0_001~004 | float32 | 1D/2D/3D/标量 | FP32 基础功能 |
| L0_005~007 | float16 | 1D/2D/3D | FP16 基础功能 |
| L0_008~010 | bfloat16 | 1D/2D/3D | BF16 基础功能 |

### L1 边界条件用例

| 用例 | 场景 | 预期行为 |
|------|------|---------|
| L1_001 | grad 全零 | var 不变 |
| L1_002 | m 全零 | 等效标准 SGD |
| L1_003 | sign_decay=0 | 退化为标准 SGD |
| L1_004 | beta=1 | m 不更新 |
| L1_005 | 全零输入 | var_out 全零 |
| L1_006 | rank=0 标量 | 正常计算 |

### L1 Shape 覆盖

| 用例 | shape | dtype |
|------|-------|-------|
| L1_007~011 | 16/64/256/1024/4096 | float32 |
| L1_012 | 32×32 (2D) | float32 |
| L1_013 | 2×4×8×16 (4D) | float32 |
| L1_014~016 | 64/1024/16×16 | float16 |
| L1_017~019 | 64/1024/16×16 | bfloat16 |

### L1 极端输入用例

| 用例 | 场景 | 说明 |
|------|------|------|
| L1_020 | FP16 上溢边界 | grad=60000，验证 FP32 提升 |
| L1_021 | 大梯度值 | grad=100 |
| L1_022 | 小学习率 | lr=1e-7 |
| L1_023 | 大 logbase | logbase=10 |

### L1 确定性测试

| 用例 | 说明 |
|------|------|
| L1_024 | 相同输入多次运行，结果 bitwise 一致 |

## 精度标准

| dtype | rtol | atol | 说明 |
|-------|------|------|------|
| float32 | 1e-5 | 1e-5 | 标准 FP32 精度 |
| float16 | 1e-3 | 1e-3 | FP16 + exp 操作 |
| bfloat16 | 1e-2 | 1e-2 | BF16 精度较低 |

## 常见问题

### Q: 所有用例报 `DYN_OPERATOR_NOT_FOUND`

A: PYTHONPATH 未正确设置。确保在启动 python 前 export 了三段路径：
```bash
export PYTHONPATH=$VTBE:$BTBE:$SP:$PYTHONPATH
```

### Q: Golden 函数未生效 (`UNSUPPORTED`)

A: 检查 `TTK_DISABLE_BUILTIN=0` 是否设置，以及 `__init__.py` 中是否注册。

### Q: BF16 用例 Golden 段错误

A: numpy 无原生 BF16 支持，Golden 中使用 float32 计算后转换。

## 算子公式

```
m_new = beta * m + (1 - beta) * grad
sign_gm = sign(m_new) * sign(grad)
var_out = var - lr * exp(logbase * sign_decay * sign_gm) * grad
```

## 参考

- [TTK 框架文档](https://gitcode.com/cann/ops-test-kit)
- [ApplyPowerSign 算子 README](../../README.md)
