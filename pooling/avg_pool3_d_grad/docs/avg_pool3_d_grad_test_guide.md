# avg_pool3_d_grad 测试指南

本文档说明如何使用 **TTK（ops-test-kit）** 对 `avg_pool3_d_grad`（3D 平均池化反向）算子进行测试。TTK 支持 Kernel/GEIR/ACLNN/E2E 等测试模式，覆盖引擎层与应用框架层的全链路验证。

## 1. 测试通路总览

| 通路 | TTK 模式 | api/op 标识 | 用例文件（`tests/st/arch35/`） |
|------|---------|-------------|-------------------------------|
| Kernel（AiCore 算子编译+执行，含 GE 图编译） | `kernel` | `op_name=avg_pool3_d_grad` | `ttk_kernel_avg_pool3_d_grad_st.csv`（117）<br>`ttk_kernel_avg_pool3_d_grad_param_arch35.csv` |
| ACLNN（引擎 API） | `aclnn` | `api_name=aclnnAvgPool3dBackward` | `ttk_aclnn_avg_pool3_d_grad_st.csv`（204） |
| torch 直调（eager） | `e2e` | `api_name=torch.ops.aten.avg_pool3d_backward` | `ttk_e2e_avg_pool3_d_grad_st.csv`（201） |
| torch 图（torch.compile） | `e2e -c` / `-d` / `--aclgraph` | 同 torch 直调 + `torch_graph` spec | `tests/assets/avg_pool3_d_grad_graph_spec.py` |
| tensorflow | e2e（TTK 不支持） | `api_name=tf.raw_ops.AvgPool3DGrad` | `ttk_e2e_avg_pool3_d_grad_tf_st.csv`（6） |

> 所有用例文件位于 `pooling/avg_pool3_d_grad/tests/st/arch35/`，ST 脚本 `scripts/ci/ops_st_test.sh` 会自动发现 `ttk_kernel_/ttk_aclnn_/ttk_e2e_` 前缀的 CSV。

## 2. 前置条件

- CANN 环境（`ASCEND_HOME_PATH` 已设置）
- NPU 设备（Ascend950 / arch35）
- 已构建算子 kernel + ophost + opapi：
  ```bash
  cd /mnt/workspace/gitCode/cann/ops-nn
  bash build.sh --opkernel --ops=avg_pool3_d_grad --soc=ascend950
  bash build.sh --ophost --ops=avg_pool3_d_grad --soc=ascend950
  ```
- TTK（ops-test-kit）：
  ```bash
  cd /mnt/workspace/gitCode/cann/ops-test-kit
  pip install -r requirements.txt
  ```
- torch 直调/图模式需 `torch` + `torch_npu` + `torchair`（图模式还需 NPU 后端）
- tensorflow：TTK 不支持 tf 执行（见 4.5），无需为 TTK 安装 `tensorflow`

## 3. 用例校验（不下设备）

所有模式均支持 `--validate` 校验 CSV 格式（参数完整性、张量数量、属性合法性）：

```bash
cd /mnt/workspace/gitCode/cann/ops-test-kit
OP=/mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests/st/arch35

python3 -m ttk kernel -i $OP/ttk_kernel_avg_pool3_d_grad_param_arch35.csv --validate
python3 -m ttk aclnn  -i $OP/ttk_aclnn_avg_pool3_d_grad_st.csv --validate
python3 -m ttk e2e    -i $OP/ttk_e2e_avg_pool3_d_grad_st.csv --validate
```

校验通过输出形如：`Validate Complete: 201 total, 201 valid, 0 invalid`。

## 3.1 按用例执行（单个/多个）

所有模式均支持 `-t TESTCASE`（`--testcase`）参数，只执行指定用例（逗号分隔可指定多个）：

```bash
# 只跑一个用例
python3 -m ttk e2e -i $OP/ttk_e2e_avg_pool3_d_grad_st.csv \
  --plugin /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests \
  -t e2e_0

# 跑多个指定用例
python3 -m ttk e2e -i $OP/ttk_e2e_avg_pool3_d_grad_st.csv \
  --plugin /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests \
  -t e2e_0,e2e_1,e2e_5
```

`-t` 支持 kernel / geir / aclnn / e2e 所有模式。用例名即 CSV 的 `testcase_name` 列（如 `geir_0`、`aclnn_3`、`e2e_0`、`tf_avgpool3dgrad_fp32_ncdhw_same`）。

也可先用 `python3 -m ttk list -i <csv>` 查看用例名列表，再 `-t` 指定。

## 4. 各通路执行

### 4.1 Kernel（AiCore 算子编译 + 执行）

```bash
cd /mnt/workspace/gitCode/cann/ops-test-kit
python3 -m ttk kernel \
  -i /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests/st/arch35/ttk_kernel_avg_pool3_d_grad_param_arch35.csv \
  --plugin /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests \
  -b release --run 1 --compare close
```

- `-b release`：使用已编译二进制 kernel（发布态精度/性能验证）
- 默认（不加 `-b`）：在线编译，验证全链路（GE 图编译 + kernel 编译 + 执行）
- 本算子另有独立 `ttk geir` 模式（GE 图编译+执行），但未提供 GEIR 用例 CSV；如用 GEIR 需自行准备 `geir` CSV
- Golden 由 `tests/assets/golden.py` 提供（`avg_pool3_d_grad_golden`）

### 4.2 ACLNN（引擎 API）

```bash
python3 -m ttk aclnn \
  -i /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests/st/arch35/ttk_aclnn_avg_pool3_d_grad_st.csv \
  --plugin /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests \
  --run 1 --compare close
```

`api_name=aclnnAvgPool3dBackward`，对应 `op_api/aclnn_avgpool3d_backward.cpp`。

### 4.3 torch 直调（eager）

```bash
python3 -m ttk e2e \
  -i /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests/st/arch35/ttk_e2e_avg_pool3_d_grad_st.csv \
  --plugin /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests \
  --run 1 --compare close
```

`api_name=torch.ops.aten.avg_pool3d_backward`。Golden 默认在 CPU 上跑同一 API 自动生成（无需额外配置）。

### 4.4 torch 图（torch.compile）

需加载 `torch_graph` spec（`tests/assets/avg_pool3_d_grad_graph_spec.py`），并用 `-c`（静态图）/ `-d`（动态图）/ `--aclgraph` 触发图模式：

```bash
# 静态图（CST）
python3 -m ttk e2e \
  -i /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests/st/arch35/ttk_e2e_avg_pool3_d_grad_st.csv \
  --plugin /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests \
  -c --run 1 --compare close

# 动态图（DYN）
python3 -m ttk e2e -i ... -d --run 1 --compare close
# aclgraph 模式（torch.compile reduce-overhead）
python3 -m ttk e2e -i ... --aclgraph --run 1 --compare close
```

- `-c` / `-d` / `--aclgraph` 是触发图模式（`graph_enabled = cst || dyn || aclgraph`）；`--fullgraph 1` 只是 `torch.compile` 的 `fullgraph` 参数，**不单独触发图模式**，可作附加参数
- spec 文件定义：`__spec__ = {"torch.ops.aten.avg_pool3d_backward": "AvgPool3DGradGraphTestSpec"}`，`torch_graph` 为 `torch.nn.Module` 子类
- **图内执行的目标算子**：spec 的 torch_graph 调用自定义算子 `torch.ops.cann_ops_nn.avg_pool3_d_grad`（`torch_extension/` 注册，含 schema/meta/fx→GE 转换器），torch.compile 通过 `graph_convert_avg_pool3_d_grad.py` 落图到 GE `AvgPool3DGrad`；CSV `api_name` 保留 `torch.ops.aten.avg_pool3d_backward` 仅用于 CPU golden 生成
- **前置条件**：需先构建/安装 `cann_ops_nn` torch_extension 包（spec 内 `import cann_ops_nn` 触发算子注册）；转换器仅 arch35（Ascend950）生效
- **注意**：反向算子图模式支持有限，若构图失败需检查 TorchAir 后端与 `graph_convert_avg_pool3_d_grad.py` 转换器是否被加载（确认 `torch.ops.cann_ops_nn.avg_pool3_d_grad` 已存在、`_is_arch35()` 命中）

### 4.5 tensorflow（TTK 不支持）

```bash
# 注意：当前 TTK 不支持 tensorflow，以下命令会失败（API_PARSE_FAIL）
python3 -m ttk e2e \
  -i /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests/st/arch35/ttk_e2e_avg_pool3_d_grad_tf_st.csv \
  --plugin /mnt/workspace/gitCode/cann/ops-nn/pooling/avg_pool3_d_grad/tests \
  --run 1 --compare close
```

- **限制**：TTK 的 E2E 只支持 PyTorch API，`tf.raw_ops.AvgPool3DGrad` 的参数签名无法被 `simple_param_extractor` 解析，执行会报 **`API_PARSE_FAIL`**，无法运行
- 该 CSV 仅作参考；如需测 tf 算子，请使用其他 tf 测试工具或 `framework/avg_pool3_d_grad_tf_plugin.cpp` 的导入通路

## 5. 通过脚本批量执行

仓库提供 ST 脚本 `scripts/ci/ops_st_test.sh`，按 `--test_type` 批量运行：

```bash
cd /mnt/workspace/gitCode/cann/ops-nn
bash scripts/ci/ops_st_test.sh --soc_version=ascend950 --ops=avg_pool3_d_grad --test_type=kernel,aclnn,e2e
```

- 自动发现 `tests/st/arch35/` 下 `ttk_kernel_/ttk_aclnn_/ttk_e2e_` 前缀 CSV（`ttk_e2e_*_tf_st.csv` 因 TTK 不支持 tf 会被跳过/失败）
- kernel/aclnn 会校验 `tests/assets/` 插件存在
- e2e 默认不带图模式开关（eager）；torch 图模式需手动加 `-c`/`-d`/`--aclgraph`（见 4.4）

## 6. 用例覆盖说明

新增用例均由现有 ATK 用例（`tests/st/aclnnAvgPool3dBackward/atk_aclnnAvgPool3dBackward.json`，201 个）转换生成，覆盖：

- **dtype**：`float16` / `float32` / `bfloat16`
- **维度**：4D（CDHW）/ 5D（NCDHW）
- **布局**：NCDHW / NDHWC
- **参数**：`ceil_mode`、`count_include_pad`、`divisor_override`（非 0）、不同 `ksize`/`strides`/`pads`

### 4D/5D 支持说明

- **arch35（Ascend950）**：支持 4D（`orig_input_shape` 为 1D `(4,)`，值 `[C,D,H,W]`）和 5D（`(5,)`，值 `[N,C,D,H,W]`）。
- **非 arch35**：仅支持 5D（共享 infershape 在非 arch35 保持 5 元素限制）。
- `orig_input_shape` 是**形状数据张量**（1D），`value` 填实际形状值。

| 覆盖维度 | GEIR | ACLNN | torch直调 | torch图 | tensorflow |
|---------|------|-------|-----------|---------|------------|
| 3 种 dtype | ✅ | ✅ | ✅ | ✅ | ✅ |
| 4D/5D | ✅ | ✅ | ✅ | ✅ | 5D |
| NCDHW/NDHWC | ✅ | ✅ | ✅ | ✅ | ✅ |
| 参数边界 | ✅ | ✅ | ✅ | ✅ | ✅ |
| SAME/VALID | — | — | — | — | ✅ |

> tensorflow 列仅为用例文件覆盖情况；实际 TTK 不支持 tf 执行（见 4.5）。

## 7. 常见问题

- **`TENSOR_COUNT_MISMATCH`**：CSV 中 `tensor_view_shapes` 张量数量与 API 签名不符。ACLNN 需包含 `output` 张量（见 4.2）；torch/ACLNN 均勿手填 `output_tensor_indexes`（返回 Tensor 的 API 自动处理）。
- **`--validate` 报 `is not a valid shapelike value`**：单元素 shape 需写成 `(5,)`（带逗号），不能是 `(5)`。
- **torch 图构图失败**：反向算子图模式支持有限，确认已用 `-c`/`-d`/`--aclgraph` 触发图模式、TorchAir 后端可用，及 `graph_convert_avg_pool3_d_grad.py` 转换器。
- **tensorflow 无法运行**：TTK E2E 只支持 PyTorch，`tf.raw_ops.AvgPool3DGrad` 用例会报 `API_PARSE_FAIL`；如需测 tf 请用其他工具（见 4.5）。
