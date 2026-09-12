# cla_gate_backward ATK 精度/性能测试

PTA 通路（`torch.ops.cann_ops_transformer.cla_gate_backward`）。

## 接口

```
grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out =
    torch.ops.cann_ops_transformer.cla_gate_backward(
        grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits)
```

- grad_merged / global_attn / local_attn：`[T, N, D]`，BF16/FP16
- global_gate_logits / local_gate_logits：`[T, N]`，与输入同 dtype
- 输出 4 路：grad_global_attn_out/dL [T,N,D]，grad_global_gate_logits_out/dL [T,N]

## 文件

| 文件 | 说明 |
|---|---|
| `executor_cla_gate_backward_A5.py` | Executor：NPU kernel + NPU bench + CPU golden |
| `cla_gate_backward_A5.json` | 用例（14 条：bf16/fp16 × 多种 T,N,D） |
| `node_accuracy_npu_A5.yaml` | 精度节点：npu(kernel) vs npu(bench) vs cpu(golden) |
| `node_perf_npu_A5.yaml` | 性能节点：npu(kernel) |
| `gen_cla_gate_backward_cases.py` | 重新生成用例 JSON |

## 运行

先保证：

- 已 `source` CANN 与算子环境（使 `import cann_ops_transformer` 能注册算子）
- 已安装 ATK（`atk --version` 可用），或 `pip install /path/to/ATK-*.whl`

精度测试（在 `ClaGateBackward/` 目录下执行）：

```bash
# 首次运行生成缓存需 data_from_save=False（见 executor 顶部 _DATA_FROM_SAVE）；
# 之后多节点复现可置 True。
# NPU 用 0 号卡；如需换卡，改 node_accuracy_npu_A5.yaml 的 devices
atk task -c cla_gate_backward_A5.json \
         -p executor_cla_gate_backward_A5.py \
         -n node_accuracy_npu_A5.yaml \
         -mt 1 -to 3000
```

性能测试：

```bash
atk task -c cla_gate_backward_A5.json \
         -p executor_cla_gate_backward_A5.py \
         -n node_perf_npu_A5.yaml \
         -mt 1 -to 3000
```

指定用例区间（如只跑 0~4）：

```bash
atk task -c cla_gate_backward_A5.json \
         -p executor_cla_gate_backward_A5.py \
         -n node_accuracy_npu_A5.yaml \
         -s 0 -e 1 -mt 1 -to 3000
```

## 标杆说明

- NPU kernel：`torch.ops.cann_ops_transformer.cla_gate_backward` 融合算子
- NPU bench：`golden_backward()`，中间计算升 FP32，输出 cast 回输入 dtype（同精度小算子拼接基准）
- CPU golden：`golden_backward()`，中间计算升 FP64，输出保持 FP64 不降精度（高精度真值）
