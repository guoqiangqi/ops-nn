# SelectTopK Torch 插件

插件使用仓库统一的 `OpBuilder`、`cann_ops_nn` Schema、Python Meta 和 `ACLNN_CMD`，
实际计算调用 `aclnnSelectTopK`。接口入口为 `cann_ops_nn.select_topk`，
直接分派入口为 `torch.ops.cann_ops_nn.select_topk`。原独立 `cann_select_topk` 包已被替换。

## 构建和使用

先安装匹配的 SelectTopK math/NN 算子包，并显式设置 `ASCEND_CUSTOM_OPP_PATH`。
启用 Radix 分流时还须加载配套的 RadixTopK 依赖，不能只凭 API 库判断 Kernel 版本。

```bash
source <cann_path>/set_env.sh
cd <ops-nn>
bash build.sh --torch_extension --ops=select_topk --vendor_name=select_topk
python -m pip install build_out/cann_ops_nn_select_topk-*.whl
```

仓库整包同样会自动收集本目录；单算子包依赖已安装的 `cann_ops_nn` 基础包，
通过 entry point 注册至统一入口。基础包可由 `bash build.sh --torch_extension` 构建。
首次 NPU 执行才 JIT 构建 C++；Meta 仅做参数检查和推形。

```python
import torch
import torch_npu
import cann_ops_nn

x = torch.randn(4, 16384, dtype=torch.float16, device="npu")
values, indices = cann_ops_nn.select_topk(x, 64, sorted=True)
```

## 参数与语义

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `input`, `topk` | 必填 | FP16/BF16/FP32、1～8 维输入及输出轴长 K |
| `sorted` | `False` | `True` 映射 order=1 按值排序，`False` 映射 order=0 |
| `begin`, `end` | `None` | 同设备 int32 张量；单值广播或逐行原轴端点，截断到 [0,N] |
| `indices_type` | `torch.int64` | int32 或 int64 索引 |
| `output_idx` | `None` | 可选索引缓冲，必须匹配形状、类型、设备且不能重叠或别名输入 |
| `output_idx_offset` | `None` | 全局整数偏移；None 等价于 0，只作用于有效原轴索引 |
| `idx_oob_fill_value` | `INT32_MAX` | 不足 K 的填充索引，不叠加偏移 |
| `value_oob_fill_value` | `-inf` | 不足 K 的填充值；直接 torch.ops 的 None 同样表示 -inf |
| `return_value` | `True` | 是否输出值 |
| `dim` | `-1` | keyword-only，排序轴 |
| `largest` | `True` | keyword-only，选择最大或最小 K 项 |
| `return_indices` | `True` | keyword-only，是否输出索引；不能同时禁用两个输出 |

始终返回 `(values 或 None, indices 或 None)`。支持非连续输入和非重叠索引缓冲。
重复值允许不同合法索引；无序输出不保证排列。SelectTopK 路径的返回值逐位等于索引指向的原值；
命中 aclnnTopk 同款 Radix 分流时，NaN 沿用其 0x7fff 规范化行为，其余值仍保持原位模式。
`sorted_index=True`、非空 `hint`、Tensor 偏移、显式 `abort_when_nan_found` 均明确拒绝。
只提供前向，无 CPU 计算、梯度或 TorchAir 图转换。

## 验证

```bash
python -m pytest index/select_topk/tests/ut/torch_extension/test_contract.py -q
```

设备测试位于 `index/select_topk/tests/st/torch_extension`；运行前检查卡占用，
由执行器记录 API 实际库、Kernel 选择/加载路径、包散列和进程退出状态。
Torch 功能检查不代替 ATK 完整 L2 性能验收。
