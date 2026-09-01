# PyTorch 竞品实现走读

## 算子基本信息

| 项 | 说明 |
|:---|:---|
| 算子名称 | PyTorch 无直接对应的 GlobalLpPool 算子 |
| 对标框架 | ONNX GlobalLpPool（ONNX opset 2+） |
| PyTorch 相关 API | `torch.nn.functional.lp_pool2d`（局部 Lp 池化，非全局） |
| 设备支持 | CPU / CUDA |

## 对外接口与 dtype

PyTorch 的 `F.lp_pool2d` 是局部 Lp 池化，计算公式为 `((sum(|x|^p)) / kernel_size)^(1/p)`，与 GlobalLpPool 的差异在于：
1. 局部池化而非全局池化（有 kernel_size 和 stride 参数）
2. 额外除以 kernel_size 进行归一化

ONNX GlobalLpPool 无 kernel_size 参数，直接对全部空间维度做 Lp 归约，不除以元素个数。

## 算子声明

ONNX GlobalLpPool 定义（opset 2+）：

```protobuf
GlobalLpPool {
  inputs: X (T)
  outputs: Y (T)
  attributes: p (int, default 2)
  type_constraints: T = tensor(float16), tensor(float), tensor(bfloat16)
}
```

- 输入 X：4D (NCHW) 或 5D (NCDHW)
- 属性 p：Lp 范数指数，默认 2
- 输出 Y：与输入同 dtype，空间维度为 1

## 实现评估

| 对比项 | ONNX GlobalLpPool | PyTorch F.lp_pool2d |
|:-------|:------------------|:-------------------|
| 池化范围 | 全局（全部空间维度） | 局部（kernel_size 窗口） |
| 归一化 | 无（纯 Lp 范数） | 除以 kernel_size |
| p 类型 | int | float |
| 输出 shape | 空间维度=1 | 空间维度按 stride 计算 |

## NPU 可迁移性

ONNX GlobalLpPool 可直接迁移到 CANN Ascend C 实现：
- 公式一致：`y = (sum(|x|^p))^(1/p)`
- dtype 一致：fp16, fp32, bf16
- 空间维度归约逻辑一致

PyTorch `F.lp_pool2d` 由于含局部窗口和归一化，不可直接迁移，但可作为局部 LpPool 算子的参考。
