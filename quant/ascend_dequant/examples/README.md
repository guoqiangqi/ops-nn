# AscendDequant ONNX 插件示例

本例使用 Python 3、ONNX 和 NumPy，展示模型及输入文件的生成。可使用已验证的 ONNX 1.23.2、NumPy 2.4.6 环境。以下脚本保存为 generate.py，在独立的可写目录运行 python3 generate.py；生成文件不应提交到仓库。

```python
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T, helper

out = Path("onnx_example_output")
out.mkdir(exist_ok=True)
shape = [1, 2, 256, 512]
rng = np.random.default_rng(2026)
x = rng.integers(-(1 << 20), 1 << 20, size=shape, dtype=np.int32)
scale_bits = int(np.float32(0.3).view(np.uint32))
deq_scale = np.array([scale_bits], dtype=np.uint64)
inputs = [("x", T.INT32, shape), ("deq_scale", T.UINT64, [1])]
arrays = [x, deq_scale]
output_type = T.FLOAT
attrs = {"relu_flag": 0, "dtype": 0, "sqrt_mode": 0}

node = helper.make_node("AscendDequant", [item[0] for item in inputs], ["y"], **attrs)
graph = helper.make_graph(
    [node], "AscendDequant_example",
    [helper.make_tensor_value_info(name, dtype, dims) for name, dtype, dims in inputs],
    [helper.make_tensor_value_info("y", output_type, shape)],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
# These custom operators are resolved by the CANN ONNX plugin, not ONNX's standard registry.
onnx.save(model, out / "model.onnx")
for i, array in enumerate(arrays):
    np.save(out / f"input_{i}.npy", array)
print(out.resolve())
```

加载所构建的自定义 ONNX 插件并设置 CANN 环境后，可在 Ascend910B3 上执行：

```bash
atc --framework=5 --model=onnx_example_output/model.onnx --output=onnx_example_output/model --soc_version=Ascend910B3
```

此示例展示插件输入和 DeqScale 编码。A2/CANN 9.1.0 对该动态 deq_scale 形式可能在 FE 融合阶段报 weights_dequant is invalid；这是已记录的平台限制，生成成功不等于 ATC 或推理通过。迁移核验需比较原版与迁移版的失败码及原因，不能把编译失败计为精度通过。

上述 ATC 命令需要相应硬件和软件环境。本例的本地检查只验证模型序列化、输入形状和数据类型；设备对照验收使用任务书的固定生成器和完整测试矩阵。
