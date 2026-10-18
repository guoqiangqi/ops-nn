# AscendQuant ONNX 插件示例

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
x = rng.standard_normal(shape).astype(np.float32)
inputs = [("x", T.FLOAT, shape)]
arrays = [x]
output_type = T.INT8
attrs = {"scale": 0.3, "offset": 1.3817, "dst_type": "INT8",
         "round_mode": "Round", "sqrt_mode": 0}

node = helper.make_node("AscendQuant", [item[0] for item in inputs], ["y"], **attrs)
graph = helper.make_graph(
    [node], "AscendQuant_example",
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

示例生成模型和输入，不将 Python 取整结果当作设备精度基准。迁移核验应在同一设备对相同模型、输入和 ATC 参数执行前后对照。

上述 ATC 命令需要相应硬件和软件环境。本例的本地检查只验证模型序列化、输入形状和数据类型；设备对照验收使用任务书的固定生成器和完整测试矩阵。
