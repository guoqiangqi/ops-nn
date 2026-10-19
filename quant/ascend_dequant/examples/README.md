# AscendDequant ONNX 示例

从仓库根目录运行，依赖 Python 3、NumPy、ONNX 和已配置环境的 CANN。脚本生成 opset 13 / IR 8 的自定义 ONNX 节点，以及固定 seed 的 NPY、裸二进制输入。

```bash
python3 quant/ascend_dequant/examples/gen_onnx_ascend_dequant.py --output out/ascend_dequant
atc --framework=5 --model=out/ascend_dequant/model.onnx \
    --output=out/ascend_dequant/model --soc_version=Ascend910B2 \
    --precision_mode=must_keep_origin_dtype --log=error
```

验证自编译插件时，将插件库放入自定义 OPP 的 `framework/` 目录，并配置 `ASCEND_CUSTOM_OPP_PATH` 后执行相同命令。迁移前后应使用同一模型、输入、设备和 ATC 参数。生成的 `input_*.bin` 可用于 OM 推理工具；`input_*.npy` 保留输入形状和类型。

输入为 INT32，`deq_scale` 为 UINT64，其低 32 位保存 FP32 scale 的位模式；输出声明为 FLOAT32。本模型演示反量化节点及两个输入的构造，不将 scale 编码改为浮点输入。

A2 / CANN 9.1.0 上，动态 `deq_scale` 模型在迁移前后均报 `weights_dequant is invalid`。这是该版本转换链路的已复现限制；该环境中不能将本示例记为推理通过，也不应忽略 ATC 退出码。
