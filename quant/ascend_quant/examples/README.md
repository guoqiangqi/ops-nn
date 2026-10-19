# AscendQuant ONNX 示例

从仓库根目录运行，依赖 Python 3、NumPy、ONNX 和已配置环境的 CANN。脚本生成 opset 13 / IR 8 的自定义 ONNX 节点，以及固定 seed 的 NPY、裸二进制输入。

```bash
python3 quant/ascend_quant/examples/gen_onnx_ascend_quant.py --output out/ascend_quant
atc --framework=5 --model=out/ascend_quant/model.onnx \
    --output=out/ascend_quant/model --soc_version=Ascend910B2 \
    --precision_mode=must_keep_origin_dtype --log=error
```

验证自编译插件时，将插件库放入自定义 OPP 的 `framework/` 目录，并配置 `ASCEND_CUSTOM_OPP_PATH` 后执行相同命令。迁移前后应使用同一模型、输入、设备和 ATC 参数。生成的 `input_*.bin` 可用于 OM 推理工具；`input_*.npy` 保留输入形状和类型。

输入为 FLOAT32，输出为 INT8；显式设置 `scale=0.3`、`offset=1.3817`、`dst_type=INT8`、`round_mode=Round` 和 `sqrt_mode=0`，覆盖 ONNX 浮点、字符串、整数属性的解析路径。
