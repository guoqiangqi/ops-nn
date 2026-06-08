# Threshold

Threshold 对齐 ops_legacy/threshold.py 的 TBE 语义：输入 `x` 与 scalar attr `threshold` 比较，输出同 shape、同 dtype 的 0/1 mask。

```text
y_i = 1, if x_i > threshold
y_i = 0, otherwise
```

本目录包含 Threshold 的 OpDef、AscendC kernel、aclnn 接口、examples、UT 和 ONNX ThresholdedRelu 图转换；本目录接口只表达 0/1 mask 语义。
