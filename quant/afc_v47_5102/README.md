# AfcV47_5102

`AfcV47_5102` 是面向 MC62 / NpuArch 5102 的 A8W2 packed-2-bit affine GEMV。权重以
2 bit 存储，AIV 解包为 int8，AIC 执行 int8×int8→int32 矩阵乘，AIV 再完成逐组
scale/low affine 修正并累加为 float32 输出。

当前 kernel 的固定分块参数为 `KC=1024`、`MT=64`、`KG=4`，host tiling 接受：

- `K = nch * 1024`，其中 `nch = ngrp * 4`；
- `M = ntile * 64`；
- 输入布局与 W2 仓 `deploy_5102_ops_nn/generate_case.py` 一致。

算子只注册 `mc62`，host tiling 和 device compile 均拒绝非 5102 目标。默认验证形状为
`K=4096, M=256, P=2`，MC62 CPU debug 的参考结果为 `rel=1.56e-3 < 6e-3`。

ops-nn 仓只保留算子编译实现。手动安装 AFC OPP 后的 `singleop.json`→OM、scp 和
服务器 B 执行脚本维护在
[`Pan-Boyi/W2_Quantization/phase3_deepseek/npu_pyr17/a5/deploy_5102_ops_nn`](https://github.com/Pan-Boyi/W2_Quantization/tree/codex/afc-v47-5102-direct/phase3_deepseek/npu_pyr17/a5/deploy_5102_ops_nn)。
该路径不依赖 ONNX parser；服务器 B 运行 OM 时不需要安装本算子包。
