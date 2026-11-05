# prepare_es_builders.py 说明

独立构建辅助脚本。读取实际 SDK 已有 ES 头文件，只为缺失算子提取仓库 REG_OP 声明；由该 SDK 的 gen_esb 生成 builder。它不伪造推导或算子支持性。

复现入口见 `norm/rms_norm/tests/st/fusion_pass/README.md`。
