# Quant MLA Prolog 1

来源：[cannbot-dsl_1883](https://gitcode.com/liqingsong16/cannbot-dsl_1883)，基线提交 `3dc84df8d5986f82b361f9c6be5f584b2d2d265b`。本目录将该实现迁移到 CANNBot-DSL 0.8.0，并以独立名称加入，不替代仓库现有的 `quant_mla_prolog`。

## 接口

公开入口 `quant_mla_prolog1(...)` 接收 `quant_mode_aw=1`、`quant_mode_c=0/1` 和必填 `norm_eps`；返回字典 `q`、`kv_cache_out`，C1 额外返回 `descale_q`。其接口与原算子的枚举参数、四输出 tuple 不兼容。

固定维度为 hidden=7168、q_lora=1536、kv_lora=512、heads=96、NoPE/RoPE=128/64。AW1 使用 MXFP8 输入和物理 NZ 权重；C0 输出 BF16，C1 输出 FP8 Q/KV。该实现不提供 RoPE 旋转参数，消费的 64 维 RoPE 分量按源码计算路径合并。

T、core 数和 cache 页数由运行时输入决定；decode 与 prefill 使用不同切分。一次调用完成单 MixKernel 计算及 PA_NZ cache 原位写入。Torch 注册命名空间为 `cannbotdsl_quant_mla_prolog1`，Native collector 为 `quant_mla_prolog1`。

## 0.8 适配

使用 `RingBuffer.next_write/next_read`、显式 `make_layout`、`copy_options`、MX `matmul(mx_mode=True)`、`onchip_rewind` 和显式 Tensor 视图。搬运格式由布局决定，L0B 为 `[N,K]`，paired MX scale 显式转置/flatten。

## 验证

```bash
python -m pytest -v test/quant_mla_prolog1/test_quant_mla_prolog1.py
```

测试使用本目录独立 CPU Golden，覆盖 C1 的 T=8/32/64/128、Q/scale/KV 精度、未命中 cache 保持不变，以及工作区污染恢复。

当前 0.8 编译在 CUBE Buffer ID 分配阶段失败：`capacity 32, explicit rewind epoch 7`，尚未进入 NPU 精度验收。原 `quant_mla_prolog` 的 12 条 Kimi 通过结果不适用于这个新实现；C0、其他 T、图回放与 Native 导出需分别验收。
