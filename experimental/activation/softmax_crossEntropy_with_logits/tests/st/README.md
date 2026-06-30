# ST 测试

- `SoftmaxCrossEntropyWithLogits_case_alltype.json`：覆盖常规 [4096,1024]、小类别 [2048,10]、
  非 32B 对齐 [512,1001]、大类别 [64,8192] 等场景，dtype 覆盖 float/float16/bfloat16。
- `test_softmax_cross_entropy_with_logits.py`：`calc_expect_func` 提供 CPU golden（fp32 计算）。
- 运行：`msopst run -i SoftmaxCrossEntropyWithLogits_case_alltype.json`（需配置 `msopst.ini`）。
