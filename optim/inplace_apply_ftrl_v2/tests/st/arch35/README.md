# InplaceApplyFtrlV2 GEIR 精度回归

`ttk_geir_inplace_apply_ftrl_v2_issue75.csv` 包含 53 个固定输入用例：

- FLOAT、FLOAT16、BFLOAT16 的零累积量和小负 `lr_power`。
- FLOAT、BFLOAT16 中小于 `1e-30` 的正累积量。
- 三种类型的 `lr_power=0/-0.5/-1` 特殊指数控制用例。
- 零梯度、零分母时的正确无穷结果，以及 L1 门控对无效除法分支的屏蔽。
- 18 个正负 L1 边界用例，检测 epsilon 引入的伪小值。
- 原尺寸 `_386` 的 3 个 FP32 收缩梯度相消点。
- 原尺寸 `_414` 的 FP16 舍入中点：真值约 `5.513671404459223`，应舍入为 `5.51171875`。

一般幂路径应直接计算 `accum^(-lr_power)`；给累积量加 epsilon 会改变合法零值和微小正值的结果。
例如 `lr_power=-0.01` 时，`0^0.01=0`，而 `(1e-30)^0.01` 约为 `0.501`；
这个偏差还会在计算线性项时被除以学习率放大。

用例使用 [operator-artifacts 的官方 Golden](https://gitcode.com/opencann/operator-artifacts/tree/master/InplaceApplyFtrlV2%28ApplyFtrlV2%29/Golden)
中的 `golden_thirdparty.py`，应使用 `dev_issue_75` 中的 FP64 Golden 修复（基于 `3a2871a` master），
对全部输入以 FP64 计算并保留 FP64 输出，避免先舍入到 FP32 中点再降精度。
大张量在升精度前按元素分块，控制 TensorFlow 图及初始化副本的内存峰值。
该 Spec 保留原生 dtype TensorFlow 三方实现和原有 L1 三方判据。
旧版本 `636a51a` 的 FP32 Golden 会误判 `_414` 的中点回归。

FP32 收缩梯度应使用融合乘加。先将 `2 * l2_shrinkage * var` 舍入，再加 `grad`，
会在线性项与梯度相消时放大小值误差；`_386` 的定向回归覆盖此问题。

从 ops-test-kit 仓库目录手工执行 GEIR 回归。TTK 应包含 `dev_issue_75` 的大响应截断修复：
收到字节数小于 Content-Length 时按传输失败重连重试，避免部分 NPZ 被误判为算子精度失败。先加载 CANN 和待测算子包环境，
设置 `OPS_NN_ROOT` 为算子仓库根目录、`FTRL_V2_GOLDEN` 为上述 Golden 文件、
`TTK_GPU_CONFIG` 为可用 TensorFlow GPU 三方服务配置：

```bash
python3 -m ttk geir \
  -i "${OPS_NN_ROOT}/optim/inplace_apply_ftrl_v2/tests/st/arch35/ttk_geir_inplace_apply_ftrl_v2_issue75.csv" \
  --plugin "${FTRL_V2_GOLDEN}" \
  --compare cross_check --provider tf --config "${TTK_GPU_CONFIG}" \
  --devices 0 --pc 1 --seed 42 --run 5 \
  -o inplace_apply_ftrl_v2_issue75_result.csv
```

每个用例都应为 `precision_status=PASS`，并在 `xpu_metrics` 中包含成功的 `tf` 三方采集结果。
