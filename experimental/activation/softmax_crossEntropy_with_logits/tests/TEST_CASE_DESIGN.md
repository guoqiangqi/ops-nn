# SoftmaxCrossEntropyWithLogits 测试用例设计文档

> 供华为检视。覆盖功能、精度、性能、边界全维度；验收阶段采用泛化数据。

## 1. 算子语义（被测对象）

输入 `features[..., C]`、`labels[..., C]`（同形状，不广播）；规约轴为末轴 C。
输出 `loss[...]`（去掉末轴）、`backprop[..., C]`（同 features）。

```
m = max(features, -1); sub = features - m; exp = e^sub; s = sum(exp, -1)
loss = -sum(labels * (sub - log s), -1);  backprop = exp/s - labels
```

支持 dtype：float32 / float16 / bfloat16；format：ND；不支持 int64 / double / 广播。

## 2. 测试维度与因子

| 维度 | 取值 |
|---|---|
| dtype | float32, float16, bfloat16 |
| 规约轴 C | 小(10/16)、常规(256/512/1024)、非 32B 对齐(1001)、大(8192)、超大(32768) |
| 批 N | 1（单行）、常规(64~4096)、大(65536) |
| rank | 2D `[N,C]`、3D `[a,b,C]`（前导维展平） |
| 数值分布 | features uniform[-2,2]；labels 归一化为合法概率分布 |
| 执行路径 | 单遍（C 小）/ 列切分两遍 online-softmax（C 超 UB）；多核行并行 + 尾核 |

## 3. 功能测试用例（ST，见 `st/SoftmaxCrossEntropyWithLogits_case_alltype.json`）

| 用例 | shape | dtype | 覆盖点 |
|---|---|---|---|
| Test_SCEWL_regular_2d | [4096,1024] | f32/f16/bf16 | 常规主路径，全 dtype |
| Test_SCEWL_small_class | [2048,10] | f32/f16 | 小 C、非 32B 对齐 |
| Test_SCEWL_unaligned_class | [512,1001] | f32/f16 | 非 32B 对齐 C（DataCopyPad 尾处理）|
| Test_SCEWL_large_class_coltile | [64,8192] | f32/f16/bf16 | 列切分两遍 online-softmax |
| Test_SCEWL_huge_class_multitile | [16,32768] | f32 | 多列块（colLoops>1）|
| Test_SCEWL_single_row | [1,1024] | f32 | N=1 单行边界、单核 |
| Test_SCEWL_large_batch | [65536,512] | f32/f16 | 大 N、多核满载、loss 分块 flush |
| Test_SCEWL_3d_input | [8,32,128] | f32 | 多维输入，loss 降一阶为 [8,32] |

预期：每个用例 NPU 输出与 `test_softmax_cross_entropy_with_logits.py:calc_expect_func`（CPU fp32 golden）对拍通过。

## 4. 精度判定标准

浮点计算类·社区 MERE/MARE（见 `../../../precision/PRECISION_REPORT.md`）：
- 阈值：fp32=2⁻¹³、fp16=2⁻¹⁰、bf16=2⁻⁷；正常值域 MERE<thr 且 MARE<10×thr。
- 小值域（backprop 近 0 元素）：绝对误差 ErrorCount 并行判定。

## 5. 性能测试用例（见 `../../../perf/PERF_REPORT.md`）

与内置 TBE 同条件对比，要求自研 ≥ TBE 95%。覆盖 fp32/fp16/bf16 × {常规、大 shape(8192×4096)、小 shape}。

## 6. 单元测试（UT，见 `ut/test_softmax_cross_entropy_with_logits_ut.py`，离线）

- golden 数学对拍 PyTorch log_softmax/softmax；
- backprop 行和≈0、loss>0 自洽；
- InferShape 规则（2D/3D/1D）；
- Tiling 派生量（bigC 触发、列切分完整覆盖、奇数 N 尾核）。

## 7. 边界与异常

| 场景 | 预期 |
|---|---|
| N=1 | 正常，单核 |
| C 非 32B 对齐（如 1001） | 正常（DataCopyPad + 对齐缓冲）|
| C 极小（10/16） | 正常 |
| C 超 UB（32768） | 走列切分两遍，正常 |
| features 含较大值 | 减最大值数值稳定，无 inf/nan |

## 8. 执行方式

```bash
# ST（真机，需先装自定义算子包）
cd tests/st && msopst run -i SoftmaxCrossEntropyWithLogits_case_alltype.json   # 或经 build.sh -t
# UT（离线）
cd tests/ut && python3 test_softmax_cross_entropy_with_logits_ut.py
# 精度/性能（真机）
cd ../../../precision && python3 run_precision.py ./build/prec
cd ../perf && bash run_perf.sh
```
