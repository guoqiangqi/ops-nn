# BatchNormGrad golden 验证报告

> 本报告由 AI Agent 根据实际执行结果整理。验证日期：2026-11-05，时区 UTC+08:00。
> 对象：本次新增的 golden；不修改生产算子实现。这里的“通过”不代表远端 CI 通过或 PR 已合入。

## 1. 结论与计数口径

NumPy CPU、Promote、device-native NPU、Torch GPU、TensorFlow GPU 的实现均已实际执行验证。TensorFlow 不是仅注册名称：真实 GPU 运算、独立 TF 原生 API 对照、真实 NPU 输入输出回放均已执行。

| 验证通路 | 最终用例数 | 通过 | 失败 | 说明 |
| --- | ---: | ---: | ---: | --- |
| CPU UT：NumPy/Torch/TensorFlow | 147 | 147 | 0 | 无跳过，包含独立标量参考、FP64/混合升精度、mask/可选输入 |
| Enable golden → NPU DYN/BIN | 44 | 44 | 0 | 每例 DYN 和 BIN 都实际执行、比对；44 是输入案例数，不把两个 DUT 路径重复当作88个不同案例 |
| Promote golden → NPU release BIN | 44 | 44 | 0 | 正确量化误差容差下的最终复验；首轮8例失败见第5节，不隐去失败历史 |
| NPU golden → NPU release BIN | 44 | 44 | 0 | 44例均 `golden_source=npu`，有非零设备性能及 kernel 记录，没有 CPU 回退 |
| Torch CUDA composition → NumPy | 384 | 384 | 0 | 四格式×三dtype×训练/推理×8种mask×reserve有/无 |
| TensorFlow GPU composition → NumPy | 384 | 384 | 0 | 同上，关闭 soft placement，断言 GPU:0 |
| Torch CUDA 原生 backward → NumPy | 24 | 24 | 0 | 独立 API，量化源输入转FP32后调用 |
| TensorFlow GPU 原生 backward → NumPy | 24 | 24 | 0 | 独立 `FusedBatchNormGradV3`，量化源输入转FP32后调用 |
| Torch CUDA 回放真实 NPU dump | 44 | 44 | 0 | 使用实际 DUT 输出，不拿 CPU golden 冒充 NPU 输出 |
| TensorFlow GPU 回放真实 NPU dump | 44 | 44 | 0 | 同一44例真实NPU数据 |

**不要把上表相加解释成互不重复的输入。** 三种 NPU golden 模式复用同一组44条CSV；Torch/TF回放也复用这些NPU数据。GPU最终去重验证调用数为 `384×2 + 24×2 + 44×2 = 904`，不是904种shape、不是GPU kernel数量；历史重跑和失败probe不增加“最终通过用例数”。GPU384例中，每框架360例至少有一项有效数值输出，另24例为推理全关闭mask契约检查；训练始终计算前三输出。

每轮NPU44例中，**43例至少一项非空有效输出实际数值比较**，另1例是推理全关闭mask，前三项按契约 `SUPPRESSED`。不把这1例或空reserve的通过宣称为数值验证。各轮有效输出的逐输出指标、`precision_status`、内存检查均已核对。

本报告对应文件：[golden实现](<assets/golden.py>)、[CPU UT](<ut/test_golden.py>)、[44条上板用例](<st/arch35/ttk_kernel_batch_norm_grad_golden.csv>)。

## 2. 环境、范围和实际耗时

### 环境

| 环境 | 实际配置 |
| --- | --- |
| CPU | Python 3.12；NumPy2.2.6；Torch2.7.1+cpu；TensorFlow2.20.0 |
| NPU | Ascend950PR，TTK识别 `Ascend950PR_9579`；CANN9.3.0；设备0；已装built-in BatchNormGrad |
| GPU | NVIDIA A100-PCIE-40GB；驱动595.99.02；设备0 |
| Torch GPU | 2.13.0+cu132；CUDA13.2；eager，无torch.compile/XLA |
| TF GPU | 2.21.0；CUDA build12.5.1；运行时cuDNN92600；eager，无XLA |
| TTK | 官方 `cann/ops-test-kit`，fetch后固定提交 `ad177f0b9c7b336c3e0ce6778721489df08b5f36`，独立worktree执行 |

NPU按release binary验证，本次未安装自定义算子包。后续两轮使用 `--expect-impl-source builtin` 防止误测别的vendor。NPU/GPU均通过设备池原子获取锁，跨次调用复用任务预留；远端前台任务退出、结果收集后释放，最终两台设备均 `LOCK_FREE`。没有修改共享服务或网络配置。

### 为什么部分阶段很快

这是小shape的golden正确性验证，不是整网、全量算子回归或大shape性能测试。GPU384组包含对同一数学输入改变mask/reserve的接口组合检查，不能理解成384个独立大型计算任务。设备已有可用框架环境，不需要为每例重新安装/编译框架。

首轮NPU Enable并不快：包含动态编译，**整批实际耗时22分38秒**。后续只执行已装release binary，跳过重复动态编译，因此明显更快。计时取同一本地CLI记录的 `started_at/finished_at`，不是跨主机日志时间相减，也不是kernel性能数据。远端日志时钟与CLI时钟有约两分钟偏差，以下统一列CLI时间。

| 阶段 | CLI时间区间（2026-11-05，UTC+08） | CLI wall time | run标识 |
| --- | --- | ---: | --- |
| NPU Enable，44例DYN/BIN | 10:25:20.020–10:47:58.048 | 1358.028秒 | `20261105-102520.762312824` |
| GPU最终baseline，两框架合计816调用 | 10:30:15.023–10:30:27.942 | 12.919秒 | `20261105-103015.3330565045` |
| NPU最终Promote+NPU，44+44例 | 10:51:49.545–10:55:10.492 | 200.947秒 | `20261105-105149.302464542` |
| GPU真实NPU回放，两框架44+44例 | 10:52:10.169–10:52:20.445 | 10.276秒 | `20261105-105210.789158203` |

两框架在各GPU批次内顺序执行；没有分别的起止证据，不猜测拆分耗时。CPU最终pytest输出为 `147 passed in 4.92s`。

## 3. 覆盖与判定依据

### CPU147条的组成

| 组别 | 数量 |
| --- | ---: |
| NumPy：四格式×FP16/BF16/FP32/FP64×训练/推理 | 32 |
| Torch CPU：同上 | 32 |
| TensorFlow CPU：同上 | 32 |
| 三框架×8种mask×训练/推理，同时验证有/无可选reserve结果一致 | 48 |
| 单元素、混合Promote、声明输出dtype | 3 |
| 合计 | 147 |

FP64用于参考/升精度测试，不宣称生产kernel支持FP64。独立标量循环按channel逐元素累加，不通过重算batch统计量规避任意saved statistics输入。

### NPU44条的组成

- 四格式×三dtype×训练/推理：24条。
- FP32训练全部8种mask：8条，验证训练不受mask影响。
- FP32推理全部8种mask：8条，未写输出必须不比较。
- 四格式单元素：4条。
- NHWC/NCHW的常规shape分别为 `(2,3,5,7)` / `(2,7,3,5)`；NDHWC/NCDHW为 `(2,2,3,5,7)` / `(2,7,2,3,5)`。不是大型shape压力测试。

### GPU独立对照

GPU baseline四格式的shape分别为 NCHW `(2,3,2,4)`、NHWC `(2,2,4,3)`、NCDHW `(2,3,2,2,4)`、NDHWC `(2,2,2,4,3)`；源输入dtype为FP16/BF16/FP32，参数FP32，epsilon=0.03。使用任意传入mean和invstd/variance；不重新计算统计量。可选reserve有值时填NaN，确认其完全不参与计算。

独立原生API使用 `aten.native_batch_norm_backward` 与 `tf.raw_ops.FusedBatchNormGradV3`，不是让composition与自身比较。原生API组接收**量化源输入转FP32**，不冒称验证了原生API的低精度kernel。Torch该CUDA版本推理也要求提供saved mean/invstd；TF GPU fused推理只支持NHWC，独立对照做精确布局转换后比较。四格式composition没有缩减覆盖。

baseline容差：FP16 dx的rtol/atol为 `1e-3`，BF16 dx为 `9e-3`；FP32及参数梯度为 `2e-5`。实际最大绝对差：Torch composition/native分别 `5.7220459e-6 / 7.6293945e-6`，TF分别 `3.8146973e-6 / 5.7220459e-6`。

真实NPU回放使用同次TTK导出的 `input_dyn` 和 **`output_bin` DUT结果**；BF16存储还原、按CSV shape恢复，仅按output_mask跳过算子未写输出，未额外关闭任何有效输出的比较，末两个reserve在NPU/GPU均断言为空。回放rtol：FP16 `0.001`、BF16 `0.004`、FP32 `0.0002`；atol均 `1e-5`。此外统计逐元素差异，没有只看PASS标签：

| 每个GPU框架的真实DUT输出组 | tensor数 | 元素数/差异 |
| --- | ---: | --- |
| FP16 dx | 8 | 2520元素逐元素一致，unequal=0，max_abs=0 |
| BF16 dx | 8 | 2520元素逐元素一致，unequal=0，max_abs=0 |
| FP32有效输出 | 104 | 最大abs `1.9073486328125e-6`；最大rel Torch `3.8656307879136875e-5` / TF `2.5171259039780125e-5` |
| 有效非空输出合计 | 120 | 每框架44例中的有效输出数；全关闭mask不虚增有效输出数 |

## 4. 关键成功日志原文

CPU：

```text
147 passed in 4.92s
All checks passed!
2 files already formatted
```

NPU最终Promote与NPU两批各自的汇总行（同一远端日志的2866、5812行）：

```text
| 44     | 44    | 0     | 0        | 100.00% (44/44)  |
| 44     | 44    | 0     | 0        | 100.00% (44/44)  |
```

另已程序逐行断言：44条NPU golden的 `golden_source == 'npu'`、设备性能值>0、golden kernel count>0；三批各44条的BIN逐输出pass、precision_status和memory_oob_status全部通过，不接受 `BIN_OFF/GOLDEN_FAILURE` 冒充结果。每批43条包含非空有效数值比较。

GPU baseline摘要原文（省略TF build的冗长元数据，不改变计数）：

```text
{"metadata": {"framework": "2.13.0+cu132", "cuda": "13.2", "device": "NVIDIA A100-PCIE-40GB"}, "composition_count": 384, "native_api_count": 24, "failures": 0, "compile_mode": "eager; no torch.compile/XLA"}
```

TF同批实际摘要字段：`framework=2.21.0`、`device=/physical_device:GPU:0`、`composition_count=384`、`native_api_count=24`、`failures=0`。真实NPU回放两行原文：

```text
{"framework": "torch", "metadata": {"version": "2.13.0+cu132", "cuda": "13.2", "device": "NVIDIA A100-PCIE-40GB"}, "count": 44, "failures": 0}
{"framework": "tensorflow", "metadata": {"version": "2.21.0", "device": "[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]"}, "count": 44, "failures": 0}
```

Torch非None输出均断言CUDA；TF关闭soft placement后全部非None输出断言GPU:0（包括空reserve），不是CPU静默回退。

## 5. 报错记录及处置（不删除失败历史）

### 5.1 首轮Promote：36通过、8失败，全部为BF16 dx正常量化误差

run标识 `20261105-104837.1708101344`，退出码1。首轮新增CSV统一 `0.002` 容差，严于BF16正常相对舍入界 `2^-8 = 0.00390625`。参数梯度均100%通过。原始首例日志节选（表格空白已压缩，数值未改动）：

```text
| BIN     | 3.426 | 86.66666666666667%,100.0%,100.0%,100%,100% | OK,OK,OK,OK,OK,OK |
| STATUS  | PASS  | FAIL                                     | PASS               |
Output 0 Compare Difference length 28 (index ascending)
Index: 000 RealIndex: 000006 Expected: -2.338150501251220703 Actual: -2.343750000000000000 Diff: 0.002395::::::
Index: 001 RealIndex: 000008 Expected: -0.297940045595169067 Actual: -0.298828125000000000 Diff: 0.002981::::::
Index: 002 RealIndex: 000025 Expected: -0.587858855724334717 Actual: -0.585937500000000000 Diff: -0.003268:::::
| 44     | 36    | 8     | 0        | 81.82% (36/44) |
```

对这8例真实dump逐元素重算：**DUT与Promote参考转换成BF16后的值全部完全相等，rounded_mismatches=0**，最大相对误差 `0.0038608855` 小于正常舍入界。只将BF16第0输出容差设为 `0.004`；其余输出仍 `0.002`。未改数学公式、未把高精度参考砍回低精度、未放宽参数梯度。修改后完整重跑44例Promote及44例NPU，全部通过。附录列出8例的原始失败指标和舍入核对结果。

### 5.2 Torch原生API探测：推理把variance放到saved-invstd位置

run标识 `20261105-102805.412619115`，退出码1。原始异常节选：

```text
AssertionError:
Not equal to tolerance rtol=2e-05, atol=2e-05
Mismatched elements: 48 / 48 (100%)
Max absolute difference: 7.0742617
Max relative difference: 2.5107977
```

这是独立验证脚本首次调用native API的接线错误，不是golden公式问题。最终按该CUDA API实际消费的saved invstd契约适配推理输入，然后完整重跑。

### 5.3 Torch原生API探测：推理传None触发内部断言

run标识 `20261105-102908.1920473031`，退出码1。原始异常：

```text
RuntimeError: save_mean->defined() INTERNAL ASSERT FAILED at "/__w/pytorch/pytorch/aten/src/ATen/native/cuda/Normalization.cu":613, please report a bug to PyTorch. save_mean should always be defined
```

最终提供mean和从running variance/epsilon计算的invstd，训练仍直接使用传入saved mean/invstd。失败probe及其中局部通过案例不计入最终24条原生API通过数。

### 5.4 TensorFlow原生API探测：GPU fused推理不支持NCHW

run标识 `20261105-102812.2971476864`，退出码1。原始异常：

```text
tensorflow.python.framework.errors_impl.InvalidArgumentError: {{function_node __wrapped__FusedBatchNormGradV3_device_/job:localhost/replica:0/task:0/device:GPU:0}} The implementation of FusedBatchNormGrad with is_training=False only support NHWC tensor format for now. [Op:FusedBatchNormGradV3] name:
```

最终独立原生API对照将输入精确转到NHWC并转回比较，四格式composition仍全覆盖。该报错发生在真实GPU:0，不是CPU回退。

### 5.5 CPU框架混合导入的环境崩溃与依赖准备错误

CPU测试曾在Torch自动加载已安装torch_npu后导入TF时崩溃，退出码139；在A5和本地均出现。实际错误信息与栈位置摘要（路径及重复框架栈已省略）：

```text
Fatal Python error: Segmentation fault
... tensorflow/python/platform/self_check.py, line 63 in preload_check
... tensorflow/python/pywrap_tensorflow.py, line 37
... test_golden.py, in test_tensorflow
Extension modules: ... torch._C, ... torch_npu._C ...
```

上述省略号明确为截取栈片段，不冒充完整栈。CPU测试设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 后，最终同一完整suite的147条全部通过、无跳过。NPU golden验证不设置这个禁用变量，并实际检查npu设备执行；没有通过禁用设备把NPU测试偷换成CPU。

准备阶段还出现过以下错误，均发生在正式用例执行前，未计入用例通过/失败数：

```text
/usr/bin/python3: No module named pytest
ERROR: Could not find a version that satisfies the requirement tensorflow-cpu==2.20.0 (from versions: none)
ERROR: No matching distribution found for tensorflow-cpu==2.20.0
```

另一次venv创建的ensurepip子进程返回非零退出码1。最终使用任务隔离依赖目录、可用的 `tensorflow==2.20.0` wheel及pytest；未覆盖共享框架环境。早期TF依赖缺失的skip结果没有计为最终TF验证通过。

### 5.6 TTK远端HTTP XPU集成未验证通过

A5到已有GPU服务的两个端口均连接超时。实际诊断输出：

```text
9090 URLError <urlopen error timed out>
9091 URLError <urlopen error timed out>
```

未修改权限/网络、未新建服务，也未把heartbeat或本地PASS冒充远端XPU调度通过。**本报告不声称TTK `--golden-mode XPU` 的远端HTTP调度集成通过。** 替代的实际验证是受锁SSH在真实GPU执行Torch/TF实现，再与44例真实NPU DUT逐输出比较；这是对golden实现正确性的验证，不是网络服务集成测试。

## 6. 复现命令与边界

```bash
# 准备对应CPU框架依赖后，从ops-nn仓库执行：
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest norm/batch_norm_grad/tests/ut/test_golden.py -q

# 从本次固定的ops-test-kit checkout执行；同一shell先source CANN。
CSV=/path/to/ops-nn/norm/batch_norm_grad/tests/st/arch35/ttk_kernel_batch_norm_grad_golden.csv
PLUGIN=/path/to/ops-nn/norm/batch_norm_grad/tests/assets/golden.py
for mode in Enable Promote NPU; do
  python3 -m ttk kernel -i "$CSV" --plugin "$PLUGIN" \
    -b=release -d=false -c=false --expect-impl-source builtin \
    --compare close --golden-mode "$mode" --seed 42 --pc 1 \
    --dump in,out,golden --dump-format npy -o "${mode}_final.csv"
done
```

首次Enable实际未设置 `-d=false -c=false`，所以还覆盖了动态DUT且耗时更长；上面命令展示可复现的release-only比较，勿把二者运行时长直接等同。GPU独立native API对照须按第3节适配不同框架的saved-statistics/布局契约，不能直接把running variance送进Torch saved-invstd参数。

范围边界：本次检查golden及其测试接口正确性，未修改生产kernel，不宣称覆盖全部tiling key、极大shape、整网或性能回归。Kernel/GEIR共用注册，但本次实际引擎执行的是TTK kernel，不单独宣称GEIR整图通过。无远端CI通过证据，未发送compile评论。

## 7. 逐例结果与数值证据附录

下表直接由最终结果CSV和GPU逐例结果汇总；不将失败首轮替换成“从未失败”。最终NPU source列均来自结果字段，不靠任务结束状态推断。

### 7.1 44条NPU案例及双框架真实DUT回放

| 序号 | testcase_name | mask | rs3 | Enable DYN/BIN | Promote BIN | NPU BIN / source | Torch回放最大abs | TF回放最大abs |
| ---: | --- | --- | --- | --- | --- | --- | ---: | ---: |
| 0 | `bn_grad_golden_NHWC_float16_True_0` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 3.5762787e-07 | 2.3841858e-07 |
| 1 | `bn_grad_golden_NHWC_float16_False_1` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 3.5762787e-07 | 4.7683716e-07 |
| 2 | `bn_grad_golden_NHWC_bfloat16_True_2` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 4.7683716e-07 |
| 3 | `bn_grad_golden_NHWC_bfloat16_False_3` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 9.5367432e-07 |
| 4 | `bn_grad_golden_NHWC_float32_True_4` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 4.7683716e-07 |
| 5 | `bn_grad_golden_NHWC_float32_False_5` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 1.4305115e-06 | 9.5367432e-07 |
| 6 | `bn_grad_golden_NCHW_float16_True_6` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 0 |
| 7 | `bn_grad_golden_NCHW_float16_False_7` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 4.7683716e-07 |
| 8 | `bn_grad_golden_NCHW_bfloat16_True_8` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 4.7683716e-07 |
| 9 | `bn_grad_golden_NCHW_bfloat16_False_9` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 4.7683716e-07 |
| 10 | `bn_grad_golden_NCHW_float32_True_10` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 2.3841858e-07 |
| 11 | `bn_grad_golden_NCHW_float32_False_11` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 4.7683716e-07 |
| 12 | `bn_grad_golden_NDHWC_float16_True_12` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 4.7683716e-07 |
| 13 | `bn_grad_golden_NDHWC_float16_False_13` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 1.4305115e-06 |
| 14 | `bn_grad_golden_NDHWC_bfloat16_True_14` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 1.4305115e-06 |
| 15 | `bn_grad_golden_NDHWC_bfloat16_False_15` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 1.4305115e-06 | 9.5367432e-07 |
| 16 | `bn_grad_golden_NDHWC_float32_True_16` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 1.4305115e-06 | 9.5367432e-07 |
| 17 | `bn_grad_golden_NDHWC_float32_False_17` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 1.9073486e-06 | 1.9073486e-06 |
| 18 | `bn_grad_golden_NCDHW_float16_True_18` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 5.9604645e-07 | 2.3841858e-07 |
| 19 | `bn_grad_golden_NCDHW_float16_False_19` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 7.1525574e-07 | 9.5367432e-07 |
| 20 | `bn_grad_golden_NCDHW_bfloat16_True_20` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 7.1525574e-07 |
| 21 | `bn_grad_golden_NCDHW_bfloat16_False_21` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 9.5367432e-07 |
| 22 | `bn_grad_golden_NCDHW_float32_True_22` | 111 | 无 | PASS / PASS | PASS | PASS / npu | 7.1525574e-07 | 4.7683716e-07 |
| 23 | `bn_grad_golden_NCDHW_float32_False_23` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 7.1525574e-07 |
| 24 | `bn_grad_golden_NHWC_float32_True_24` | 000 | 有 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 9.5367432e-07 |
| 25 | `bn_grad_golden_NHWC_float32_True_25` | 001 | 有 | PASS / PASS | PASS | PASS / npu | 5.9604645e-07 | 7.1525574e-07 |
| 26 | `bn_grad_golden_NHWC_float32_True_26` | 010 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 9.5367432e-07 |
| 27 | `bn_grad_golden_NHWC_float32_True_27` | 011 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 4.7683716e-07 |
| 28 | `bn_grad_golden_NHWC_float32_True_28` | 100 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 4.7683716e-07 |
| 29 | `bn_grad_golden_NHWC_float32_True_29` | 101 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 9.5367432e-07 |
| 30 | `bn_grad_golden_NHWC_float32_True_30` | 110 | 有 | PASS / PASS | PASS | PASS / npu | 7.1525574e-07 | 9.5367432e-07 |
| 31 | `bn_grad_golden_NHWC_float32_True_31` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 9.5367432e-07 |
| 32 | `bn_grad_golden_NHWC_float32_False_32` | 000 | 有 | PASS / PASS | PASS | PASS / npu（mask-only） | 0 | 0 |
| 33 | `bn_grad_golden_NHWC_float32_False_33` | 001 | 有 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 4.7683716e-07 |
| 34 | `bn_grad_golden_NHWC_float32_False_34` | 010 | 有 | PASS / PASS | PASS | PASS / npu | 7.1525574e-07 | 7.1525574e-07 |
| 35 | `bn_grad_golden_NHWC_float32_False_35` | 011 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 7.1525574e-07 |
| 36 | `bn_grad_golden_NHWC_float32_False_36` | 100 | 有 | PASS / PASS | PASS | PASS / npu | 1.7881393e-07 | 1.7881393e-07 |
| 37 | `bn_grad_golden_NHWC_float32_False_37` | 101 | 有 | PASS / PASS | PASS | PASS / npu | 4.7683716e-07 | 9.5367432e-07 |
| 38 | `bn_grad_golden_NHWC_float32_False_38` | 110 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 4.7683716e-07 |
| 39 | `bn_grad_golden_NHWC_float32_False_39` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 9.5367432e-07 | 1.1920929e-06 |
| 40 | `bn_grad_golden_NHWC_float32_True_40` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 0 | 0 |
| 41 | `bn_grad_golden_NCHW_float32_True_41` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 0 | 0 |
| 42 | `bn_grad_golden_NDHWC_float32_True_42` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 2.3841858e-07 | 2.3841858e-07 |
| 43 | `bn_grad_golden_NCDHW_float32_True_43` | 111 | 有 | PASS / PASS | PASS | PASS / npu | 2.9802322e-08 | 2.9802322e-08 |

mask-only行的最大abs=0表示没有有效非空输出进入差异统计，**不是数值完全一致的证据**。其余行均执行至少一项有效输出比较。

### 7.2 GPU baseline按数学输入组汇总

每行composition计数16 = 8种mask × reserve有/无，两个框架分别实际执行。原生API每组各1条，FP32接收量化源输入。

| 格式 | 源dtype | 模式 | Torch composition | TF composition | Torch native | TF native | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| NCHW | float16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NCHW | float16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NCHW | bfloat16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NCHW | bfloat16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NCHW | float32 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NCHW | float32 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NHWC | float16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NHWC | float16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NHWC | bfloat16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NHWC | bfloat16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NHWC | float32 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NHWC | float32 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NCDHW | float16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NCDHW | float16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NCDHW | bfloat16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NCDHW | bfloat16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NCDHW | float32 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NCDHW | float32 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NDHWC | float16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NDHWC | float16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NDHWC | bfloat16 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NDHWC | bfloat16 | 推理 | 16 | 16 | 1 | 1 | PASS |
| NDHWC | float32 | 训练 | 16 | 16 | 1 | 1 | PASS |
| NDHWC | float32 | 推理 | 16 | 16 | 1 | 1 | PASS |

### 7.3 首轮Promote八条BF16失败及舍入证据

| testcase_name | 首轮BIN各输出匹配率 | DUT对未量化参考最大相对差 | DUT对参考转BF16的不一致元素数 | 最终Promote |
| --- | --- | ---: | ---: | --- |
| `bn_grad_golden_NHWC_bfloat16_True_2` | 86.66666666666667%,100.0%,100.0%,100%,100% | 0.003648976795 | 0 | PASS |
| `bn_grad_golden_NHWC_bfloat16_False_3` | 89.52380952380953%,100.0%,100.0%,100%,100% | 0.003588587744 | 0 | PASS |
| `bn_grad_golden_NCHW_bfloat16_True_8` | 82.85714285714286%,100.0%,100.0%,100%,100% | 0.003766071284 | 0 | PASS |
| `bn_grad_golden_NCHW_bfloat16_False_9` | 86.19047619047619%,100.0%,100.0%,100%,100% | 0.003478515893 | 0 | PASS |
| `bn_grad_golden_NDHWC_bfloat16_True_14` | 86.42857142857143%,100.0%,100.0%,100%,100% | 0.003629612969 | 0 | PASS |
| `bn_grad_golden_NDHWC_bfloat16_False_15` | 74.28571428571429%,100.0%,100.0%,100%,100% | 0.003523526713 | 0 | PASS |
| `bn_grad_golden_NCDHW_bfloat16_True_20` | 86.42857142857143%,100.0%,100.0%,100%,100% | 0.00386088551 | 0 | PASS |
| `bn_grad_golden_NCDHW_bfloat16_False_21` | 85.0%,100.0%,100.0%,100%,100% | 0.003523318795 | 0 | PASS |

### 7.4 产物指纹与留存

以下SHA256对应实际最终源码、结果CSV及GPU结果JSON；用于识别本次结果版本，不把重跑记录混为同一批。完整原始CSV/JSON、dump与失败日志均保留在本次任务验证归档，本文已摘录失败原因和最终逐例结果，不发布设备访问配置或认证信息。

```text
761ed6b15061b13ba1baf38b816122fcb8708ce42ec19f27fc320d37e8d5c9ce  norm/batch_norm_grad/tests/assets/golden.py
dca0ca25144ef7efe64e4b5eeb6af792dfd61e35c9dd42381d25b5b4e785375f  norm/batch_norm_grad/tests/ut/test_golden.py
cef8a0b73ad393e618ab359d411ad75e4c7a68d2afd4a1cdc4e04c9fea5d57b1  norm/batch_norm_grad/tests/st/arch35/ttk_kernel_batch_norm_grad_golden.csv
c565b23ebad800c670804ef862185126329ae96f03e55ab8a64c0779a77b9bdb  .ticket-validation-final/enable.csv
54d3143102c7b02b1c8c54db14ed6667004569ba7650003caac4ea2e11234fa0  .ticket-validation-final/Promote_final.csv
67738e44dd58421d2f559366cc0cb082ce34dd9762cd2bb7e6ef67785415a52a  .ticket-validation-final/NPU_final.csv
65172462a8cd6292c7d24bad9a8670ed872e7377e17f50c281056292d0445198  .ticket-gpu/results/torch.json
659e2fd42819553cec872ce7c13a68017085ce0ed3e0c837669a8534d5dd3d04  .ticket-gpu/results/tensorflow.json
96bb626f4d8d06da34d7c07315bade72b2dc7c25f40015e0b09e537dd2cc458a  .ticket-gpu/results/npu-replay-torch.json
9944927ffd80f3f03d0e0526f1822f7ce2d6f357fb753c1269d520f08ad204f3  .ticket-gpu/results/npu-replay-tensorflow.json
```

### 7.5 三方实现确实注册，不仅有CPU golden

用本次固定TTK的真实 `SpecResolver.resolve_third_party()` / `resolve_golden()` 对插件进行加载检查；kernel/geir两个注册通路均实际命中下列实现类，非空且可调用。当前TTK以TestSpec的 `third_party` 属性映射消费类，不要求类名必须字面叫ThirdPartyImpl；因此没有为了名称增加空壳或重复实现。

```text
kernel golden= batch_norm_grad_golden third_party= {'torch': '_BatchNormGradTorch', 'tf': '_BatchNormGradTensorFlow'}
geir golden= batch_norm_grad_golden third_party= {'torch': '_BatchNormGradTorch', 'tf': '_BatchNormGradTensorFlow'}
```

此项只证明注册被实际解析，**不替代**GPU执行证据，也不把注册检查冒称远端XPU HTTP调度或GEIR整图执行通过。GPU执行与DUT回放见前文。
