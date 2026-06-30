# SoftmaxCrossEntropyWithLogits 测试用例设计

## 1. 测试目标

验证 Ascend C 实现的 SoftmaxCrossEntropyWithLogits 算子在功能、精度、泛化能力和性能上与原 TBE 算子对齐，满足社区赛验收要求。

## 2. 被测对象

- 算子名称：`SoftmaxCrossEntropyWithLogits`
- 输入：`features`、`labels`
- 输出：`loss`、`backprop`
- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持 format：ND
- 关键约束：输入至少 2 维，最后一维为类别数；`features` 和 `labels` 同 shape、同 dtype；不支持广播、`int64`、`double`。

## 3. 测试方法

### 3.1 编译部署

```bash
cd /mnt/workspace/gitCode/cann/ops-nn

bash build.sh \
  --pkg \
  --soc=ascend910b \
  --vendor_name=custom_nn \
  --ops=softmax_cross_entropy_with_logits \
  --experimental

./build_out/cann-ops-nn-custom-linux.aarch64.run
```

### 3.2 单元测试

通过华为云 Lab 右侧面板或命令行执行 UT，工程配置需要包含 `--experimental`，算子名称选择 `softmax_cross_entropy_with_logits`。

建议命令：

```bash
cd /mnt/workspace/gitCode/cann/ops-nn
bash build.sh --experimental --ops=softmax_cross_entropy_with_logits --soc=ascend910b -u
```

### 3.3 ACLNN 端到端测试

```bash
cd /mnt/workspace/gitCode/cann/ops-nn

bash build.sh \
  --experimental \
  --run_example softmax_cross_entropy_with_logits eager cust \
  --vendor_name=custom_nn \
  --soc=ascend910b
```

### 3.4 精度与性能测试

使用 AscendOpTest 执行精度测试和 msprof 性能测试。精度判定采用 AscendOpTest 默认阈值，性能对比同 shape、同 dtype 下的 Ascend C 与原 TBE `Task Duration(us)`。

性能达标判定：

```text
Ascend C 耗时 <= TBE 耗时 / 0.95
```

等价于：

```text
耗时比 AscendC/TBE <= 105.26%
```

## 4. 正向测试用例

| 用例编号 | shape | dtype | 场景说明 | 期望结果 |
| --- | --- | --- | --- | --- |
| SCEWL-001 | `[40,1000]` | float32 | 典型大类别 2D 场景 | `loss`、`backprop` 精度通过，性能达标 |
| SCEWL-002 | `[1,2]` | float32 | 极小 shape 场景 | 精度通过，小 shape 性能误差在可接受范围内 |
| SCEWL-003 | `[8,4096]` | float32 | 大类别 SplitR/大 R 场景 | 精度通过，性能达标 |
| SCEWL-004 | `[40,1000]` | float16 | 典型 FP16 2D 场景 | 精度通过，性能达标 |
| SCEWL-005 | `[1,2]` | float16 | 极小 FP16 场景 | 精度通过，性能达标 |
| SCEWL-006 | `[8,4096]` | float16 | 大类别 FP16 场景 | 精度通过，性能达标 |
| SCEWL-007 | `[40,1000]` | bfloat16 | 典型 BF16 2D 场景 | 精度通过，性能达标 |
| SCEWL-008 | `[1,2]` | bfloat16 | 极小 BF16 场景 | 精度通过，性能达标 |
| SCEWL-009 | `[8,4096]` | bfloat16 | 大类别 BF16 场景 | 精度通过，性能达标 |
| SCEWL-010 | `[2,4,8,128]` | float32 | 多维泛化场景，最后一维为类别数 | 精度通过 |

## 5. 约束与异常用例

| 用例编号 | 输入条件 | 期望结果 |
| --- | --- | --- |
| SCEWL-011 | `features` 与 `labels` dtype 不一致 | 参数校验失败 |
| SCEWL-012 | `features` 与 `labels` shape 不一致 | 参数校验或 tiling 校验失败 |
| SCEWL-013 | 输入 rank 小于 2 | infershape/tiling 校验失败 |
| SCEWL-014 | dtype 为 `int64` 或 `double` | 参数校验失败 |
| SCEWL-015 | 需要广播的输入 shape | 当前版本不支持，参数校验失败 |

## 6. 已测结果汇总

| shape | dtype | 精度 | TBE 耗时(us) | Ascend C 耗时(us) | 耗时比(AscendC/TBE) | 性能结论 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `[40,1000]` | float32 | 通过 | 5.84 | 5.88 | 100.68% | 达标 |
| `[1,2]` | float32 | 通过 | 2.86 | 2.94 | 102.80% | 达标 |
| `[8,4096]` | float32 | 通过 | 3.86 | 3.86 | 100.00% | 达标 |
| `[40,1000]` | float16 | 通过 | 8.32 | 8.32 | 100.00% | 达标 |
| `[1,2]` | float16 | 通过 | 2.74 | 2.52 | 91.97% | 达标 |
| `[8,4096]` | float16 | 通过 | 4.14 | 4.14 | 100.00% | 达标 |
| `[40,1000]` | bfloat16 | 通过 | 12.46 | 12.10 | 97.11% | 达标 |
| `[1,2]` | bfloat16 | 通过 | 3.04 | 3.12 | 102.63% | 达标 |
| `[8,4096]` | bfloat16 | 通过 | 3.98 | 4.00 | 100.50% | 达标 |
| `[2,4,8,128]` | float32 | 通过 | - | - | - | 泛化精度通过 |

## 7. 结论

当前测试集覆盖三类核心 dtype、极小 shape、典型训练 batch、大类别场景和多维泛化场景。已测精度均通过；有 TBE 对比数据的 2D 场景均满足性能不低于原 TBE 95% 的要求。
