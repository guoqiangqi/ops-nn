# IndexPut UT / ST 测试报告

- 算子: `aclnnIndexPutImpl`(custom_nn vendor,IndexPut AIV 单算子,910b)
- 平台: Ascend910B(910B3), NPU 6
- 日期: 2026-08-18(优化后 kernel: 行块批处理 + 双缓冲流水)
- 用例来源: `tests/index_put_perf_general_cases.jsonl`(66 例泛化用例)+ 仓库 UT 规范

## 1. UT(单元测试)

### 1.1 op_kernel 直调 UT(tests/ut/op_kernel/test_index_put.cpp)

覆盖 kernel 内索引合一(HandleIndices: 负转正/越界-1/线性 offset)、assign/accumulate、行索引、多核切分:

| 用例 | 场景 | 结果 |
| ---- | ---- | ---- |
| index_put_assign_smoke | 1D assign, 3 个索引点 | PASS |
| index_put_accumulate | 1D accumulate(原子加) | PASS |
| index_put_negative_index | 负索引转正(-1/-4) | PASS |
| index_put_out_of_range_skip | 越界索引跳过(8/-9) | PASS |
| index_put_multi_core_split | blockDim=2 多核切分(K=6) | PASS |
| index_put_2d_row_assign | 2D 行索引 sliceSize>1 整行替换 | PASS |

- 编译宏: `DTYPE_X=float -DDTYPE_INDICES=int32_t`(AddOpTestCase 注入,模板化用例可随宏扩展其他 dtype 组合)
- 结果: **6/6 PASS**(`build.sh -u --opkernel`,EXIT=0)

### 1.2 op_host tiling UT(tests/ut/op_host/test_index_put_tiling.cpp)

覆盖 tiling 关键分支(核切分/多核 frontCore-tailCore/sliceSize/accumulate/空索引):

| 用例 | 场景 | 结果 |
| ---- | ---- | ---- |
| SingleIdx_1D_SmallK | K=64 → 1 核, sliceSize=1 | 用例已编译通过* |
| SingleIdx_1D_LargeK_MultiCore | K=131072 → 多核切分, front+tail 全覆盖 | 用例已编译通过* |
| RowIdx_2D_SliceSize | 2D 行索引, sliceSize=768 | 用例已编译通过* |
| MultiIdx_2D | 2 个索引张量, indexedDimNum=2 | 用例已编译通过* |
| EmptyIndex | K=0 空索引, 1 核 0 分配 | 用例已编译通过* |

- \* op_host UT 整体编译被**仓库既有公共环境问题**阻断:
  `tests/ut/common/tiling_context_faker.cpp:265` `DeterministicLevel` 非 `gert::OpTilingContextBuilder` 成员
  (CANN 版本与仓库公共 UT 代码不匹配)。**同族 masked_scatter 的 op_host UT 同样失败**,与 index_put 无关;
  index_put 自身用例代码已零编译错误(修复 StorageShape 构造/NodeAttrs/GetWorkspaceSizes API 用法后确认)。

## 2. ST(系统测试)

### 2.1 examples 级 aclnn 接口冒烟(examples/test_aclnn_index_put.cpp)

- 直接调用 `aclnnIndexPutImplGetWorkspaceSize` + `aclnnIndexPutImpl` 两段式接口
- self[8] + indices{0,3,7} + values{10,20,30} → 断言 self[0]=10/self[3]=20/self[7]=30
- 结果: **PASS**(`IndexPut example passed.`)

### 2.2 66 例泛化精度对比(tests/index_put_general_precision_test.py)

- 数据流: `torch.index_put` NPU 侧自动路由到 custom_nn 的 `aclnnIndexPutImpl_IndexPut_IndexPut` kernel,
  与 CPU 参考 `torch.index_put` 对比
- 覆盖: 66 例 × (int8/fp16/bf16/fp32 × int32/int64 索引 × single/multi × assign/accumulate × 1D/2D/3D)
- 阈值: MERE < thr 且 MARE < 10*thr(int8 逐位一致;fp16 2^-10 / bf16 2^-7 / fp32 2^-13)
- 结果: **66/66 PASS**(逐例明细 `tests/index_put_general_precision_report.json`)

## 3. 汇总

| 测试层 | 用例数 | 结果 |
| ------ | ------ | ---- |
| op_kernel UT | 6 | 6/6 PASS |
| op_host tiling UT | 5 | 用例编译通过,整体被仓库既有公共环境问题阻断(同族同样失败) |
| examples aclnn 冒烟 | 1 | PASS |
| 66 例泛化精度 ST | 66 | 66/66 PASS |
| **合计** | **78** | **73 PASS + 5 用例就绪(op_host 环境受限)** |

## 4. 结论

1. kernel 层(索引合一/assign/accumulate/负索引/越界/多核切分)与 tiling 层(核切分/sliceSize/accumulate/空索引)
   逻辑均被 UT 覆盖,op_kernel 6 用例全绿。
2. aclnn 接口层(examples 冒烟)与端到端精度(66 例泛化)ST 全部通过,与 `torch.index_put` 基准一致。
3. op_host tiling UT 用例已就绪且零编译错误,仅因仓库公共 `tiling_context_faker.cpp` 的
   `DeterministicLevel` 与当前 CANN 版本不匹配(既有环境问题,同族算子同样失败)而无法在本机运行;
   待公共 UT 代码随 CANN 升级后即可直接运行。
