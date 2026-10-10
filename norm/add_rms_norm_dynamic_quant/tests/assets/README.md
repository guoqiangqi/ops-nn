# AddRmsNormDynamicQuant V1/V2 测试参考

本次修改和验证范围为 Ascend 950（regbase）。共用入口的产品隔离及人工审核点见
[950-regbase-scope.md](../../docs/950-regbase-scope.md)。其他产品不套用本次新增校验。

`golden.py` 是同一算子族的唯一新增维护点，显式注册 native V1/V2、ACLNN V1/V2 和
`torch_npu.npu_add_rms_norm_dynamic_quant` 两个公共别名。GEIR 复用 native key。
它不依赖 TTK 内部模块，输入、输出和属性适配依据当前公开头文件及真实 torch schema。

资产来源是本任务 `MyTestCase/AddRmsNormDynamicQuant/golden/main.py`，原始文件和全部
CSV 保留。该副本与用户指定的 `/workspace/AddRmsNormQuant/MyTestCase` 来源逐文件一致。
原先只检查部分输出的功能 golden 不作为最终数值验收依据。

- FP32 中间残差参与 RMS 计算；x 按输入 dtype 存储。
- Native V2 的 y3/y4 是加 beta 之前的归一化结果，分别存为 FP32/输入 dtype。
- output_mask 禁用的输出返回 None；这些槽位没有数值合同。
- 整数量化先按最近偶数取整，再做饱和与存储编码。
- ACLNN 的 INT32 是八个有符号 INT4 的打包存储，低四位在前；它不是普通整数输出。
- 空 ACLNN 的非空 scale 缓冲没有初始化保证；这些 scale 槽位返回 None。
- NumPy FP32 与独立 PyTorch FP64 两套计算只共享最终 dtype/打包编码及接口适配。
  声明 third_party 不表示已经完成独立 DATA 验证，执行证据另存任务 validation 目录。

逐输出精度配置：INT4/INT8 采用 1 LSB、超差比例 0；INT32 显式解包为 INT4 后使用
同一标准；FP8/HIFLOAT8 采用相邻可表示值的距离，沿用 TTK requant 的 1 step 与
0.001 超差比例；普通浮点输出采用原始参考的 stat_rel_err 默认阈值。
普通功能验收不使用全局 `--compare` 覆盖不同输出的标准。单独的独立参考组使用
`--compare cross_check` 检查普通浮点输出的三方误差；整数量化仍沿用声明的 quant 标准。
量化浮点 DATA 组保持 requant，并保存第三方数据作逐输出直接比较。

本任务的 TTK 分支 `fix/add_rms_norm_dynamic_quant-validation` 基于 master
`dd85a32497c77a493048502ad09ae4c48aab5cec`，增加了以下显式能力：

1. FP8/HIFLOAT8 按数值顺序比较相邻表示，修正窄整数相减溢出与特殊值比较。
2. 仅为三个量化浮点 dtype 接受 Spec.tolerance 中的 `requant`。
3. 仅在 INT32 配置 `standard: quant, packed_dtype: int4` 时解包比较；普通 INT32
   输出仍要求精确一致。

测试时从本任务 `ops-test-kit` 运行，显式传入本文件的绝对路径及 `--pc=1`。
旧 master 不具备全部声明能力，不能绕开 validator 后声称与本分支等价。


## 随 PR 交付的回归用例

`cases/` 中的 CSV 来自已验证的 MyTestCase 补充用例，内容保持逐字节一致。
原始 158 条用例仍由 MyTestCase 维护。GEIR 负例交付不含任务绝对路径的参数表；
实际验收回放表仅增加保存输入的位置，其他参数相同。

| CSV | 条数 | 验证内容 |
|---|---:|---|
| single_row_probe_2.csv | 2 | 第二路有/无 smooth2 的最小对照 |
| single_row_regression_32.csv | 32 | V1/V2、输入/输出类型、mask、邻近分发边界 |
| single_row_zero_2.csv | 2 | 零输入 |
| aclnn_dtype_negative_11.csv | 11 | 非法跨输入/输出 dtype，预期早期拒绝 |
| geir_contract_negative_12.csv | 12 | shape、dtype、dst_type、未知 rank mask 的预期拒绝 |
| geir_dynamic_positive_4.csv | 4 | 动态维及未知 rank 正向 |
| torch_e2e_valid_6.csv | 6 | Torch 公共 API |
| performance_sample_4.csv | 4 | 四例 binary 计时抽样 |

在完成本任务 CANN 部署并激活环境后，从 TTK 仓运行正向回归，例如：

```bash
assets=/path/to/ops-nn/norm/add_rms_norm_dynamic_quant/tests/assets
cd /path/to/ops-test-kit
python -m ttk kernel --pc=1 --binary-only --plugin "$assets/golden.py" -i "$assets/cases/single_row_regression_32.csv"
```

主线的 32 条补充回归中有 10 条 scale1 失败，修复版 32 条全部通过。
负例应检查实际算子拒绝位置，不能把 golden 生成失败当作算子正确拒绝。
GEIR 负例需先仅准备非法输入，再关闭 numerical golden 执行并检查推导报错；
其 FAIL/ERROR 是预期拒绝，不计作数值 PASS。不要将本表直接当成全正向集合。
