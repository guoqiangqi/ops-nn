# AddRmsNormDynamicQuant V1/V2 测试参考

以下测试参考适用于 Ascend 950（regbase）。

`golden.py` 显式注册 native V1/V2、ACLNN V1/V2 和
`torch_npu.npu_add_rms_norm_dynamic_quant` 两个公共别名。GEIR 复用 native key。
它不依赖 TTK 内部模块，输入、输出和属性适配依据当前公开头文件及真实 torch schema。

- FP32 中间残差参与 RMS 计算；x 按输入 dtype 存储。
- Native V2 的 y3/y4 是加 beta 之前的归一化结果，分别存为 FP32/输入 dtype。
- output_mask 禁用的输出返回 None；这些槽位没有数值合同。
- 整数量化先按最近偶数取整，再做饱和与存储编码。
- ACLNN 的 INT32 是八个有符号 INT4 的打包存储，低四位在前；它不是普通整数输出。
- 空 ACLNN 的非空 scale 缓冲没有初始化保证；这些 scale 槽位返回 None。
- NumPy FP32 与独立 PyTorch FP64 两套计算只共享最终 dtype/打包编码及接口适配。
  使用 third_party 参考时，需要实际执行 DATA 比较并检查逐输出结果。

逐输出精度配置：INT4/INT8 采用 1 LSB、超差比例 0；INT32 显式解包为 INT4 后使用
同一标准；FP8/HIFLOAT8 采用相邻可表示值的距离，沿用 TTK requant 的 1 step 与
0.001 超差比例；普通浮点输出采用原始参考的 stat_rel_err 默认阈值。
普通功能验收不使用全局 `--compare` 覆盖不同输出的标准。单独的独立参考组使用
`--compare cross_check` 检查普通浮点输出的三方误差；整数量化仍沿用声明的 quant 标准。
量化浮点 DATA 组保持 requant，并保存第三方数据作逐输出直接比较。

运行前请确认所用 TTK 支持以下能力，尤其是 `requant` 和 INT4 打包比较：

1. FP8/HIFLOAT8 按数值顺序比较相邻表示，修正窄整数相减溢出与特殊值比较。
2. 仅为三个量化浮点 dtype 接受 Spec.tolerance 中的 `requant`。
3. 仅在 INT32 配置 `standard: quant, packed_dtype: int4` 时解包比较；普通 INT32
   输出仍要求精确一致。

测试时从 `ops-test-kit` 运行，显式传入 `golden.py` 的绝对路径及 `--pc=1`。
若所用 TTK 不支持上述能力，需先补齐支持；不能通过关闭参数校验或改用普通整数比较绕过。


## 回归用例

`cases/` 提供以下回归用例，其中负例用于检查算子是否按接口约束拒绝非法参数。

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

安装待验证算子的 CANN 算子包并激活对应环境后，从 TTK 仓运行正向回归，例如：

```bash
assets=/path/to/ops-nn/norm/add_rms_norm_dynamic_quant/tests/assets
cd /path/to/ops-test-kit
python -m ttk kernel --pc=1 -d=false -b=release --plugin "$assets/golden.py" -i "$assets/cases/single_row_regression_32.csv"
```

负例应检查实际算子拒绝位置，不能把 golden 生成失败当作算子正确拒绝。
GEIR 负例需先仅准备非法输入，再关闭 numerical golden 执行并检查推导报错；
其 FAIL/ERROR 是预期拒绝，不计作数值 PASS。不要将本表直接当成全正向集合。
