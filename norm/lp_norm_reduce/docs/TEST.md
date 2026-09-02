# LpNormReduce 测试记录

## 验收范围

| 项目 | 内容 |
| --- | --- |
| 目标 SoC | Ascend950PR、Ascend950DT（DAV_3510 / arch35） |
| dtype / format | FLOAT16、FLOAT、BFLOAT16 / ND |
| rank | 0–8，含动态 shape/rank 和空 Tensor |
| 调用层 | GEIR、Kernel；无 aclnn |
| 旧链语义 | Reduce 输出 `sum(abs(x)^p)` 等中间量，Update 再完成根运算和 epsilon 下限 |

`p=0/1/2/3/其他非负 int64/INT32_MAX/INT32_MIN`、轴规范化、keepdim、两类空 Tensor、
有限负 p 拒绝和无穷空归约拒绝均在 Host 或设备用例中覆盖。Reduce 的 `epsilon` 是 ABI
保留属性，不参与数值计算。

## 编译、Host UT 与覆盖率

当前产品源码已在工作区私有 CANN 9.2.0 完成 Ascend 950 单算子构建、打包及部署；三种
release Kernel binary 与正式取数使用的已验证 binary 逐字节一致。相同产品构建输入还在
私有 CANN 9.0.0 下以 clean、ccache off、`-j8` 完成定向出包，三个 dtype 各生成 2828 个
kernelList，包 SHA256 为
`0a15ea4cb28ada2473624d09b24ecd8b46c3a72e88619f75e6e99329c2f31b58`。

最终 Host/Tiling/InferShape 定向回归 46/46 PASS，生产源码覆盖如下：

| 文件/指标 | 覆盖 | 结果 |
| --- | ---: | --- |
| `lp_norm_reduce_tiling.cpp` 行覆盖 | 185/185 | PASS |
| `lp_norm_reduce_infershape.cpp` 行覆盖 | 38/38 | PASS |
| `lp_norm_reduce_tiling.h` 行覆盖 | 3/3 | PASS |
| 上述生产源码函数覆盖 | 26/26 | PASS |

| dtype | CANN 9.2.0 最终 `.o` SHA256 |
| --- | --- |
| BF16 | `320de6608727f767bc042fe1e363cf6eedf3837dc0ef600feb466d595428c5af` |
| FP16 | `0606c1221bc24f5a88f1a11f38c64602f39a244d912a2c92f92d92c00c7ac06c` |
| FP32 | `69688c00c9b8e3d850c427483d8d56eba487a63aa1a5a7bcebca0f3a8d7fe39f` |

本轮最终设备收口固定使用工作区私有 CANN 9.2.0 与 TTK
`add_ops_onto_master@d8168d4797fc01e59a56cc16c4c5b3c1310c7ab1`；每个 TTK 任务均
`--pc=1`，普通场景和大 shape 分轮执行。binary 一致性证明 Kernel 数值路径未变化，但不
替代三方性能的同输入证据。

## 正式设备、A100 与 GEIR 结果

原泛化、三方精度和 GEIR 用例在结果产生前冻结并记录 manifest/SHA256，没有按结果删例。
GEIR 的 NPU、CPU Golden 和 A100 结果来自同次 TTK 同一用例。历史 200 例 Kernel 性能的
NPU/A100 输入由两套脚本分别生成且未保存逐例输入摘要，因此仅保留为工程观察，不作为正式
同通路同用例竞品性能验收。

| 验证项 | 用例数 | 结果 |
| --- | ---: | --- |
| 冻结 release binary 泛化 | 1143 | 1143/1143 PASS，全部 `BINARY_MATCH`、memory OOB PASS |
| 新版规则普通增量 | 33 | 33/33 PASS，全部 `BINARY_MATCH`、精度及 memory OOB PASS |
| 第二轮大 shape | 4 | 4/4 PASS，全部 `BINARY_MATCH`、精度及 memory OOB PASS |
| 最终累计泛化集合 | 1180 | 1180/1180 PASS；旧 1143 条保留，未按结果裁剪 |
| NPU / CPU Golden / A100 三方精度 | 120 | 120/120 PASS，mare/mere/rmse 门槛通过 |
| NPU / A100 历史性能 | 200 | 数据完整；folded G/N 均值 21.886、中位数 4.963、最小值 0.957、最大值 655.393；不作正式 PASS |
| GEIR 正式三方通路 | 100 | 100/100 PASS；folded G/N 均值 4.963、中位数 5.050、最小值 0.848 |
| 既有包 GEIR 回归 | 105 | 冻结 100 例及缺省属性 5 例，常量图/动态图全部 PASS |
| `p=0` 非空 ST 位级专项 | 12 | 12/12 PASS，覆盖三 dtype、尾块、大归约域和轴布局 |
| p=4 Inf/NaN 三 dtype 专项 | 3 | 3/3 PASS，release binary 与 OOB 均通过 |
| `p/axes/keepdim/epsilon` 缺省兼容 | 5 | Kernel、GEIR 常量图/动态图均 5/5 PASS |
| `LpNormReduce -> LpNormUpdate` 完整旧链 | 7 | CANN 9.2.0 built-in Update，p=0/1/2/3/4/±inf 共 7/7 PASS |

新增普通场景中，非 `p=0` 的 28 条按 `ops-precision-standard` 正式 mixed tolerance
双门槛复核为 28/28 PASS，最小逐点匹配率 100%，最大绝对误差 `0.001953125`；`p=0`
的 5 条另按 `binary_equal` 为 5/5 PASS。大 shape 4 条按同一正式双门槛为 4/4 PASS，
最小匹配率 100%、最大绝对误差 0。

新版覆盖规则下，1143+33 的普通集合覆盖 dtype、rank 1–8、192 种属性组合；加入 4 条
大 shape 后共 1180 条，自动审计的 R0–R6 可判项无明显缺口。正向组合口径为 1-way
46/47、2-way 699/1001；唯一 1-way 缺项 `dfx=oob` 属于预期失败的独立负向腿，已用 Host
拒收 UT 覆盖，不把非法输入伪装成正向精度用例。canonical rank-0 由 Host UT 覆盖，因
TTK direct CSV 会将标量物化为 `[1]`，不虚报设备 CSV 为真实 rank-0。

大 shape 实跑包括约 32 MiB BF16 `(16777217,)`、约 128 MiB FP16
`(4096,16385)`，以及 `(0,2147483649)`、`(0,4294967297)` 两个跨 32 位边界的零体积
元数据用例。运行前确认没有其他 TTK 或 NPU 进程；结果不作为性能时延证据。

## 完整旧链验证

旧链使用隔离的 Reduce-only vendor，确认其中没有 `LpNormUpdate` 文件；可执行程序的全部
CANN 动态依赖解析到工作区 CANN 9.2.0，并命中其 built-in Update 对象。首次设备执行发现
裸 `ge::Operator("LpNormUpdate")` 没有 `x/y` schema，建图时 `SetInput` 失败，因此仅在
示例内增加不使用 `REG_OP` 的局部 `LegacyLpNormUpdate` schema 包装类。修复后 7/7 PASS。
该改动不引入 `norm/lp_norm_update` 源码，也不改变全局算子原型、Kernel、Host/Tiling 或
Golden。示例同时通过 CANN 9.2.0/9.0.0 语法检查。

## 大 shape 静态检查

shape、axes、`p`、总元素数、stride、每核处理量和跨块累计量在 Host/Tiling/Kernel 全局
链路均为 64 位；32 位字段只承载受 rank、物理核数、UB 或模板枚举上界约束的局部值。
在本机 32 GiB 可运行范围内没有发现 int32 截断、地址越界或死循环风险。共享规约框架的
`IterateInnerA` 只在实体 payload 远超 32 GiB 时存在理论边界，当前需求和可执行规模不触达，
不为不可运行场景扩大改动面。

## 本轮代码影响与回归边界

- 普通 33 条补测没有引起产品源码或 Golden 修改；只将一个仍属纯负类别的测试数据范围从
  `(-2,0,-1)` 校准到 `(-0.2,0,-0.1)`，避免大输出处一个 FP32 ULP 超过固定绝对误差门槛。
- 严格静态检视发现 InferShape 会接受 `< -1` 的非法负维，已做最小 Host 修复并由
  46 条 Host UT 覆盖；合法输入、Kernel、TilingKey 和数值结果不变。
- 完整旧链设备实测发现并修复上述示例 schema 问题；只回归双版本语法和旧链 7 个场景。
- Kernel/Golden 没有变化，因此冻结 1143 条泛化、120 条三方精度和 200 条历史性能数据
  未作无意义全量重跑，原 binary 身份证据继续有效。

## 结论

- 主动兼容实现保持旧 `LpNormReduce` 中间量语义，并由可追溯 built-in Update 的完整链路验证。
- Host、CANN 9.2/9.0 构建、release binary、累计泛化、正式三方精度、GEIR 静态/动态和旧链均通过。
- 历史 200 例 Kernel 性能因缺少同输入摘要不作为正式性能 PASS；若未来验收该通路，只需补
  同输入性能取数，无需重跑无关泛化与精度。
- 本轮按影响范围执行必要回归，没有发生产品数值 Kernel 的精度改码循环。
