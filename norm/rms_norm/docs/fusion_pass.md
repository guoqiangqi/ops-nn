# RMSNorm 小算子融合

## 作用与入口

JD 推荐业务的 GE 图可将下述小算子链替换为 `RmsNorm(x, gamma, epsilon).y`：

```text
q = x * x
m = mean(q, axes, keepdims=True)
rstd = rsqrt(m + epsilon)
y = (x * rstd) * gamma
```

实现位于 `op_graph/fusion_pass/rms_norm_fusion_pass.cpp`，通过
`REG_FUSION_PASS(RmsNormFusionPass)` 注册到 `kAfterInferShape`。仓库构建规则递归收集
`op_graph/*.cpp`，无需增加独立的生产构建入口。目标算子已有 kernel、tiling 和接口保持不变。

Pass 从最终 `Mul` 或 `Cast` 向前解析各阶段，避免为所有表达式组合建立大量重复 Pattern。
匹配、语义检查、目标能力检查全部成功后，才调用 `SubgraphRewriter::Replace`。
不满足条件返回 `GRAPH_NOT_CHANGED`，不得修改原图；图替换自身出错则向 GE 返回错误。
沿用 RMSNorm 家族的公共日志宏：正常约束拒绝、目标 checker 原因及替换结果记录 DEBUG 日志，
边界构造和图替换失败记录 ERROR 日志。边界 `AddInput` 失败立即返回其错误码，并设置
`CustomPassContext` 错误信息；不会继续构造替换图或修改原始图。

## 支持边界

| 阶段 | 默认支持 | 必须满足的条件 |
| --- | --- | --- |
| 平方 Q1–Q3 | `Square`、`Mul(x,x)`、`Pow(x,2)` | 同一数据源且输出端口相同；指数精确为 2 |
| 均值 A1/A2 | `ReduceMean[D]`、`ReduceSum[D] * (1/N)`、`ReduceSum[D] / N` | 非空、无重复的连续尾轴；A2 仅静态 Shape，N 为归约维乘积 |
| EPS E1–E3 | `Add`、`AddV2`、`Adds.value` | 常量可广播标量，转换为 FP32 后有限、非负且无损 |
| 倒数平方根 R1–R4 | `Rsqrt`、`Reciprocal(Sqrt)`、`1/Sqrt`、`Pow(-0.5)` | 精确常量，除法方向正确 |
| RMS R5/R6 | `Sqrt`、`Pow(0.5)` | 仅匹配 `x/RMS` |
| gamma G1 | `(x*rstd)*gamma` 或 `(x/RMS)*gamma` | `Mul` 可交换输入；gamma 右对齐广播后必须恰好覆盖归约尾轴 |
| keepdims K0–K2 | 保留维度、显式恢复维度、可证明的隐式广播 | 恢复后的归约因子逐维等于非归约前缀加尾部全 1 |
| 精度 T0/T2/T3/T4 | FP32、FP32 归一化的混合精度路径 | 输入/输出 dtype 映射明确，最终 Shape、dtype、Format 完全一致 |

`Div` 和 `RealDiv` 均可解析。轴支持 INT32/INT64 常量及 `Reduce*D.axes` 属性。
`Reshape` 仅接受正整数常量目标 Shape，`Unsqueeze` / `UnsqueezeV2` / `ExpandDims`
仅接受可证明的插入单维操作，不接受任意重排数据的变换。

gamma 的多余前导单维通过 `Reshape` 规范化为归约尾维 Shape，不生成 gamma 数据副本。
同尺寸但不同位置的维度不能互换。动态非归约维允许为 `-1`，归约维及 gamma 必须静态可知。
输入秩为 1–8，格式为 ND；未支持的格式、FP64、整数及空维均保留原图。

常量按其实际 dtype 解码。指数和除数使用精确比较；`1/N` 与正确舍入到常量 dtype 的值
精确比较，不使用浮点宽松容差。动态 epsilon、动态 Shape 计算的分母、反向除法均拒绝。

以下形式默认不融合：无 gamma 的 G0、重关联 G2/G3、RSTD 先降精度的 T5、带 beta 的结果。
全链路 FP16/BF16 的 T1 由单独的 `RmsNormLowPrecisionFusionPass` 控制，默认关闭；
仅在对应业务精度回归通过后显式开启。G0/G2/G3 不提供开启入口。

```json
{
  "Switch": {
    "GraphFusion": {
      "RmsNormFusionPass": "on",
      "RmsNormLowPrecisionFusionPass": "off"
    }
  }
}
```

具体 x/gamma dtype 组合及 Soc 能力最终由 `GeUtils::CheckNodeSupportOnAicore` 判断，
Pass 内没有芯片白名单。允许的浮点误差不等同于 bitwise 一致承诺。

## 图边界与切分

中间节点存在外部数据消费者或控制依赖时不融合，防止误删活跃张量或改变执行依赖。
边界输入按“生产者 + 输出端口”去重；共享常量留在原图，替换子图通过控制边保留边界关系。
连续匹配多个 RMSNorm 时每次改写后重新获取节点，重复执行 Pass 应当无变化。

对归约轴 `A=[r-k,...,r-1]`，只有 `[0,...,r-k-1]` 是独立的 Elementwise 切分轴；
gamma 在这些轴上广播，归约轴不可作为独立的图切分轴。本 Pass 不新增切片或跨归约轴拆分，
以完整 `RmsNorm` 节点交给 GE 后续调度，沿用目标算子的实现与切分约束。

`AddRmsNorm + Cast -> AddRmsNormCast` 属于另一条规则，不在本 Pass 中实现。

## 验证方法

图级 UT 位于 `tests/ut/op_graph/test_rms_norm_fusion_pass.cpp`，覆盖公式组合、交换输入、
多轴/gamma 规范化、keepdims、混合精度、动态前缀、非法常量/广播/轴、输出端口身份、
外部消费者、控制依赖、目标 checker 拒绝、边界构造失败及幂等性。边界失败测试在 UT
可执行文件中拦截 GE `AddInput`，覆盖首条边及部分构造后的失败，核对错误码、上下文信息和
原图不变，解除注入后原图仍可融合。UT 的目标 checker 使用替身；
真实 checker 和设备运行由以下 GE 集成测试验证。

仓库正式 UT 入口会通过 `tests/ut/op_graph/CMakeLists.txt` 收集测例，并使用
`common/stub/op_graph` 中的 math IR 生成 ES 构图接口。在仓库根目录执行：

```bash
source /path/to/cann/set_env.sh
bash build.sh --opgraph -u --ops=rms_norm --soc=ascend950 -j8
```

应核对 `nn_op_graph_ut` 实际运行 19 组测试；仅构建成功或“0 tests”不代表测试通过。
也可以使用下面的独立构建入口，直接链接 CANN 提供的 ES 库：

```bash
source /path/to/cann/set_env.sh
cmake -S norm/rms_norm/tests/st/fusion_pass -B build-rms-fusion \
  -DCANN_PATH="$ASCEND_HOME_PATH" -DBUILD_GRAPH_UT=ON -DGTest_DIR=/path/to/abi0/gtest/lib/cmake/GTest
cmake --build build-rms-fusion --parallel 8
ctest --test-dir build-rms-fusion --output-on-failure

python3 norm/rms_norm/tests/st/fusion_pass/validate.py \
  --runner build-rms-fusion/rms_norm_fusion_runner \
  --ttk-root /path/to/ops-test-kit --pc=1 --level L2 --output /path/to/new-results
```

设备测试依赖完整 CANN、可用 NPU、NumPy、ml_dtypes 及提供 `cross_check` 的 TTK。
使用环境必须隔离其他任务的 vendor，核对实际 CANN/OPP 和算子加载路径。测试 runner 的
`SOC_VERSION` 可设置目标完整型号，默认 `Ascend950PR_9579`；该默认值只用于测试。

精度测试固定 seed 并保存原始输入，小算子、Pass 融合和原生算子复用同一份输入字节。
Golden 复用本算子 `tests/assets/golden.py`，将已量化的输入提升为 FP64 后计算。
使用 TTK 精度 2.0 `cross_check`，以小算子结果作为对照，显式记录 L2 的三误差比及小值域检查；
另检查融合结果与同环境原生 RmsNorm 的字节一致性。所有结果、命令、版本与输入 SHA 写入
`report.json`，任一用例失败返回非零。

### 原始图 GEIR 自动融合验证

`validate_geir.py` 构造原始小算子图，经 C++ GEIR `Session::AddGraph/RunGraph` 编译执行。
auto 路径不手动调用 `Pass::Run`，由 GE 根据注册阶段和融合开关调用生产 Pass。
当前 TTK 的单算子 CSV geir 模板不能表达这一多节点链，因此本入口使用 GEIR 图 runner，
复用指定 TTK 的精度 2.0 比较器。

```bash
python3 norm/rms_norm/tests/st/fusion_pass/validate_geir.py \
  --runner build-rms-fusion/rms_norm_fusion_runner \
  --ttk-root /path/to/ops-test-kit --pc=1 --output /path/to/new-geir-results
```

默认 64 个场景：48 个预期融合、16 个预期保留原图。覆盖 Q/A/R 两两组合、epsilon 表达、
交换输入、正负/INT32 轴、keepdims 恢复、安全广播、多轴及 gamma 前导单维，
以及 FP16/BF16 混合精度和动态非归约维。
负例包括近似指数、错误/反向分母、不同源输入、共享中间输出、beta、非尾轴、动态 epsilon、
gamma 重结合、RSTD 降精度、默认关闭的 T1 和动态 Shape 的常量分母。

每例保存原始图节点列表、输入 SHA、完整命令和日志、GE `fusion_result.json`、编译图及输出。
通过条件同时要求：源图未预置 RmsNorm、Pass 生效次数正确、编译图目标节点数量正确、
输出 shape/dtype 保持。正例再检查精度 2.0 L2 和 auto/native 字节一致；负例比较开/关 Pass
后的全部输出字节，共享平方分支的额外输出也必须保持。任一失败返回非零并保留失败证据。
支持重复传入 `--case` 选择用例；串行执行并在 NPU 0 有其他进程时等待自然空闲。
本入口用于功能和融合验证，执行耗时不作为性能验收数据。

性能需分别采集小算子、融合及原生图的完整设备 kernel 序列，不能使用主机调用耗时代替。
runner 支持 `--probe-warmup-op ArgMax` 探测和 `RMS_NORM_PROFILE=1` 采集：先执行一次
目标图完成准备，再执行固定 10 组“256 MiB FP16 ArgMax 预热 → 同步 → 目标图 → 同步”。
结合 `msprof` 的逐任务记录和执行清单，核对 kernel 序列、剔除准备/预热角色，取 10 次目标
总耗时的中位数。以原生 RmsNorm 为算子基准，同时要求融合图对小算子图不回退；
代表性测例的通过结果不能替代实际 JD 图和目标设备上的验收。

若两个 `RunGraph` 之间的主机调度间隙影响测量，可同时设置 `RMS_NORM_EMBEDDED_WARMUP=1`，
在同一 GE 图内通过控制边实现预热完成后再执行目标节点。该测试插桩在 Pass 改写完成后进行，
仅支持 small/fused/native 模式；自动触发需要使用未插桩的 auto 模式另行验证。
预热增加的输出只用于测试，最终比较仍取原始 y。此模式的准备序列包含一次完整的预热和目标，
随后固定 10 组，不删除样本，也不能与其他预热方式混合比较。

`tests/st/fusion_pass/perf_adapter.py` 对接 `collect_perf_application.py` 的执行清单协议。
配置中固定 runner SHA、输入 SHA、用例参数和诊断采集确认的逐 kernel 名称；
性能采集配置必须显式指定 `conditioning=graph_control|host_synchronize`，缺失或非法值直接报错；
`graph_control` 对应上述图内同步模式，`host_synchronize` 对应两个 `RunGraph` 间的主机同步。
GE 每进程导出独立 PROF 目录，
采集器应按精确 topology 将每个会话限制为一个用例，不能手工拼接不匹配的采集记录。

### 动态图与重放诊断

`validate.py --device-inputs` 将输入一次性搬到 Device 并在所有执行中复用，避免每次
`RunGraph` 重复搬入 Host 输入。`--dynamic-prefix` 将第一个非归一化维设为 `-1`，
实际执行仍使用用例指定的具体 Shape；用 `--case` 选择 `fp32_r1`、`fp16_large`、
`bf16_large`、`fp32_large` 可验证 A1 动态前缀。报告记录输入放置与动态模式，
普通精度入口会清理继承的 profiling 开关，防止测试配置串用。

对应的 C++ runner 开关是 `RMS_NORM_DEVICE_INPUTS=1` 和 `RMS_NORM_DYNAMIC_PREFIX=1`。
application adapter 配置中的 `input_placement=host|device`、`dynamic_prefix=false|true`
会显式设置这些开关，并写入执行清单。不同执行方式的数据应分别归档比较。

若 `msprof op` 在 GE 静态模型加载期间重放 kernel，可能出现地址异常或 `Task Duration=NA`；
这类记录不能用于性能结论。对动态 GE 的隔离验证，可使用 `RMS_NORM_OP_PROFILE=1`，
runner 执行 10 次完整目标图，由工具对每个 kernel 预热：

```bash
RMS_NORM_DYNAMIC_PREFIX=1 RMS_NORM_DEVICE_INPUTS=1 RMS_NORM_OP_PROFILE=1 \
  msprof op --aic-metrics=BasicInfo --warm-up=100 --launch-count=1000 --kernel-name='*' \
  --output=/path/to/new-profile /path/to/rms_norm_fusion_runner \
  /path/to/case auto 0 float32 2,3,64 64 0 0 0 0 1e-5 /path/to/case/switch-auto.json
```

`switch-auto.json` 需启用 `RmsNormFusionPass` 并关闭 `RmsNormLowPrecisionFusionPass`。
短 kernel 预热 10 次仍可能降频，上例统一预热 100 次，采集后仍需逐条检查当前频率与额定频率。
该重放开关与 application profiling 互斥；`--launch-count` 是采集上限，实际重复由 runner
控制。必须核对全部 10 次的完整 kernel 序列、有效耗时、频率、采样后的输出及原生算子
二进制；使用全部样本统计每次图的 kernel 耗时之和。`msprof op` 的 kernel 重放会影响缓存
状态，结果只与同一协议的基线比较，不与 application 数据混合，也不替代静态 GE 的验收。
