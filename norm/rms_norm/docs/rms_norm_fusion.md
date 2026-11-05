# RMSNorm 小算子图融合

JD 推荐业务的 GE 图可将平方、均值、epsilon、归一化和 gamma 乘法组成的
RMSNorm 表达式替换为标准 `RmsNorm`。

## 实现路径

采用 GE 图级融合，将小算子表达式替换为标准 `RmsNorm`。按兼容性要求，
直接继承 `ge::fusion::FusionBasePass`，注册于 `kAfterInferShape`。
`Run` 只转发到无状态的 `RunGraph`，不读取 `CustomPassContext` 选项，
不构造 context，不依赖 Pattern V1/V2 或 `InferShapeUtil`，也不包含版本宏门禁。
基类签名中的 context 引用属于框架接口，不能从覆盖函数参数表中删除。

扫描每个末端 Mul，并尝试 gamma/scale 的输入端口顺序，向上证明完整 RMSNorm 公式。
识别范围覆盖原来的 16 种尾部形态，不再创建 `Patterns()` 对象。
三个输入边界依次是计算用 X、RSTD/RMS 和 gamma，输出为最终 y；
每个消费端口都与证明得到的源节点及输出端口核对，防止输入交换后接错边。

替换图保留三个输入，其中统计量输入不再使用，后续 GE 清理失去用途的统计链。
混合精度先证明计算用 X 来自同源 FP16/BF16 的精确提升，再恢复低精度 X 交给
RmsNorm；共享 Cast 保留在替换边界外，避免形成环，冗余往返 Cast 由 GE 清理。

替换前将完整 TensorDesc 复制到输入 Data，按 index 排列 shape，调用
`GeUtils::InferShape`。gamma Reshape 的维度常量在替换图内部创建，
不依赖增强推导接口从边界复制常量。随后核对输出描述符并调用
`GeUtils::CheckNodeSupportOnAicore`；证明、推导或支持性检查失败时保留原图。
两参数 `SubgraphRewriter::Replace` 完成改写及执行属性继承；替换异常向框架返回错误。
候选上的用户流标签必须一致，类型错误、部分设置或冲突时保守拒绝。
每次成功替换后重新获取节点列表，避免继续使用失效句柄。

这一基类迁移提交尚未限制平台，仍由目标 checker 判断具体 shape/dtype 是否支持。
后续平台限制提交将按明确要求复用公共 `CheckNpuArch`。算子支持范围见
[算子说明](../README.md)，它不等同于本 pass 的上板实测范围。

## 支持范围

| 维度 | 默认支持 | 约束或拒绝条件 |
| --- | --- | --- |
| 平方 | Square、Mul(X,X)、Pow(X,2) | Mul 必须同源同端口；指数精确等于 2 |
| 均值 | ReduceMean；ReduceSum×1/N；ReduceSum/N | 轴非空、无重复、合法且连续至尾维；A2 要求静态 shape、精确 dtype 常量 |
| epsilon | Add/AddV2 双向、Adds 属性 | 标量/全 1 shape，有限、非负、可精确表示为 FP32；拒绝运行时 epsilon |
| 根与归一化 | Rsqrt、Sqrt→Reciprocal、1/Sqrt、Pow(-0.5)；X/Sqrt、X/Pow(0.5) | 常量不使用近似容差；拒绝反向除法 |
| gamma | 归一化后 Mul，双向输入 | 与连续尾维完全对应；允许等价单维广播并按需 Reshape；拒绝 batch 广播和 beta |
| keepdims | true；false 后 Reshape/Unsqueeze/UnsqueezeV2/ExpandDims；可证明的直接广播 | 恢复结果必须与 keepdims=true 一致，不能仅凭元素总数相同判断 |
| 精度 | FP32；T2/T4 的同源 FP32 提升；T3 的 FP32 归一化及 gamma、外部最终 Cast | T5 的 RSTD 提前降精度拒绝；FP64/整数拒绝 |
| 边界 | 多个独立/串行候选、共享输入及常量 | 统计中间值有外部消费者或存在控制边时拒绝 |
| rank | 1–8 | 与目标算子 tiling 的已知上限保持一致，不依赖 checker 代替完整 tiling 校验 |
| 输出残差 | T0/T3 后全 shape 的 Add/AddV2，支持输入交换及外部 Cast 链 | 仅放行静态 shape/dtype/format 与输出一致，且非归约前缀至少一维大于 1 的另一输入；Add 保留在 替换边界外；T2/T4 残差图保留原图 |

G0 的自动 gamma 注入和 G2/G3 的重结合未启用。全链路 FP16/BF16（T1）
因中间舍入与标准 RmsNorm 不同，当前一律保留原图，不提供绕过该检查的开关。
动态 A1 只接受已知 rank、已知归约尾维且广播可证明的形态；动态 A2 拒绝。

逐通道 beta、一般广播 Add、动态残差及 rank-1/全 1 前缀等无法排除 beta 的形态
继续拒绝。检查覆盖输出的所有消费者及外部 Cast 链，不能因存在一个合法残差消费者
而忽略另一条 beta 分支。仓库 AddRmsNorm pass 匹配 `Add → RmsNorm`，
它不负责本 pass 输出后接 Add 的小算子图。

T2/T4 原图在归一化后、乘 gamma 前转换为 FP16/BF16，标准 RmsNorm 不保留这次
中间舍入。2026-11-05 上板发现，后续残差相消会将该差异放大至超出精度标准，
因此这两类残差图不能仅凭 shape 等价就放行，须保持原图。T0/T3 没有这次中间降精度。
这一限制也适用于输出经 Cast 链再接 Add 的情况。

设计要求仅非归约前缀轴可按 Elementwise 方式切分，归约尾轴不能这样切分。
这一框架切分配置仍未完成验证，不能由本 pass 的数学语义或 kernel tiling 推断为已支持。
2026-11-05 对 CANN 9.2 运行时 `GetInferAxisTypeInfoFunc` 的只读探针显示：
Add/LayerNorm 有注册，RmsNorm 无注册；这只证明该注册入口的现状。
对应头文件不在本机公共 SDK 中。本 pass 不引入 GE 私有头文件，也不添加未经确认的
切分属性；该设计项需要标准 RmsNorm/GE 侧补齐注册并完成图切分验证。

## 构建与测试隔离

本 pass 不再提供 `ge.rmsNormFusionEnable` 或 `ge.rmsNormFusionLowPrecision`。
测试基线和优化图运行在两个独立进程：基线不加载本插件，优化进程在 GE 初始化前
通过 dlopen 加载本次构建的插件。不能在同一进程中卸载插件来撤销已注册的 pass。

源码由算子现有 `op_graph` CMake 自动收集到图插件中。UT 使用仓库入口：

```bash
export RMSNORM_TEST_SOC=Ascend950PR_9579 # 改为本机 CANN 支持的实际 SoC
bash build.sh -u --opgraph --ops=rms_norm -j8
```

UT 初始化真实 GE registry 和支持性 checker。仓库生成的 ES 仅包含部分 IR，
因此测试先加载当前 SDK 的完整 ES 库，以满足 GE 装载内置插件的符号依赖。
不需要修改全局 CANN 安装。

上板适配器和证据审计的主机侧回归使用以下入口：

```bash
python3 -m unittest discover -s norm/rms_norm/tests/st/fusion_pass -p 'test_*support.py' -v
```

覆盖非二维输入拒绝、缺失/无效/歧义图 dump、未融合或多融合，以及错误插件
加载和基线被插件污染的情况。跨版本兼容性使用真实 SDK 编译、链接和图合约测试，
不再用“旧版本整段不编译”的探针作为兼容证据。
矩阵适配器还检查输入 shape/dtype、标量存储，以及超时后清理自有 GE 编译进程组。
TTK 适配器从输入 tensor 获取逻辑 NPU 编号，并传给 GE 子进程。
TTK golden 使用 CPU tensor 时，沿用 worker 已初始化的 NPU 上下文。
CPU 输入且无 NPU 上下文，或直接运行 runner 时，可用 `RMSNORM_TEST_DEVICE` 指定设备，缺省为 0。
TTK 的 `--dev=1` 表示只使用一张卡，指定设备须使用其设备白名单参数。

## 上板复现

独立 runner 仅链接 SDK，按进程模式加载本次构建的 pass，使用 GE Session 编译和执行。
构建入口及 TTK 适配器位于 `tests/st/fusion_pass`。

```bash
cmake -S norm/rms_norm/tests/st/fusion_pass -B /path/to/task/fusion-build
cmake --build /path/to/task/fusion-build --parallel 8
export RMSNORM_TEST_RUNNER=/path/to/task/fusion-build/rms_norm_ge_runner
export RMSNORM_TEST_ARTIFACTS=/path/to/task/fusion-evidence
export RMSNORM_TEST_SOC=Ascend950PR_9579
export PYTHONPATH="$PWD/norm/rms_norm/tests/st/fusion_pass:/path/to/ops-test-kit:$PYTHONPATH"
python3 -m ttk e2e -i norm/rms_norm/tests/st/fusion_pass/cases.csv \
  --pc=1 --dev=1 --task-prof false --run 1 --warmup false \
  --compare stat_rel_err --seed 12345 --input-dist normal -o /path/to/task/results.csv
```

baseline 是未加载本插件时在 NPU 执行的小算子图，fused 是同一图加载插件后的结果。
两者输入来自同一 TTK 用例，保存输入哈希、命令、dump、输出和日志。
适配器核验 `/proc/self/maps` 中的插件路径，并检查真实
`RunCustomPass_AfterInferShape` 图中 RmsNorm 数量；完整矩阵还核验编译后图、
统计链删除及输出合同。基础接口不提供 context 生效计数，不伪造官方统计。
生产 pass 通过 `OPS_LOG_D` 记录诊断，受 CANN 日志级别控制；验证不依赖 stdout 文本。
runner 的命令行契约为二维 `rows/columns`，适配器在写文件或启动进程前拒绝
标量、一维和三维及以上输入。新增命名矩阵 runner 支持多维和多输出，
用于多轴、动态前缀、多个候选及完整设计通路的上板回归，入口见通路测试说明。
已有 `tests/assets/golden.py` 是 FP64 数学 golden，本场景要求小算子与融合图
直接对比，因此没有使用或修改该 golden。

统计精度判据为 `rel=abs(fused-baseline)/(abs(baseline)+1e-7)`，要求均值
小于阈值且最大值小于 10 倍阈值；FP32/FP16/BF16 的阈值分别为
`2^-13`、`2^-10`、`2^-7`。当前 TTK 将该判据命名为 `stat_rel_err`；
NaN/Inf 位置或符号不一致判失败。

TTK 适配层的耗时包含子进程与数据搬运，不能作为算子性能。
设备性能应对相同 runner、输入和 SoC 分别采集 msprof，排除前 5 次预热，
比较后续相同次数的设备任务序列。优化图必须确认统计链已删除，T2/T4 中
冗余 Cast 已删除，不能仅凭 Replacement 日志宣称性能达标。

## 验证记录

2026-11-05 基类迁移提交的结果：

- 真实 CANN 8.5.0（目标 Ascend910_9391）、9.0.0 和 9.2（目标 Ascend950PR_9579）
  均完成正式源码构建、链接和 3,292/3,292 图合约测试，无跳过。
- 24/24 主机侧适配器与证据审计回归通过。
- 首轮 8 例 NPU 冒烟为 7/8：固定 T1 输入在 GE 算子编译阶段超时；原始日志保留。
  同一冻结输入在独立进程复测 1/1 通过；随后完整 8 例冒烟复跑 8/8 通过，
  16 张执行图的加载隔离、输入哈希、输出合同和图改写审计全部通过。精度阈值未变。
  完整 759 例设备矩阵尚待完成。
- T1 和 T2/T4 残差冻结用例验证的是保留原图；不能称为这些形态融合精度通过。
- 历史 V2 的 662 例设备结果不作为此次基类迁移的完整验收结果。
- 8.5/9.0 的图合约测试不代表对应版本已完成 NPU 数值或性能验证。

之前 V2 版本在 Ascend950PR_9579、CANN 9.2 的四个构造子图上测得
3.93×、2.52×、4.86×、4.66× 加速；本次基类迁移尚未重测性能，不沿用为当前结论。
性能应通过 msprof 对相同输入的 baseline/fused 设备任务计时，排除预热；
TTK 适配器含编译、子进程和数据搬运的耗时不能替代设备性能。

未提供 JD 业务模型或 dump，整网验收尚未完成；图切分配置仍需标准算子/GE 侧补齐。
