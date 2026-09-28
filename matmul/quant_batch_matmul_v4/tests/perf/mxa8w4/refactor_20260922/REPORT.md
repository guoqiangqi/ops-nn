# MXA8W4 SWAT solver / helper 整理

基线为 ops-nn `54f19f192`，ops-tensor 保持 `d759c02d24ec8992c514229524431cff94fff5cd`。本次仅整理职责、补充注释，不调整模型参数、候选边界、搜索顺序、浮点表达式或 kernel。

## 代码职责

| 组件 | 职责 |
|---|---|
| `WeightQuantMxSwatTilingSolver` | 输入校验、当前 tiling 状态、SWAT 排布/尾块、L0/L1/UB 容量规则、cache policy、120字节 tiling 输出 |
| `WeightQuantMxSwatTilingHelper` | 数据流瓶颈模型、正向基本块、各核实际工作量、流水开销评分、候选比较、KL1/scaleKL1及独立buffer搜索、基本块遍历及fallback决策 |

`Solve()` 完成 `Init()` 和 layout/bias 初始化后，在栈上创建 helper，调用 `SelectTiling()`，最后序列化结果。helper 的生命周期限于本次调用；它通过一个 solver 引用使用相同的资源/排布规则，模型和候选类型只存在于 helper。没有增加虚函数、动态分配的接口对象或第二份可变 tiling 状态。

主流程：`InitDataflowModel → CalcBasicBlock → SWAT排布 → SelectResources → SearchBasicBlocks → fallback/提交选中配置`。ND/大网格原路径保持。solver 实现由1768行降至700行；辅助类的函数注释说明输入依赖、资源副作用、估计量单位及同分比较规则。

保留既有的浮点运算顺序，尤其不将总搬运量、critical-core工作量或逐片段代价互换。`GetCandidateScore` 保留不同producer/consumer的重叠和启动成本分支，M1 cache service修正的适用范围仍是NZ、无bias。KL1、scale窗口、buffer的枚举顺序和同分规则也保持不变。

## 行为核对

- 对迁出的16个函数，去除注释、所有者前缀和只读局部引用后，函数体逐一一致。见 `extraction_audit.json`。
- 5679条记录 = PR2400 + DT2400 + DT256 + 原始583 + 前次新增40条；存在重复形状，不宣称5679个唯一形状。
- PR：32核，HBM992/L23200 B/cycle，L2 128MiB；DT_9582：32核，2560/3200，128MiB；DT_9583：32核，2240/3200，112MiB。
- 三个平台配置各5679条的**完整probe记录相同**：tiling所有字节、score、command数、逐核排布、资源结果。所有记录资源合法、M/N覆盖完整、AIC/AIV一致。DT属于CPU静态验证，并非DT新设备测量。
- 35项原生C++单测通过；新增复用同一solver、交替PR/DT速率及ND/NZ、bias、不同shape的测试，检查每次helper会话之间无残留状态。
- 标准CMake host目标成功编译、链接；项目原有 `op_tiling/*.cpp` 递归收集已包含新增helper，无需额外构建开关。

完整矩阵输出保存在 `/home/s00940320/mxa8w4_refactor_20260922/{baseline,candidate}/*.jsonl`，记录数、位置和SHA256见 `matrix_manifest.json`。`compare_all.py`、`build_checks.py` 等保存当时本机验证脚本和路径，依赖该工作区已有的CPU调度stub；不是跨机器独立安装脚本。

## Host求解耗时

单独计时公开 `Solve()`，不包含probe输出、调度覆盖检查或kernel执行。固定同一CPU，5679条/轮，按 `before→after→after→before` 重复3组，共12轮，校验输出checksum相同。

| 指标 | 重构前 | 重构后 | 变化 |
|---|---:|---:|---:|
| 每轮总时长均值 | 16.990秒 | 17.248秒 | +1.51% |
| 每轮总时长中位数 | 16.829秒 | 17.248秒 | +2.49% |

单轮存在数个百分点波动；上述结果不能宣称host耗时严格零变化，也未证明存在稳定退化。完整逐例计时和每轮结果在 `host_timing/`。未以减少候选或降低精度换取host耗时。

## 标准包及设备验证

重构前使用上次已验收的 `single_row_service/package`。重构后沿用同一完整包，仅替换标准CMake生成的host tiling库。逐文件核对仅host so及其symlink不同，所有kernel对象、opapi均相同；见 `package_manifest.json`。

20例覆盖7个重点、decode/prefill、ND/NZ、bias、fp16/bf16及高K窄N。按 `before→after→before→after→before` 交错，所有输入和种子相同，每例30次预热+5×40个计时Task；首次baseline用CPU全M/全K、采样N校验，后续均比较全输出。每个after与相邻两次before均值比较，两组结果再取均值。

20例全部准确性通过：23000个原始Task、20000个计时Task。配对总耗时变化 **+0.180%**，最差绝对差值 **+2.543 us**。`device/` 保存逐例结果、原始Task和独立均值/输入/so审计。

| 主网络 | 20例上下文 before | after | 差值 us |
|---|---:|---:|---:|
| original583__MAIN01 | 52.708 | 54.917 | +2.209 |
| original583__MAIN16 | 56.982 | 55.041 | -1.941 |
| original583__MAIN64 | 65.976 | 65.891 | -0.085 |

M=1在该上下文出现+2.209 us，因此进一步读取标准包实机debug日志，确认前后均为 `16/256/128, KL256, scaleKL7168, 4/4 buffer, cacheK5120`，其余SWAT字段也相同（`device_tiling_comparison.json`）。日志验证与计时分开运行，计时未打开debug。

随后仅对三个主网络反向交错 `after→before→after→before→after`，每例预热100次、5×60个计时Task，共6000个原始Task/4500个计时Task，全部准确性通过：

| 主网络 | before | after | 差值 us |
|---|---:|---:|---:|
| original583__MAIN01 | 51.405 | 47.968 | -3.438 |
| original583__MAIN16 | 55.291 | 56.754 | +1.463 |
| original583__MAIN64 | 65.730 | 65.580 | -0.151 |

反序集合总差值 **-1.232%**，M=1差异反转为-3.438 us；M=16也出现方向相反的差异。相同kernel、相同实际tiling以及不同测试顺序的结果，未显示稳定的设备性能回退。不能将反序的加速作为重构收益，也不能承诺任意缓存上下文下测量值严格不变。两组均完整保留。

## 交付及后续修改边界

- 常量与对齐运算集中在 `quant_batch_matmul_v4_weight_quant_mx_swat_tiling_common.h`，避免SWAT资源规则和评分使用不同物理边界。经验流水系数仍仅位于helper实现中。
- 标准包目录：`/home/s00940320/mxa8w4_refactor_20260922/candidate/package`；vendor目录压缩包：`/home/s00940320/mxa8w4_refactor_20260922/custom_nn_refactor.tar.gz`。
- 后续调模型/搜索主要修改helper；调实际容量、划窗/尾块、tiling ABI主要修改solver。共享物理常量改common，并核对ops-tensor的scheduler/kernel。
- 在已有custom构建配置下先运行CMake configure，使原有递归源文件收集看到新增helper.cpp，再构建host或完整custom包。
- 本次无新的950DT实机计时，仅提供两组DT参数下的完整等价性证明；不更新此前优化的性能验收结论。

共享常量抽取后已重新运行三组5679条对比及35项单测；重新链接的host库SHA256仍为 `09bb4fb8f612c90847d17154ebcd2c1468ac365bb1ce5efc4da9aed8f7a7cd11`，与设备计时使用的库完全相同。最终源码哈希、包哈希见 `package_manifest.json`。
