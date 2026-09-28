# M=1 专项调研：GEMV、A全载和小N/大K切分

结论：950 支持 MX GEMV，但本轮尚未找到可替换 v4、使主网络 M=1 稳定不退化的方案。没有修改或重新提交 v4 生产代码。GEMV、小N大K、A全载的原型和实验数据仅作进一步优化依据。

## 1. 原有未达标表现与本轮复核

原 v4 主网络 M=1 的六轮专项差值平均为 +1.497 µs；最新原 v4 三轮平均为 +2.095 µs。见 ../v4/REPORT_950PR.md。不能选取全量批次里的有利结果覆盖专项回退。

本轮正常 torch_npu API 使用 7 个重点输入常驻、每例 30 次预热和 300 个设备 Task 样本。下表均相对各自夹测的 CMCT；不同实验的 CMCT 绝对时间不同，不可直接跨行相减来推断两个候选间的收益。

| 方案 | 轮数 | CMCT µs | 候选 µs | 差值 µs |
|---|---:|---:|---:|---:|
| v4 | 2 | 57.007 | 59.165 | +2.158 |
| gemv | 2 | 57.007 | 59.184 | +2.177 |
| N64 diagnostic | 3 | 55.354 | 60.520 | +5.167 |
| GEMV + full A | 2 | 54.772 | 57.500 | +2.727 |

这些正常 API 运行的精度均通过；候选完整输出与同 seed 的 CMCT 完全相等。M=1 原型均未通过性能验收。M16 的 GEMV 包也出现跨进程波动，不能宣称对其它 M 全无影响。

## 2. GEMV 能力与实测

官方文档确认 MxMatmul 可通过 A/scaleA 的 VECTOR 格式启用 GEMV；A 和 scaleA 不转置且来自 GM。低层实现使用 MX MMAD 的 disable_gemv=false。现有 v4 的 tile_trait.h 明确为 true。

- [华为：矩阵向量乘](https://www.hiascend.com/document/detail/zh/canncommercial/900/programug/Ascendcopdevg/atlas_ascendc_10_10019.html)
- [华为：MxMatmul 场景](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_10029.html)
- [Ascend C：GEMV 数据布局](https://asc.gitcode.com/api/SIMD-API/c_api/cube_compute/mmad_compute_key_features/GEMV.html)

原型保留 W4→FP8 转换、B/scaleB、SWAT、L0C 和 Fixpipe。A 改成连续向量；scaleA 按实际 MMAD 的 K 粒度分段，每段起点32B对齐。GM搬运步长是块头到块头的字节距离。完整 K64 对齐条件避免复用原 NZ A 的尾部清零逻辑。不能只把 GEMV 开关改为 false。

同地址 v4/GEMV/v4 对照（每段300样本）结果：

| 用例 | v4 µs | GEMV µs | 延迟变化 |
|---|---:|---:|---:|
| EX01 | 6.753 | 7.034 | +4.16% |
| EX02 | 4.416 | 4.168 | -5.61% |
| EX03 | 5.623 | 5.646 | +0.42% |
| MAIN01 | 45.393 | 49.030 | +8.01% |

EX02 的 -5.6% 是单轮局部正例，尚不足以建立可泛化选择规则。EX01/EX03 和大 KN 不支持“所有 M=1 开启 GEMV”。

## 3. 已确认的瓶颈证据与未确认的原因

MAIN01 的 A 只有7 KiB，packed B 为126 MiB，scaleB 为7.875 MiB。B+scaleB=133.875 MiB，超过 PR 的128 MiB L2。GEMV 不减少这部分权重流量，也不消除 W4 解包和 AIV→AIC 的交接。M=1 的 SWAT 没有多行 M 之间的 B 复用机会。

同地址 Level1 代表性计数：普通 v4→GEMV 的 AIC MTE1 约35.19→35.09 µs、MAC约24.11→24.37 µs，未出现实质下降；AIC MTE2约20.85→23.43 µs、Scalar约20.92→22.45 µs。说明本原型节省A补齐搬运的收益没有转化成主网络流水收益。各流水可以重叠，计数不能相加解释Task时间。

同一形状在直接kernel桥接和普通API七用例常驻下的绝对时间、候选排序不同。这说明运行上下文是未建模的重要条件。尚未采集物理地址/缓存计数来闭环证明原因，不能断言是L2组冲突，也不能把差异全部叫作随机噪声。编译信息的PR带宽/L2读数沿用此前已核对的数据；本轮没有发现新的错误读数。

## 4. 搜索范围和评分的具体问题

补测了18个合法的窄N/大K或缓存控制候选。N64/K512/KL1024/scaleKL7168、L1/UB=4/4在同地址三轮中相对v4分别变化：-9.11%, -9.29%, -7.57%。将两侧weight缓存前缀统一为3072，收益依旧存在。所有完整输出等于v4。

现行 GetBaseNCandidates 虽包含 L0 容量边界，但 CollectBasicBlocks 的轮数预算随后会过滤掉18个N任务/核的N64候选。评分也明显不匹配该同地址实验：

| 模型项（cycle估计，非硬件测量） | v4 N256/K128/KL256 | N64/K512/KL1024 |
|---|---:|---:|
| 每核最大N任务数 | 5 | 18 |
| 每核KL阶段数 | 140 | 126 |
| memory | 100490 | 107567 |
| fillDrain | 13915 | 52026 |
| 总分 | 119277 | 165641 |

模型按N任务数叠加1536-cycle转换开销，并累加首轮搬运开销；本原型保持跨N任务的L1/UB环形buffer。将这些首尾项全部视作串行暴露开销，是需要进一步校准的模型假设。详见 results/model_diagnostics/model.log。

但该候选正常API三轮比CMCT慢5.167 µs，不能因为直接桥接快就合入。实验包和直接桥接的30个tiling字段以及SWAT排布已逐一相等验证（results/manual_n64/tiling_equality.json）。扩大搜索范围本身不能保证验收收益；评分还要覆盖实际调用上下文。

代表性N64流水计数显示：AIV MTE2约42.78→37.95 µs，而AIC Scalar约21.00→33.15 µs、Fixpipe约5.46→18.76 µs。PR的受限HBM带宽下能隐藏的开销，在DT上可能成为限制，不能推广PR的窄N最优结果。

## 5. A全载实验

在GEMV原型上，把A放入第一L1半区原先已经预留的A空间，每个核仅加载一次、供后续N任务复用。B及scale窗口地址不变。仅在K+512B不超过该空间时启用，额外512B保护Load2D末尾的整块读取。

完整输出仍正确；同地址MAIN01仍比v4慢约7.37%，正常API结果见第一节。因此也未合入。最后版本额外检查了EX01～EX03的全部输出列。

## 6. 后续优化应如何收敛

1. 首先建立CMCT/v4候选在同一输入存储、相同调用上下文中的归因测试，并覆盖单用例/七用例常驻及cache热态，结合实际L2/GM流量计数。正常API夹测仍是验收依据。
2. M=1搜索保留满足资源约束的小N大K候选，但将N任务数与KL交接次数分开建模；按实际跨N预取/输出依赖计算暴露首尾开销，不能简单把波数上限调大就完成修改。
3. 优先优化W4读取、解包、UB→L1交接和实际关键路径；GEMV仅保留为可选择分支候选，小N正例需要更多形状验证。避免给MAIN01硬编码N64，也不全局启用GEMV。
4. DT带宽高于PR，缓存容量也应读取实际SKU。分别核对MTE2下降后Scalar/MTE1/Fixpipe是否成为瓶颈。没有DT实测时不宣布DT达标。

原576个decode_perf用例实际M取4/64/128/1024，不含M=1；583项中只有MAIN01为M=1。本轮增加EX01～EX03，不把原576平均达标等同于M=1泛化达标。

## 7. 复现与数据边界

参见README.md、summary.json、provenance.json。普通API脚本在../v4，scripts/保留本机实验生成器与计时脚本（含机器绝对路径）；原始环境和桥接实现位于README列出的工作目录。补丁仅用于复现独立实验，未推送、未修改update v4提交。

仅验证950PR、NZ转置weight、无bias、BF16；未验证FP16的GEMV分支、ND/bias分支或950DT。性能原型未合入，因此没有重跑未受影响的576项并冒充新版本验收。
