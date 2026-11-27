# DynamicBlockMxQuant 增量开发 STATE

## 任务
1. 新增 `scale_alg=1`（FP8 only，cuBLAS ceil 语义，与 DynamicMxQuant 对齐，不加 max_low_bound）
2. 所有 scale_alg 支持 FP32 输入（dst 四种，对齐 DynamicMxQuant 的 dtype 矩阵）
3. `scale_alg=2` 时 FP16/FP32 按 FP32 计算，BF16 保持 BF16
4. 附带修正：`AutoTiling` 的 `delta` 在 `C%n==0` 分支改为 `* colNormalBlock`，补 `allTiling.empty()` 保护

## 环境
- 目标：Ascend950 / dav-3510（arch35）；CANN `/home/p00940163/Ascend-NvFp4/cann-9.3.0`
- 无 NPU 设备：真机 ST 未执行；用 op_host UT + op_kernel UT(CPU debug 仿真) + bisheng 内核编译 + Python golden 校验替代

## 实现摘要
| 层 | 文件 | 变更 |
|---|---|---|
| 模板 key | `op_kernel/arch35/dynamic_block_mx_quant_struct.h` | 追加 `TPL_SCALE_ALG_1`（列表 `{0,2,1}`，alg0/2 key 保持 0..2/8..10，alg1 = 16..18） |
| kernel | `..._base.h` | 新增 `ComputeScaleFp32`（alg0 fp32 / alg1 全 dtype / alg2 fp16+fp32），alg1/alg2 的 S 与 ceil 判定严格照 `dynamic_mx_quant` 的 `ComputeScaleCeilAlg`（乘 1/Amax(DType)、正规 man>0 / 非正规 man>2^22 进位、`S==0` 视为零块）；`ComputeY1ToFP4/FP8` 增加 fp32 分支；`oneBlockCountB16_` 固定 32；reciprocal buffer 按 `uint16` 分配；bf16↔fp32 cast helper（规避 g++ ICE）；新增常量加 `DBMQ_` 前缀 |
| OpDef | `op_host/..._def.cpp` | x 增加 DT_FLOAT（8→12 组合，fp32 追加在末尾） |
| tiling | `op_host/..._tiling.cpp` | x 允许 fp32；scale_alg ∈{0,1,2} 与 dst 的合法性矩阵；SplitCore 按 dtype 字节数算 UB + `max(1,...)` 兜底；AutoTiling delta 修正 + empty 检查 |
| 配置 | `op_host/config/ascend{350,950,960dt,960pr}/*.json` | 各补 4 条 fp32（8→12），4 份一致 |
| 原型/文档 | `op_graph/*_proto.h`、`README*`、`docs/aclnnDynamicBlockMxQuant*.md` | x dtype、scale_alg 取值、alg=1 公式、fp32 精度说明 |
| 测试 | `tests/assets/golden.py` | alg1 分支；alg2 按输入 dtype 分支（bf16 位域 / fp16+fp32 fp32 精度）；fp32 alg0 指数逐位提取 |
| 测试 | `tests/st/arch35/*.csv` | 8 → 18 条（fp32 × 4 dst × alg、alg1 × 3 dtype、fp16 alg2 回归、3D） |
| 测试 | `tests/ut/op_host/*tiling.cpp` | 新增 fp32×alg0/alg1、fp16×alg1 正向用例 + alg1×fp4 负向；原 fp32 负向改为 int32 |
| 测试 | `tests/ut/op_kernel/*` | 新增 5 个数值用例（fp32 alg0/alg1/alg2、fp16 alg2、bf16 alg2、dstTypeMax=7），直接实例化 Base 模板 |

## 验证结果
| 项 | 结果 |
|---|---|
| op_host UT（tiling + infershape） | **39/39 PASS** |
| op_kernel UT（CPU debug，含 6 个数值用例） | **10/10 PASS** |
| bisheng kernel bin（ascend950，12 dtype × 9 key） | **SUCCESS** |
| bisheng kernel bin（ascend350） | **SUCCESS** |
| golden 定点校验（14 组，含 fp16/bf16 判别点） | **ALL OK** |
| kernel 公式 vs 数学 ceil（800k 随机 + 160 边界） | **0 mismatch** |
| **TTK 真机 ST（Ascend950DT）** | **18/18 逐字节一致**（device 3 默认 seed、device 3 seed=42、device 5 各跑一轮全通过） |
| 自建 ctypes 直调 ST | 常规 15 例 + 边界 15 例（全零 / inf+nan / 次正规 / 1e38 极值）全通过 |
| 真机 ST 覆盖 | fp16/bf16/fp32 × alg0/1/2 × 4 dst；dstTypeMax 0/6/7；64×64/128×256/200×96/256×512/512×640/33×65(奇数)/20×40(行<32)/3D；全零 / inf+nan / 次正规 / 1e38 极值 |

## 第二轮增量（max_low_bound + tilingKey 顺序化）
| 层 | 文件 | 变更 |
|---|---|---|
| 属性 | `op_graph/*_proto.h`、`op_host/*_def.cpp` | 新增 `max_low_bound`（`.Version(2)` → 生成 `aclnnDynamicBlockMxQuantV2`，V1 不变） |
| 配置 | `op_host/config/ascend*/*_binary.json` | 每个 op_list 的 attrs 补 `max_low_bound`（float），否则 opbuild 按字符串处理导致编译失败 |
| tiling | `op_host/*_tiling.{h,cpp}` | 新增 `maxLowBound` 字段/索引；nullptr 时保持默认 0；校验"仅 alg=1 可非 0"、"非负有限" |
| tilingData | `op_kernel/arch35/*_tilingdata.h` | 新增 `float maxLowBound`（sizeof 仍 272B） |
| kernel | `..._base.h` | alg=1 分支：先用原始 amax 算 zeroMask，再 `Maxs(acc0, maxLowBound_)`（照 DynamicMxQuant 顺序） |
| tilingKey | `op_kernel/arch35/*_struct.h` | scaleAlg 列表改顺序 `{0,1,2}`：alg1=8..10、alg2=16..18（与之前互换） |
| 测试 | `tests/assets/golden.py` | `max_low_bound` 参数 + 钳位（全零块不钳位）；`tests/st/arch35/*.csv` 21 条（+3 条 low_bound）；op_host UT +4 例、op_kernel UT +1 例 |
| 文档 | `docs/aclnnDynamicBlockMxQuantV2{,_en}.md`、`README*`、`op_graph/*_proto.h` 注释 | V2 接口文档、参数表、公式 |

验证：op_host UT **43/43**、op_kernel UT **11/11**、TTK **21/21**（device 5 默认 seed、device 1 seed=7 两轮）、
自建 ctypes ST 15/15、`aclnnDynamicBlockMxQuantV2` ctypes 直调端到端通过（max_low_bound=0/0.5 均与 golden 一致）。

## 死代码清理（纯删除）
见 `troubleshooting.md` 第 8 条。base.h -52 行、tiling.cpp -13 行、def.cpp -1 行，0 新增。
回归：op_host UT 43/43、op_kernel UT 11/11、TTK 21/21（两卡两种子）、ctypes ST 15/15，与清理前一致。

## 泛化 ST（331 条，含大 shape）
新增 `tests/st/arch35/ttk_kernel_dynamic_block_mx_quant_general.csv`：21 个 (x×y×alg) 三元组全覆盖、
28 种形状（纳米/小于块/对齐/非对齐/大 shape/细长/3D）、18 种值域（正常/单向/全零/极值/次正规）+14 条关键点用例。
新增 14 条几千×几千大 shape（4M~25M 元素，对齐/非对齐/3D/次正规/±1e10）。
TTK：常规 317 条两轮全通过（device5 默认种子、device1 seed=2026）；
大 shape 14/14 通过（kernel 11~91µs）；全量 331/331 通过，matched_ratio 全 1.000000、
fp4 走 binary_equal 逐字节相等。生成器与结果留档在 `docs/dev/st/`。

## rebase 到最新 upstream/master（解冲突）
上游 `cann/ops-nn` 有两个文档质量整改提交改过 `docs/aclnnDynamicBlockMxQuant.md`：
`a7d5c7ee9c`（```Cpp → ```cpp）、`82aa56b9aa`（目的数据类型→目标数据类型、冒号/句号）。
rebase 后自动合并（改动行不重叠），我们的改动零丢失，仅该文件带入上游 5 处整改。
rebase 后重新验证：op_host UT 43/43、op_kernel UT 11/11、打包成功、
TTK 全量 331/331 通过（matched_ratio 全 1.000000）。强推 `dd9b17adc5 -> 442ad309f0`。

## 阶段
- [x] 0 准备 / [x] 1 STATE / [x] 2 可编译基线 / [x] 3 定义 / [x] 4 设计（含确定性校验）/ [x] 5 测试套件
- [x] 6 实现（三批增量 + tiling 修正）/ [x] 7 验证（可执行项全部通过）/ [x] 7.5 test_gate=off（跳过）/ [x] 8 收尾
