# tune_base_mn.py 调优工具说明

对 `conv3d_backprop_filter_v2`（dw，arch35）的 tiling 参数 **baseM/baseN** 做黑盒调优：
在上下限约束内搜索使指定用例 duration 最小的组合。每次评估 = 真实跑一次 NPU 用例。

---

## 一、原理

### 1. 参数注入（env 模式，核心机制）

```
baseM/baseN 由 host tiling（libophost_nn.so 的 InitBaseBlock）每次算子执行时现算
  → case-optimization 分支在函数开头安了 getenv 读取器：
     TUNER_BASE_M / TUNER_BASE_N 都设置且非空时强制取值
     （复刻原函数尾部的 dbL0C 判定 + GetBaseK 联动后提前 return，依赖参数保持一致）
  → 未设置 = 原逻辑，零影响
```

环境变量是**进程树广播信道**：`TUNER_BASE_M=16 python3 xrunfk.py ...` 沿
`bash → xrunfk → 测试进程 → so` 一路继承，框架层零侵入。
因此 **build 一次，全部候选复用**（省掉 N-1 次 × T_build）。

### 2. 候选空间（从 Excel 用例行自动解析）

```
mValue = ⌈cout/16⌉×16              nValue = kh·kw×⌈ci/16⌉×16
baseM ∈ {16 的倍数, 16 ≤ baseM ≤ min(cout, m_grid_max=320)}     （不得超过 cout）
baseN ∈ {hkwk·16 的整数倍, hkwk·16 ≤ baseN ≤ min(nValue, n_grid_max=1024, L0B/(dtype_bytes×2×16))}
        上限是 baseK≥16 的 L0B 反推约束（GetBaseK: L0B/(baseN·dtype·DB)≥16），
        fp16/bf16(2B) 下 = 65536/(2×2×16) = 1024；fp32(4B) 下 = 512
        ——默认从 hkwk·16 起步，天然排除子行档位（kernel N 轴以 hkwk×C0 完整行为
        装载/编址/搬出的公共单位，见"四、限制"第 2 条）
L0C 硬过滤: baseM·baseN·c_dtype_bytes ≤ l0c_size
        （单 tile 的 C 必须整体装进 L0C，超限直接 NPUFail；
          fp32 出口 + 256KB L0C → baseM·baseN ≤ 65536）
剪枝: m_cands_override / n_cands_override 直接指定候选列表
```

每候选算参考指标（与 tiling 代码同公式）：

| 指标 | 公式 | 含义 |
|------|------|------|
| mCnt/nCnt | ⌈mValue/singleCoreM⌉, ⌈nValue/singleCoreN⌉ | MN 分块数（singleCoreM=baseM，singleCoreN=max(⌊bn/(hkwk·16)⌋,1)·hkwk·16） |
| totalCnt | mCnt×nCnt×kd×realGroup | MN 并行块总数 |
| coreStreamK | ⌊core_num/(totalCnt % core_num)⌋（尾轮块数为 0 或 >半核 → 0） | 每个尾轮块的 K 切分数 |
| usedCoreNum | core_num | 恒等于核数 |
| util | 尾波利用率 | grid 排序依据（热点优先） |

### 3. 搜索策略

| 模式 | 说明 |
|------|------|
| auto（默认） | 空间 ≤ max_grid(64) → 全网格；否则 TPE（需 `pip3 install optuna`） |
| grid | util 降序 + host 默认值优先（中断也有价值） |
| coord | 坐标下降（零依赖备选） |
| tpe | optuna TPESampler，host 默认值 warm start |

两阶段协议：`--reps 1` 粗扫全空间 → 不带参数重跑自动对 top 补 `--reps 3` 精测
（缓存按 valid_reps 判断，只补测不足的）。

### 4. 执行协议（每轮 rep，严格串行）

```
① [clean] rm -rf result/*          ← 屏障1：清空结果目录，之后出现的文件必属本轮
② 阻塞执行 npu_off                 ← run_shell 流式输出 + 等进程树退出
③ 轮询等 result csv 出现            ← ≤csv_wait_sec(60s) 容忍晚写，+2s 防半行
④ 读 duration（匹配 case_name 的最后一行）
⑤ [clean] rm -rf result/*          ← 屏障2：读后清空
⑥ 落盘 tuning_result.csv 一行      ← 失败/无产出记 inf，不炸流程
```

### 5. 可观测性

- 全程 tee 到 **tune.log**（脚本同目录，`tail -f` 实时看）
- 每候选头行：`== [k/N] baseM=.. baseN=.. | best xx @ (..) | Xmin elapsed, ETA ~Ymin`
- 命令输出逐行实时打印；超时分治：run 900s / build 3600s（静默计时，长编译不误杀）

---

## 二、使用方法

### 配置（scripts/tools/tuning_config.json，一次）

| 键 | 说明 |
|----|------|
| repo_root / aclnn_root | 代码仓 / aclnn 测试根目录 |
| case_name | 目标用例行名（Excel 定位 + duration 过滤键，**必须一字不差**） |
| create_json_case_name | json 生成范围（推荐填成同 case_name 做单用例隔离；空 = 全量生成） |
| m_grid_max / n_grid_max | 穷举网格上限（baseM 侧 320；baseN 侧 1024，且受 L0B 公式再压） |
| c_dtype_bytes | y 输出 dtype 字节数（0=按 y_dtype 自动解析；L0C 硬过滤用） |
| core_num | 实际 AI 核数（只影响参考指标） |
| m_cands_override / n_cands_override / reps / mode / csv_wait_sec / clean_cmd | 可选 |

### 命令

```bash
# 预检查（打印空间/热点/命令，不执行）
python3 scripts/tools/tune_base_mn.py --dry-run

# 首跑 / 源码或 so 变更后（含一次 build+部署）
python3 scripts/tools/tune_base_mn.py --reps 1

# 后续重跑（so 未变，跳过 build）
python3 scripts/tools/tune_base_mn.py --reps 1 --skip-build

# 精测 top（自动只补 valid_reps<3 的候选）
python3 scripts/tools/tune_base_mn.py --skip-build

# 中断续跑：直接重跑（tuning_result.csv 缓存自动跳过已测点）
# 清空重来：rm -f tuning_result.csv
# 看排行：sort -t, -k6 -g tuning_result.csv | head
```

### 首轮验收标准

1. 前两个候选 duration **不同**（相同 = env 未生效，见"四"）
2. plog `grep -a "api tiling"` 应见 `baseM: <注入值>`
3. 原始 result csv 最后一行与 tuning_result.csv 记录一致

---

## 三、结果格式

`tuning_result.csv`（脚本同目录，追加式）：

```
baseM,baseN,totalCnt,coreStreamK,usedCoreNum,duration,valid_reps
176,64,8,8,64,0.0312,3
```

---

## 四、前提与限制（重要，均为实测教训）

1. **路由前提**：env 钩子只对走 **Conv3DBackpropFilterV2** tiling 的用例生效
   （aclnn 入口按 stride 元素数分流：3 元素 → V2；2 元素 → legacy v1）。
   2D net case 需改造为 D=1 的 3D 等价用例，或在已验证 env 生效的环境上跑
   （判据：不同 baseN 产生不同结果）。
2. **baseN 只能取 hkwk·16 的整数倍（实证约束）**：本用例家族（hkwk=4）唯一安全档 = 64。
   bn < hkwk·16 时：L1 装载按完整窗口行（hkwk×16）交付、输出侧重排按 C0 行口径
   编址，中间各级算术脱节 → kernel 死锁（START RUN CASE 后无输出，无报错）。
   同机对照实验：64 跑通、16 挂死；32/48 同机理推断亦挂（未实测）。
   脚本默认只生成 hkwk·16 倍数的候选；要冒险探子行档位用 n_cands_override
   显式指定（run_timeout 900s 兜底，坏点记 inf 不炸全局）。
3. **合法值域（穷举网格全覆盖）**：baseM 为 16 的倍数、≤min(cout, 320)；
    baseN 为 hkwk·16 倍数、≤min(nValue, 1024, L0B/(dtype·2·16))（fp16 下上限=1024）；
    组合还需过 L0C 硬过滤 baseM·baseN·c_dtype_bytes ≤ l0c_size（fp32 出口 → ≤65536）。
4. 首次 npu_off 可能有 JIT 二进制编译长静默（数分钟），属正常，勿误判挂死。
5. 依赖：openpyxl（读 Excel）；optuna 可选（仅 TPE 模式）。
6. `--skip-build` 前提：部署的 so 确实带钩子（case-optimization 分支构建部署过）。

---

## 五、产物位置

| 文件 | 位置 |
|------|------|
| 脚本 / 配置 / 本说明 | 仓内 `scripts/tools/`（case-optimization 分支） |
| tuning_result.csv / tune.log | 运行时脚本同目录 |
| 原始结果 | `<aclnn_root>/result/aclnn_result/aclnnConvolutionBackward_result.csv`（每轮被清空重建） |

---

## 六、附：host 原生 tiling 公式速查

```
baseM = mValue>256 ? ⌈(mValue/⌈mValue/256⌉)/16⌉·16 : ⌈mValue/16⌉·16
baseN = nValue>256 ? ⌈(nValue/⌈nValue/256⌉)/16⌉·16 : ⌈nValue/16⌉·16
        （随后 hkwk 对齐 + l1Cin1 两步向下截断）
baseK = min(⌊L0A/(baseM·dtype·2)⌋·16, ⌊L0B/(baseN·dtype·2)⌋·16)，再受 kValue/splitWo 约束
例（cout=1408, ci=4, khkw=4）: host 默认 baseM=240, baseN=64, baseK=64
```
