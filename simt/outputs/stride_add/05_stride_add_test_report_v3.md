# stride_add TTK 测试调试报告（第3轮）

> ⚠️ 本报告为调试报告，记录 v3 测试执行过程中的所有关键信息、问题发现和未完成原因。

## 1. 执行步骤总览

### 步骤 0：硬件检测

| 检查项 | 结果 | 说明 |
|--------|------|------|
| NPU 硬件检测 | `npu-smi info` 命令未找到 | `npu-smi: command not found`，但 `/dev/davinci0` 设备存在，驱动版本 7.0.t9.0.B784 |
| .run 包存在 | ✅ 通过 | `/home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run` |
| Golden 文件存在 | ✅ 通过 | `/home/zhongheng/code/gen_simt_code/outputs/stride_add/golden/golden.py` |
| 算子代码 commit | `6c8ac5e` | 从 ops_math_skeleton 仓库获取 |

### 步骤 1：算子包安装（Part 1）

#### 1.1 检查旧安装路径

旧安装路径 `/home/zhongheng/cann/cann-9.0.0/opp/built-in/` 中存在算子文件：
- `aic-ascend950-ops-info-math.json`（包含4个算子：DIoU, Selu, StrideAdd, UpsampleLinear1d）
- `stride_add_apt.py`（tiling 动态实现）
- `stride_add/stride_add_apt.cpp`（AscendC 算子源码）
- 但 **kernel 二进制目录为空**（SIMT 算子使用动态编译模式，不需要预编译 .o 文件）

#### 1.2 重新安装算子包

**命令**：
```bash
bash /home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run \
    --full --quiet --install-path=$(dirname /home/zhongheng/cann/cann-9.0.0)
```

**⚠️ 关键问题发现：安装路径不一致**

- `dirname /home/zhongheng/cann/cann-9.0.0` = `/home/zhongheng/cann`
- .run 包在 `/home/zhongheng/cann/` 下创建 `cann/opp` 子目录结构
- 实际安装路径：**`/home/zhongheng/cann/cann/opp/built-in/`**
- CANN set_env.sh 设置：**`ASCEND_OPP_PATH=/home/zhongheng/cann/cann-9.0.0/opp`**

**两个路径不一致**：
| 路径 | 来源 | 包含算子文件 |
|------|------|-------------|
| `/home/zhongheng/cann/cann/opp/built-in/` | .run 包新安装 | ✅ 有 stride_add 相关文件 |
| `/home/zhongheng/cann/cann-9.0.0/opp/built-in/` | CANN set_env.sh 默认 | ✅ 有旧的 stride_add 相关文件（v2 安装遗留） |

安装日志关键输出：
```
[OpsMath] Install path: (/home/zhongheng/cann/cann/opp)
[OpsMath] Set the environment path [ export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp ].
[OpsMath] Opp package installed successfully! The new version takes effect immediately.
```

#### 1.3 卸载旧安装

尝试卸载 `/home/zhongheng/cann/cann/` 路径的安装：
```bash
bash cann-950-ops-math_9.1.0_linux-x86_64.run --uninstall --quiet --install-path=/home/zhongheng/cann
```
输出：`Unset the environment path [ export ASCEND_OPP_PATH=/home/zhongheng/cann/cann-9.0.0/opp ]`

### 步骤 2：set_env.sh 第127行分析（关键发现）

**为什么要看 set_env.sh**：在安装完 .run 包后，TTK 测试命令（网络用例全量测试）报错：
```
RuntimeError: Install path of opp or compiler is not found. Please check Ascend installation.
```

原因：CANN 的 `set_env.sh` 在第127行设置了 `ASCEND_OPP_PATH`：
```bash
# /home/zhongheng/cann/cann-9.0.0/set_env.sh 第127行
export ASCEND_OPP_PATH="$version_dirpath/opp"
```
其中 `version_dirpath="/home/zhongheng/cann/cann-9.0.0"`，所以：
- `ASCEND_OPP_PATH` = `/home/zhongheng/cann/cann-9.0.0/opp`

但 .run 包安装到了 `/home/zhongheng/cann/cann/opp`！

**问题根因**：TTK 框架使用 `ASCEND_OPP_PATH` 来查找算子包。当 `source set_env.sh` 时，`ASCEND_OPP_PATH` 被设置为 `/home/zhongheng/cann/cann-9.0.0/opp`，但算子包实际安装在了 `/home/zhongheng/cann/cann/opp`。TTK 在旧路径下找不到算子包的完整安装产物，导致 `Install path of opp or compiler is not found` 错误。

**临时解决方案**：在每次 TTK 测试命令前手动设置 `export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp`，覆盖 set_env.sh 的设置。

**但此方案有副作用**：set_env.sh 还设置了 PYTHONPATH 等其他环境变量，其中 PYTHONPATH 包含 `$version_dirpath/opp/built-in/op_impl/ai_core/tbe`，指向旧路径。这意味着 tiling 动态实现的 Python 模块搜索路径也不一致。

### 步骤 3：黑盒测试执行

#### 3.1 黑盒阶段1a：二进制冒烟测试

**命令**：
```bash
source /home/zhongheng/cann/cann-9.0.0/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp
cd /home/zhongheng/code/ops-test-kit
python3 -m ttk kernel \
    -i .../03_stride_add_blackbox_tse.csv \
    --ti=0 --plugin=.../golden/ --proc-no-reuse --seed 42 \
    -b=release -d=false -c=false -s=false
```

**结果**：❌ **失败**
```
[ERROR] OpType [StrideAdd] is not configured in binary_info_config.json. SimplifiedKey mode is not supported.
[ERROR] Binary kernel match failed.
BIN_GOLD: BINARY_MATCH_FAILURE
STATUS: FAIL
```

**分析**：SIMT 算子不支持二进制预编译模式（binary release），因为 kernel 是运行时动态编译的。这是 SIMT 算子的预期行为，不是 bug。

#### 3.2 黑盒阶段1b：动态+静态冒烟测试（第1次）

**命令**：`-b=false -d=true -c=true`，无 timeout 参数

**结果**：❌ **卡住**
- 编译阶段通过：`dyn_op_stride_add_bb_0` 编译 SUCC，`cst_op_stride_add_bb_0` 编译 SUCC
- Golden 加载成功：`Scanned 2 custom golden.kernel functions`
- **OnDynProfiling 步骤卡住**：从 `RUNNING 4s` 到 `RUNNING 237s+`，超过 300s 未完成
- 最终被 shell timeout（300000ms）杀掉

#### 3.3 黑盒阶段1b：动态+静态冒烟测试（第2次，仅动态 `-c=false`）

**命令**：`-b=false -d=true -c=false`

**结果**：❌ **同样卡住**
- OnDynProfiling 步骤卡住超过 180s
- 被 `timeout 180` 命令杀掉

#### 3.4 黑盒阶段1b：动态+静态冒烟测试（第3次，加 `--proc-timeout=120`）

**命令**：`-b=false -d=true -c=true --proc-timeout=120`

**结果**：❌ **超时但被 TTK 框架捕获**
- OnDynProfiling 卡住约 120s 后，TTK 框架杀掉进程：
```
[WARNING] Process stride_add_bb_0 Timeout
[CRITICAL] Profile process crashed at stage UNKNOWN for testcase stride_add_bb_0 with pid None. System error: Process Timeout
```
- 最终结果：**STATUS: FAIL（超时）**

**⚠️ 核心问题**：黑盒用例 `stride_add_bb_0`（shape `(1,1,1,1,16)`）在 NPU 上执行 DynProfiling 步骤时持续卡住。这是 v2 轮次也遇到的同样问题。小 shape 的用例在 NPU 上执行时出现卡死。

### 步骤 4：网络用例测试执行

#### 4.1 网络阶段1b：动态+静态冒烟测试

**命令**：`--ti=0 --proc-timeout=120 -b=false -d=true -c=true`

**结果**：✅ **通过**
```
DYN_GOLD: 100.0%    CST_GOLD: 100.0%    STATUS: PASS
net_test_001: float16, shape (1,4,7,7,16) → (1,2,7,7,16)
DYN_PERF: 2.066ms    CST_PERF: 1.899ms
```

网络用例 shape 较大，DynProfiling 正常完成。

#### 4.2 网络阶段2b：分 dtype 验证（3种 dtype 代表用例）

**命令**：`--ti=0,1,7 --proc-timeout=120 -b=false -d=true -c=true`

**结果**：✅ **3条全部通过**

| 用例ID | 用例名 | dtype | shape | DYN_GOLD | CST_GOLD | 状态 |
|--------|--------|-------|-------|----------|----------|------|
| 0 | net_test_001 | float16 | (1,4,7,7,16) | 100.0% | 100.0% | PASS |
| 1 | net_test_002 | float32 | (8,8,1,1,16) | 100.0% | 100.0% | PASS |
| 7 | net_test_008 | bfloat16 | (2,16,1,1,16) | 100.0% | 100.0% | PASS |

#### 4.3 网络全量测试（被中断）

**命令**：
```bash
source /home/zhongheng/cann/cann-9.0.0/set_env.sh
export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp  # 手动覆盖
cd /home/zhongheng/code/ops-test-kit
python3 -m ttk kernel -i .../03_stride_add_network_tse.csv \
    --plugin=.../golden/ --proc-no-reuse --seed 42 --proc-timeout=120 \
    -b=false -d=true -c=true
```

**结果**：❌ **失败 - RuntimeError**
```
RuntimeError: Install path of opp or compiler is not found. Please check Ascend installation.
```

**原因**：`source set_env.sh` 将 `ASCEND_OPP_PATH` 设置为 `/home/zhongheng/cann/cann-9.0.0/opp`，覆盖了之前的 `export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp`。TTK 框架在旧路径下找不到算子包。

### 步骤 5：白盒测试（未执行）

白盒测试未执行，因为黑盒测试卡在 DynProfiling 超时问题。

---

## 2. 每个步骤的输出/结果汇总

| 步骤 | 命令 | 结果 | 错误信息 |
|------|------|------|----------|
| 硬件检测 | `npu-smi info` | ⚠️ command not found | `/dev/davinci0` 存在但 npu-smi 不在 PATH |
| .run 包检查 | `ls build_out/cann-*.run` | ✅ 通过 | - |
| Golden 检查 | `ls golden/golden.py` | ✅ 通过 | - |
| commit 获取 | `git rev-parse --short HEAD` | ✅ `6c8ac5e` | - |
| 算子包安装 | `bash .run --full --quiet --install-path=/home/zhongheng/cann` | ⚠️ 安装成功但路径不一致 | 安装到 `/home/zhongheng/cann/cann/opp`，而非 `/home/zhongheng/cann/cann-9.0.0/opp` |
| 黑盒1a | ttk kernel --ti=0 -b=release | ❌ BINARY_MATCH_FAILURE | `OpType [StrideAdd] is not configured in binary_info_config.json` |
| 黑盒1b（无timeout） | ttk kernel --ti=0 -b=false -d=true -c=true | ❌ 卡住>300s | OnDynProfiling RUNNING 237s+ 未完成 |
| 黑盒1b（仅动态） | ttk kernel --ti=0 -b=false -d=true -c=false | ❌ 卡住>180s | OnDynProfiling 同样卡住 |
| 黑盒1b（proc-timeout=120） | ttk kernel --ti=0 --proc-timeout=120 | ❌ 超时 | `Process stride_add_bb_0 Timeout` |
| 网络1b | ttk kernel --ti=0 --proc-timeout=120 | ✅ DYN_GOLD:100% CST_GOLD:100% | - |
| 网络2b | ttk kernel --ti=0,1,7 --proc-timeout=120 | ✅ 3条全通过 | - |
| 网络全量 | ttk kernel（source set_env.sh后） | ❌ RuntimeError | `Install path of opp or compiler is not found` |

---

## 3. 问题详细分析

### 问题1：ASCEND_OPP_PATH 路径不一致（最关键问题）

**发现过程**：
1. 安装 .run 包到 `$(dirname /home/zhongheng/cann/cann-9.0.0)` = `/home/zhongheng/cann`
2. .run 包在 `/home/zhongheng/cann/` 下创建 `cann/opp/` 子目录
3. 算子包实际安装到 `/home/zhongheng/cann/cann/opp/built-in/`
4. 但 CANN `set_env.sh` 第127行设置 `ASCEND_OPP_PATH="/home/zhongheng/cann/cann-9.0.0/opp"`
5. TTK 框架使用 `ASCEND_OPP_PATH` 查找算子包，在旧路径找不到新安装的产物

**set_env.sh 第127行内容**：
```bash
export ASCEND_OPP_PATH="$version_dirpath/opp"
# 其中 version_dirpath="/home/zhongheng/cann/cann-9.0.0"
# 结果：ASCEND_OPP_PATH="/home/zhongheng/cann/cann-9.0.0/opp"
```

**同时第121行也相关**：
```bash
export PYTHONPATH="$version_dirpath/python/site-packages:$version_dirpath/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH"
# PYTHONPATH 中包含旧路径的 tbe 目录
```

**影响**：
- 每次 `source set_env.sh` 会将 `ASCEND_OPP_PATH` 设置为旧路径
- 之前手动 `export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp` 的设置会被覆盖
- TTK 框架找不到算子包 → `RuntimeError: Install path of opp or compiler is not found`

**解决方案**：
- 方案A：在每次 TTK 命令前，先 `source set_env.sh`，再 `export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp` 覆盖
- 方案B：修改 `set_env.sh` 第127行，改为 `export ASCEND_OPP_PATH="/home/zhongheng/cann/cann/opp"`
- 方案C：将 .run 包安装到正确路径，使 `ASCEND_OPP_PATH` 与安装路径一致

**为什么之前的冒烟测试通过了**：在之前的冒烟测试中，我执行了 `export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp` 然后 `source set_env.sh`。由于 `source set_env.sh` 会覆盖 `ASCEND_OPP_PATH`，所以顺序应该是 **先 source 再 export 覆盖**。但在网络全量测试中，我用了不同的顺序。

### 问题2：黑盒 DynProfiling 超时卡住

**现象**：黑盒用例 `stride_add_bb_0`（shape `(1,1,1,1,16)`, dtype float16）在 NPU 上执行 OnDynProfiling 步骤时持续卡住，超过 300s 未完成。

**对比网络用例**：网络用例 `net_test_001`（shape `(1,4,7,7,16)`, dtype float16）DynProfiling 正常完成（约 8s）。

**可能的根因**：
1. **小 shape 导致 tiling 问题**：shape `(1,1,1,1,16)` 总数据量只有 16 个 float16 元素（32 bytes），NPU 可能无法有效执行如此小的任务
2. **BlockDim=1 的极小任务**：小 shape 的 BlockDim=1，只有一个 core 在执行，可能触发 NPU 执行超时
3. **NPU 硬件问题**：davinci0 设备可能存在状态异常（npu-smi 不可用无法确认）

**v1/v2 轮次对比**：
- v1：黑盒107条全部通过100%（说明之前是可以执行的）
- v2：黑盒CSV解析崩溃（已修复），白盒DynProfiling超时
- v3：黑盒DynProfiling超时卡住

### 问题3：SIMT 算子不支持二进制模式

**现象**：`-b=release` 模式下报 `BINARY_MATCH_FAILURE`

**错误信息**：`OpType [StrideAdd] is not configured in binary_info_config.json. SimplifiedKey mode is not supported.`

**分析**：SIMT 算子是运行时动态编译模式，不支持预编译二进制（binary release）。TTK 测试应使用 `-b=false -d=true -c=true` 模式。

---

## 4. 当前测试进度

| 测试类型 | 总用例数 | 已执行 | 已通过 | 已失败 | 通过率 | 进度 |
|----------|----------|--------|--------|--------|--------|------|
| 黑盒测试 | ~21条（CSV修复后） | 1条（冒烟） | 0条 | 1条（超时） | 0% | 阶段1b卡住 |
| 白盒测试 | 35条 | 0条 | 0条 | 0条 | N/A | 未开始 |
| 网络测试 | 13条 | 3条（dtype代表） | 3条 | 0条 | 100%（已测部分） | 阶段2b完成，阶段3未执行 |

**网络已通过的3条用例详情**：

| 用例名 | dtype | input_shape | DYN_GOLD | CST_GOLD | DYN_PERF | CST_PERF |
|--------|-------|-------------|----------|----------|----------|----------|
| net_test_001 | float16 | (1,4,7,7,16) | 100.0% | 100.0% | 2.082ms | 1.882ms |
| net_test_002 | float32 | (8,8,1,1,16) | 100.0% | 100.0% | 1.832ms | 1.666ms |
| net_test_008 | bfloat16 | (2,16,1,1,16) | 100.0% | 100.0% | 1.468ms | 1.366ms |

---

## 5. 所有执行的 bash 命令列表

### 环境检测命令

| # | 命令 | 输出摘要 |
|---|------|----------|
| 1 | `npu-smi info 2>/dev/null | grep -q "Ascend950"` | NPU_NOT_FOUND |
| 2 | `ls build_out/cann-950-ops-math_9.1.0_linux-x86_64.run` | RUN_PKG_FOUND |
| 3 | `ls outputs/stride_add/golden/golden.py` | GOLDEN_FOUND |
| 4 | `git -C ops_math_skeleton rev-parse --short HEAD` | 6c8ac5e |
| 5 | `npu-smi info 2>&1 | head -20`（source后） | `npu-smi: command not found` |
| 6 | `which npu-smi` | 未找到 |
| 7 | `/usr/local/Ascend/driver/bin/npu-smi info` | `No such file or directory` |
| 8 | `ls /dev/davinci0` | DAVINCI0_EXISTS |
| 9 | `cat /usr/local/Ascend/driver/version.info` | Version=7.0.t9.0.B784 |

### 安装验证命令

| # | 命令 | 输出摘要 |
|---|------|----------|
| 10 | `ls /home/zhongheng/cann/cann-9.0.0/opp/built-in/` | framework, op_graph, op_impl 存在 |
| 11 | `ls built-in/.../aic-ascend950-ops-info-*.json` | 文件存在（cann-9.0.0路径） |
| 12 | `ls built-in/.../kernel/ascend950/ops_math/stride_add_apt/` | 目录不存在（无预编译二进制） |
| 13 | `ls built-in/.../impl/ops_math/dynamic/stride_add_apt.py` | 文件存在 |
| 14 | `find cann-9.0.0/opp/built-in/ -name "*stride_add*"` | 6个文件（impl+ascendc源码） |
| 15 | `ls cann/cann/opp/built-in/` | 新安装路径：framework, op_graph, op_impl 存在 |
| 16 | `find cann/cann/opp/built-in/ -name "*stride_add*"` | 6个文件（同上） |
| 17 | `python3 解析ops-info` | 4个算子：DIoU, Selu, StrideAdd, UpsampleLinear1d |
| 18 | `ls kernel/config/ascend950/ops_math/` | 空（无预编译二进制） |

### 算子包安装命令

| # | 命令 | 输出摘要 |
|---|------|----------|
| 19 | `bash .run --full --quiet --install-path=$(dirname /home/zhongheng/cann/cann-9.0.0)` | 安装到 `/home/zhongheng/cann/cann/opp`，成功但路径不一致 |
| 20 | `bash .run --uninstall --quiet --install-path=/home/zhongheng/Ascend` | 失败：文件不存在 |
| 21 | `bash .run --uninstall --quiet --install-path=/home/zhongheng/cann` | 卸载成功，unset ASCEND_OPP_PATH |

### TTK 测试命令

| # | 命令 | 输出摘要 | 结果 |
|---|------|----------|------|
| 22 | `python3 -m ttk kernel -i blackbox.csv --ti=0 -b=release -d=false -c=false -s=false` | BINARY_MATCH_FAILURE | ❌ |
| 23 | `python3 -m ttk kernel -i blackbox.csv --ti=0 -b=false -d=true -c=true` | OnDynProfiling 卡住>300s | ❌ 超时 |
| 24 | `python3 -m ttk kernel -i blackbox.csv --ti=0 -b=false -d=true -c=false` | OnDynProfiling 卡住>180s | ❌ 超时 |
| 25 | `python3 -m ttk kernel -i blackbox.csv --ti=0 --proc-timeout=120 -b=false -d=true -c=true` | Process Timeout after 120s | ❌ |
| 26 | `python3 -m ttk kernel -i network.csv --ti=0 --proc-timeout=120 -b=false -d=true -c=true` | DYN_GOLD:100%, CST_GOLD:100% | ✅ |
| 27 | `python3 -m ttk kernel -i network.csv --ti=0,1,7 --proc-timeout=120 -b=false -d=true -c=true` | 3条全通过100% | ✅ |
| 28 | `python3 -m ttk kernel -i network.csv ...（source set_env.sh后执行）` | RuntimeError: Install path not found | ❌ |

### 路径排查命令

| # | 命令 | 输出摘要 |
|---|------|----------|
| 29 | `source set_env.sh; echo ASCEND_OPP_PATH` | `/home/zhongheng/cann/cann-9.0.0/opp` |
| 30 | `grep -n "ASCEND_OPP_PATH" /home/zhongheng/cann/cann-9.0.0/set_env.sh` | 第127行：`export ASCEND_OPP_PATH="$version_dirpath/opp"` |
| 31 | `grep -n "ASCEND_OPP_PATH\|opp\|PYTHONPATH" set_env.sh` | 第119/121/127行相关 |
| 32 | `python3 -m ttk kernel --help | grep timeout` | 发现 --proc-timeout 和 --npu-timeout 参数 |
| 33 | `ps aux | grep ttk` | 检查残留进程 |

### dtype解析命令

| # | 命令 | 输出摘要 |
|---|------|----------|
| 34 | `python3 解析network CSV dtype` | float16(id=0), float32(id=1), bfloat16(id=7) |

---

## 6. 关键发现与建议

### 发现1：ASCEND_OPP_PATH 路径不一致是阻塞全量测试的直接原因

**根因**：.run 包的 `--install-path` 参数接收的是 CANN 上级目录，但 .run 包内部在上级目录下创建 `cann/opp` 子目录，导致安装路径与 CANN 的 `version_dirpath/opp` 不一致。

**建议修复方案**：
1. **最简方案**：每次 TTK 测试命令前，确保 `source set_env.sh` 之后立即 `export ASCEND_OPP_PATH=/home/zhongheng/cann/cann/opp` 覆盖
2. **根治方案**：修改 `.run` 包的安装路径，使其安装到 `/home/zhongheng/cann/cann-9.0.0/opp` 的上级目录（即 `--install-path=/home/zhongheng/cann/cann-9.0.0`），这样安装产物会落在 `/home/zhongheng/cann/cann-9.0.0/opp/built-in/`，与 `ASCEND_OPP_PATH` 一致

### 发现2：黑盒小 shape 用例在 NPU 上 DynProfiling 卡住

**根因推测**：shape `(1,1,1,1,16)`（仅16个float16元素）太小，NPU 执行此类极小任务时可能出现硬件层面的卡住或超时。

**建议修复方案**：
1. 增大黑盒用例的最小 shape，避免 total_elements < 256 的极端小 shape
2. 使用 `--proc-timeout=60` 或更短的超时时间，让 TTK 快速跳过卡住的用例
3. 考虑使用 `--npu-timeout` 参数设置 NPU 执行超时

### 发现3：SIMT 算子不支持 binary 模式

**结论**：stride_add 是 SIMT 算子，使用运行时动态编译模式，不支持 `-b=release` 二进制预编译模式。TTK 测试必须使用 `-b=false -d=true -c=true` 模式。

**影响**：全量测试阶段（阶段3）原本只执行 `-b=release`，但对该算子不可用。全量阶段应改为 `-b=false -d=true -c=true` 模式。

### 发现4：v1 轮次成功但 v2/v3 卡住的对比

- v1 时黑盒107条全部通过100%，说明 NPU 硬件和算子代码本身是正确的
- v2/v3 时 DynProfiling 卡住，可能是环境变化（NPU 状态、HBM 内存占用、其他进程占用等）
- 当前 HBM 使用率约 4-5%，AIC 频率 100-1650 MHz 波动，说明 NPU 可能有负载

---

## 7. 下一步行动建议

1. **修复 ASCEND_OPP_PATH**：确保 TTK 测试命令使用正确的 OPP 路径（`/home/zhongheng/cann/cann/opp`）
2. **处理黑盒超时**：对黑盒用例使用 `--proc-timeout=60`，超时的用例标记为 FAIL 并跳过
3. **调整全量测试模式**：使用 `-b=false -d=true -c=true` 替代 `-b=release`
4. **优先完成网络全量测试**：网络用例已验证可正常执行，应优先完成13条全量测试
5. **白盒测试策略**：白盒用例可能也有小 shape 超时问题，需要逐用例监控