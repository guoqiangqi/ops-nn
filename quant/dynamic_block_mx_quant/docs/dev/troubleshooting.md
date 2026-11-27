# 增量开发问题记录

## 1. CPU-debug 构建 g++ ICE（Reg::Cast 实例化）
- 现象：`g++ 12.3` 在 CPU-debug（tikicpulib）编译 `ComputeY1ToFP4<float, fp4x2_e2m1_t>` 时
  `internal compiler error: in tsubst, at cp/pt.cc:15902`；bisheng（dav-3510）编译正常。
- 根因：CastTrait 写成**函数内 `static constexpr`**（在模板函数里反复实例化）触发了 gcc 的 tsubst ICE。
- 最终处理：把 `CastTrait` 提升为 **namespace 作用域的 `constexpr` 常量**
  （`DBMQ_CAST_BF16_TO_FP32` / `DBMQ_CAST_FP32_TO_BF16`），调用处直接写 `Reg::Cast<...>`，
  不再包 helper 函数。CPU-debug 与 bisheng 均正常编译。
- 预防：CastTrait 一律定义在 namespace 作用域或类内 `static constexpr`，不要写在函数体内。

## 2. 常量名与 CPU-debug 头文件宏冲突
- 现象：`constexpr uint32_t FP32_MAN_MASK` 在 CPU-debug 下报 `expected unqualified-id before numeric constant`
  （`stub_def.h` 已有同名宏）。bisheng 侧不报。
- 处理：本次新增常量统一加 `DBMQ_` 前缀。
- 预防：kernel 侧新增常量避免使用 `FP32_*` / `BF16_*` 这类泛化名。

## 3. CPU-debug 下 FP8 输出不可校验
- 现象：`ComputeY1ToFP8` 整段被 `#ifndef ASCENDC_CPU_DEBUG` 保护，CPU-debug 下不执行，
  `y` 输出是未初始化数据。
- 处理：kernel UT 的数值用例只对 FP4 校验 `y`，FP8 只校验 `scale1/scale2`；
  FP8 的 `y` 必须由真机 ST 校验（`tests/st/arch35/*.csv` 已补 fp32/alg1 用例）。
- 预防：后续在 CPU-debug 增加数值用例时，先确认目标 compute 函数未被该宏关闭。

## 4. AutoTiling 的 delta 笔误（本次修正）
- 现象：`C % n == 0` 分支写的是 `... - (R % rowNormalBlock) * n`，其中 `n` 是列方向核数，
  正确应为列方向每核块数 `colNormalBlock`（`dynamic_mx_quant` 尾轴 tiling 与 pangu 均为后者）。
- 影响：delta 语义为"最大核块数 - 最小核块数"，用 `n` 会得到错误值甚至负数（例：R=5, C=24, (2,12) → -18）。
  扫描 `total∈{24,40,48,64} × R,C∈[2,120)`：两版选出的 (m,n) 有 9032 组不同，其中 5128 组原实现选到更差的最大负载。
- 处理：改为 `* colNormalBlock`，并补 `allTiling.empty()` 保护。
- 回归：现有 5 条 ST shape 与全部 UT shape 的切分结果不变（已逐个核对），op_host UT 全部通过。

## 5. UB 预算与 reciprocal buffer
- `oneBlockCountB16_` 原为 `ubBlockSize_/sizeof(T)`，被当作 reciprocal 偏移步长使用；T=float 时会变成 8。
  改为固定 `ubBlockSize_/sizeof(uint16_t)`（32 element slot），`InitBuffer` 也改按 `sizeof(uint16_t)` 计。
- fp32 输入 `SplitCore` 需要按 4 字节计算 per-block UB，否则会低估（`maxUbAvailable` 可能为 0）；
  已改为按 dtype 取字节数并加 `max(1, ...)` 兜底。

## 6. 数值口径（fp16/fp32 与 bf16 在 alg=2 的差异）
- 判别用例：amax=1.502（fp16）/1.5（bf16），S=amax/6。
  fp16 走 fp32：尾数 0.502>0.5 进位 → scale byte 126、y=3.0；
  bf16 位域：尾数 0x40 不进位 → byte 125、y=6.0。
- 三处实现（kernel / kernel-UT 数值用例 / golden.py）在该用例上结果一致，已交叉验证。

## 7. alg=1/alg=2 的 fp32 scale 实现必须照 DynamicMxQuant（TTK 上板才暴露）
- 现象：自建的 "位运算直接由 amax 求 d" 版本在 CPU 仿真下全过、ttk 上板 17/18，`bf16_e4m3_alg1`
  在 amax≈7e-38（bf16 正规、但 S=amax/448 为 fp32 次正规）时 y 与 golden 不符。
- 定位（上板定点实验，`docs/dev/st/probe_ftz.py`）：
  - `amax=4e-36 → S=8.9e-39`（fp32 次正规）设备给 `d=1`，说明硬件**不做 FTZ**，次正规 S 参与正常计算；
  - 因此分歧不在下溢，而在「`d==0` 时倒数是否写 0」。
- 正确语义（照 `dynamic_mx_quant` 的 `ComputeScaleCeilAlg`）：
  - `S = amax * (1/Amax(DType))`（fp32），对 S 取指数/尾数；
  - 进位条件：正规 `exp>0 && exp<254 && man>0`，非正规 `exp==0 && man>0x400000`；
  - **零块判据是 `S == 0`，不是 `d == 0`**：`d==0` 但 `S!=0`（amax 低于 E8M0 下限、scale 钳到 2^-127）时
    倒数仍为 `2^127`；`S==0` 时 scale 与倒数都写 0。
- 结论：算法细节不要自己重写，直接对齐 `dynamic_mx_quant` 对应函数；上表 18 条 ttk 用例覆盖该分歧点。
- 附带修正：golden 中"bf16 次正规输入置 0"的规则只适用于 16bit 计算域（alg=0、alg=2 的 bf16），
  fp32 计算域（alg=1、alg=2 的 fp16/fp32）不做该处理，否则与设备差 100%。

## 8. 死代码清理（纯删除，行为不变）
清掉的历史遗留（均为"只声明/只写不读"）：
- kernel 类成员：`infValue_`、`fp8MaxValue_`、`invDtypeMax_`、`fp4SpecialValue_`、
  `totalCoreNum_`/`ubSize_`/`batchNum_`/`rowBlockLoopNum_`/`colBlockLoopNum_`/`rowScaleNum_`/`rowTileNum_`/
  `rowTailCoreNum_`/`colTailCoreNum_`（均只从 tilingData 拷贝、从不读取）、`coreRowNum_`（算完不用，
  连带 `endRowBlockNum_`/`endBath`/`endSingleBatchBlock`）
- 常量：`INF_FOR_BF16`、`INF_FOR_FP16`、`FLOAT_SEVEN`、`UbBlockRow`、`UbBlockCol`；
  级联失效的 `FP8_E4M3_MAX`/`FP8_E5M2_MAX`/`SPECIAL_VALUE_E2M1`/`SPECIAL_VALUE_E1M2`
- 局部变量：`outputColAlign`（Compute/CopyOut 各一处）、`scale2UbOffset`
- 未使用的 Reg 寄存器：`expMaxDim1`（ComputeOcp/ComputeDdr）、`x0BF16`/`x1BF16`（仅 FP8 函数里那对）、
  `scaleForMulOneFP32`、`condReg`、`bitReg`
- host `tiling.cpp`：`DIGIT_THOUSAND`/`DIGIT_HUNDRED`/`DIGIT_TEN`/`EXIST_NODE_NUM`/`AXIS_NUM_AFTER_MERGE`/
  `NEW_SHAPE_INDEX_TWO`/`WORKSPACE_SIZE`/`DIGIT_32`/`SCALE1_COL`/`SCALE2_ROW`/`TAIL_TILING_KEY_DIGIT`/
  `SINGLE_LOOP_MIN_COLS`/`INPUT_FP16_DTYPE_SET`
- host `def.cpp`：`DEFAULT_BLOCK_SIZE`
- 验证：base.h 相对清理前 **0 新增 / 52 删除**，tiling.cpp **0 新增 / 13 删除**；
  op_host UT 43/43、op_kernel UT 11/11、TTK 21/21（device 5 默认 seed、device 1 seed=11）、
  自建 ctypes ST 15/15 —— 与清理前完全一致。
- 注意：删同名 Reg 寄存器时不能简单按字符串替换（`x0BF16` 在 ComputeOcp/ComputeDdr 里是**在用**的），
  需按函数作用域定位，否则会误删。

## 9. ttk 测试"卡死"并打印全线程栈的真实原因（非 ttk/TBE 缺陷）
- 现象：整轮跑到后面输出一大段
  `Thread 0x... (most recent call first): ... simple_command.py:157 in _dump_and_default`、
  `knowledge_base.py:64`、`tbe/.../multiprocess_util.py:73 in run`，之后无汇总表。
- 误判：看起来像 ttk 的 KnowledgeBase 进程或 TBE 的 multiprocessing.Manager 死锁。
- 实际：`_dump_and_default` 是 ttk worker 注册的 **SIGTERM 处理器**
  （`simple_command.py:145 _install_crash_diagnostics`：先 `faulthandler.dump_traceback()`
  再按默认语义赴死）。只有进程收到 SIGTERM 才会打印这种栈。
  即：**主进程被外部信号杀掉**（用后台命令 + shell 超时/中断时，`kill` 打到整个进程组），
  不是 ttk 自己挂住。旁证：卡住那轮日志里没有任何异常；未开始的用例一条日志都没有；
  主进程消失、设备上留孤儿 worker。
- 处理：用 `setsid nohup ... &` 启动，让 ttk 脱离当前 shell 的进程组，脚本超时/中断就不会误杀它。
  另加 `--proc-timeout=<秒>`（默认 3600，单用例一卡就是一小时）与 `--npu-timeout`。
- 提速：`--task-prof=false`（关 msprof，省大量磁盘与时间）+ `--run=1`（精度验证不需要重复 3 次）
  + 多卡 `--devices=4,5,6,7`：331 条从单卡约 17min 降到约 3.5min。
- 附带：`--task-prof=true` 会持续写 `msprof/`、`kernel_meta/`（实测累计 273MB + 1.9GB），
  跑多轮后需清理，否则会顶满根分区（本机曾出现 `/` 100% 导致 run 包安装失败）。
