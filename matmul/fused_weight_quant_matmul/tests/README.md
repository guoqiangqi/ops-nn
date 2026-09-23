# FusedWeightQuantMatmul VC tests

This is a GEIR-only test entry. It does not add an ACLNN API or Torch extension.
`golden.py` is independent of the kernel's tiling and addressing. NumPy and pytest
are the only Python dependencies. The generated manifest is the single source
for input paths, logical/storage shapes, attributes, hashes and comparison policy.

## 中文操作指南：从源码到测试结果

本节为完整操作顺序；下文保留数值合同、存储布局和历史验证范围。
所有命令在同一个 Bash 终端执行。开始时位于 **ops-nn 仓库根目录**；
先加载目标机器实际安装的 CANN `set_env.sh`，确认 `ASCEND_HOME_PATH` 已设置。
需要 Python 3、NumPy、pytest 和能链接该 CANN 的 C++ 编译器；
按项目构建说明准备其余源码构建依赖。设备测试前按所在环境预约设备，
确认设备节点可见、设备型号与包匹配。1952 的平台配置必须来自对应工具包。

### 1. 选择目标并构建

下面两种构建方式二选一，不要把 950 兼容包用于 1952。

```bash
# 1952 / DAV_RESV：工具包必须提供 mc62 平台。
unset FWQM_ENABLE_950_TEST_CONFIG
bash build.sh --pkg --ops=fused_weight_quant_matmul --soc=mc62 --noaicpu -j8
```

```bash
# 本机 950 兼容验证：显式启用兼容注册和 1:2 物理启动。
FWQM_ENABLE_950_TEST_CONFIG=1 bash build.sh --pkg \
  --ops=fused_weight_quant_matmul --soc=ascend950 --noaicpu -j8
```

默认产物为 `build_out/cann-ops-nn-custom_linux-x86_64.run`。
生产路径为 1:1 VC；950 测试路径仅启用 AIV subblock 0。
若工具包报不认识 `mc62`，需在真实 1952 工具包重试，不能据此判定 kernel 编译失败。

### 2. 加载本次包并编译 GE runner

以下采用独立目录解包加载，与已验证的 950 方法一致，不覆盖系统 OPP。
`mktemp` 每次生成新目录，避免混用旧包。也可以按目标环境的部署规范安装包，
然后加载该安装包生成的环境脚本；两种加载方式选一种。

```bash
export FWQM_TEST_ROOT=$(mktemp -d /tmp/fwqm-test.XXXXXX)
bash build_out/cann-ops-nn-custom_linux-x86_64.run \
  --noexec --extract="$FWQM_TEST_ROOT/package"
export ASCEND_CUSTOM_OPP_PATH="$FWQM_TEST_ROOT/package/packages/vendors/custom_nn"
test -d "$ASCEND_CUSTOM_OPP_PATH/op_impl"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
bash matmul/fused_weight_quant_matmul/examples/build_ge_runner.sh \
  "$FWQM_TEST_ROOT/fwqm_ge_runner"

# 本文先验证离线编译包；950 兼容测试必须使用该设置。
export FWQM_GE_BINARY_ONLY=1
unset FWQM_GE_GENERIC_NZ FWQM_GE_NZ_PRODUCER
export FWQM_DEVICE_ID=0

git rev-parse HEAD > "$FWQM_TEST_ROOT/source_commit.txt"
sha256sum build_out/cann-ops-nn-custom_linux-x86_64.run \
  "$FWQM_TEST_ROOT/fwqm_ge_runner" > "$FWQM_TEST_ROOT/binary_sha256.txt"
```

这里主动指定本次 custom OPP，避免同名旧包优先命中；不要在另一个未加载这些变量的
终端运行 runner。1952 默认 JIT 路径需要独立验证：离线包通过后，可另开进程
`unset FWQM_GE_BINARY_ONLY` 复测并单独保存结果。950 的 JIT 兼容配置尚未验收。

### 3. 先检查 CPU/Host，再生成输入

```bash
cd matmul/fused_weight_quant_matmul/tests
OPENBLAS_NUM_THREADS=1 python3 -m pytest -q
bash host/run.sh "$FWQM_TEST_ROOT/host"
OPENBLAS_NUM_THREADS=1 python3 cases.py \
  --output "$FWQM_TEST_ROOT/cases" --suite smoke
```

`pytest` 从本目录执行，避免仓库根目录的其他 Python 包导入干扰。
Host 测试使用实际 SDK 上下文，但平台资源是 stub，不等于设备验证。
每例 `manifest.json` 保存 shape、属性、布局、数据 hash 和比较规则；
`y.bin` 是独立 Golden，`actual.bin` 是设备输出。不要修改旧 manifest 去适配新 kernel；
改变规格或数值合同时重新生成输入和 Golden。

### 4. 静态精度：最小例 → 定向例 → 全部 smoke

```bash
python3 run_ge.py --cases "$FWQM_TEST_ROOT/cases" \
  --runner "$FWQM_TEST_ROOT/fwqm_ge_runner" --device "$FWQM_DEVICE_ID" --case minimal
python3 run_ge.py --cases "$FWQM_TEST_ROOT/cases" \
  --runner "$FWQM_TEST_ROOT/fwqm_ge_runner" --device "$FWQM_DEVICE_ID" \
  --case group_17 --case edge_tx0_tw0_ND_float16 \
  --case edge_tx1_tw1_FRACTAL_NZ_int8 --case nz_rank_ambiguous_16
python3 run_ge.py --cases "$FWQM_TEST_ROOT/cases" \
  --runner "$FWQM_TEST_ROOT/fwqm_ge_runner" --device "$FWQM_DEVICE_ID"
```

最后一条遍历目录内的所有 manifest；不传 `--case` 才是全量。
当前历史 GE 验收仅覆盖五个静态例，以上全量命令是提供给目标环境的扩展验收方法，
不是声明全部 smoke 已通过。每次执行会覆盖相应日志、输出和根目录汇总；
需要对比两次运行时使用不同的测试目录。

### 5. 同图动态形状复用

```bash
# 可先只准备元数据，不启动设备。
python3 run_ge.py --cases "$FWQM_TEST_ROOT/cases" \
  --runner "$FWQM_TEST_ROOT/fwqm_ge_runner" --dynamic --case group_17 --prepare-only
python3 run_ge.py --cases "$FWQM_TEST_ROOT/cases" \
  --runner "$FWQM_TEST_ROOT/fwqm_ge_runner" --device "$FWQM_DEVICE_ID" \
  --dynamic --case group_17

# NZ 独立验收项：本机 950 尚未通过，在 1952 上需要复测。
python3 run_ge.py --cases "$FWQM_TEST_ROOT/cases" \
  --runner "$FWQM_TEST_ROOT/fwqm_ge_runner" --device "$FWQM_DEVICE_ID" \
  --dynamic --case edge_tx1_tw1_FRACTAL_NZ_int8
```

动态测试为同一 Session、同一 graph ID 的 A→B→A，不是三个静态图。
`group_17` 改变 M/K/N；`nz_rank_ambiguous_16` 仅改变 M，不能代替 K/N 动态覆盖。

### 6. 结果判定与问题定位

| 检查对象 | 通过条件或处理方法 |
|---|---|
| CPU / Host | 命令退出码 0，检查 pytest 和 Host PASS 输出；Host build/run 日志在指定目录 |
| 静态 GE | `ge_results.json` 非空，每条 `returncode=0` 且 `pass_=true`；驱动失败返回非零 |
| 动态 GE | `ge_dynamic_results.json` 每条 `pass_=true`，三个 outputs 全部通过；查看 `dynamic_reuse/plan.json` 确认变化的 shape |
| 只准备元数据 | `--prepare-only` 不执行设备，不构成精度通过 |
| FP16 / INT8 | FP16 使用 manifest 的误差阈值，INT8 必须逐元素相等；具体定义见下文 |
| 找不到算子或 kernel | 核对 CANN、`ASCEND_CUSTOM_OPP_PATH`、包目标和 runner；先读失败例 `ge_run.log` 中的 GE 错误 |
| NZ 形状推导失败 | 确认 compact 16×16 与 `FRACTAL_NZ_C0_16`；动态 NZ 已知边界见下文，不可按尾维为 16 猜测 batch |
| 数值不通过 | 保留原始输入、manifest、Golden、actual、日志与包 hash，先核对转置、group、打包量化合同 |

独立 `quant_offset` 必须缺省，不能传零 tensor；输出 offset 已编码在 UINT64
`quant_scale` 中。辅助参数不带独立 batch 维，所有输出 batch 共享。
新增规格时在 `cases.py` 的 `catalog()` 中添加配置，复用现有生成与比较流程，
不要另写一个依赖 kernel 地址算法的 Golden。可用重复 `--case` 只生成选定用例。

### 7. 典型性能规格与测量边界

```bash
OPENBLAS_NUM_THREADS=1 python3 cases.py \
  --output "$FWQM_TEST_ROOT/performance-cases" --suite performance
python3 run_ge.py --cases "$FWQM_TEST_ROOT/performance-cases" \
  --runner "$FWQM_TEST_ROOT/fwqm_ge_runner" --device "$FWQM_DEVICE_ID"
```

这组命令生成并检查 24 个典型性能规格的**精度**，不采集可比较的算子 task time。
性能测试应在精度通过后使用目标环境的 profiler，提取本算子的 AI Core task，
排除图编译、输入生成和 Host 进程启动时间，记录 warmup、重复次数、时钟、核数、
shape/G/布局、源码与二进制身份。当前 runner 没有 warmup/repeat 参数，不能把
`time python3 run_ge.py ...` 当作 kernel 延迟；TTK/性能 runner 接入仍需另行实现。
在 Ascend950PR_9589 上测性能前执行 `asys info -r status`，若 AI Core 为 100 MHz，
先恢复工作频率并复查。当前固定 tile 基线不代表完整 SWAT 设计的性能。

## CPU validation and input generation

```bash
cd matmul/fused_weight_quant_matmul/tests
OPENBLAS_NUM_THREADS=1 python3 -m pytest -q
OPENBLAS_NUM_THREADS=1 python3 cases.py --output /tmp/fwqm-cases --suite smoke
# Adds the four M35 shapes and twenty M1 shapes from the request:
OPENBLAS_NUM_THREADS=1 python3 cases.py --output /tmp/fwqm-cases --suite performance
# Or select names with repeated --case; --suite all generates all 64 cases.
```

The 40 smoke cases include all ND/NZ × two X transposes × two W transposes ×
FP16/INT8 combinations, broadcast `[2,1]` with `[1,3]`, differing batch ranks,
G=1 and nonaligned/tail groups, M=1/128, missing optional inputs, odd N/K.
CPU negative tests cover invalid groups, parameter batches, dtype/presence and
fusion combinations. These CPU negatives are not evidence of device rejection.
The larger suite is generated on demand because weights/FP64 Golden may consume
substantial host memory and time; no giant binary assets are checked in.

## 1952 GE execution

Build/install the formal operator package using the **target 1952 CANN toolkit**
and source its `set_env.sh` plus the generated custom OPP environment. Source,
installed OPP and toolkit must correspond; a successful runner build alone does
not prove kernel package registration. Do not substitute a public SoC alias for
1952 without the environment's actual platform configuration.

```bash
# ASCEND_HOME_PATH comes from the target toolkit environment.
bash ../examples/build_ge_runner.sh /tmp/fwqm_ge_runner
python3 run_ge.py --cases /tmp/fwqm-cases --runner /tmp/fwqm_ge_runner --device 0
# First isolate one case if validating a new installation:
python3 run_ge.py --cases /tmp/fwqm-cases --runner /tmp/fwqm_ge_runner --device 0 --case minimal
```

`ge_run.log` and `actual.bin` live in each generated case directory;
`ge_results.json` records return codes and numerical comparison. The runner
passes raw DT_INT4 with logical origin shape and explicit NZ storage shape to
GE; it preserves byte counts and does not convert packed values to INT8.
For compact 16×16 W4 NZ, the runner explicitly uses GE
`FORMAT_FRACTAL_NZ_C0_16`. Generic `FORMAT_FRACTAL_NZ` may let GE select
INT4 C0=64 and rewrite storage shape, which is incompatible with these bytes.
`FWQM_GE_GENERIC_NZ=1` retains the generic descriptor only for diagnostics.
The operator package must register the explicit C0_16 format; compiling the
runner alone is not evidence that GE executes this format successfully.
Use the site's shared-device reservation procedure and frequency preflight for
performance collection. This driver is for correctness, not a calibrated task
latency benchmark. Default execution uses static graphs; `--dynamic` enables the reuse test below.

## Numerical and storage boundaries

* Anti-quantization is separate FP32 Add then FP32 Mul, cast to FP16 nearest even.
  The independent matmul uses FP64 accumulation over the exact FP16 operands,
  cast to FP32 before bias and ReLU. Device FP32 accumulation is compared with
  recorded `rtol=1e-3`, `atol=1e-8`, bad fraction ≤1e-3. These explicit engineering
  thresholds are not a claim that an external matmul-close tool was run.
* INT8 expects exact equality. Packed UINT64 scale decoding follows
  `matmul/common/tests/st/arch35/matmul_quant_util.py`: low32 `& 0xffffe000`,
  signed 9-bit offset in bits37..45. The epilogue is FP32
  `c*scale + packedOffset`, RINT, saturation to [-128,127].
  UINT64 already merges the output scale and offset; no separate offset is added.
  The reserved quant_offset port MUST be absent; supplying it is invalid.
  Generated cases omit it, and negative tests check rejection even when
  quant_scale is present.
* INT4 uses low nibble first, two's complement. ND is a flat continuous nibble
  stream, including odd row/batch offsets. NZ uses logical pre-transpose matrix
  `[R,C]` mapped to `[ceil(C/16),ceil(R/16),16,16]` with zero padding; nibble
  index is `(((c/16)*ceil(R/16)+r/16)*16+r%16)*16+c%16`.
  CPU packing tests do not prove GE accepts odd inner ND dimensions or preserves
  16×16 external INT4 NZ on every toolkit. Those cases intentionally expose such
  integration incompatibilities instead of silently narrowing the contract.
* Finite random inputs avoid undefined NaN/Inf INT8 conversions. Special-value
  policy, unknown-rank GE graphs, memory sanitizers and 1952 end-to-end performance
  remain separate acceptance work.

## Dynamic shape graph reuse

The same GE runner accepts `--dynamic`. The Python driver derives a second case
with the same attrs/ports/dtypes/ranks, changes M/K/N, generates fresh inputs and
Golden, and runs **A → B → A in one Session and one graph ID**. Descriptors use
`-1` on varying axes and dimension ranges from the concrete cases. Runtime feeds
carry concrete logical/storage shapes; each output shape/dtype and all three
outputs are checked. This tests shape changes and restoration, not three new
static graphs.

```bash
python3 run_ge.py --cases /tmp/fwqm-cases --runner /tmp/fwqm_ge_runner --device 0 \
  --dynamic --case group_17 --case edge_tx1_tw1_FRACTAL_NZ_int8
# Inspect generated metadata/commands without accessing a device:
python3 run_ge.py --cases /tmp/fwqm-cases --runner /tmp/fwqm_ge_runner \
  --dynamic --case group_17 --prepare-only
```

Per-case `dynamic_reuse/plan.json`, `ge_run.log`, `result.json`, and three
`actual_*.bin` outputs bind the reuse sequence; the root summary is
`ge_dynamic_results.json`. Local CANN 9.2 compile/link and metadata generation
were checked; GE execution on 1952 remains pending. Unknown-rank `-2` graph reuse
is not included in this driver.

## Actual-SDK host context tests

```bash
bash host/run.sh
```

This compiles and executes the real inference/tiling source against installed
SDK contexts. The exact current inference/tiling counts are printed by the
executable; use the final run log rather than a stale documentation count.
Its output directory and build/run
logs are printed by the script. These are host checks, distinct from the 26
NumPy Golden CPU checks and from GE/device execution; none substitutes for 1952
kernel accuracy.

For explicit offline-binary package validation, `FWQM_GE_BINARY_ONLY=1` sets
GE option `ge.jit_compile=0`; the runner prints this mode in its log. Use it when
testing the packaged 950 compatibility binaries: a successful offline run does
not validate that package's JIT compilation configuration. Without this variable
the GE option is not overridden. GE failures include `GEGetErrorMsgV2` detail.


The `nz_rank_ambiguous_16` case has weight logical shape `[1,1,16,16]`,
X shape `[3,16]`, and expected Y `[1,1,3,16]`. Its dynamic sequence changes only M
(3→2→3). This catches implementations that guess logical versus physical NZ
from trailing 16 dimensions and accidentally lose weight batch axes.

A standard upstream-producer diagnostic is available via
`FWQM_GE_NZ_PRODUCER=1`: the driver derives actual ND packed bytes from the frozen
NZ input, then the graph executes `Data(ND) → TransData(NZ_C0_16) → FusedWeightQuantMatmul`.
It tests a graph-produced NZ tensor, separately from a graph input already stored
in NZ. The NumPy Golden and target NZ 16×16 layout remain unchanged. This path
requires the installed TransData INT4→NZ_C0_16 implementation; support in an
ops-info file alone does not prove its execution passes.


Current 950 GE boundary: direct NZ static cases execute, but changing K/N in a
same-graph NZ input sequence has not passed. The runtime Data descriptor loses
the distinct logical origin shape. The explicit standard TransData producer
reproduction also failed before this operator ran: installed TransData tiling
reported `The c0 should be 16 when dst format is FRACTAL_NZ_C0_16!`.
Producer mode is opt-in and is retained only to reproduce that failure; it is
not an accepted dynamic-NZ workaround. Retest descriptor propagation and
standard TransData behavior with the actual 1952 toolkit. ND dynamic results
do not close this NZ integration requirement.

## Validation recorded on 2026-09-23

| Check | Result and boundary |
|---|---|
| Golden CPU tests | 26 passed |
| SDK Host contexts | 20 inference and 8 tiling checks passed; platform resources stubbed |
| 950 compatibility package | Build passed; explicit offline-binary mode, six format/output variants |
| 950 direct kernel | 51 cases / 79 launches passed; final device text and normalized relocations match the accepted binary |
| Final package through GE | Five static cases passed, including ND, transposed/broadcast NZ INT8 and the ambiguous 16×16 batch case |
| ND dynamic GE | One graph, A→B→A with changed M/K/N; all three outputs passed |
| NZ dynamic GE | Not passed; descriptor/standard TransData failure described above |
| 1952 | Target toolkit package build and device execution remain unverified |

The 64-case catalog is test input coverage, not a claim that all 64 cases have
been run through GE. These results do not validate performance or the complete
SWAT design. Compatibility validation used Ascend950PR_9589 and CANN
9.2.0-weekly.20260828.01, with 16 logical AIC blocks and only AIV subblock 0 active.
