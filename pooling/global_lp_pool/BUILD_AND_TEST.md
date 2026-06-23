# GlobalLpPool 编译 & 测试指引

> 适用环境：CANN 9.1.0 + Ascend950 (arch35)
> 前提：NPU 驱动正常 (`npu-smi info` 能看到设备)

## 一键执行（复制整段到终端）

```bash
# ═══════════════════════════════════════════════════════════════
# 0. 环境设置（不 source setenv.bash，只 export 两个变量）
export ASCEND_TOOLKIT_HOME=/home/developer/Ascend/cann-9.1.0
export ASCEND_HOME_PATH=$ASCEND_TOOLKIT_HOME

# ═══════════════════════════════════════════════════════════════
# 1. 编译（ops-nn 树内驱动）
cd /workspace/ops-nn
rm -rf build build_out
bash build.sh --pkg --soc=ascend950 --ops=global_lp_pool --vendor_name=customize -j16

# ═══════════════════════════════════════════════════════════════
# 2. 安装到隔离目录
CANN=$ASCEND_TOOLKIT_HOME
ISO=/workspace/_lppool_vendor_aclnn
rm -rf "$ISO"
/workspace/ops-nn/build_out/cann-ops-nn-customize_linux-x86_64.run --install-path="$ISO" --quiet
ISOV=$ISO/vendors/customize_nn

# ═══════════════════════════════════════════════════════════════
# 3. 编译 aclnn 测试程序
g++ -std=c++17 -O2 \
  /workspace/ops-nn/pooling/global_lp_pool/examples/test_aclnn_global_lp_pool.cpp \
  -o /tmp/glp_aclnn_test \
  -I"$CANN/include" -I"$ISOV/op_api/include" \
  -L"$CANN/lib64" -lascendcl -lnnopbase \
  -L"$ISOV/op_api/lib" -lcust_opapi \
  -Wl,-rpath,"$CANN/lib64" -Wl,-rpath,"$ISOV/op_api/lib"

# ═══════════════════════════════════════════════════════════════
# 4. 上板运行
export LD_LIBRARY_PATH="$CANN/lib64:$ISOV/op_api/lib:$LD_LIBRARY_PATH"
export ASCEND_CUSTOM_OPP_PATH="$ISOV"
export CANN_KNOWLEDGE_BANK_PROCESS_NUM=0
/tmp/glp_aclnn_test
```

## 期望输出

```
TILING: A=6 R=16 aUb=6/6 rUb=16/16 cores=56 used=1 preUb=384 postUb=32 tmpBuf=384 cacheLvl=8 p=2.0 invP=0.500
workspaceSize: 0
result[0]: NPU=5.329165, Golden=5.329165
result[1]: NPU=11.548161, Golden=11.548161
...
==== OVERALL: PASS ====
```

## 关键路径

| 文件 | 说明 |
|------|------|
| `/workspace/ops-nn/pooling/global_lp_pool/` | 算子工程（ops-nn 树内） |
| `op_kernel/arch35/global_lp_pool_kernel.h` | Kernel 实现 |
| `op_host/arch35/global_lp_pool_tiling_arch35.cpp` | Tiling 实现 |
| `/workspace/ops-nn/build_out/cann-ops-nn-customize_linux-x86_64.run` | 编译产物 |
| `/workspace/_lppool_vendor_aclnn/` | 安装目录 |

## 故障排查

| 现象 | 解决 |
|------|------|
| `aclInit failed. ERROR: 500000` | NPU 驱动异常，需重启系统 |
| `error: redefinition of 'outBuf'` | 删掉 `build/` 和 `build_out/` 重编 |
| `TILING:` 不出现 | 检查 `ASCEND_CUSTOM_OPP_PATH` 是否正确 |
| 编译报错找不到文件 | 确认 ops-nn 源码在 `/workspace/ops-nn/` |
| 输出值全为 0 或全相同 | 检查是否安装了正确版本的 `.o` 文件 |

## 修改说明 (2026-06)

### 环境注意
- 系统 Python 3.12 的 `ctypes` 模块损坏（`undefined symbol: _PyErr_SetLocaleString`），导致 `asc_opc` 编译失败
- 解决：使用 conda Python (`/workspace/c00947090/miniconda3/bin/python3`)，或在 PATH 前追加 conda bin 目录
- 或用 `export HI_PYTHON=/workspace/c00947090/miniconda3/bin/python3` 通过环境变量传递

### Bug 修复清单 (2026-06-17)

Kernel 中所有算数运算已从 Membase API 改为 Regbase VF 操作：

- `Mul(workBuf, workBuf, workBuf, n)` → `Reg::Mul(vx, vx, vx, mask)`
- `Sqrt(workBuf, workBuf, n)` → `Reg::Sqrt(vx, vx, mask)`
- 同理 `Abs/Ln/Exp/Muls` 均改为 `Reg::` 版本

原 Membase API 在 TBuf/VECCALC 缓冲区上为静默 no-op，是之前精度不达标的根因。
参照 euclidean_norm 的 CastSquareVf 实现修复。

### Bug 1: ProcessAChunk 诊断桩恢复
- **症状**：输出恒为 99.0
- **原因**：`ProcessAChunk` 被替换为 `Duplicate(99)` 诊断桩
- **修复**：恢复完整计算流水线 `ClearCacheTreeVf → CopyIn → PreElewiseVf → ReduceSum → DoCaching → PostElewiseVf → CopyOut`

### Bug 2: PostElewiseVf DataCopy 跨 Queue + VF 内运行时分支
- **症状**：bisheng 编译器 segfault (exit code 139)；修复后输出仍为旧值（kernel crash）
- **原因**：
  a. `DataCopy(outBuf, workBuf, outCount)` — VECCALC→VECOUT 跨 Queue DataCopy 不可靠
  b. `__VEC_SCOPE__` 内 `if (invPVal == 0.5f)` 运行时分支 — 违反 VF 约束 #1
- **修复**：参照 `euclidean_norm PostElewiseAndCopyOut`：
  - 直接从 cache root 读取，用 `Reg::StoreAlign` 直写 outQue_ tensor 物理地址
  - 运行时分支移到 `__VEC_SCOPE__` 外面

### Bug 3: ReduceSum Pattern 与 UB 数据布局不匹配
- **症状**：输出数值错误（非全等常量，但值不对）
- **原因**：CopyInChunk 输出 UB 排布为 `[A_bundle, R_bundle]`，但 ReduceSum 用 `Pattern::Reduce::RA` + shape `{R, A}` — 按错误维度 reduce
- **修复**：改为 `Pattern::Reduce::AR` + shape `{A, R}` — 第一维 A (keep)、第二维 R (reduce)，匹配实际 UB 排布

### Bug 4: PreElewiseVf p=3.0 专用路径在 __VEC_SCOPE__ 内访问类成员
- **症状**：p=3.0 输出精度错误（实际计算的是 p=2.0 的 x²，而非 |x|³）
- **原因**：p=3.0 专用 Abs→Copy→Mul→Mul 链在 `__VEC_SCOPE__` 内访问 `bufSizeTmp_` 类成员（VF 约束 #5 违规），且跨 slot VF copy 的 PipeBarrier 同步不可靠
- **修复**：弃用 p=3.0 专用路径，将 p≥3.0 路由到通用 Abs→Ln→Muls→Exp 路径，精度充足且无跨 slot 同步问题

### 测试覆盖 (2026-06-17)
综合测试覆盖 14 种 shape × 3 dtypes (fp32/fp16/bf16) = 42 个 case，全部通过：
- 4D/5D 输入、小/大/奇/偶/非对称/单位 spatial、大 batch/channel
- p=1.0/1.5/2.0/2.5/3.0 覆盖 L1/L2/L3 及非整数 p
- fp16/bf16 使用 bit-accurate 浮点转换进行精度比对
