# fused_linear_cross_entropy_loss_grad TTK 测试交接文档

## 1. 总体状态

| 项目 | 状态 |
|------|------|
| 算子 A5 适配 | 已完成（master 分支，未提交） |
| 自研 ST 验证 | A2/A3 + A5 均完成，28 PASS / 9 FAIL |
| TTK 框架迁移 | 已完成，kernel + aclnn 模式均验证通过 |
| TTK cross_check + xpu-perf | 已完成（小 shape PASS，大 shape V≥2048 待修复 tiling bug） |

## 2. 环境信息

### NPU 侧（当前环境）

| 项目 | 值 |
|------|-----|
| CANN 路径（推荐） | `/home/m00813309/cann_20260812/cann-9.2.0` |
| CANN 路径（旧版，有问题） | `/home/m00813309/cann_0730/cann-9.2.0`（stream sync 卡住，勿用） |
| CANN 版本 | 9.2.0 (V100R001C12B066) |
| SocVersion | Ascend950PR_9589 |
| Python | 3.10.12 |
| torch | 2.7.1+cpu（需 `export TORCH_DEVICE_BACKEND_AUTOLOAD=0`） |
| TTK 仓库 | `/home/m00813309/gitcode/ops-test-kit` |
| 算子仓库 | `/home/m00813309/gitcode/ops-nn` |
| 分支 | `verify-st-a2a3` |
| 自定义算子包 | 已安装到 `cann_20260812/cann-9.2.0/opp/vendors/custom_nn/` |

### GPU 侧

| 项目 | 值 |
|------|-----|
| SSH 别名 | `gpu-20102` |
| 连接方式 | ProxyJump 跳板机 `root@47.116.187.48:80` → `test@127.0.0.1:60023` |
| SSH 私钥 | `~/.ssh/gpu_key`（已配置） |
| ~/.ssh/config | 已配置 `gpu-jump` + `gpu-20102` 两个 Host |
| 连接验证 | `ssh gpu-20102 "echo connected"` 已通过 |

### SSH config 内容

```
Host gpu-jump
    HostName 47.116.187.48
    Port 80
    User root
    IdentityFile ~/.ssh/gpu_key
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null

Host gpu-20102
    HostName 127.0.0.1
    Port 60023
    User test
    ProxyJump gpu-jump
    IdentityFile ~/.ssh/gpu_key
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
```

## 3. 测试文件位置

| 文件 | 路径（相对 ops-nn 根目录） |
|------|------|
| kernel CSV（基础用例） | `matmul/fused_linear_cross_entropy_loss_grad/tests/st/ttk_kernel_fused_linear_cross_entropy_loss_grad.csv` |
| kernel CSV（大 shape BT=8k） | `matmul/fused_linear_cross_entropy_loss_grad/tests/st/ttk_kernel_bt8k.csv` |
| kernel CSV（大 shape V=1024/2048） | `matmul/fused_linear_cross_entropy_loss_grad/tests/st/ttk_kernel_large_case.csv` |
| kernel CSV（验收大 shape BT 8k-64k, H 4096/5120, V=19392） | `matmul/fused_linear_cross_entropy_loss_grad/tests/st/ttk_kernel_acceptance.csv` |
| aclnn CSV | `matmul/fused_linear_cross_entropy_loss_grad/tests/st/ttk_aclnn_fused_linear_cross_entropy_loss_grad.csv` |
| golden 插件 | `matmul/fused_linear_cross_entropy_loss_grad/tests/assets/golden.py` |
| ttk.conf.yaml | `ops-test-kit/ttk.conf.yaml`（已配置 endpoint `127.0.0.1:19097`） |

## 4. TTK 框架修改

### forkserver → fork

文件：`ops-test-kit/ttk/core_modules/infra/instance_base.py` 第 68 行

```python
# 原始
self.mp_context: BaseContext = multiprocessing.get_context("forkserver")
# 修改为
self.mp_context: BaseContext = multiprocessing.get_context("fork")
```

原因：A5 容器环境 `forkserver` 模式报 `signal handler must be signal.SIG_IGN...` 错误。

## 5. 已验证结果

### Kernel 模式（单用例 PASS）

```
DYN_PERF: 17.832 μs
DYN_GOLD: PASS,PASS
DYN_MEM: OK,OK,OK
STATUS: PASS
```

用例：`fused_linear_cross_entropy_loss_grad_bf16_bool_i64`（BT=64, V=512, H=256, bf16+bool+i64）

### Kernel cross_check + xpu-perf（已完成）

| 用例组 | shape | dtype | cross_check | stat_rel_err | close | NPU 耗时 | GPU 耗时 |
|--------|-------|-------|:-----------:|:------------:|:-----:|:--------:|:--------:|
| bool 系列（4 条） | BT=64, V=512, H=256 | fp16/bf16 × bool × i32/i64 | ✅ PASS | ✅ PASS | ✅ 100% | 17.5 us | 107 us (eager) / 80.8 us (compile) |
| u8 系列（4 条） | BT=64, V=512, H=256 | fp16/bf16 × u8 × i32/i64 | ❌ GOLDEN_FAILURE* | ✅ PASS | ✅ 100% | 17.5 us | — |

> *u8 cross_check 失败根因：XPU server 不可达导致 third_party 无输出（非精度问题），`close` 比对 NPU 与 golden 100% 精确匹配。

大 shape 验证（cross_check）：

| 用例 | BT | V | H | cross_check |
|------|:--:|:--:|:--:|:-----------:|
| fp16_bt8k_v512 | 8192 | 512 | 256 | ✅ PASS |
| fp16_bt8k_v1024 | 8192 | 1024 | 512 | ✅ PASS |
| fp16_v1024 | 64 | 1024 | 512 | ✅ PASS |
| fp16_v2048 | 64 | 2048 | 512 | ❌ kernel 死锁（tiling bug） |

性能对比报告：`ops-test-kit/docs/perf_report_fused_linear_cross_entropy_loss_grad.md`

### 大 shape 验证范围补充（BT 8k-64k, H 4096/5120, V=19392）

已生成 128 条大 shape 验收用例，CSV 文件：`ttk_kernel_acceptance.csv`

| 维度 | 取值 | 说明 |
|------|------|------|
| BT | 8192, 16384, 32768, 65536 | 8k ~ 64k |
| H | 4096, 5120 | |
| V | 19392 | 真实模型词表规模 |
| dtype | bf16 / fp16 | |
| target_mask | bool / uint8 | |
| masked_target | int32 / int64 | |
| 分支 | 高性能（softmax 非空）/ 省显存（softmax 为空） | |
| 每组合用例数 | 4 BT × 2 H × 8 dtype × 2 分支 = **128 条** | |

> 注意：之前 V≥2048 存在 kernel 死锁（tiling bug），V=19392 的大 shape 用例需确认 tiling 修复后方可执行。

### ACLNN 模式（单用例 PASS）

```
GOLD: PASS,PASS
PRECISION_STATUS: PASS
```

注意：ACLNN 模式需要 `--warmup false`（warmup kernel 在 A5 上会导致 stream sync 卡住）。Kernel 模式不需要。

### 自研 ST 验证（A2/A3 + A5 一致）

37 条用例：28 PASS / 9 FAIL。9 个失败是**原始算子 bug**（DataCopyPad 4 字节写入踩踏 softmax），非 A5 适配引入。

#### PASS 用例（28 条）

| 用例 | 分支 | dtype | shape | 说明 |
|------|------|-------|-------|------|
| L0_001_bf16_bool_i64 | 高性能 | bf16+bool+i64 | 64×512×256 | 基准 |
| L0_002_bf16_u8_i64 | 高性能 | bf16+u8+i64 | 64×512×256 | |
| L0_003_fp16_bool_i64 | 高性能 | fp16+bool+i64 | 64×512×256 | target_mask 全 true |
| L0_004_fp16_u8_i64 | 高性能 | fp16+u8+i64 | 64×512×256 | |
| L0_005_bf16_bool_i32 | 高性能 | bf16+bool+i32 | 64×512×256 | target_mask 全 false |
| L0_006_bf16_u8_i32 | 高性能 | bf16+u8+i32 | 64×512×256 | |
| L0_011_fp16_bool_i64 | 省显存 | fp16+bool+i64 | 64×512×256 | |
| L0_013_bf16_bool_i32 | 省显存 | bf16+bool+i32 | 64×512×256 | |
| L0_014_bf16_u8_i32 | 省显存 | bf16+u8+i32 | 64×512×256 | inf 输入 |
| L0_015_fp16_bool_i32 | 省显存 | fp16+bool+i32 | 64×512×256 | -inf 输入 |
| L0_016_fp16_u8_i32 | 省显存 | fp16+u8+i32 | 64×512×256 | nan 输入 |
| L0_017_grad_zero | 高性能 | fp16+bool+i64 | 16×256×256 | grad=0 |
| L0_018_grad_one | 高性能 | bf16+u8+i32 | 16×256×256 | grad=1 |
| L0_019_softmax_nan | 高性能 | fp16+bool+i64 | 4×128×128 | softmax=nan |
| L0_021_v128 | 高性能 | bf16+u8+i64 | 4×128×256 | V=128 最小词表 |
| L0_023_inf | 高性能 | bf16+bool+i64 | 8×512×256 | inf 输入 |
| L0_024_neginf | 省显存 | fp16+u8+i32 | 16×1024×512 | -inf 输入 |
| L0_025_nan | 高性能 | bf16+bool+i32 | 32×2048×1024 | nan 输入 |
| L0_026_poszero | 省显存 | fp16+u8+i64 | 64×4096×2048 | +0 输入 |
| L0_027_negzero | 高性能 | bf16+bool+i64 | 128×8192×4096 | -0 输入 |
| L0_028_fp16max | 省显存 | fp16+u8+i32 | 256×16384×16 | ±65504 |
| L0_029_bf16max | 高性能 | bf16+bool+i32 | 512×128×32 | ±3.389e38 |
| L0_030_omit_logitsMax | 高性能 | bf16+bool+i64 | 32×256×128 | 省略 logitsMax |
| L0_032_cross_fp16_i32 | 高性能 | fp16+bool+i32 | 64×512×256 | 全1数据 |
| L0_033_cross_bf16_i32 | 高性能 | bf16+bool+i32 | 64×512×256 | 全1数据 |
| L0_034_cross_fp16_i64 | 高性能 | fp16+bool+i64 | 64×512×256 | 全1数据 |
| L0_035_cross_bf16_i64 | 高性能 | bf16+bool+i64 | 64×512×256 | 全1数据 |
| L0_037_neg_bf16_i32 | 高性能 | bf16+bool+i32 | 64×512×256 | 负值数据(bf16容差大) |

#### FAIL 用例（9 条，均为原始算子 bug）

| 用例 | 分支 | dtype | shape | 失败模式 | 根因 |
|------|------|-------|-------|---------|------|
| L0_007_fp16_bool_i32 | 高性能 | fp16+bool+i32 | 64×512×256 | 16382/16384 不匹配，actual≈-512(=-V) | DataCopyPad 4字节写入踩踏 softmax |
| L0_008_fp16_u8_i32 | 高性能 | fp16+u8+i32 | 64×512×256 | 1475/16384 不匹配 | 同上，部分行被踩踏 |
| L0_009_bf16_bool_i64 | 省显存 | bf16+bool+i64 | 64×512×256 | 287/16384 不匹配 | 省显存分支 mm0 精度问题 |
| L0_010_bf16_u8_i64 | 省显存 | bf16+u8+i64 | 64×512×256 | 276/131072 不匹配 | 同上 |
| L0_012_fp16_u8_i64 | 省显存 | fp16+u8+i64 | 64×512×256 | 1024/131072 不匹配 | 同上 |
| L0_020_bt1 | 高性能 | fp16+bool+i64 | 1×128×128 | 138/16384 不匹配 | BT=1 边界，tiling 切分异常 |
| L0_031_omit_sumExp | 高性能 | fp16+u8+i32 | 32×256×128 | 125/4096 不匹配 | 省略 sumExp，tiling 异常 |
| L0_036_neg_fp16_i32 | 高性能 | fp16+bool+i32 | 64×512×256 | 同 L0_007 | 同 L0_007（相同数据） |
| L0_022_grad_broadcast | 高性能 | fp16+bool+i32 | 4×128×256 | 161002 shape 不支持 | grad 广播不支持 |

#### 失败根因总结

- **L0_007/008/036**：ProcessUpdate 中 DataCopyPad 写入单个 float（4字节）到 GM，踩踏相邻 softmax 数据。全1数据不触发（踩踏后值不变），负值数据触发（值完全错误）。
- **L0_009/010/012**：省显存分支 mm0（input @ weight^T）精度问题，与数据值范围和 dtype 相关。
- **L0_020**：BT=1 边界场景，tiling 切分导致尾块处理异常。
- **L0_031**：省略 sumExpLogits 输入时 tiling 异常。
- **L0_022**：grad 广播（size-1 维）不被算子支持。

## 6. golden.py 当前内容

golden.py 使用 `__golden__` 字典注册，同时支持 kernel（numpy）和 aclnn（torch）两种模式：

- **kernel golden**：`fused_linear_cross_entropy_loss_grad_golden`（numpy 实现）
- **aclnn golden**：`aclnn_fused_linear_cross_entropy_loss_grad_golden`（torch 实现，staticmethod）

golden 逻辑：
1. 高性能分支（softmax 非空）：softmax update → mul grad → matmul
2. 省显存分支（softmax 为空）：input @ weight^T → exp/normalize → update → mul grad → matmul

## 7. 待完成任务：cross_check + xpu-perf

### 步骤 1：GPU 侧启动 xpu_server

```bash
ssh gpu-20102 "cd ~/ops-test-kit && nohup python3 -c '
import sys; sys.path.insert(0,\".\")
from ttk.remote.server.xpu_server import run_server
run_server(port=9097, bind=\"0.0.0.0\", devices=\"0\")
' > /tmp/xpu_server.log 2>&1 &"

# 验证
ssh gpu-20102 "curl -s http://127.0.0.1:9097/v1/heartbeat"
# 期望返回：{"status": "ok", "device_count": 1, ...}
```

### 步骤 2：NPU 侧建立 SSH 隧道

```bash
setsid ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -N -L 19097:127.0.0.1:9097 gpu-20102 < /dev/null > /tmp/ssh_tunnel.log 2>&1 &

# 验证
curl -s http://127.0.0.1:19097/v1/heartbeat
```

### 步骤 3：golden.py 添加 cross_check 支持

需要在 golden.py 中添加：

```python
# third_party：指定三方参考实现
# 由于没有直接对应的 torch API，需要写一个函数字符串或 dict
# third_party 在远端 GPU 上执行，接收 torch.Tensor

third_party = {
    "torch": "fused_linear_cross_entropy_loss_grad_golden"
    # 或者用一个独立的 torch 函数名
}

# tolerance：cross_check 精度标准
tolerance = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}
```

注意：
- cross_check 只支持 float16/bfloat16/float32
- bool/uint8/int32/int64 输入的精度比对会被跳过
- third_party 的函数在远端 GPU 执行，接收 torch.Tensor，返回 list[torch.Tensor]
- 需要确保 third_party 函数名在远端可解析（或用字符串形式的完整函数路径）

### 步骤 4：运行 cross_check + xpu-perf

```bash
# 环境准备
source /home/m00813309/cann_20260812/cann/set_env.sh
export LD_LIBRARY_PATH=/home/m00813309/cann_20260812/cann-9.2.0/opp/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
touch /tmp/TTK_FORCE_MEMORY_OVERRIDE

# 运行（先跑单条）
cd /home/m00813309/gitcode/ops-test-kit
python3 -m ttk kernel \
  -i /home/m00813309/gitcode/ops-nn/matmul/fused_linear_cross_entropy_loss_grad/tests/st/ttk_kernel_fused_linear_cross_entropy_loss_grad.csv \
  --plugin /home/m00813309/gitcode/ops-nn/matmul/fused_linear_cross_entropy_loss_grad/tests/assets/ \
  -t fused_linear_cross_entropy_loss_grad_bf16_bool_i64 \
  --compare cross_check \
  --xpu-perf \
  --single-log \
  --process-count 1 \
  --proc-timeout 90 \
  --npu-timeout 60000
```

### 步骤 5：查看结果

```bash
# 控制台输出会有：
# DYN_PERF: NPU耗时(us)
# DYN_GOLD: cross_check 结果
# xpu_metrics: GPU 侧 device_us, peak_memory_mb

# 结果 CSV
python3 -c "
import csv
with open('result.csv') as f:
    for row in csv.DictReader(f):
        print('NPU:', row['dyn_perf_us'], 'us')
        print('GPU:', row['xpu_metrics'])
        print('precision:', row['precision_metrics'])
"
```

## 8. 常见问题

### Q: rtStreamSynchronize 卡住

用 `cann_20260812`（新版 CANN），不要用 `cann_0730`（旧版）。

### Q: ACLNN 模式 warmup 卡住

加 `--warmup false`。Kernel 模式不需要。

### Q: 内存不足 "Task paused because of insufficient memory"

```bash
touch /tmp/TTK_FORCE_MEMORY_OVERRIDE
```

### Q: forkserver 报错

确认 `instance_base.py` 第 68 行已改为 `fork`。

### Q: torch_npu 加载失败

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

### Q: 算子未找到 / platform not supported

确认自定义算子包已安装：
```bash
find $ASCEND_HOME_PATH/opp/vendors/custom_nn -name "*fused_linear*"
```

如未安装：
```bash
/home/m00813309/gitcode/ops-nn/build_out/cann-ops-nn-custom_linux-x86_64.run --quiet --install-for-all
```

### Q: cross_check 报 "no third_party output"

远端 xpu_server 不可达。检查：
1. xpu_server 是否在 GPU 侧运行
2. SSH 隧道是否建立
3. `curl -s http://127.0.0.1:19097/v1/heartbeat` 是否返回正常

## 9. 参考文档

- TTK cross_check 操作指南：`ops-test-kit/docs/cross_check_xpu_perf_guide.md`
- TTK 用例编写：`ops-test-kit/.claude/skills/ttk-how-write-case/SKILL.md`
- TTK 插件编写：`ops-test-kit/.claude/skills/ttk-how-write-plugin/SKILL.md`
- 算子 spec.yaml：`ops-nn/matmul/fused_linear_cross_entropy_loss_grad/docs/spec.yaml`

## 10. 算子开发与验证过程中遇到的问题及解决方案

### 10.1 算子 A5 适配阶段

#### 问题 1：`DEPENDENCIES mat_mul_v3` 导致编译拉入其他算子

- **现象**：编译 `fused_linear_cross_entropy_loss_grad` 时拉入了 `mat_mul_v3` 等其他 matmul 算子，编译时间从 5 分钟暴增到 40 分钟。
- **根因**：`op_host/CMakeLists.txt` 中 `DEPENDENCIES mat_mul_v3` 声明了不必要的依赖。
- **解决**：去掉 `DEPENDENCIES mat_mul_v3`。host 代码只用了 CANN SDK 的 `matmul_tiling::MultiCoreMatmulTiling`，无实际依赖。

#### 问题 2：`DTYPE_INPUT` 等宏硬编码导致 8 个 kernel 二进制相同

- **现象**：8 个 dtype 组合编译出的 kernel `.o` 文件大小相同（156992 bytes），md5 也相同。
- **根因**：`fused_linear_cross_entropy_loss_grad_tiling_data_def.h` 中 `#define DTYPE_INPUT bfloat16_t` 硬编码，编译器 `-DDTYPE_INPUT=half` 宏被覆盖。
- **解决**：改为 `#ifndef DTYPE_INPUT` 保护，让编译器命令行宏优先。

#### 问题 3：手动 tiling 覆盖 `GetTiling` 返回值

- **现象**：去掉 `SetFixSplit` 和手动 `set_stepKa/stepKb/depthA1/depthB1` 后，算子执行结果变化。
- **根因**：之前手动设置的 tiling 参数可能违反 TCubeTiling 约束（如 `depthA1 = stepM * stepKa * db`）。
- **解决**：去掉所有手动 tiling 覆盖，让 `GetTiling` 自动计算。但这改变了 A2/A3 的 tiling 行为（见第 10.5 节）。

#### 问题 4：`CheckPlatformSupported` 不识别 A5 设备

- **现象**：ST 测试全部报 `361001 Current platform is not supported`。
- **根因**：设备实际型号 `Ascend950PR_9589`，`GetSocVersion()` 返回值不在 `SocVersion` 枚举中（枚举只有 `ASCEND950`，9589 没有对应条目）。
- **解决**：在 `CheckPlatformSupported` 中增加 `npuArch == NpuArch::DAV_3510` 判断，通过架构而非 SocVersion 识别 A5 平台。

#### 问题 5：kernel 二进制未生成

- **现象**：`.run` 包安装后 kernel 目录为空，ST 报 `561103`（kernel 找不到）。
- **根因**：`build_out` 中的旧包缓存导致增量编译没有重新生成 kernel `.o` 文件。
- **解决**：`rm -rf build/` 清空后全量编译，8 个 kernel `.o` 文件正确生成。

#### 问题 6：ST 测试二进制链接到旧 CANN 路径

- **现象**：安装了新算子包到 `cann_0730`，但 ST 测试二进制链接的是 `cann_0722`（旧路径）。
- **根因**：ST 的 CMakeLists 缓存了旧的 CANN 路径。
- **解决**：`rm -rf build-real/` 后重新 `cmake .. && make`。

#### 问题 7：`LD_PRELOAD` 加载自定义算子

- **现象**：算子包安装到 `opp/vendors/custom_nn/` 后，ST 仍然调用内置算子（`libopapi.so` 中的）。
- **根因**：内置 `libopapi.so` 符号优先级高于自定义 `libcust_opapi.so`。
- **解决**：`export LD_PRELOAD=.../libcust_opapi.so` 强制加载自定义算子。

### 10.2 精度调试阶段

#### 问题 8：DumpTensor 定位 mm1 输出错误

- **现象**：高性能分支 mm1（softmax @ weight）输出值为 -576.5，golden 应为 ±1 量级。
- **调试过程**：在 kernel 中插入 `#ifdef DEBUG_DUMP` 的 DumpTensor 和 PRINTF，按 desc 编号追踪数据流：
  - desc=100（AIV Mul 后 softmax）→ 正常
  - desc=200（AIV Cast 后 half）→ 正常
  - desc=300（AIV CopyOut 后 half）→ 正常
  - desc=400（AIV ND2NZ 后 workspace）→ 正常
  - desc=500（AIC mm1 输出 gradInput）→ **错误**
- **结论**：AIV 侧数据正确，问题在 AIC 侧 MatmulImpl 计算。

#### 问题 9：交叉验证发现失败模式与 dtype 和数据值相关

- **现象**：相同 shape 下，fp16+bool+i32 失败但 bf16+bool+i32 通过；全1数据通过但负值数据失败。
- **调试过程**：设计交叉验证用例 L0_032~037，控制变量对比。
- **结论**：失败与 `ProcessUpdate` 中 DataCopyPad 写入负值 softmax 后踩踏相邻数据有关。bf16 容差更大（rtol=1e-2 vs fp16 的 1e-3）掩盖了踩踏造成的偏差。

#### 问题 10：`ENABLE_CV_COMM_VIA_SSBUF` 编译选项影响

- **现象**：怀疑 A5 的 CV 同步机制（`-DENABLE_CV_COMM_VIA_SSBUF=true`）可能导致核间通信异常。
- **调试过程**：在 `LaunchMM1` 前加 `PipeBarrier<PIPE_ALL>`，但无效。
- **结论**：排除 CV 同步问题。PipeBarrier 无效说明问题不在时序，而在数据本身。

### 10.3 A2/A3 验证阶段

#### 问题 11：A2/A3 环境缺少编译器和 Python 依赖

- **现象**：`bash build.sh` 报 `No CMAKE_CXX_COMPILER` 和 `invalid command 'bdist_wheel'`。
- **解决**：`yum install gcc-c++` + `pip3 install wheel`（用阿里云镜像源）。

#### 问题 12：A2/A3 ST CMakeLists 不匹配 aarch64 路径

- **现象**：`fatal error: aclnn_util.h: No such file or directory`。
- **根因**：CMakeLists 硬编码了 `x86_64-linux` 路径，A2/A3 是 `aarch64-linux`。
- **解决**：修改 CMakeLists 自动检测架构子目录，同时修正 `opp/vendors` 路径前缀。

#### 问题 13：A2/A3 验证结果与 A5 完全一致

- **现象**：28 PASS / 9 FAIL，失败的用例和数值完全相同。
- **结论**：9 个失败是**原始算子 bug**，在 A2/A3 上就存在，不是 A5 适配引入的。A5 适配没有引入新的精度问题。

### 10.4 TTK 框架迁移阶段

#### 问题 14：TTK `forkserver` 模式报 signal handler 错误

- **现象**：`TypeError: signal handler must be signal.SIG_IGN, signal.SIG_DFL, or a callable object`。
- **根因**：A5 容器环境的 `multiprocessing forkserver` 模式与 signal handler 不兼容。
- **解决**：`instance_base.py` 第 68 行改为 `multiprocessing.get_context("fork")`。

#### 问题 15：TTK 缺少 Python 依赖

- **现象**：`ModuleNotFoundError: No module named 'psutil'/'sympy'/'scipy'/'ml_dtypes'/'torch'`。
- **解决**：逐个安装 `pip3 install psutil sympy scipy ml_dtypes torch`。

#### 问题 16：TTK ACLNN 模式无法解析自定义算子 API 签名

- **现象**：`get_api_params("aclnnFusedLinearCrossEntropyLossGrad")` 返回 Not found。
- **根因**：TTK 从 CANN 的 `aclnnop` 头文件目录扫描 API 签名，自定义算子头文件不在扫描路径中。
- **解决**：在 `golden.py` 中调用 `register_api_params` 手动注册 API 签名（11 个 ParamInfo）。

#### 问题 17：TTK golden 函数参数绑定问题

- **现象**：`TypeError: golden() takes from 6 to 10 positional arguments but 11 were given`。
- **根因**：TTK `getattr(cls, 'golden')` 获取的是未绑定方法，Python 3 中需要额外传 `self`。
- **解决**：用 `staticmethod(_golden_impl)` 赋值给类属性，避免 self 绑定问题。

#### 问题 18：TTK CSV 格式问题

- **现象**：`TypeError: 'tuple' object is not callable` 和 `CASE_FIELD_AMBIGUOUS`。
- **根因**：CSV 中 shape 元组之间缺少逗号分隔（`)(` 应为 `),(`）；`\r\n` 换行符导致解析异常。
- **解决**：修正 `)(` → `),(`；用 `sed -i 's/\r$//'` 去除 `\r`。

#### 问题 19：TTK tolerance 不接受 `isclose`

- **现象**：`InvalidSpecError: 'isclose' is a framework enhancement/alias (CLI-only via --compare)`。
- **根因**：`Spec.tolerance` 只接受 `stat_rel_err`/`binary_equal`/`cross_check`/`quant`，`isclose` 只能通过 `--compare` 命令行指定。
- **解决**：改为 `"standard": "stat_rel_err"`。

#### 问题 20：TTK ACLNN 模式 `rtStreamSynchronize` 卡住

- **现象**：算子执行成功（`aclnnFusedLinearCrossEntropyLossGrad() Success`），但 `rtStreamSynchronize` 无限等待。
- **调试过程**：
  - 尝试 `aclrtSynchronizeStream` 替代 → 同样卡住
  - 尝试 `aclrtSynchronizeDevice` → 同样卡住
  - 尝试 `--warmup false` → **ACLNN 模式通过**
  - 对比 `aclnnAdd`（内置算子）→ 同样卡住（旧 CANN）
  - 换用新 CANN `cann_20260812` → `aclnnAdd` 通过，自定义算子仍卡住（ACLNN 模式）
  - Kernel 模式不需要 `--warmup false`，直接通过
- **根因**：旧 CANN `cann_0730` 的 runtime API 在 A5 上有 stream sync 兼容性问题。ACLNN 模式的 warmup kernel 在 A5 上会导致 stream 状态异常。
- **解决**：
  - CANN 用 `cann_20260812`（新版）
  - ACLNN 模式加 `--warmup false`
  - Kernel 模式不受影响

#### 问题 21：TTK 内存不足

- **现象**：`Task paused because of insufficient memory, available: 55GB, total: 125GB`。
- **解决**：`touch /tmp/TTK_FORCE_MEMORY_OVERRIDE` 跳过内存检查。

### 10.5 算子代码修改对 A2/A3 的影响

#### 问题 22：去掉手动 tiling 覆盖影响 A2/A3 行为

- **现象**：`tiling.cpp` 中去掉 `SetFixSplit` 和手动 `set_stepKa/stepKb/depthA1/depthB1` 后，A2/A3 的 tiling 参数会变化。
- **根因**：原来固定 `stepKa=4, stepKb=4, depthA1=8, depthB1=8`，改为 `GetTiling` 自动计算后参数可能不同。
- **影响**：可能影响 A2/A3 的性能或精度。
- **解决**：在 `verify-st-a2a3` 分支上已恢复原始算子代码（`git checkout HEAD -- tiling.cpp`），不影响 A2/A3。A5 适配的修改只在 master 分支的 worktree 中。
- **建议**：后续可以用 `#ifdef` 或平台判断隔离 tiling 修改，让 A2/A3 保持原有逻辑。

### 10.6 测试用例设计不足

#### 问题 23：大 shape 用例全部使用特殊值

- **现象**：28 个 PASS 用例中，大 shape（BT/V/H > 256）的用例全部使用 inf/nan/0/±max 特殊值。
- **根因**：自研 ST 测试用例设计时，大 shape 主要用于验证极端输入处理，没有覆盖大 shape + 正常随机数据的组合。
- **影响**：大 shape 下的正常精度实际上没有验证。
- **建议**：使用 CANNBot 的 `ascendc-whitebox-design` skill 重新生成测试用例，该 skill 的 `pick_dims.py` 支持从 `lo/hi/count` 范围随机采样 shape，配合 TTK 的 `input_data_ranges` 随机生成数据，能更充分地覆盖参数空间。

#### 问题 24：fp16 + ProcessUpdate 路径精度未通过

- **现象**：fp16 + 随机 target_mask + 负值 softmax 的组合（最常见的实际使用场景）全部 FAIL（L0_007/008/036）。
- **根因**：`ProcessUpdate` 中 `DataCopyPad` 写入单个 float（4 字节）到 GM 时踩踏相邻 softmax 数据。
- **影响**：这是原始算子的 bug，在 A2/A3 上也复现。虽然不影响 A5 适配的正确性评估，但算子本身在 fp16 路径下存在严重精度问题。
- **建议**：后续修复 `ProcessUpdate` 中的 `DataCopyPad` 调用，确保 4 字节写入不踩踏相邻数据。
