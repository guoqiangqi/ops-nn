# 模板穿刺结果 — apply_ftrl_fp16_align_nol1

| 项目 | 内容 |
|------|------|
| **Task Name** | apply_ftrl_fp16_align_nol1 |
| **TilingKey** | (FLOAT16, PAD_TAIL=0, HAS_L1=0) |
| **Dtype** | FLOAT16（内部 fp32 计算，入口 Cast→fp32，末尾 Cast→fp16 CAST_RINT） |
| **OpType / 算子** | ApplyFtrl / apply_ftrl |
| **实现方式** | Kernel 直调（ascendc-direct-invoke-template，Vector 分支），真实 NPU |
| **运行环境** | **NPU**（Ascend 910B3，device 0，dav-2201；libascendcl/libruntime 直链，无 simulator/camodel） |
| **状态** | ✅ 成功 |

## 穿刺目标

验证 **HAS_L1=0 模板键的静态裁剪正确**：`l1=0` 时 `sign(linear_t)·l1=0` ⇒ `x_res=-linear_t`，
gate `|linear_t|>0`；当 `linear_t=0` 时 `-0/quadratic=0`，故 **`var = -linear_t/quadratic` 对全元素成立**
（DESIGN §3.1 / §3.7 fast path）。需与通用路径（含 sign+gate，l1=0）数值一致。

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | ✅ 通过 | bisheng ASC 编译 dav-2201，无错误；executable `build/apply_ftrl` 生成 |
| NPU 运行 | ✅ 通过 | device 0（910B3）执行 `<<<40, stream>>>`，usedCore=40 |
| 快路化简正确性 | ✅ 通过 | fast-path golden 与 general-path golden（l1=0）**逐元素完全一致**（max\|Δ\|=0，三输出均 0） |
| 精度（三输出比对） | ✅ 通过 | var/accum/linear 均满足 FLOAT16 社区单标杆容差 |

### 精度指标（FLOAT16 社区标准；Threshold=2^-10≈9.766e-4）

> 判定：MERE=avg(\|act-gold\|/(\|gold\|+1e-7)) < Threshold **且** MARE=max(...) < 10×Threshold。
> golden 按 spec 公式（canndev apply_ftrl_d.py）在 fp64 计算，三输出全比对。

| 输出 | MERE (<9.766e-4) | MARE (<9.766e-3) | max_abs | 判定 |
|------|------------------|------------------|---------|------|
| var    | 1.767e-04 | 6.222e-04 | 2.438e-04 | ✅ |
| accum  | 1.793e-04 | 4.806e-04 | 4.883e-04 | ✅ |
| linear | 1.777e-04 | 7.085e-04 | 4.882e-04 | ✅ |

## 测试配置

- shape：totalElements=8192（16 整数倍 → PAD_TAIL=0 对齐尾块）；dtype=float16。
- 标量：lr=0.5、**l1=0.0**（HAS_L1=0 快路）、l2=0.1、lr_power=0.5。
- 张量：var∈[-1,1]、accum∈[0.5,1.5]（>0 避 Ln(0)）、linear∈[-1,1]、grad∈[-0.5,0.5]；
  无 _pow/Div 奇点（quadratic>0，accum_new>0）。
- Tiling：blockFactor=208（CeilAlign(CeilDiv(8192,40),16)）、ubFactor=208、usedCore=40；
  IN/OUT 队列 depth=2 双缓冲，10 个 fp32 scratch buffer，chunk≤2048。

## 关键发现 / 结论

1. **HAS_L1=0 快路化简正确**：`var = -linear_t/quadratic` 与通用 sign+gate 路径（l1=0）golden
   逐元素完全一致（差值精确为 0），DESIGN §3.1 化简推导得到数值验证。可安全静态裁掉
   2×Compare + 2×Select(sign) + gate Compare/Select + `Muls(sign,l1)`。
2. **fp32 内算 + fp16 出口策略有效**：三输出 MERE≈1.8e-4（约阈值 1/5），MARE≤7.1e-4（约 10×阈值 1/14），
   误差由末尾 fp16 CAST_RINT 主导，符合预期。
3. **`_pow` 分解（Exp(Muls(Ln(a),-lr_power))）数值正确**：accum_new^(-0.5) 与 numpy `**` 一致（base>0）。
4. **ABI（三输出）打通**：8 张量/标量输入 + var/accum/linear 三输出，accum=accum_new、linear=linear_t、
   var=fast-path，全部正确写回（穿刺工程用独立 out buffer 便于三输出比对）。
5. **迭代二整合可复用本 kernel**：fast-path 计算逻辑（S1–S6 + 化简 S7/S9）可直接并入统一
   `ApplyFtrl<T, PAD_TAIL, HAS_L1=false>` 分支；fp16 Cast 入/出策略可推广到 bf16（标量需借道 Cast，见 DESIGN §3.5）。

## 复现

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
cd experimental/optim/apply_ftrl/probe/apply_ftrl_fp16_align_nol1
bash run.sh                 # 编译 + 生成数据 + NPU 运行 + 三输出精度验证
bash run.sh --skip-build    # 复用已编译产物
```

## 产物

- `op_kernel/apply_ftrl_kernel.asc` — fp16 HAS_L1=0 fast-path kernel（fp32 内算）
- `op_kernel/apply_ftrl_tiling.h`  — ApplyFtrlTilingData + 常量
- `op_host/apply_ftrl.asc`         — host tiling + <<<>>> 直调（8 入 + 3 出）
- `scripts/golden.py`              — fp64 golden（general + fast 双算）
- `scripts/gen_data.py`            — fp16 数据生成 + 快路==通用路径断言
- `scripts/verify_result.py`       — MERE/MARE 三输出比对
- `CMakeLists.txt` / `run.sh`
