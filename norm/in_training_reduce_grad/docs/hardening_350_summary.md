# in_training_reduce_grad 算子加固整改与 ascend350 平台支持

- 分支：`JasonZhang88/ops-nn` `reduceGrad`（HEAD `27b157996`，rebase 上游 `cann/ops-nn` master）
- 关联 Issue：[cann/ops-nn#7370](https://gitcode.com/cann/ops-nn/issues/7370)
- PR：[cann/ops-nn/merge_requests/12592](https://gitcode.com/cann/ops-nn/merge_requests/12592)
- Origin（信息来源）：海思（CI 复现命令与失败现象、mSan initcheck 报告、350 平台支持要求）

---

## Background（背景信息）

### 1. in_training_reduce_grad 算子加固整改

#### 1.1 精度问题

**用例名**：`INTrainingReduceGrad_L0_006`、`INTrainingReduceGrad_L0_023`

**复现命令**（CI 环境）：

```bash
python3 -m ttk geir -i /home/CI/run_csv/INTrainingReduceGrad/INTrainingReduceGrad_l0.csv \
    --plugin /home/CI/golden/INTrainingReduceGrad/ --device-whitelist=0 -c --xpu-perf --dl=1 \
    -t INTrainingReduceGrad_L0_006
```

**问题现象**（2026-10-14 12:30:43 CI 日志）：

```
[COMPARE] [933052 INTrainingReduceGrad_L0_006 OnGeirCompare] [logging.py:134]:
Comparing geir_INTrainingReduceGrad_L0_006 with cross_check
Output 0 Precision is FAIL

【用例 INTrainingReduceGrad_L0_006】
+--------------------------------------+
| MODE | Performance | Comparison |
+--------------------------------------+
| CST | 25.467 | FAIL |
+--------------------------------------+
| DYN | DYN_OFF | DYN_OFF |
+--------------------------------------+
| STATUS | FAIL | FAIL |
+--------------------------------------+
```

两例同属极值/次正规数值族失败（定位轮证据：L0_023 dyn mare=31.27×（`failed_result_old.csv`）/ cst=18.81×（`verify_geir_result.csv`）；L0_006 三模式 NaN/Inf mismatch，dyn 失败 747 元素 / cst 2241 元素）。

#### 1.2 内存问题

`MultiCopyParams` 结构体（`kernel_struct_data_copy.h:129-132`）为纯聚合、无 NSDMI：

```cpp
struct MultiCopyParams {
    MultiCopyLoopInfo<dim> loopInfo;
    T constantValue;          // 无默认成员初始化
};
```

算子内核声明 `MultiCopyParams` 数组后 Init/Setup 只写 `loopInfo`、从未写 `constantValue`；而三参 NDDMA 重载 `DataCopy(dst, src, params)`（`kernel_operator_data_copy_intf_impl.h:1879-1883`）**无条件**传值 `params.constantValue`（与 `NdDmaConfig` pad 是否设置无关）→ 确定性未初始化读（UB），mSan initcheck 报 `uninitialized read of size 4 on PRIVATE`。

### 2. in_training_reduce_grad 算子支持 350 平台

ascend350 平台支持需求（海思）：与 ascend950 同为 dav_3510 架构，共享 arch35 内核与 tiling。

---

## 修复内容

### 修复 1：精度问题（L0_023 / L0_006，双端修复）

**L0_023——双重开方精度缺陷**（内核 + golden）：

| 端 | 根因 | 修复 | 提交 |
|---|---|---|---|
| 内核 | `AscendC::Sqrt`（INTRINSIC）~2 ULP 近似经两次除法传播放大（隔离实验 ATTR-F：全链 3 ULP，2 ULP 来自开方） | `data_sqrt` 改 `SqrtConfig{PRECISION_0ULP_FTZ_FALSE}` 正确舍入开方（ATTR-F 复测 0 ULP） | `2c853648c` |
| golden | 真值参考 torch fp32 开方，~20% 输入偏离正确舍入 1 ULP；与三方镜像共享偏差使 cross_check 分母趋零 | golden 真值链升级**全程 fp64**（含开方），出口窄回输入 dtype；ThirdPartyImpl 保持 fp32 竞品自然精度 | `2c853648c`、`39df13c7b` |

```cpp
// op_kernel/arch35/in_training_reduce_grad.h
constexpr AscendC::SqrtConfig kPreciseSqrtConfig = {AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};
AscendC::Sqrt<float, kPreciseSqrtConfig>(buf_[B5].Get<float>(), buf_[B5].Get<float>(), count);
```

```python
# tests/assets/golden.py —— 真值链全程 fp64
dy_t = torch.from_numpy(dy_np.astype(numpy.float64))
variance_t = _align_stat(variance_np, dy_t.ndim, torch.float64)
```

**L0_006——max-float 精确消融假象（结论反转：缺陷在参考实现）**：

- 该输入构造使 `offset = res_beta×(−1/num)` 与 `t/data_sqrt`（商 ~e35）在 fp32 下恰好抵消：旧 fp32 golden 得 ±0.0，NPU 得 ∓inf；
- fp64 真值链证明该位置主要为 ±inf——旧 golden 的 ±0.0 属 fp32 精确消融算术假象，**NPU 输出更接近精确值**；
- 修复：golden 全链 fp64（`39df13c7b`，与 L0_023 golden 侧同一提交），消除上溢级联、精确消融、开方偏差三类假阳性。

**遗留如实声明**：修复后 L0_006 的 golden 99.9% 为 ±inf（dump 实测：golden 862785 inf + 747 零；NPU 全量 ±inf；三方 2241 零），**该用例已无逐位鉴别力**——`gamma=+3.4e38`/`mean=−3.4e38` 类全溢出构造的数据域收紧属 ST 资产后续治理项，非本 PR 交付内容。

### 修复 2：内存问题（NDDMA 参数未初始化读）

参照仓内范本（`bn_training_update.h:338` Init 显式置零 / `batch_norm3d_ra_full_reduce.h:233` 聚合初始化），声明处值初始化（提交 `10427ee75`）：

```cpp
// Two NDDMA param sets: one for T-typed (dy/x), one for float-typed (aux inputs)
// 值初始化消除未初始化读：MultiCopyParams 为纯聚合（constantValue 无 NSDMI），
// 三参 DataCopy 重载无条件读取 params.constantValue；本算子 pad 关闭时该值
// 不参与搬运语义，置零仅消除 UB（mSan initcheck）。
AscendC::MultiCopyParams<T, ND> nddmaParamsT_[2]{};     // dy, x
AscendC::MultiCopyParams<float, ND> nddmaParamsF_[5]{}; // variance, mean, res_gamma, res_beta, gamma
```

pad 关闭时 constantValue 不参与搬运语义，置零仅消除 UB、无行为变化。

### 修复 3：ascend350 平台支持（提交 `1b1eca2a1`）

```cmake
# CMakeLists.txt
set(SUPPORT_COMPUTE_UNIT "ascend950" "ascend350")
set(SUPPORT_TILING_DIR "arch35" "arch35")
add_kernel_sources(COMPUTE_UNITS ascend950 ascend350 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")
```

```cpp
// op_host/in_training_reduce_grad_def.cpp
this->AICore().AddConfig("ascend950", aicoreConfig);
this->AICore().AddConfig("ascend350", aicoreConfig);   // 共用同一 aicoreConfig
```

新增 `op_host/config/ascend350/in_training_reduce_grad_binary.json`（fp16/fp32 × NCHW/NHWC 4 组二进制配置）。

---

## 验证结论

| 验证项 | 结果 |
|---|---|
| Issue 两例复跑（Kernel dyn + GEIR cst 双通路，HEAD 同源二进制） | **2/2 PASS**（L0_023 mare=1.0 / mere=0.36 / rmse=1.0，阈值 10/2/2） |
| 内存修复板级回归（`cvfix_spec31.csv`） | 23 PASS + 8 负向受控拒绝，与全部历史基线一致（零行为变化） |
| 第九轮全量 | Kernel L1 **520/520**、GEIR L1 **520/520**、spec 边界 31 例、L2 负例 63/63 受控拒绝 |
| 确定性 | Kernel/GEIR 双通路 53 用例 ×10 轮 MD5 全一致 |
| UT | 29/29 |
| 包构建 | `--soc=ascend950/ascend350` 双平台通过 |

证据文件：`CannbotHarness/ascendc-operator-validation/validation-runs/p1-attribution-20261020/`（issue1020_kernel_dyn2 / issue1020_geir_verify / cvfix_spec31 / cvfix_issue1020 / full2b / full2_geir / r9x 系列 CSV 与日志）。

## 提交清单（问题对应）

| 问题 | 提交 |
|---|---|
| 精度（内核开方） | `2c853648c` |
| 精度（golden fp64 真值链） | `39df13c7b` |
| 内存（NDDMA 值初始化） | `10427ee75` |
| 350 平台支持 | `1b1eca2a1` |
| 注释失实修正（"precise div"/FTZ 理由） | `f26fb58c5` |
| 0ULP 实验遗留（S12 Div/Muls 合回 CoefVF，逐位一致 + 性能 ~1-2%） | `27b157996` |

---

## Origin（信息来源）

海思。包含：CI 环境复现命令与失败现象（L0_006/L0_023，2026-10-14）、mSan initcheck 未初始化读报告（MultiCopyParams）、ascend350 平台支持要求。整改与验证由算子维护侧完成，详细分析见同目录 `issue7370_case_fixes.md`、`issue_fixes.md`、`golden_changes.md`。
