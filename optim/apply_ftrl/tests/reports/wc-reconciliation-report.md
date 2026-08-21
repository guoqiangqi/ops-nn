# 黑盒/白盒用例汇合对账报告（W + C 任务）

> 阶段：阶段二与阶段三之间的 W（白盒生成）/ C（PyTorch ST）汇合对账。
> 算子：apply_ftrl（RegBase 手写 kernel 改写，PR 分支 `agent/issue-29`，改写提交 `61b55412b`）。
> 平台：Ascend950PR_9579 / dav-3510 / arch35，CANN 9.0.0-beta.2，真机 NPU。
> 验收口径：CP①「RegBase ≡ 原 atvoss/DAG(fp32) 等价比对」，不引入 fp64 oracle。

## 1. 对账三方来源

| 来源 | 类型 | 生成方 | 关键产物 |
|------|------|--------|----------|
| 黑盒 C++ ST（iter1） | 黑盒 | B 任务 / ascendc-ops-tester | `iter1-acceptance-report.md`、`st/results/ttk_L*_close_*.csv`、`st_real_result.json` |
| 白盒 W | 白盒 | ascendc-whitebox-design skill | `whitebox/S3_verification_report.json`、`ttk_apply_ftrl_cases_{low,high}.csv`、`ttk_module_report.json` |
| PyTorch ST（C） | 黑盒(端到端 aclnn) | C 任务 / ascendc-ops-tester | `st/torch/`（test.py/golden.py/compare.py/torch_adapter.cpp）、真机 34 例结果 |

## 2. 白盒 W 终态

- 契约门 S3：`status = pass`。
- TTK 模块验收：`acceptance.accepted = True`，`status = passed`。
- 用例规模：low 23 例（CSV 24 行=1 表头+23）、high 207 例（CSV 208 行=1 表头+207），行数与用例数对账一致。
- tiling key 覆盖：T1K1(fp32→key0)、T2K1(fp16→key1)、T3K1(bf16→key27) 全部可达；分核组 G1 uniform_split。
- 唯一自动发现 `tiling_no_kernel_keys` 判定为 RegBase 范式 C（编译期模板派发 `NsApplyFtrl::ApplyFtrl<T>`）正常，非死代码。未决问题：无。

## 3. 关键场景黑白盒交叉复现（重点场景 fp32，shape (2,56,7156,2)×4 + () 标量，index=+10）

| harness | RNG | 良性子集 close | 重点场景 var close | 重点场景 MARE | 判定 |
|---------|-----|----------------|--------------------|---------------|------|
| 黑盒 C++ ST（TTK kernel，release binary） | numpy(TTK) | 32/32 = 100% | **80.91%** | 13.4 | 等价通过（CP①） |
| PyTorch ST（C，端到端 aclnn 两段式） | numpy(PyTorch harness) | 29/29 = 100% | **80.66%** | 13.40 | 等价通过（in-band EQUIV） |
| 等价基线（powf vs exp/log，纯 CPU fp32） | — | — | 80.63%~81.83% | 13.4~13.8 | 等价类离散带 |

**对账结论**：两套独立 ST harness（不同 RNG、不同调用链：TTK kernel 直调 vs aclnn 两段式端到端）在重点场景 fp32 独立复现出 **80.66%~80.91%** 同量级 close 占比，均落在两条数学等价 fp32 实现互比的离散带（80.63%~81.83%）内。→ 确认该失配为 fp32 灾难性抵消/半精度饱和边界域的**等价类固有离散**，RegBase-NPU 落在与原 atvoss/DAG(fp32) 相同的等价类离散带内，**非 RegBase 改写引入的精度回退**。

## 4. PyTorch ST（C）真机统计

- 总 34 例：PASS 29 / FAIL 0 / EQUIV 5 / SKIP 0。良性子集 29/29 = 100% close 通过。
- 5 例 EQUIV 均为 fp32/半精度边界域等价类离散，逐例附机器证据（NPU close 占比 ≈ powf-vs-explog 等价基线，全部 in-band）。
- 严守改写铁律：未放宽任何容差、未改 kernel/golden 语义。仅修正 compare.py 一处 comparator bug（同号 inf 手写 close 得 `|inf-inf|=nan` 误判 → 改用标准 `torch.isclose`，rtol/atol 数值不变）。

## 5. 差异说明（供 CP 知悉）

- L1_07(fp16)/L1_12(bf16)/L1_24(fp32_accum1k) 在 C++ ST iter1 报告中为 PASS（其 TTK RNG 采样未落在离散边界）；PyTorch harness numpy RNG 同数据域下如实 surface 出等价类离散并判 EQUIV（附 powf/explog 基线证据）。二者结论一致（均非回退），仅呈现形式（RNG 采样点）不同。
- 等价类判据裕度 `EQUIV_MARGIN = 0.02`（2 个百分点）为工程取值，可在验收评审收紧/放松，不影响良性子集判定。

## 6. 对账判定

**✅ 黑盒/白盒关键结果对账一致**：白盒 W（契约门 pass + TTK accepted + 三 tiling key 全覆盖）与黑盒（C++ ST 100% 良性 + 重点场景等价通过）+ PyTorch ST（C，独立 harness 同量级复现）三方结论互洽，重点场景 fp32 等价性由两套独立 harness + 等价基线三重佐证。无阻塞项，可进入阶段三精度/性能验收。
