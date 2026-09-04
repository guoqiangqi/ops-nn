# 迭代一穿刺汇总（PROBE_SUMMARY）

| 任务 | 状态 | 重试次数 |
|------|------|----------|
| probe_p2_fp32_fullaxis | ✅ | 0 |
| probe_p2_fp16_inner_axis | ✅ | 0 |

> 由主 Agent 于 Wave 1 汇总时创建（两穿刺任务并行执行，各自维护 RESULT.md，避免并发写冲突）。
> 迭代二穿刺（probe_p0_bf16 / probe_pinf_bf16 / probe_pninf_bf16 / probe_pother_negp_bf16 / probe_geir_dyn）待迭代二 Wave 1 启动后追加行。

## 关键结论（传导迭代二）

1. 框架接入方式已验证：`ReduceSch<REDUCE_TPL_VALUE, P2Dag>` + AR normal tiling 字段构造可复用主线（probe_p2_fp32_fullaxis）
2. bisheng ASC（`__vector__` 直调）编译 atvoss 需要 prelude 头方案：`#define __CCE_AICORE__ 3510` + `MicroAPI = Reg` 别名（probe_p2_fp32_fullaxis 的 `lp_norm_reduce_probe_prelude.h`）
3. atvoss 头与 ccec `<<<>>>` 混编不兼容 → 两阶段编译（`--aicore-only` + host 手动 `aclrtBinaryLoadFromData` 启动）（probe_p2_fp16_inner_axis）
4. 本机默认 ASCEND_HOME_PATH 指向系统 cann-9.1.0，run 脚本必须显式 source 本工作目录 CANN（Ascend/cann/set_env.sh）
5. AR pattern 尾轴归约（axes=[-1]）bitwise 精确，负轴归一正确，确定性复现通过
