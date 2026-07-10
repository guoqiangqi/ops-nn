# Comparative report — Quantize (ascend910b)

- **Operator:** `Quantize` (`aclnnQuantize`), experimental ascend910b SoC-extension
- **Target SoC:** ascend910b (Ascend 910B3), CANN 9.0.0
- **Date:** 2026-07-10
- **Verdict:** **N/A — no runnable baseline exists on this SoC** (rung 4). This is not a miss; it is the honest outcome for an op with no pre-existing default implementation on the target SoC.

## Baseline detection (why N/A)

The comparative step benchmarks a new op against the **pre-existing default implementation it replaces**. For `Quantize` on ascend910b there is none:

1. **No deployed CANN builtin.** `Quantize` is absent from the installed CANN 9.0.0 op-info for *every* SoC probed:
   ```
   $ for soc in ascend910b ascend910_93 ascend950 ascend310p ascend910; do
       grep -lq '"Quantize"' $ASCEND_OPP_PATH/built-in/op_impl/ai_core/tbe/config/$soc/aic-$soc-ops-info-*.json
     done
   → absent for all five SoCs
   ```
   So there is no deployed builtin routing (via `aclnnQuantize` or a framework API) to time against.

2. **No runnable in-repo implementation on 910b.** The only open-source implementation of `Quantize` is the source repo's `quant/quantize`, whose kernel/tiling/`AddConfig` cover **ascend950 only** (arch35 / regbase, guarded `#if __NPU_ARCH__==3510`). It cannot execute on ascend910b (DAV_2201) hardware, so it is not a runnable timing baseline for this SoC.

3. **No canndev TBE/DSL reference** for this op.

An aclnn decomposition (Div→Add→Round→Cast) could be assembled, but it is **not the default `Quantize` path this op replaces** — inventing one would be a fabricated baseline, which this step explicitly does not do.

## Correctness (already validated — see step 3)

Accuracy was validated independently against a CPU golden `saturate_cast_to_y(rint(x/scales + zero_points))` via ATK (pyaclnn vs cpu, `stand_quantize`, |diff|≤1):

- **208 / 208 PASS (100.0%)** — see `tests/reports/atk_result.json` and `tests/st/aclnnQuantize/`.

## Performance

No relative target applies (rung 4, no baseline). Absolute latency was not benchmarked as part of this comparative step because there is nothing to compare against; if an absolute us/op figure is later required, capture it with `msprof op --warm-up>=10 --launch-count>=5` (or ATK `performance_device`) over the representative (shape, dtype) set from the ST suite. The kernel is the standard 910b elementwise+broadcast quantize path (unified fp32 compute, per-channel scale/zp read by runtime dtype).

## Conclusion

`Quantize` on ascend910b is a **from-absent SoC extension with no pre-existing default** on the target silicon → comparison is **N/A**. Functional correctness is fully established (ATK 208/208). This file is development scaffolding; the PR description's comparative section should simply state "no runnable baseline on ascend910b (op not deployed for any SoC; ascend950-only source impl not runnable on 910b); accuracy validated via ATK 208/208."
