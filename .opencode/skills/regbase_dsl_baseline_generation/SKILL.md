---
name: regbase_dsl_baseline_generation
description: Generate regbase-style AscendDSL baseline code from functional PyTorch
---

## What I do

Generate initial **regbase** AscendDSL code, aligned to arch35 VFCompute + register-based compute style.

## When to use me

Use this when you need DSL baseline generation for regbase scenarios (register compute path), not the legacy UB-only compute style.

## Workflow

1. Read input functional PyTorch code `{op_name}_functional.py`
2. Select reference examples(such as softmax):
   - input example: `references/input_example`
   - output example: `references/output_example`
3. Read regbase DSL spec: `references/ascendDSL.py`
4. Generate regbase Ascend DSL code
5. Save to `output/{op_name}/{op_name}_dsl.py`

## Input Explain

- **[module_fn]**: pure PyTorch functional implementation
- **[Model Definition]**: `Model(nn.Module)` calling `module_fn`
- **[Configurations]**: shape/hyper-parameters and input helper methods

## Regbase Generation Requirements

1. Output must follow `references/ascendDSL.py` exactly.
2. Kernel must keep `copyin -> compute -> copyout` structure.
3. In compute stage, use `with tl.VFCompute():` for vector register compute path.
   In VFCompute(), you can use MicroAPI *ONLY*.
4. **Namespace rule**:
   - Non-VFCompute APIs keep `tl.*` (e.g. `tl.copyin`, `tl.load`, `tl.alloc_ub`)
   - VFCompute register APIs use `tl.micro.*` (e.g. `tl.micro.create_reg`, `tl.micro.vadd`)
5. Mask rule:
   - For aligned main loop, mask can be omitted (default `MASK_ALL`)
   - For tail/unaligned branch, pass explicit mask
6. Prefer symbolic vector length style (`VEC_LEN`) over hardcoded per-op magic numbers.
7. Host function arguments must match `module_fn` arguments.
8. Launch only one kernel.
9. Natural-language comments are mandatory in generated DSL.
