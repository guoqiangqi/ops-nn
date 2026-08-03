# Fix Conv Transpose Fixpipe Quant Scope Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Execute this plan inline and verify each step before proceeding.

**Goal:** Apply `NoQuant` for SplitK/SplitDk only in `LoadL0c2GmForNz2Dn`, while preserving existing quantization for Kernel Split H/HW paths.

**Architecture:** Keep `SetFixPipeQuantVal` as the common default configuration used by all store paths. Override `quantPre` locally in `LoadL0c2GmForNz2Dn` when `enableSplitDk_ || useUbAccumForSplitK_`, matching its FP32 workspace output without changing Kernel Split H/HW behavior.

**Tech Stack:** Ascend C++, C310 Fixpipe API, Git.

## Global Constraints

- Preserve existing user changes and the untracked `.ua` directory.
- Do not change `LoadL0c2GmDnForKernelSplitH` or `LoadL0c2OutForKernelSplitHW` quantization behavior.
- Use the remote `fix_conv_transpose_fixpipe_aic` branch as the source of the intended `NoQuant` behavior.

---

### Task 1: Scope Split Quantization to NZ-to-DN Workspace Store

**Files:**
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_sub_func_mix.h`
- Modify: `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c.h`

**Interfaces:**
- Consumes: `SetFixPipeQuantVal`, `LoadL0c2GmForNz2Dn`, `enableSplitDk_`, `useUbAccumForSplitK_`
- Produces: Local `QuantMode_t::NoQuant` selection only for the FP32 workspace store

- [ ] **Step 1: Fetch and inspect the reference branch**

Run:

```powershell
git fetch origin fix_conv_transpose_fixpipe_aic
git diff HEAD..origin/fix_conv_transpose_fixpipe_aic -- conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl
```

Expected: The reference branch changes `SetFixPipeQuantVal` to select `NoQuant` for SplitK/SplitDk.

- [ ] **Step 2: Restore the shared helper to default output-type quantization**

Keep `SetFixPipeQuantVal` dependent only on the configured source/destination types and quantization mode, without runtime SplitK/SplitDk overrides.

- [ ] **Step 3: Add the local workspace override**

Immediately after `SetFixPipeQuantVal` in `LoadL0c2GmForNz2Dn`, apply:

```cpp
if (self->ctx.enableSplitDk_ || self->ctx.useUbAccumForSplitK_) {
    fixPipeParams.quantPre = QuantMode_t::NoQuant;
}
```

- [ ] **Step 4: Verify affected call sites**

Run:

```powershell
rg -n -C 5 "SetFixPipeQuantVal|QuantMode_t::NoQuant|LoadL0c2GmForNz2Dn|LoadL0c2GmDnForKernelSplitH|LoadL0c2OutForKernelSplitHW" conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop
git diff --check
```

Expected: The local override exists only in `LoadL0c2GmForNz2Dn`; Kernel Split H/HW still receive the shared default configuration.

- [ ] **Step 5: Run the narrowest available Conv3D backprop input compile or unit test**

Discover the repository-supported command from nearby build/test metadata, run the narrowest applicable target, and report the exact result.
