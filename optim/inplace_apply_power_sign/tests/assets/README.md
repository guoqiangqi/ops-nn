# InplaceApplyPowerSign regression assets

The Golden uses TensorFlow ResourceApplyPowerSign and reads both private updated states. It promotes FP16/BF16 reference inputs to FP32 and preserves FP32/FP64. Run the small CPU suite with `python test_power_sign_golden.py` in a NumPy/TensorFlow environment.

`inplace_apply_power_sign_full_regression.csv` retains the accepted 1149 enabled nonempty native Kernel CSV recipes and their original precision fields. Run identity: `Power_V3_full1149_original_source_precision_20261020`, seed 42, `powersign_repair` with r4 numeric kernels. CSV SHA256: `af48566e2cbe535d1245010a49810a26c337e1aa0d95f4fb70d091c6bbc1e7a8`. Terminal receipt SHA256: `eced472aab8ac334667a5028e1fbcdc4f7dbd4ec2e01fd4dd89b08b62fa11723`.

The kernel source and 15/15 native Kernel UT evidence correspond to repair commit `7bd5915d397496733098088979e40f93b8c3e2d4`. The four Host files were supplied and independently validated as a separate 40-check SDK bundle; they are not all part of that numeric commit. Host source manifest SHA256: `5247bf4dc8ba8d00b2106de1703ea648fdaf576ec0afa7ce27d2850258af1d13`.

Integration is based on upstream `fecab671a2f4e35052dff8b47d852a24a79f7269`. The accepted Host snapshot reports `PlatformAscendC::GetLibApiWorkSpaceSize()`; the integrated `SetWorkspace` reports `ws[0] = 0`, matching upstream master (rechecked at `7eab75a2f3672d624395e03a7c3c4bc6282c1a30`). The integrated function also drops the older workspace-only platform lookup. Other differences from the accepted tiling source are formatting and comments.

`tests/ut/op_host/arch35/test_inplace_apply_power_sign_workspace_tiling.cpp` executes the registered production tiling callback using SDK CPU context builders and synthetic platform metadata. Its three tests verify that nonempty and empty inputs overwrite a nonzero workspace sentinel with zero, and that zero workspace capacity returns `GRAPH_FAILED`. Run them through the existing Host UT target with `--gtest_filter=InplaceApplyPowerSignWorkspaceTest.*`. All three passed against the integrated source; this is runtime callback evidence beyond the earlier syntax check. No new device execution is claimed. In particular, the historical 1149 numerical cases do not validate this merged workspace behavior or the delivered Host guards; the guards have the separate historical Host40 source evidence stated above. CPU callback tests do not establish device/TE_COMPILE workspace compatibility.

Kernel computations retain the accepted source with formatting/license cleanup. REG_OP is unchanged.

The accepted Golden before formatting has SHA256 `6775770f1b67a60443e7162b943960beb67fef481d454835e70b95bb32b12c7d`.
