# InplaceApplyPowerSign regression assets

The Golden uses TensorFlow ResourceApplyPowerSign and reads both private updated states. It promotes FP16/BF16 reference inputs to FP32 and preserves FP32/FP64. Run the small CPU suite with `python test_power_sign_golden.py` in a NumPy/TensorFlow environment.

`inplace_apply_power_sign_full_regression.csv` retains the accepted 1149 enabled nonempty native Kernel CSV recipes and their original precision fields. Run identity: `Power_V3_full1149_original_source_precision_20261020`, seed 42, `powersign_repair` with r4 numeric kernels. CSV SHA256: `af48566e2cbe535d1245010a49810a26c337e1aa0d95f4fb70d091c6bbc1e7a8`. Terminal receipt SHA256: `eced472aab8ac334667a5028e1fbcdc4f7dbd4ec2e01fd4dd89b08b62fa11723`.

The kernel source and 15/15 native Kernel UT evidence correspond to repair commit `7bd5915d397496733098088979e40f93b8c3e2d4`. The four Host files were supplied and independently validated as a separate 40-check SDK bundle; they are not all part of that numeric commit. Host source manifest SHA256: `5247bf4dc8ba8d00b2106de1703ea648fdaf576ec0afa7ce27d2850258af1d13`.

Integration is based on upstream `fecab671a2f4e35052dff8b47d852a24a79f7269`. It preserves upstream's zero workspace report instead of replacing it with the older Host snapshot's system-workspace allocation. Therefore the integrated tiling file differs from the historically tested Host snapshot; current delivery checks are reported separately and no new NPU run is claimed. Kernel computations retain the accepted source with formatting/license cleanup. REG_OP is unchanged.

The accepted Golden before formatting has SHA256 `6775770f1b67a60443e7162b943960beb67fef481d454835e70b95bb32b12c7d`.
