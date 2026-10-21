# ApplyProximalGradientDescent regression assets

The Golden uses TensorFlow ResourceApplyProximalGradientDescent with private resource state. FP16 inputs are promoted to FP32; FP32 and FP64 references retain their precision. Run the small CPU suite with `python test_proximal_gradient_descent_golden.py` in a NumPy/TensorFlow environment.

`apply_proximal_gradient_descent_full_regression.csv` contains 1684 accepted native Kernel CSV cases (1540 nonempty and 144 empty), run with seed 42 against the CANN 9.2.0 builtin kernels. Its SHA256 is `9591399e4d5f81d56026d3a2be22bf463895f11a4a0dcc53781b16cf6a52b935`; the terminal receipt SHA256 is `5ca73cae617f1b593d60eb5f6904bbb88d8615cb609d2d7f1297c0b52fbfdf9a`.

That result validates this Golden with the builtin implementation. The exact build correspondence between the two installed numeric object files and repository kernel source remains unknown. This change includes no Prox kernel modifications. The delivered Host sources have independent SDK evidence: 8 expected failures, 2 legal output controls, and 3 registered tiling controls. These checks must not be reported as a full numerical run of changed Host/private-kernel sources.

`apply_proximal_gradient_descent_l2_exception.csv` retains the 16 native exception recipes with SHA256 `6d72a780a97783721986c765739ea1118b725ff361e6e2320eb08d757312b0e4`. They passed generation/strict QA and semantic review; this is not evidence of 16 new device executions. The accepted Golden before formatting has SHA256 `dd6a9a23c812025d68409041639f231d8b655c702581d7b735a13fbe1803ed98`.
