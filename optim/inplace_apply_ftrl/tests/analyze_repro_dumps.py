import numpy as np


ROOT = "/home/z00982109/reference/ops-test-kit-latest"


def to_fp32(value):
    array = np.asarray(value)
    if array.dtype.kind not in ("f", "i", "u") and array.dtype.itemsize == 2:
        words = array.view(np.uint16).astype(np.uint32) << 16
        return words.view(np.float32)
    return array.astype(np.float32)


for case_id in ("032", "189", "254", "424"):
    prefix = f"{ROOT}/aclnnInplaceApplyFtrl_L1_{case_id}_repro"
    inputs = [np.load(f"{prefix}_dyn_input_{i}.npy") for i in range(8)]
    outputs = [np.load(f"{prefix}_dyn_output_{i}.npy") for i in range(3)]
    goldens = [np.load(f"{prefix}_golden_{i}.npy") for i in range(3)]
    scalars = [float(to_fp32(value).flat[0]) for value in inputs[4:]]
    print("CASE", case_id, "scalars", scalars)
    tolerance = 0.004 if case_id == "032" else 0.0001 if case_id == "254" else 0.001
    for output_id, (output, golden) in enumerate(zip(outputs, goldens)):
        output_fp32 = to_fp32(output)
        golden_fp32 = to_fp32(golden)
        passed = np.isclose(
            output_fp32, golden_fp32, rtol=tolerance, atol=tolerance, equal_nan=True
        )
        failed_indices = np.flatnonzero(~passed)
        print(
            " output", output_id, "fail", failed_indices.size,
            "nan(output,golden)", np.isnan(output_fp32).sum(), np.isnan(golden_fp32).sum(),
            "inf(output,golden)", np.isinf(output_fp32).sum(), np.isinf(golden_fp32).sum(),
        )
        for index in failed_indices[:8]:
            values = [to_fp32(value).flat[index] for value in inputs[:4]]
            print(
                "  index", index, "inputs", values,
                "output/golden", output_fp32.flat[index], golden_fp32.flat[index],
            )
    if case_id in ("189", "254"):
        accum = to_fp32(inputs[1])
        grad = to_fp32(inputs[3])
        accum_new = (accum + grad * grad).astype(np.float32)
        cpu_delta = (np.sqrt(accum_new) - np.sqrt(accum)).astype(np.float32)
        golden_zero_delta = np.isnan(to_fp32(goldens[2]))
        print(
            " cpu sqrt zero classification mismatch",
            np.count_nonzero((cpu_delta == 0.0) != golden_zero_delta),
            "accum unchanged classification mismatch",
            np.count_nonzero((accum_new == accum) != golden_zero_delta),
        )
