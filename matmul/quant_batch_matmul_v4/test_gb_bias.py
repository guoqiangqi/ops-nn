import torch
import torch_npu


# G-B: group_sizes = [group_size_m, group_size_n, group_size_k]
GROUP_SIZES = [1, 128, 128]
M, K, N = 128, 256, 256


def make_gb_inputs():
    """Construct INT8 x INT8 inputs and FP32 per-group scales for G-B."""
    x1 = torch.randint(-8, 8, (M, K), dtype=torch.int8).npu()
    x2 = torch.randint(-8, 8, (K, N), dtype=torch.int8).npu()

    # trans_x1=False: x1_scale shape is [M, ceil(K / group_size_k)].
    x1_scale = torch.rand(
        (M, (K + GROUP_SIZES[2] - 1) // GROUP_SIZES[2]),
        dtype=torch.float32,
    ).npu()

    # trans_x2=False: x2_scale shape is
    # [ceil(K / group_size_k), ceil(N / group_size_n)].
    x2_scale = torch.rand(
        (
            (K + GROUP_SIZES[2] - 1) // GROUP_SIZES[2],
            (N + GROUP_SIZES[1] - 1) // GROUP_SIZES[1],
        ),
        dtype=torch.float32,
    ).npu()
    return x1, x2, x1_scale, x2_scale


def run_gb_case(case_name, bias, expect_success):
    x1, x2, x1_scale, x2_scale = make_gb_inputs()

    try:
        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            x2_scale,
            pertoken_scale=x1_scale,
            bias=bias,
            output_dtype=torch.bfloat16,
            group_sizes=GROUP_SIZES,
        )
        torch_npu.npu.synchronize()

        if expect_success:
            print(
                f"[PASS] {case_name}: "
                f"shape={tuple(output.shape)}, dtype={output.dtype}"
            )
        else:
            print(
                f"[UNEXPECTED PASS] {case_name}: "
                f"INT32 bias should be rejected, got "
                f"shape={tuple(output.shape)}, dtype={output.dtype}"
            )
    except Exception as error:  # Keep running so all three cases print a result.
        if expect_success:
            print(f"[FAIL] {case_name}: {type(error).__name__}: {error}")
        else:
            print(f"[EXPECTED FAIL] {case_name}: {type(error).__name__}: {error}")


def main():
    torch.manual_seed(0)
    torch_npu.npu.set_device(0)

    # Case 1: x1/x2 are INT8 and bias is absent. Expected to succeed.
    run_gb_case("G-B INT8xINT8, bias=None", bias=None, expect_success=True)

    # Case 2: x1/x2 are INT8 and bias is FP32. Expected to succeed.
    fp32_bias = torch.rand((N,), dtype=torch.float32).npu()
    run_gb_case("G-B INT8xINT8, bias=FP32", bias=fp32_bias, expect_success=True)

    # Case 3: x1/x2 are INT8 and bias is INT32. Expected to be rejected.
    int32_bias = torch.randint(-8, 8, (N,), dtype=torch.int32).npu()
    run_gb_case("G-B INT8xINT8, bias=INT32", bias=int32_bias, expect_success=False)


if __name__ == "__main__":
    main()
