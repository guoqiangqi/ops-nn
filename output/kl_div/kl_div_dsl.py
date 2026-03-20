import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def kl_div_kernel(
    input_ptr,
    target_ptr,
    output_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
    tail_size,
):
    """
    KL Divergence kernel: output = target * (log(target) - input)
    """
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # Allocate UB buffers
    input_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    target_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    output_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    log_target_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    diff_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # Main loop: process full tiles
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # Copy-in: load input and target from GM to UB
        with tl.copyin():
            tl.load(input_ptr + offsets, input_ub)
            tl.load(target_ptr + offsets, target_ub)

        # Compute: log(target) - input
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_input = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_log_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_output = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Load target and input to registers
                    tl.micro.load2reg(vreg_target, target_ub[base])
                    tl.micro.load2reg(vreg_input, input_ub[base])
                    # Compute log(target)
                    tl.micro.vln(vreg_log_target, vreg_target)
                    # Compute log(target) - input
                    tl.micro.vsub(vreg_diff, vreg_log_target, vreg_input)
                    # Store intermediate diff to UB
                    tl.micro.storefromreg(diff_ub[base], vreg_diff)

        # Compute: target * diff
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_output = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Load target and diff to registers
                    tl.micro.load2reg(vreg_target, target_ub[base])
                    tl.micro.load2reg(vreg_diff, diff_ub[base])
                    # Compute target * diff
                    tl.micro.vmul(vreg_output, vreg_target, vreg_diff)
                    # Store result to output UB
                    tl.micro.storefromreg(output_ub[base], vreg_output)

        # Copy-out: store result from UB to GM
        with tl.copyout():
            tl.store(output_ptr + offsets, output_ub)

    # Tail loop: process remaining elements
    if tail_size > 0:
        tail_start = core_start + inner_loops * tile_size
        offsets = tail_start + tl.arange(0, tail_size)

        # Copy-in: load remaining input and target
        with tl.copyin():
            tl.load(input_ptr + offsets, input_ub, mask=tail_size)
            tl.load(target_ptr + offsets, target_ub, mask=tail_size)

        # Compute: log(target) - input (tail)
        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_input = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_log_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    # Load target and input to registers
                    tl.micro.load2reg(vreg_target, target_ub[base], pmask)
                    tl.micro.load2reg(vreg_input, input_ub[base], pmask)
                    # Compute log(target)
                    tl.micro.vln(vreg_log_target, vreg_target, pmask)
                    # Compute log(target) - input
                    tl.micro.vsub(vreg_diff, vreg_log_target, vreg_input, pmask)
                    # Store intermediate diff to UB
                    tl.micro.storefromreg(diff_ub[base], vreg_diff, pmask)

        # Compute: target * diff (tail)
        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_output = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    # Load target and diff to registers
                    tl.micro.load2reg(vreg_target, target_ub[base], pmask)
                    tl.micro.load2reg(vreg_diff, diff_ub[base], pmask)
                    # Compute target * diff
                    tl.micro.vmul(vreg_output, vreg_target, vreg_diff, pmask)
                    # Store result to output UB
                    tl.micro.storefromreg(output_ub[base], vreg_output, pmask)

        # Copy-out: store remaining result
        with tl.copyout():
            tl.store(output_ptr + offsets, output_ub, mask=tail_size)


def kl_div_host(input: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    """
    Host function for KL Divergence: output = target * (log(target) - input)
    """
    total_elems = input.numel()

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 16
    elements_per_core = total_elems // n_cores

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    tile_size = 2048
    inner_loops = elements_per_core // tile_size
    tail_size = elements_per_core % tile_size

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    kl_div_kernel[n_cores](
        input,
        target,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
        tail_size,
    )
