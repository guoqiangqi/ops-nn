import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def mse_loss_backward_kernel(
    grad_output_ptr,
    input_ptr,
    target_ptr,
    grad_input_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
    tail_size,
    total_elems,
    reduction_mode,
):
    """
    Kernel for MSE loss backward pass.
    Computes: grad_input = 2 * grad_output * (input - target) / reduction_factor
    """
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # Allocate UB buffers
    grad_output_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    input_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    target_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    grad_input_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # Precompute scalar factor based on reduction mode
    # reduction_mode: 0=mean, 1=sum, 2=none
    if reduction_mode == 0:
        scalar_factor = 2.0 / float(total_elems)
    else:
        scalar_factor = 2.0

    # Main loop: process full tiles
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # Copy-in: load grad_output, input, and target from GM to UB
        with tl.copyin():
            tl.load(grad_output_ptr + offsets, grad_output_ub)
            tl.load(input_ptr + offsets, input_ub)
            tl.load(target_ptr + offsets, target_ub)

        # Compute: calculate gradient
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Create vector registers
                vreg_grad_out = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_input = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_result = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Load data from UB to registers
                    tl.micro.load2reg(vreg_grad_out, grad_output_ub[base])
                    tl.micro.load2reg(vreg_input, input_ub[base])
                    tl.micro.load2reg(vreg_target, target_ub[base])

                    # Compute diff = input - target
                    tl.micro.vsub(vreg_diff, vreg_input, vreg_target)

                    # Compute result = scalar_factor * grad_output * diff
                    # Step 1: result = grad_output * diff
                    tl.micro.vmul(vreg_result, vreg_grad_out, vreg_diff)

                    # Step 2: result = result * scalar_factor
                    tl.micro.vmul_scalar(vreg_result, vreg_result, scalar_factor)

                    # Store result back to UB
                    tl.micro.storefromreg(grad_input_ub[base], vreg_result)

        # Copy-out: store grad_input from UB to GM
        with tl.copyout():
            tl.store(grad_input_ptr + offsets, grad_input_ub)

    # Tail processing: handle remaining elements
    if tail_size > 0:
        tail_start = core_start + inner_loops * tile_size
        offsets = tail_start + tl.arange(0, tail_size)

        # Copy-in with tail mask
        with tl.copyin():
            tl.load(grad_output_ptr + offsets, grad_output_ub, mask=tail_size)
            tl.load(input_ptr + offsets, input_ub, mask=tail_size)
            tl.load(target_ptr + offsets, target_ub, mask=tail_size)

        # Compute with tail mask
        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_grad_out = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_input = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_diff = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_result = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    # Load data from UB to registers with mask
                    tl.micro.load2reg(vreg_grad_out, grad_output_ub[base], pmask)
                    tl.micro.load2reg(vreg_input, input_ub[base], pmask)
                    tl.micro.load2reg(vreg_target, target_ub[base], pmask)

                    # Compute diff = input - target
                    tl.micro.vsub(vreg_diff, vreg_input, vreg_target, pmask)

                    # Compute result = scalar_factor * grad_output * diff
                    tl.micro.vmul(vreg_result, vreg_grad_out, vreg_diff, pmask)
                    tl.micro.vmul_scalar(vreg_result, vreg_result, scalar_factor, pmask)

                    # Store result back to UB with mask
                    tl.micro.storefromreg(grad_input_ub[base], vreg_result, pmask)

        # Copy-out with tail mask
        with tl.copyout():
            tl.store(grad_input_ptr + offsets, grad_input_ub, mask=tail_size)


def mse_loss_backward_host(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    grad_input: torch.Tensor,
    reduction: str = 'mean'
):
    """
    Host function for MSE loss backward pass.
    
    Args:
        grad_output: Gradient from the next layer
        input: Input tensor
        target: Target tensor
        grad_input: Output gradient tensor (to be computed)
        reduction: Reduction mode ('mean', 'sum', or 'none')
    """
    total_elems = input.numel()

    # Determine reduction mode
    # 0 = mean, 1 = sum, 2 = none
    reduction_mode = 0  # mean (default)
    if reduction == 'sum':
        reduction_mode = 1
    elif reduction == 'none':
        reduction_mode = 2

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
    mse_loss_backward_kernel[n_cores](
        grad_output,
        input,
        target,
        grad_input,
        elements_per_core,
        tile_size,
        inner_loops,
        tail_size,
        total_elems,
        reduction_mode,
    )