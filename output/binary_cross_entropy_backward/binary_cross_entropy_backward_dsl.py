import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def binary_cross_entropy_backward_kernel(
    grad_output_ptr,
    self_ptr,
    target_ptr,
    weight_ptr,
    grad_input_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
    tail_size,
    total_elems,
    reduction_mode,
    has_weight,
):
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)
    eps = 1e-8

    # Allocate UB buffers
    grad_output_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    self_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    target_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    weight_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    grad_input_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # Main loop processing
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # Copy-in: Load input tensors from GM to UB
        with tl.copyin():
            tl.load(grad_output_ptr + offsets, grad_output_ub)
            tl.load(self_ptr + offsets, self_ub)
            tl.load(target_ptr + offsets, target_ub)
            if has_weight > 0:
                tl.load(weight_ptr + offsets, weight_ub)

        # Compute: Calculate gradient in registers
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Create vector registers
                vreg_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_grad_output = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_one = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_eps = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_self_clamped = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_one_minus_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_denominator = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_numerator = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_grad = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_weight = tl.micro.create_reg(dtype=tl.micro.float32)

                # Initialize constants
                tl.micro.duplicate(vreg_one, 1.0)
                tl.micro.duplicate(vreg_eps, eps)

                for j in range(vec_loops):
                    base = j * VEC_LEN

                    # Load data to registers
                    tl.micro.load2reg(vreg_self, self_ub[base])
                    tl.micro.load2reg(vreg_target, target_ub[base])
                    tl.micro.load2reg(vreg_grad_output, grad_output_ub[base])

                    # Clamp self to avoid division by zero: self_clamped = clamp(self, eps, 1-eps)
                    # First clamp lower bound: max(self, eps)
                    tl.micro.vmax(vreg_self_clamped, vreg_self, vreg_eps)
                    # Then clamp upper bound: min(self_clamped, 1-eps)
                    # Calculate 1 - eps
                    tl.micro.vsub(vreg_one_minus_self, vreg_one, vreg_eps)
                    tl.micro.vmin(vreg_self_clamped, vreg_self_clamped, vreg_one_minus_self)

                    # Compute gradient: (self - target) / (self * (1 - self))
                    # numerator = self - target
                    tl.micro.vsub(vreg_numerator, vreg_self_clamped, vreg_target)
                    # one_minus_self = 1 - self
                    tl.micro.vsub(vreg_one_minus_self, vreg_one, vreg_self_clamped)
                    # denominator = self * (1 - self)
                    tl.micro.vmul(vreg_denominator, vreg_self_clamped, vreg_one_minus_self)
                    # grad = numerator / denominator
                    tl.micro.vdiv(vreg_grad, vreg_numerator, vreg_denominator)

                    # Apply weight if provided
                    if has_weight > 0:
                        tl.micro.load2reg(vreg_weight, weight_ub[base])
                        tl.micro.vmul(vreg_grad, vreg_grad, vreg_weight)

                    # Apply grad_output (chain rule)
                    tl.micro.vmul(vreg_grad, vreg_grad, vreg_grad_output)

                    # Apply reduction: divide by total_elems if reduction='mean'
                    if reduction_mode == 0:  # mean
                        # Create a scalar register for division
                        total_elems_scalar = float(total_elems)
                        tl.micro.vdiv_scalar(vreg_grad, vreg_grad, total_elems_scalar)

                    # Store result back to UB
                    tl.micro.storefromreg(grad_input_ub[base], vreg_grad)

        # Copy-out: Store result from UB to GM
        with tl.copyout():
            tl.store(grad_input_ptr + offsets, grad_input_ub)

    # Tail processing for remaining elements
    if tail_size > 0:
        tail_start = core_start + inner_loops * tile_size
        offsets = tail_start + tl.arange(0, tail_size)

        # Copy-in with tail mask
        with tl.copyin():
            tl.load(grad_output_ptr + offsets, grad_output_ub, mask=tail_size)
            tl.load(self_ptr + offsets, self_ub, mask=tail_size)
            tl.load(target_ptr + offsets, target_ub, mask=tail_size)
            if has_weight > 0:
                tl.load(weight_ptr + offsets, weight_ub, mask=tail_size)

        # Compute tail elements
        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_grad_output = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_one = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_eps = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_self_clamped = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_one_minus_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_denominator = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_numerator = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_grad = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_weight = tl.micro.create_reg(dtype=tl.micro.float32)

                tl.micro.duplicate(vreg_one, 1.0)
                tl.micro.duplicate(vreg_eps, eps)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    tl.micro.load2reg(vreg_self, self_ub[base], pmask)
                    tl.micro.load2reg(vreg_target, target_ub[base], pmask)
                    tl.micro.load2reg(vreg_grad_output, grad_output_ub[base], pmask)

                    # Clamp self
                    tl.micro.vmax(vreg_self_clamped, vreg_self, vreg_eps, pmask)
                    tl.micro.vsub(vreg_one_minus_self, vreg_one, vreg_eps)
                    tl.micro.vmin(vreg_self_clamped, vreg_self_clamped, vreg_one_minus_self, pmask)

                    # Compute gradient
                    tl.micro.vsub(vreg_numerator, vreg_self_clamped, vreg_target, pmask)
                    tl.micro.vsub(vreg_one_minus_self, vreg_one, vreg_self_clamped)
                    tl.micro.vmul(vreg_denominator, vreg_self_clamped, vreg_one_minus_self, pmask)
                    tl.micro.vdiv(vreg_grad, vreg_numerator, vreg_denominator, pmask)

                    # Apply weight if provided
                    if has_weight > 0:
                        tl.micro.load2reg(vreg_weight, weight_ub[base], pmask)
                        tl.micro.vmul(vreg_grad, vreg_grad, vreg_weight, pmask)

                    # Apply grad_output
                    tl.micro.vmul(vreg_grad, vreg_grad, vreg_grad_output, pmask)

                    # Apply reduction
                    if reduction_mode == 0:  # mean
                        total_elems_scalar = float(total_elems)
                        tl.micro.vdiv_scalar(vreg_grad, vreg_grad, total_elems_scalar, pmask)

                    tl.micro.storefromreg(grad_input_ub[base], vreg_grad, pmask)

        # Copy-out tail results
        with tl.copyout():
            tl.store(grad_input_ptr + offsets, grad_input_ub, mask=tail_size)


def binary_cross_entropy_backward_host(
    grad_output: torch.Tensor,
    self_tensor: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    grad_input: torch.Tensor,
    reduction: str = 'mean'
):
    total_elems = self_tensor.numel()

    # Determine reduction mode: 0=mean, 1=sum, 2=none
    reduction_mode = 0  # mean (default)
    if reduction == 'sum':
        reduction_mode = 1
    elif reduction == 'none':
        reduction_mode = 2

    # Check if weight is provided
    has_weight = 1 if weight is not None else 0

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
    binary_cross_entropy_backward_kernel[n_cores](
        grad_output,
        self_tensor,
        target,
        weight if has_weight > 0 else grad_output,  # Dummy tensor if no weight
        grad_input,
        elements_per_core,
        tile_size,
        inner_loops,
        tail_size,
        total_elems,
        reduction_mode,
        has_weight,
    )
