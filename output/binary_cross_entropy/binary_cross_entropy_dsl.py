import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


# Multi-core loss operator kernel computation requires a two-step approach:
# Step 1: Each core processes and calculates the loss sum for its tile, writing results to shared GM memory
# Step 2: Core 0 aggregates all partial results to produce the final output and writes it out
@ascend_kernel
def binary_cross_entropy_kernel(
    self_ptr,
    target_ptr,
    weight_ptr,
    has_weight,
    workspace_ptr,
    output_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
    tail_size,
    total_elems,
    reduction_mode,
):
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # Allocate UB buffers
    self_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    target_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    weight_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    loss_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    temp_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    shared_ub = tl.alloc_ub(1, dtype=tl.float32)
    workspace_in_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    
    # Initialize shared_ub to 0
    shared_ub[0] = 0.0

    # Phase 1: Each core calculates partial loss sum for its tile
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # Load input data from GM to UB
        with tl.copyin():
            tl.load(self_ptr + offsets, self_ub)
            tl.load(target_ptr + offsets, target_ub)
            if has_weight:
                tl.load(weight_ptr + offsets, weight_ub)

        # Compute BCE loss: -[target*log(input) + (1-target)*log(1-input)]
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Create vector registers
                vreg_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_one = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_log_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_log_one_minus_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_temp = tl.micro.create_reg(dtype=tl.micro.float32)
                
                # Duplicate 1.0 to vreg_one
                tl.micro.duplicate(vreg_one, 1.0)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    
                    # Load data from UB to registers
                    tl.micro.load2reg(vreg_self, self_ub[base])
                    tl.micro.load2reg(vreg_target, target_ub[base])
                    
                    # Clamp self to avoid log(0): max(self, epsilon)
                    # Using epsilon = 1e-7
                    epsilon = 1e-7
                    # self_clamped = max(self, epsilon)
                    tl.micro.vmax_scalar(vreg_self, vreg_self, epsilon)
                    # self_clamped = min(self_clamped, 1 - epsilon)
                    tl.micro.vmin_scalar(vreg_self, vreg_self, 1.0 - epsilon)
                    
                    # Compute log(self)
                    tl.micro.vln(vreg_log_self, vreg_self)
                    
                    # Compute 1 - self
                    tl.micro.vsub(vreg_temp, vreg_one, vreg_self)
                    # Clamp 1 - self
                    tl.micro.vmax_scalar(vreg_temp, vreg_temp, epsilon)
                    tl.micro.vmin_scalar(vreg_temp, vreg_temp, 1.0 - epsilon)
                    
                    # Compute log(1 - self)
                    tl.micro.vln(vreg_log_one_minus_self, vreg_temp)
                    
                    # Compute target * log(self)
                    tl.micro.vmul(vreg_log_self, vreg_target, vreg_log_self)
                    
                    # Compute (1 - target) * log(1 - self)
                    # First compute 1 - target
                    tl.micro.vsub(vreg_temp, vreg_one, vreg_target)
                    tl.micro.vmul(vreg_log_one_minus_self, vreg_temp, vreg_log_one_minus_self)
                    
                    # Compute target*log(self) + (1-target)*log(1-self)
                    tl.micro.vadd(vreg_loss, vreg_log_self, vreg_log_one_minus_self)
                    
                    # Negate to get final loss: -[...]
                    tl.micro.vneg(vreg_loss, vreg_loss)
                    
                    # Apply weight if provided
                    if has_weight:
                        tl.micro.load2reg(vreg_temp, weight_ub[base])
                        tl.micro.vmul(vreg_loss, vreg_loss, vreg_temp)
                    
                    # Store result back to UB
                    tl.micro.storefromreg(loss_ub[base], vreg_loss)

        # Sum up the loss for this tile
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                # Initialize sum to 0
                tl.micro.vxor(vreg_sum, vreg_sum, vreg_sum)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_loss, loss_ub[base])
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss)

                # Reduce sum across all lanes
                mask_all = tl.micro.create_mask(all)
                tl.micro.reduce_sum(vreg_sum, vreg_sum, mask_all)
                
                # Add to shared accumulator
                tl.micro.load2reg(vreg_loss, shared_ub[0])
                tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss, mask_all)
                tl.micro.storefromreg(shared_ub[0], vreg_sum)

    # Handle tail elements (remaining elements that don't fill a full tile)
    if tail_size > 0:
        tail_start = core_start + inner_loops * tile_size
        offsets = tail_start + tl.arange(0, tail_size)

        with tl.copyin():
            tl.load(self_ptr + offsets, self_ub, mask=tail_size)
            tl.load(target_ptr + offsets, target_ub, mask=tail_size)
            if has_weight:
                tl.load(weight_ptr + offsets, weight_ub, mask=tail_size)

        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_target = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_one = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_log_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_log_one_minus_self = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_temp = tl.micro.create_reg(dtype=tl.micro.float32)
                
                tl.micro.duplicate(vreg_one, 1.0)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    tl.micro.load2reg(vreg_self, self_ub[base], pmask)
                    tl.micro.load2reg(vreg_target, target_ub[base], pmask)
                    
                    # Clamp self
                    epsilon = 1e-7
                    tl.micro.vmax_scalar(vreg_self, vreg_self, epsilon)
                    tl.micro.vmin_scalar(vreg_self, vreg_self, 1.0 - epsilon)
                    
                    # Compute log(self)
                    tl.micro.vln(vreg_log_self, vreg_self)
                    
                    # Compute 1 - self
                    tl.micro.vsub(vreg_temp, vreg_one, vreg_self)
                    tl.micro.vmax_scalar(vreg_temp, vreg_temp, epsilon)
                    tl.micro.vmin_scalar(vreg_temp, vreg_temp, 1.0 - epsilon)
                    tl.micro.vln(vreg_log_one_minus_self, vreg_temp)
                    
                    # Compute target * log(self)
                    tl.micro.vmul(vreg_log_self, vreg_target, vreg_log_self)
                    
                    # Compute (1 - target) * log(1 - self)
                    tl.micro.vsub(vreg_temp, vreg_one, vreg_target)
                    tl.micro.vmul(vreg_log_one_minus_self, vreg_temp, vreg_log_one_minus_self)
                    
                    # Sum and negate
                    tl.micro.vadd(vreg_loss, vreg_log_self, vreg_log_one_minus_self)
                    tl.micro.vneg(vreg_loss, vreg_loss)
                    
                    # Apply weight if provided
                    if has_weight:
                        tl.micro.load2reg(vreg_temp, weight_ub[base], pmask)
                        tl.micro.vmul(vreg_loss, vreg_loss, vreg_temp)
                    
                    tl.micro.storefromreg(loss_ub[base], vreg_loss, pmask)

        # Sum tail elements
        with tl.compute():
            vec_loops = (tail_size + VEC_LEN - 1) // VEC_LEN
            with tl.VFCompute():
                vreg_loss = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                tl.micro.vxor(vreg_sum, vreg_sum, vreg_sum)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    remaining = tail_size - j * VEC_LEN
                    if remaining < VEC_LEN:
                        pmask = tl.micro.create_mask(remaining)
                    else:
                        pmask = tl.micro.create_mask(VEC_LEN)

                    tl.micro.load2reg(vreg_loss, loss_ub[base], pmask)
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss, pmask)

                mask_all = tl.micro.create_mask(all)
                tl.micro.reduce_sum(vreg_sum, vreg_sum, mask_all)
                tl.micro.load2reg(vreg_loss, shared_ub[0])
                tl.micro.vadd(vreg_sum, vreg_sum, vreg_loss, mask_all)
                tl.micro.storefromreg(shared_ub[0], vreg_sum)

    # Write partial sum to workspace
    with tl.copyout():
        tl.store(workspace_ptr + tl.arange(pid, pid + 1), shared_ub, 1)

    # Phase 2: Core 0 aggregates all partial results
    if pid == 0:
        # Load all partial sums from workspace
        with tl.copyin():
            tl.load(workspace_ptr + tl.arange(0, tl.num_programs(0)), workspace_in_ub)

        # Sum all partial results
        with tl.compute():
            tl.reduce_sum(shared_ub, workspace_in_ub, shared_ub)
            
            # Extract scalar value and apply reduction
            sum_loss = tl.extract_scalar(shared_ub, 0)
            
            if reduction_mode == 0:  # mean
                bce_loss = sum_loss / float(total_elems)
            else:  # sum
                bce_loss = sum_loss
                
            tl.set_scalar(output_ub, 0, bce_loss)

        # Store final result
        with tl.copyout():
            tl.store(output_ptr + tl.arange(0, 1), output_ub)


def binary_cross_entropy_host(self_tensor: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, output: torch.Tensor, reduction: str = 'mean'):
    total_elems = self_tensor.numel()
    has_weight = 1 if weight is not None else 0

    # Determine reduction mode: 0 = mean, 1 = sum
    reduction_mode = 0  # mean (default)
    if reduction == 'sum':
        reduction_mode = 1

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

    # Workspace for intermediate partial sums
    workspace = torch.empty(16 * 1024 * 1024 + n_cores * sizeof(tl.float32), dtype=torch.float32, device=self_tensor.device)

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    binary_cross_entropy_kernel[n_cores](
        self_tensor,
        target,
        weight if weight is not None else self_tensor,  # Dummy tensor if no weight
        has_weight,
        workspace,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
        tail_size,
        total_elems,
        reduction_mode,
    )
