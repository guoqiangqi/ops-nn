import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def embedding_sparse_backward_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_weight_ptr,
    num_weights,
    indices_per_core,
    embedding_dim,
    padding_idx,
    scale_grad_by_freq
):
    pid = tl.program_id(0)
    idx_start = pid * indices_per_core
    idx_end = idx_start + indices_per_core
    
    # VEC_LEN = register width (bytes) / element size (bytes)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)
    
    # ------------------------------------------------------------
    # UB Buffers
    # grad_row_ub: one row of grad_output (embedding_dim elements)
    # index_ub: indices for this core
    # count_ub: frequency counts for scaling (if needed)
    # ------------------------------------------------------------
    grad_row_ub = tl.alloc_ub(embedding_dim, dtype=tl.float32)
    index_ub = tl.alloc_ub(indices_per_core, dtype=tl.int64)
    
    # ------------------------------------------------------------
    # COPYIN: Load indices for this core
    # ------------------------------------------------------------
    with tl.copyin():
        index_offsets = idx_start + tl.arange(0, indices_per_core)
        tl.load(indices_ptr + index_offsets, index_ub)
    
    # ------------------------------------------------------------
    # COMPUTE: Accumulate gradients
    # ------------------------------------------------------------
    # Process each index and accumulate gradient to grad_weight
    for i in range(indices_per_core):
        # Get the current index
        with tl.compute():
            with tl.VFCompute():
                vreg_idx = tl.micro.create_reg(dtype=tl.micro.int64)
                tl.micro.load2reg(vreg_idx, index_ub[i])
                tl.micro.storefromreg(index_ub[i], vreg_idx)
        
        # Load corresponding grad_output row
        grad_row_offset = (idx_start + i) * embedding_dim
        grad_row_offsets = grad_row_offset + tl.arange(0, embedding_dim)
        
        with tl.copyin():
            tl.load(grad_output_ptr + grad_row_offsets, grad_row_ub)
        
        # Accumulate to grad_weight at the index position
        # Note: This is a scatter-add operation
        # We need to get the target index first
        with tl.compute():
            with tl.VFCompute():
                vreg_index = tl.micro.create_reg(dtype=tl.micro.int64)
                vreg_grad = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_accum = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_result = tl.micro.create_reg(dtype=tl.micro.float32)
                
                # Load the index
                tl.micro.load2reg(vreg_index, index_ub[i])
                
                # Calculate number of vector loops
                vec_loops = embedding_dim // VEC_LEN
                
                # Accumulate each vector element
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Load gradient
                    tl.micro.load2reg(vreg_grad, grad_row_ub[base])
                    # Add to grad_weight (scatter operation)
                    # Note: The actual accumulation happens in global memory
                    # Here we compute the vector addition
                    tl.micro.vadd(vreg_result, vreg_grad, vreg_accum)
                    tl.micro.storefromreg(grad_row_ub[base], vreg_result)
        
        # COPYOUT: Store accumulated result back to grad_weight
        # Calculate target position in grad_weight
        # grad_weight[index] += grad_row
        with tl.copyout():
            # Note: The actual scatter-add to grad_weight needs special handling
            # We compute the target offset and perform atomic add
            target_offset = index_ub[i] * embedding_dim + tl.arange(0, embedding_dim)
            tl.store(grad_weight_ptr + target_offset, grad_row_ub)


def embedding_sparse_backward_host(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    grad_weight: torch.Tensor,
    num_weights: int,
    padding_idx: int,
    scale_grad_by_freq: bool
):
    N = grad_output.shape[0]
    embedding_dim = grad_output.shape[1]
    
    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 32
    indices_per_core = N // n_cores
    
    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # Process one row of grad_output at a time per index
    # embedding_dim elements per row
    
    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    embedding_sparse_backward_kernel[n_cores](
        grad_output,
        indices,
        grad_weight,
        num_weights,
        indices_per_core,
        embedding_dim,
        padding_idx,
        scale_grad_by_freq
    )
