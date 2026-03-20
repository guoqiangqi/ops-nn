import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def diagflat_kernel(
    input_ptr, output_ptr,
    input_size, output_size,
    offset,
    rows_per_core, tile_length
):
    """
    Kernel for diagflat operation.
    Flattens input and creates a diagonal matrix.
    """
    pid = tl.program_id(0)
    row_start_idx = pid * rows_per_core
    row_end_idx = row_start_idx + rows_per_core
    
    # VEC_LEN = register width (bytes) / element size (bytes)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)
    
    # ------------------------------------------------------------
    # UB Buffers
    # input_ub: flattened input values (read once and reused)
    # output_row_ub: one row of the output matrix
    # ------------------------------------------------------------
    input_ub = tl.alloc_ub(input_size, dtype=tl.float32)
    output_row_ub = tl.alloc_ub(output_size, dtype=tl.float32)
    
    # ------------------------------------------------------------
    # COPYIN: Load input data from global memory to UB
    # All cores load the same input data (broadcast)
    # ------------------------------------------------------------
    with tl.copyin():
        # Load input in chunks if needed
        input_loops = (input_size + tile_length - 1) // tile_length
        for i in range(input_loops):
            start = i * tile_length
            end = min(start + tile_length, input_size)
            offsets = start + tl.arange(0, end - start)
            tl.load(input_ptr + offsets, input_ub[start:end])
    
    # ------------------------------------------------------------
    # COMPUTE: Process output rows
    # Each core processes its assigned rows
    # ------------------------------------------------------------
    vec_loops = output_size // VEC_LEN
    
    for row_idx in range(row_start_idx, row_end_idx):
        # Calculate which diagonal element (if any) goes in this row
        # For offset >= 0: diagonal element at column (row_idx - offset)
        # For offset < 0: diagonal element at column (row_idx - offset)
        diag_col = row_idx - offset
        
        with tl.compute():
            with tl.VFCompute():
                # Registers for computation
                vreg_zero = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_input_val = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)
                
                # Initialize zero register
                tl.micro.duplicate(vreg_zero, 0.0)
                
                # Get the input value for this diagonal position (if valid)
                # Valid when diag_col >= 0 and diag_col < input_size
                # and row_idx >= 0 and row_idx < output_size
                is_valid_diag = (diag_col >= 0) and (diag_col < input_size)
                
                # Load the diagonal value if valid, otherwise use 0
                # Since we can't do if-else in VFCompute, we'll handle this
                # by loading and using a flag approach
                if is_valid_diag:
                    tl.micro.load2reg(vreg_input_val, input_ub[diag_col:diag_col+1])
                else:
                    tl.micro.duplicate(vreg_input_val, 0.0)
                
                # Fill the row: zeros everywhere except at diag_col
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # For each position in the vector, determine if it's the diagonal position
                    for k in range(VEC_LEN):
                        col_idx = base + k
                        if col_idx == diag_col and is_valid_diag:
                            tl.micro.storefromreg(output_row_ub[base + k:base + k + 1], vreg_input_val)
                        else:
                            tl.micro.storefromreg(output_row_ub[base + k:base + k + 1], vreg_zero)
        
        # ------------------------------------------------------------
        # COPYOUT: Store output row to global memory
        # ------------------------------------------------------------
        with tl.copyout():
            offsets = row_idx * output_size + tl.arange(0, output_size)
            tl.store(output_ptr + offsets, output_row_ub)


def diagflat_host(x: torch.Tensor, output: torch.Tensor, offset: int = 0):
    """
    Host function for diagflat operation.
    
    Args:
        x: Input tensor of any shape
        output: Output diagonal matrix tensor
        offset: Diagonal offset (0=main, positive=upper, negative=lower)
    """
    # Get input size (flattened)
    input_size = x.numel()
    
    # Calculate output matrix size
    # For offset=0: output is (N, N) where N = input_size
    # For offset=k: output is (N+|k|, N+|k|)
    output_size = input_size + abs(offset)
    
    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 32
    # Each core processes some rows of the output matrix
    rows_per_core = output_size // n_cores
    
    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # We process the output matrix row by row.
    # Each row has output_size elements.
    # Set tile_length to handle partial loads when input_size is large.
    tile_length = min(256, input_size)
    
    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    diagflat_kernel[n_cores](
        x, output,
        input_size, output_size,
        offset,
        rows_per_core, tile_length
    )
