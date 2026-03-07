---
name: regbase_dsl_lowering_v2
description: Translate regbase DSL into AscendC code through multiple passes with explicit build.sh compile gate after each pass.
subagent:
  enabled: true
  agent_type: general
  reason: "Regbase DSL lowering involves 4 complex transformation passes; process pass additionally includes VFCompute-to-MicroAPI lowering with strict coding conventions."
  timeout: 1200  # 20 minutes
  max_iterations: 15
---


## What I do

Use Sub-Agent to translate the operator DSL into AscendC code through four passes: `tiling_pass`, `init_pass`, `process_pass`, and `process_nonaligned_pass`.
The input AscendC code may already include modifications from earlier passes. Apply **only** the transformation described in the task.


## When to use me

Use this after Ascend950 operator project creation to lower DSL code to AscendC code

## Workflow

use **Sub-Agent Strategy**

This skill uses a subagent to handle the complex multi-pass transformation:
- The subagent autonomously executes all 4 passes sequentially
- Runs compile gate after each pass with fixed command `cd {workspace_dir} && rm build build_out -rf && bash build.sh --pkg --soc=ascend950 --ops={custom_op_name} -j$(nproc)`
- Handles compilation errors with automatic retry (up to 3 attempts)
- Manages intermediate file state and error recovery
- Reports progress after each pass

## Read the operator DSL file `output/{op_name}/{op_name}_dsl.py` and the directory created by the previous AscendC project generation step
If `op_class` is not provided by upstream, use `demo` as the default op class.

#### Project Layout (Required)
Use the following workspace structure as the canonical read/write scope:
```text
{workspace_dir}/
  build.sh  # build entry for --pkg
  {op_class}/  # default: demo (when op_class is missing)
    {custom_op_name}/
      CMakeLists.txt
      op_host/
        arch35/                         # tiling code for Ascend950
          {custom_op_name}_tiling.cpp   # host tiling compute + blockDim + tiling serialization
        {custom_op_name}_def.cpp  # op registration, IO/attr, AICore config
        {custom_op_name}_infershape.cpp  # infer shape/data type
      op_kernel/
        arch35/                         # kernel code for Ascend950
          {custom_op_name}_tiling_data.h  # tiling struct
          {custom_op_name}_tiling_key.h  # tiling key / mode definitions
          {custom_op_name}.h  # kernel class implementation header
        {custom_op_name}_apt.cpp  # kernel entry wired to GET_TILING_DATA. For Ascend950, it is necessary to check the "_apt" suffix and pay attention to the corresponding association made in the "{custom_op_name}_def.cpp" file.
```
Compile command must be executed from `{workspace_dir}`.

## Based on the operator DSL file, sequentially execute four transformation passes.
After each pass, run compile command from workspace root:
`cd {workspace_dir} && rm build build_out -rf && bash build.sh --pkg --soc=ascend950 --vendor_name=custom --ops={custom_op_name} -j$(nproc)`.
If compilation fails, use compile output for diagnosis, apply minimal fix, then retry (max 3 attempts).
Specifically, the four transformation passes are as follows:

## 1. `tiling_pass`'s task description is below：

#### Tiling Instruction for DSL → AscendC Conversion

When converting AscendDSL kernels into AscendC, the **tiling logic must be moved to the host side**.  
The purpose of tiling is to compute all scalar parameters, attributes, and workspace requirements on the host and store them in a tiling struct that will be passed to the AscendC kernel.

AscendC kernels follow the SPMD execution model: each core handles one data block.  
Thus, tiling must determine how data is partitioned across cores.

#### Required Components in Tiling

### 1.1 Define a Tiling Struct
Create a tiling data structure.
This struct stores:
- All scalar values originally computed in DSL.
- Attributes (if any).

### 1.2 Compute and Set Tiling Parameters
All scalar computations that were inside DSL must be moved to the host:
- Core partitioning logic (e.g. rows per core, tiles per core)
- UB tiling parameters (tile sizes, loop counts)
- Shape-derived constants

### 1.3 Set Kernel Attributes
If used attributes, add corresponding fields into the tiling struct.
Access attributes via context->GetAttrs()->GetAttrPointer<float>(index).

### 1.4 Set Workspace Sizes

Workspace should be allocated in AscendC **only when the original DSL host code explicitly allocates a GM buffer for intermediate results**.

In other words:

- If the DSL contains statements like:
```python
workspace = torch.empty(n, dtype=torch.float32, device=...)
```
In such cases:
```cpp
#include "tiling/platform/platform_ascendc.h" // must include for using PlatformAscendC

  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  currentWorkspace[0] = requiredWorkspaceBytes + sysWorkspaceSize;
```
### 1.5 Refer to the existing knowledge of AscendC API in `references/ascend_api/`, example usages of specific APIs are as follows:

**API Name:** `GetAttrPointer`  

**Function Prototype:**  
```cpp
template<typename T>
const T* GetAttrPointer(size_t index) const
```

**Usage Example:** 
To obtain the first attribute (negative_slope):
```cpp
namespace ops {
class LeakyReluCustom : public OpDef {
public:
    LeakyReluCustom(const char *name) : OpDef(name)
    {
        // Define the attribute with default value
        this->Attr("negative_slope").AttrType(OPTIONAL).Float(0.0);
    }
};
}
```
```cpp
namespace optiling {
static ge::graphStatus LeakyReluCustomTilingFunc(gert::TilingContext *context)
{
    gert::TilingContext context;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();

    // Access the attribute value by index
    const float* negativeSlope = attrs->GetAttrPointer<float>(0);
}
}
```

### 1.6 Based on the operator category, refer to the most appropriate `tiling` template for the corresponding operator under the `references/lowering_examples/` directory and perform the transformation accordingly.


## 2. `init_pass`' task description is below：

Implement kernel code init part in AscendC kernels based on the AscendDSL code. 

### 2.1 DSL to AscendC Kernel Key Principles
#### 2.1.1. Parameter and Core Setup

| DSL Concept | AscendC Implementation | Principle |
| :--- | :--- | :--- |
| **DSL Tiling Parameters** (`rows_per_core`, `tile_length`, etc.) | Store these as **`uint32_t` member variables** within the AscendC class. | These parameters determine the loop bounds and data access size within the `Process()` method. |
| **program_id** | Retrieve using **`GetBlockIdx()`** in the `Init()` method. | This value is used to calculate the starting GM address for the core's data partition. |
| **Global Memory (GM) Access Ranges** | Calculated and configured using **`SetGlobalBuffer`**. | Configure the **`In`** and **`Out`** Tensors (member variables) to ensure the AI Core accesses only its assigned block of data from Global Memory (GM). |

---

#### 2.1.2. Buffer and Queue Initialization

You must strictly select the type of variable, either TBuf (Calculation Buffer) or TQue (Data Queue), based on its purpose in the data flow. This is a core requirement for AscendC kernel design.

| DSL Buffer Type | AscendC Object Type | VEC TPosition | Initialization and Purpose |
| :--- | :--- | :--- | :--- |
| **Input Buffers** (e.g., ub used in copyin) | **`TQue`** (Tensor Queue) | **VECIN** (Vector Input) | **Purpose:** Used for synchronized data transfer into the `Compute` function. **Initialization:** `pipe.InitBuffer(TENSOR_QUEUE, slot_count, SIZE_IN_BYTES)`. |
| **Output Buffers** (e.g., ub used in copyout) | **`TQue`** (Tensor Queue) | **VECOUT** (Vector Output) | **Purpose:** Used for synchronized data transfer out of the `Compute` function to `CopyOut`. **Initialization:** `pipe.InitBuffer(TENSOR_QUEUE, slot_count, SIZE_IN_BYTES)`. |
| **Intermediate/Working Buffers** (`tmp_ub`, `shared_ub`) | **`TBuf`** (Tensor Buffer) | **VECCALC** (Vector Calculation) | **Purpose:** Used for temporary, short-term storage during a single `Compute` phase (e.g., reduction workspace, intermediate results). **Initialization:** `pipe.InitBuffer(TENSOR_BUFFER, SIZE_IN_BYTES)`. |


### 2.2 Based on the operator category, refer to the most appropriate `init` template for the corresponding operator under the `references/lowering_examples/` directory and perform the transformation accordingly.


### 2.3 Refer to the existing knowledge of AscendC API in `references/ascend_api/`.

## 3. `process_pass`'s task description is below：

Implement the kernel process part in AscendC kernels based on AscendDSL code.

### DSL to AscendC Kernel Key Principles
### 3.1 Overall Code Structure and Control Flow

The AscendC code must map the DSL's overall workload execution model onto the AI Core's execution environment.

| DSL Concept | AscendC Implementation | Principle |
| :--- | :--- | :--- |
| **Workload Loop** (Iterating over partitioned data/tiles) | Encapsulated in the **`Process()`** method. | `Process()` manages the execution loop over the data units assigned to the core. |
| **Computational Phases** | `Process()` must call dedicated functions: **`CopyInX`**, **`ComputeX`**, and **`CopyOutX`**. |  Use numbering (e.g., `CopyIn1`, `Compute2`) if the core logic involves multiple distinct passes or data movement steps. |
| **Function Definition** | Each stage function must be defined as `__aicore__ inline` and accept the current loop index (`uint32_t idx`) if needed for global memory (GM) address calculation. | Standard kernel function attributes and structure. |

Regbase VFCompute note:
- All compute logic is expressed via `tl.VFCompute()` and lowered to MicroAPI register instructions.
- Each micro instruction operates on a fixed register length `GetVRegSize()`.
- Active lanes are controlled by `MaskReg` (no per-op `count` parameter in micro ops).


### 3.2. Data and Buffer Management

This section defines how DSL's memory allocation and movement map to AscendC's Queue and Tensor Buffer (`TBuf`) system for managing the Unified Buffer (UB).

#### 3.2.1. Data Loading (`CopyInX` Functions)

1.  **Allocate UB Space:** Use the appropriate input queue's **`AllocTensor<T>()`** method to reserve a local tensor in the UB.
2.  **Move Data (GM to UB):** Use **`AscendC::DataCopy`** to transfer the data tile from Global Memory (DSL's input tensor) to the local UB tensor.
3.  **Transfer to Compute:** Use the input queue's **`EnQue()`** method to pass the loaded local tensor to the next stage.

#### 3.2.2 Computation (`ComputeX` Functions)

1.  **Acquire All Tensors (Mandatory Start):** At the **very beginning** of every `ComputeX` function, obtain all tensors required for that calculation phase:
    * **Input Tensors:** Dequeue from the input queue(s) (`inQueue.DeQue<T>()`).
    * **Working Buffers:** For internal temporary buffers, use the pre-defined member Tensor Buffers' (`TBuf`) **`Get<T>()`** method (e.g., `sharedBuf.Get<float>()`).
2.  **Execute Logic:** In regbase, all compute is lowered via `tl.VFCompute()` to MicroAPI register ops (fixed `GetVRegSize()` length, masked by `MaskReg`).
    * **Regbase VFCompute Rule (additional):** For DSL blocks under `with tl.VFCompute():`, lower to `AscendC::MicroAPI` style code.
      - Keep `__local_mem__` pointer declarations outside `__VEC_SCOPE__`.
      - Declare each `AscendC::MicroAPI::RegTensor<T>` on a separate line.
      - Use `AscendC::MicroAPI::MaskReg` + `AscendC::MicroAPI::UpdateMask<T>(...)`.
      - `UpdateMask<T>(uint32_t &scalarValue)` uses `scalarValue` as the remaining element count to operate on, generates the corresponding `MaskReg`, and decrements `scalarValue` by `VL_T` after each call. In loops, use `uint32_t sreg = count;` and call `UpdateMask` each iteration without manual decrement.
      - Use `AscendC::MicroAPI::DataCopy` for reg<->ub data movement in VF scope.
      - Lower arithmetic directly by DSL semantics (e.g. `vadd` -> `AscendC::MicroAPI::Add`) without adding unrelated operations.
3.  **Flow Control:**
    * If the result is needed by a subsequent stage (`Compute` or `CopyOut`), use the output queue's **`EnQue()`** method.
    * Once an input tensor is processed and no longer needed, use **`FreeTensor()`** on its originating queue.
4.  **Global synchronization**
When different kernels operate on the same global memory and potential data dependency issues arise, synchronization statements `AscendC::SyncAll()` are inserted.

#### 3.2.3. Data Storing (`CopyOutX` Functions)

1.  **Acquire Result:** Use the output queue's **`DeQue<T>()`** method to retrieve the final result tensor from the previous stage.
2.  **Move Data (UB to GM):** Use **`AscendC::DataCopy`** to transfer the result from the local UB tensor to the DSL's output Global Tensor.
3.  **Release UB Space:** Use **`FreeTensor()`** on the output queue to release the local tensor buffer.


### 3.3 Refer to the existing knowledge of AscendC MicroAPI in `references/ascend_api/`.

- Use `tl_micro_routing.md` for micro instruction definitions and routing tables.
- Note: `GetValue` belongs to Tensor methods (LocalTensor/GlobalTensor), not micro instructions.

### 3.4 Based on the operator category, refer to the most appropriate `process` template for the corresponding operator under the `references/lowering_examples/` directory and perform the transformation accordingly.

For regbase process lowering, prefer templates under current skill path `references/lowering_examples/` (for example leaky_relu, softmax), then generalize to target op.

## 4. `process_nonaligned_pass`'s task description is below：
Process non-32-byte–aligned data transfers in AscendC kernels and **output the full, complete kernel code**.

For all data transfers in the `CopyIn` and `CopyOut` stages:
- If the **data size being transferred** is 32-byte aligned, keep the original `AscendC::DataCopy` implementation.
- If the **data size is not 32-byte aligned**, replace `AscendC::DataCopy` with `AscendC::DataCopyPad`.

⚠️ Important:
- Do NOT output partial code or diffs.

### 4.1 Refer to the existing knowledge of AscendC API in `references/ascend_api/`, example usages of specific APIs are as follows:

```
API Name: DataCopy
API Description: Data transfer interface for aligned data. 
Parameter List:
  - dstLocal or dstGlobal: Destination operand. Type: LocalTensor or GlobalTensor.
  - srcGlobal or srcLocal: Source operand. Type: GlobalTensor or LocalTensor.
  - calCount: Number of elements involved in the transfer. The amount of data transferred must be a multiple of 32 bytes.

API Name: DataCopyPad
API Description: Data transfer interface for non-aligned data.
Parameter List:
  - dstLocal or dstGlobal: Destination operand. Type: LocalTensor or GlobalTensor.
  - srcGlobal or srcLocal: Source operand. Type: GlobalTensor or LocalTensor.
  - dataCopyParams, needed for all situations, typically set to {1, count * sizeof(dtype), 0, 0} for contiguous data.
  - padParams, only needed for Global Memory->Local Memory, usually {false, 0, 0, 0} when padding is not required.
Example:
```cpp
AscendC::DataCopyPad(dstGlobal, srcLocal, {1, static_cast<uint16_t>(1 * sizeof(float)), 0, 0, 0}); // four parameters for dataCopyParams: blockCount, blockLen, srcStride, dstStride
AscendC::DataCopyPad(dstLocal, srcGlobal, {1, static_cast<uint16_t>(20 * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0}); // Global Memory->Local Memory, needs four parameters
```

### 4.2 Refer to the examples in the `references/lowering_examples/non_aligned/` directory for the transformation.

## Note

- Apply **only** the transformation described in the task.  
- Follow the logic strictly as defined in the AscendDSL code.  Do **not** introduce extra logic (e.g., conditional checks).  
- Maintain the original code formatting and structure.
- The AscendC code generated by each pass overwrites the existing files directly in the AscendC project.
- In case of compilation failure, attempt up to **three** rounds of automatic repair.
- Provide clear status messages after each pass transformation and after each compilation attempt.
- Compile diagnostics source must be the terminal output of `build.sh` command above.
- When include `{custom_op_name}_tiling_data.h` and `{custom_op_name}_tiling_key.h`, use relative paths instead of absolute paths.