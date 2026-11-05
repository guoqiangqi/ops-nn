# IndexToAddr

## Supported Products

| Product | Supported |
| ---- | :----: |
| <term>Ascend 950PR&950DT Series</term> | Yes |
| <term>Atlas A3 Series</term> | Yes |
| <term>Atlas A2 Series</term> | Yes |
| <term>Atlas 200I/500 A2 Inference Products</term> | No |
| <term>Atlas Inference Series</term> | Yes |
| <term>Atlas Training Series</term> | Yes |

## Function

- Generates an address table for each row in a block from the block index, original matrix shape, block shape, and base address.

## Parameters

| Name | I/O/Attribute | Description | Data Type | Format |
| ---- | ---- | ---- | ---- | ---- |
| `base_addr` | Input | Base address tensor with shape `[2]`. | INT64, UINT64 | ND |
| `x` | Input | Block index tensor with shape `[2]`; element 0 is the block row index and element 1 is the block column index. | INT64, UINT64 | ND |
| `ori_shape` | Attribute | Original matrix shape, a list of length 2. | ListInt | - |
| `block_size` | Attribute | Block shape, a list of length 2. | ListInt | - |
| `ori_storage_mode` | Attribute | Original matrix storage mode. Defaults to `Matrix`; only `Matrix` is supported. | STRING | - |
| `block_storage_mode` | Attribute | Block storage mode. Defaults to `Matrix`; only `Matrix` is supported. | STRING | - |
| `rank_id` | Attribute | Rank ID. Defaults to 0. | INT | - |
| `dtype` | Attribute | Base data type. Defaults to `DT_FLOAT`. | TYPE | - |
| `addrs_table` | Output | Address table tensor with shape `[block_size[0], 4]`. | INT64, UINT64 | ND |

## Constraints

- `base_addr` and `x` must have the same data type.
- `base_addr` and `x` must be one-dimensional tensors with two elements each.
- `ori_shape` and `block_size` must each be a `ListInt` of length 2, and every dimension must be positive.
- `ori_storage_mode` and `block_storage_mode` support only `Matrix`.
- `x[0]` and `x[1]` must be non-negative. In addition, `x[0] * block_size[0]` must be less than `ori_shape[0]`, and `x[1] * block_size[1]` must be less than `ori_shape[1]`.
- The output tensor must contain at least `block_size[0] * 4` elements.

## Usage

| Usage | Example | Description |
| ---- | ---- | ---- |
| Graph mode | [test_geir_index_to_addr](./examples/test_geir_index_to_addr.cpp) | Builds the operator graph with [operator IR](./op_graph/index_to_addr_proto.h) and invokes `IndexToAddr`. |
